"""Pre-norm ParaSLSTM + SwiGLU residual block for stacking LMs / SSM hybrids."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layers.para_rnn import ParaRNN
from pararnn.solvers.newton import NewtonConfig, NewtonStats


class SwiGLU(nn.Module):
    """Gated MLP used in LLaMA-style blocks (``SiLU(u) * v``).

    ``mlp_ratio=4`` yields hidden width ``4 * d_model`` (BabyLM / common
    LLM default). The up-projection is ``2 * hidden`` before the gate split.

    Attributes
    ----------
    up : nn.Linear
        Projection ``d_model → 2 * hidden``.
    down : nn.Linear
        Projection ``hidden → d_model``.
    """

    def __init__(self, d_model: int, *, mlp_ratio: float = 4.0) -> None:
        """
        Parameters
        ----------
        d_model : int
            Model / residual stream width.
        mlp_ratio : float, default=4.0
            Expansion factor: ``hidden = int(mlp_ratio * d_model)``.

        Raises
        ------
        ValueError
            When ``mlp_ratio <= 0`` or the resulting ``hidden`` is ``< 1``.
        """
        super().__init__()
        if mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be > 0, got {mlp_ratio!r}")
        hidden = int(mlp_ratio * d_model)
        if hidden < 1:
            raise ValueError(f"mlp_ratio={mlp_ratio} yields hidden={hidden} for d_model={d_model}")
        self.up = nn.Linear(d_model, 2 * hidden)
        self.down = nn.Linear(hidden, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : Tensor
            Input. Tensor of shape ``(..., d_model)``.

        Returns
        -------
        y : Tensor
            Output. Tensor of shape ``(..., d_model)``.
        """
        u, v = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(u) * v)


class BlockRMSNorm(nn.Module):
    """RMSNorm inside contiguous groups of ``group`` channels.

    ``mix='tree'`` uses ``group=4``, one sLSTM node. A root's activation
    scale stays on the root; leaves in the same tree keep their own RMS.
    Trees do not share a group.
    """

    def __init__(self, d_model: int, *, group: int, eps: float = 1e-6) -> None:
        super().__init__()
        if group < 1 or d_model % group != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by BlockRMSNorm group={group}"
            )
        self.group = int(group)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        group = self.group
        y = x.reshape(*x.shape[:-1], -1, group)
        inv = y.square().mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        y = y * inv
        weight = self.weight.view(-1, group)
        return (y * weight).reshape(x.shape)


class ParaSLSTMBlock(nn.Module):
    """Pre-norm residual: RMSNorm → ParaRNN(ParaSLSTM) → + → RMSNorm → SwiGLU → +.

    ``mix='tree'`` swaps both norms for :class:`BlockRMSNorm` over each
    4-channel node and refuses ``causal_conv=True`` (no Conv1d on this path).

    Attributes
    ----------
    d_model : int
        Residual stream width (also ``ParaSLSTM`` ``d_in`` / ``d_h``).
    norm_rnn : nn.RMSNorm
        Pre-norm before the recurrent branch.
    rnn : ParaRNN
        Single-layer ``ParaSLSTM`` wrapper with ``output_hidden=True``.
    norm_mlp : nn.RMSNorm
        Pre-norm before the SwiGLU branch.
    mlp : SwiGLU
        Feed-forward network.
    drop : nn.Dropout or nn.Identity
        Residual dropout.

    See Also
    --------
    ParaSLSTM, ParaRNN, SwiGLU
    """

    def __init__(
        self,
        d_model: int,
        *,
        mlp_ratio: float = 4.0,
        mix: str = "diag",
        n_blocks: int | None = None,
        d_block: int | None = None,
        n_heads: int | None = None,
        config: NewtonConfig | None = None,
        solver: str = "auto",
        max_recurrent_norm: float | None = 0.5,
        dropout: float = 0.0,
        eps: float = 1e-6,
        recurrence: str = "exp",
        forget_bias_init: float | tuple[float, float] | None = None,
        d_tree: int | None = None,
        causal_conv: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        d_model : int
            Model width (``>= 1``).
        mlp_ratio : float, default=4.0
            SwiGLU expansion factor.
        mix : {'diag', 'block', 'dense'}, default='diag'
            ``ParaSLSTM`` recurrent mixing mode. ``'head'`` is stored as ``'block'``.
        n_blocks : int or None, default=None
            Block count when ``mix='block'``.
        d_block : int or None, default=None
            Block width when ``mix='block'``.
        n_heads : int or None, default=None
            Alias of ``n_blocks``.
        config : NewtonConfig or None, default=None
            Newton settings. Defaults to ``NewtonConfig(max_iters=3)``
            (paper uses 3 Newton iterations for ParaGRU/ParaLSTM; sLSTM
            training in this repo follows the same ``K=3`` default).
        solver : {'auto', 'newton', 'sequential'}, default='auto'
            Forwarded to ``ParaRNN``.
        max_recurrent_norm : float or None, default=0.5
            App. C.1 clip on ``R`` (Danieli / this repo BabyLM default).
        dropout : float, default=0.0
            Residual dropout probability.
        eps : float, default=1e-6
            Epsilon for both ``RMSNorm`` layers.
        recurrence : {'exp', 'sigmoid'}, default='exp'
            Gate algebra on the cell (``ParaSLSTM.recurrence``).
        forget_bias_init : float or (float, float) or None, default=None
            Forwarded to ``ParaSLSTM``. ``None`` keeps cell defaults
            (zeros on ``exp``; linspace 3.4→6.0 on ``sigmoid``).
        d_tree : int or None, default=None
            Forest depth for ``mix='tree'``. ``None`` selects 3.
        causal_conv : bool, default=False
            Must stay ``False``. This block has no causal Conv1d; a ``k=4``
            conv would hold local memory beside ``R``.

        Raises
        ------
        ValueError
            When ``d_model < 1``, ``mix='block'`` lacks ``n_blocks`` / ``d_block``,
            those are set with another mix, or ``causal_conv`` is set.
        """
        super().__init__()
        if causal_conv:
            raise ValueError(
                "causal_conv must be False. ParaSLSTMBlock has no Conv1d, "
                "so the recurrent mix is the only horizontal memory."
            )
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model!r}")
        self.causal_conv = False
        # App. C.1 default clip 0.5 on R (Danieli / this repo BabyLM).
        if mix == "head":
            mix = "block"
        if n_heads is not None:
            if n_blocks is not None and n_blocks != n_heads:
                raise ValueError(f"n_blocks={n_blocks} and n_heads={n_heads} disagree")
            n_blocks = n_heads
        cell_kw: dict = {
            "mix": mix,
            "max_recurrent_norm": max_recurrent_norm,
            "recurrence": recurrence,
            "forget_bias_init": forget_bias_init,
        }
        if mix == "block":
            if n_blocks is None and d_block is None:
                raise ValueError("mix='block' requires n_blocks or d_block")
            cell_kw["n_blocks"] = n_blocks
            cell_kw["d_block"] = d_block
        elif mix == "tree":
            raise ValueError("mix='tree' is archived in archive/slstm_lowrank_tree")
        elif n_blocks is not None or d_block is not None:
            raise ValueError("n_blocks and d_block are only used with mix='block'")
        elif d_tree is not None:
            raise ValueError("d_tree is only used with mix='tree'")
        self.d_model = int(d_model)
        self.norm_rnn = nn.RMSNorm(d_model, eps=eps)
        self.rnn = ParaRNN(
            ParaSLSTM(d_model, d_model, **cell_kw),
            config=config or NewtonConfig(max_iters=3),
            output_hidden=True,
            solver=solver,
        )
        self.norm_mlp = nn.RMSNorm(d_model, eps=eps)
        self.mlp = SwiGLU(d_model, mlp_ratio=mlp_ratio)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    @property
    def last_stats(self) -> list[NewtonStats]:
        """Per-layer Newton stats from the most recent recurrent forward."""
        return list(self.rnn.last_stats)

    def forward(self, x: Tensor) -> Tensor:
        """Apply pre-norm RNN and SwiGLU residual branches.

        Parameters
        ----------
        x : Tensor
            Input. Tensor of shape ``(batch, time, d_model)``.

        Returns
        -------
        y : Tensor
            Output. Tensor of shape ``(batch, time, d_model)``.

        Raises
        ------
        ValueError
            When ``x`` is not rank-3 or the last dim differs from
            ``d_model``.
        """
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected x (B, T, {self.d_model}), got {tuple(x.shape)}")
        x = x + self.drop(self.rnn(self.norm_rnn(x)))
        return x + self.drop(self.mlp(self.norm_mlp(x)))
