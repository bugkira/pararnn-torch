"""sLSTM (Beck et al. 2024) as a Newton cell.

State ``(..., 4, hidden_size)`` = ``(c, n, m, h)``. Stabilizer ``max``, exp
input/forget, normalizer ``n``, memory mixing ``R h``.

``mix='diag'`` is the fused path: channelwise ``R``, 4×4 Jacobian per
feature, Triton Newton. ``mix='block'`` is a block-diagonal ``R``: dense
``d_block × d_block`` inside each block. Newton scans the per-block
``(4 d_block)×(4 d_block)`` monoid. ``mix='dense'`` is a full-width ``R``
oracle for tests (``hidden_size`` capped at ``DENSE_MAX_HIDDEN``).
``lowrank`` and ``tree`` live in ``archive/slstm_lowrank_tree``.

Newton init is the ``R h = 0`` unroll (running ``m``/``n``). Recurrent mix
is exactly one of ``R`` / ``R_dense`` / ``R_block``.
"""

from __future__ import annotations

import logging
import warnings
from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pararnn.cells.protocol import resolve_layer_sizes
from pararnn.layout import (
    SLSTM_CELL,
    SLSTM_HIDDEN,
    SLSTM_NORMALIZER,
    SLSTM_SLOTS,
    SLSTM_STABILIZER,
)
from pararnn.weight_init import kaiming_uniform_linear_, xavier_gaussian_vec_

log = logging.getLogger(__name__)

_MIX = ("diag", "dense", "block")


def spectral_rescale(blocks: Tensor, cap: float) -> Tensor:
    """Scale each trailing matrix so its spectral norm is at most ``cap``.

    ``blocks`` ends in ``(n, n)``. A block already inside the cap is unchanged.
    """
    compute = blocks if blocks.dtype in (torch.float32, torch.float64) else blocks.float()
    sigma = torch.linalg.matrix_norm(compute, ord=2)
    scale = torch.clamp(cap / sigma.clamp_min(torch.finfo(compute.dtype).tiny), max=1.0)
    return blocks * scale.to(dtype=blocks.dtype).unsqueeze(-1).unsqueeze(-1)


_REC = ("exp", "sigmoid")
# Beck et al. xLSTM: forget biases linspace on [3, 6] so σ(b) spans
# timescales (thesis §forget gate). NX-AI ``bias_linspace_init_`` defaults
# start=3.4, end=6.0. Constant 0 leaves logsigmoid(0)=1/2 and the T=256
# marker product vanishes. Fallback if a length still dies: raise ``end``
# (log-grid on {6,8,10}) before a constant fill.
_SIGMOID_FORGET_BIAS = (3.4, 6.0)
_JAC = {
    "diag": "block4",
    "dense": "dense",
    "block": "block",
}
# Full-width J is (4 d_h)×(4 d_h). Cap so mix='dense' stays a unit-test oracle
# (autograd vs analytic), not a training width. Scan compose is O((4 d_h)³).
DENSE_MAX_HIDDEN = 8
RMode = Literal["near_i", "free"]
_BLOCK_WARN = (
    "mix='block' is a block-diagonal R: dense d_block×d_block inside each "
    "block. Newton scans the per-block (4 d_block)×(4 d_block) monoid: "
    "tiled on CUDA, Blelloch in PyTorch. One-step leaves keep four zero "
    "slot-blocks (c←n, n←c, m←c, m←n). Default fused training still uses "
    "mix='diag' (4×4 SRAM)."
)


class ParaSLSTM(nn.Module):
    """Four-slot sLSTM: state ``(..., 4, d_h)`` = ``(c, n, m, h)``.

    Beck et al. 2024 cell for Newton: exp gates, stabilizer ``m``, normalizer
    ``n``, mix ``R h``. Default ``mix='diag'`` is the fused 4×4 path;
    ``mix='block'`` is a block-diagonal ``R`` with a parallel monoid scan;
    ``dense`` is a test oracle (capped at ``DENSE_MAX_HIDDEN``).
    ``lowrank`` and ``tree`` are in ``archive/slstm_lowrank_tree``.

    Attributes
    ----------
    input_size, d_in, hidden_size, d_h : int
    state_slots : int
        Always ``4`` (``c, n, m, h``).
    hidden_slot : int
    mix : {'diag', 'block', 'dense', 'lowrank'}
    jac_structure : str
        ``block4`` / ``block`` / ``dense`` / ``woodbury``.
    n_blocks, d_block : int or None
        Block count and block width for ``mix='block'``. ``d_h = n_blocks * d_block``.
    rank : int or None
        Outer rank for ``mix='lowrank'``.
    r_mode : {'near_i', 'free'} or None
    max_recurrent_norm : float or None
        Cap on each recurrent gate. ``mix='diag'`` clamps entries.
        ``mix='block'`` rescales each ``d_block × d_block`` block so its
        spectral norm stays within the cap.
    eps : float
        Floor on ``n`` in the readout.
    W_x : nn.Linear
    R, R_block, R_dense, U, V, lam_logit, diag_free
        Active mix parameter for the chosen ``mix``.

    See Also
    --------
    ParaGRU, ParaLSTM, ParaSLSTMBlock, pararnn.solvers.slstm_picard
    """

    def __init__(
        self,
        input_size: int | None = None,
        hidden_size: int | None = None,
        *,
        d_in: int | None = None,
        d_h: int | None = None,
        mix: str = "diag",
        n_blocks: int | None = None,
        d_block: int | None = None,
        n_heads: int | None = None,
        d_tree: int | None = None,
        rank: int = 4,
        r_mode: RMode = "near_i",
        max_recurrent_norm: float | None = 0.5,
        eps: float = 1e-6,
        recurrence: Literal["exp", "sigmoid"] = "exp",
        forget_bias_init: float | tuple[float, float] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """
        Parameters
        ----------
        input_size : int or None, default=None
            Input feature width. Alias of ``d_in``.
        hidden_size : int or None, default=None
            Channel width. Alias of ``d_h``.
        d_in : int or None, default=None
            Alias for ``input_size``.
        d_h : int or None, default=None
            Alias for ``hidden_size``.
        mix : {'diag', 'block', 'dense', 'lowrank'}, default='diag'
            Recurrent mixing. ``'diag'`` uses channelwise ``R``.
            ``'block'`` uses a block-diagonal ``R`` and requires ``d_block``
            or ``n_blocks`` dividing ``hidden_size``. ``'dense'`` uses a
            full-width linear mix and requires
            ``hidden_size <= DENSE_MAX_HIDDEN``.
            ``'lowrank'`` uses ``R_g = diag + U_g V_gᵀ`` (M1b).
            ``'head'`` is accepted and stored as ``'block'``.
        n_blocks : int or None, default=None
            Block count for ``mix='block'``.
        d_block : int or None, default=None
            Block width for ``mix='block'``. ``n_blocks = hidden_size / d_block``.
        n_heads : int or None, default=None
            Alias of ``n_blocks``.
        d_tree : int or None, default=None
            Forest depth for ``mix='tree'``. ``None`` selects 3 (28 channels
            per tree). Allowed values are 1, 2, and 3.
        rank : int, default=4
            Outer rank of ``U Vᵀ`` for ``mix='lowrank'``.
        r_mode : {'near_i', 'free'}, default='near_i'
            ``near_i``: ``diag(σ(λ))`` with ``lam_logit=2.2`` (σ≈0.90).
            ``free``: unconstrained diagonal vector.
        max_recurrent_norm : float or None, default=0.5
            Cap on each recurrent gate. ``mix='diag'`` clamps every entry
            to ``[-cap, cap]``. ``mix='block'`` rescales each
            ``d_block × d_block`` block so its spectral norm is at most
            ``cap``. ``None`` disables the cap.
        eps : float, default=1e-6
            Additive floor on the normalizer in ``h = o * c / (n + eps)``.
            Unused when ``recurrence='sigmoid'`` (``n`` is already ``>= 1``).
        recurrence : {'exp', 'sigmoid'}, default='exp'
            Gate algebra. ``'exp'`` is the fused-kernel stabilizer
            (``f = exp(z_f + m - m_new)``, ``n + eps``). ``'sigmoid'``
            matches flashrnn 1.0.6 (``vanilla/slstm.py``,
            ``triton_fused/slstm_fw.py``): ``logsigmoid`` forget,
            ``m = z_i`` when ``n = 0``, uncapped ``exp(· - m)`` gates,
            ``n = max(fn + i, 1)``, readout ``o c / n``. Newton uses the
            matching block4 / packed Jacobian.
        forget_bias_init : float or (float, float) or None, default=None
            Forget-gate slice of ``W_x.bias`` (pack ``i,f,z,o`` →
            ``bias[d_h:2 d_h]``). ``None``: zeros on ``exp``; on
            ``sigmoid``, linspace ``(3.4, 6.0)`` (NX-AI xLSTM
            ``bias_linspace_init_``; Beck et al. interval [3, 6]).
            A scalar fills that slice; a pair is linspace over ``d_h``.
            ``0`` restores zeros on sigmoid.
        device : torch.device or str or None, default=None
            Parameter device.
        dtype : torch.dtype or None, default=None
            Parameter dtype.

        Raises
        ------
        ValueError
            When ``mix`` is unknown, ``n_blocks`` / ``d_block`` is misused, or
            ``mix='dense'`` exceeds ``DENSE_MAX_HIDDEN``.
        """
        super().__init__()
        if mix == "head":
            mix = "block"
        if mix not in _MIX:
            raise ValueError(f"mix must be one of {_MIX}, got {mix!r}")
        if n_heads is not None:
            if n_blocks is not None and n_blocks != n_heads:
                raise ValueError(
                    f"n_blocks={n_blocks} and n_heads={n_heads} disagree"
                )
            n_blocks = n_heads
        if recurrence not in _REC:
            raise ValueError(f"recurrence must be one of {_REC}, got {recurrence!r}")
        input_size, hidden_size = resolve_layer_sizes(input_size, hidden_size, d_in=d_in, d_h=d_h)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.d_in = input_size
        self.d_h = hidden_size
        self.state_slots = SLSTM_SLOTS
        self.hidden_slot = SLSTM_HIDDEN
        self.mix = mix
        self.jac_structure = _JAC[mix]
        self.max_recurrent_norm = max_recurrent_norm
        self.eps = eps
        self.recurrence = recurrence
        if forget_bias_init is None and recurrence == "sigmoid":
            forget_bias_init = _SIGMOID_FORGET_BIAS
        self.forget_bias_init = forget_bias_init
        self.n_blocks = None
        self.d_block = None
        self.W_x = nn.Linear(input_size, 4 * hidden_size, bias=True, **factory_kwargs)
        self.R = None
        self.R_dense = None
        self.R_block = None
        self.rank = int(rank)
        self.r_mode = r_mode
        if d_tree is not None:
            raise ValueError("mix='tree' is archived in archive/slstm_lowrank_tree")
        if mix == "diag":
            if n_blocks is not None or d_block is not None:
                raise ValueError("n_blocks and d_block are only for mix='block'")
            self.R = nn.Parameter(torch.empty(4, hidden_size, **factory_kwargs))
        elif mix == "dense":
            if n_blocks is not None or d_block is not None:
                raise ValueError("n_blocks and d_block are only for mix='block'")
            if hidden_size > DENSE_MAX_HIDDEN:
                raise ValueError(
                    "mix='dense' is a Jacobian oracle for tests "
                    f"(hidden_size <= {DENSE_MAX_HIDDEN}); got hidden_size={hidden_size}. "
                    "Use mix='diag'."
                )
            self.R_dense = nn.Linear(hidden_size, 4 * hidden_size, bias=False, **factory_kwargs)
        else:
            if d_block is not None:
                if d_block < 1 or hidden_size % int(d_block) != 0:
                    raise ValueError(
                        f"mix='block' needs d_block that divides hidden_size={hidden_size}, "
                        f"got {d_block!r}"
                    )
                implied = hidden_size // int(d_block)
                if n_blocks is not None and int(n_blocks) != implied:
                    raise ValueError(
                        f"n_blocks={n_blocks} disagrees with hidden_size/d_block={implied}"
                    )
                n_blocks = implied
            if n_blocks is None or int(n_blocks) < 1 or hidden_size % int(n_blocks) != 0:
                raise ValueError(
                    f"mix='block' needs d_block or n_blocks that divides "
                    f"hidden_size={hidden_size}, got n_blocks={n_blocks!r} d_block={d_block!r}"
                )
            self.n_blocks = int(n_blocks)
            self.d_block = hidden_size // self.n_blocks
            self.R_block = nn.Parameter(
                torch.empty(4, self.n_blocks, self.d_block, self.d_block, **factory_kwargs)
            )
            warnings.warn(_BLOCK_WARN, UserWarning, stacklevel=2)
            log.warning(
                "slstm_mix_block hidden_size=%d n_blocks=%d d_block=%d",
                hidden_size,
                self.n_blocks,
                self.d_block,
            )
        self.reset_parameters()
        if recurrence == "sigmoid":
            log.info(
                "slstm_recurrence_sigmoid mix=%s d_h=%d forget_bias=%s newton=diag_fused_or_triton_scan",
                mix,
                hidden_size,
                forget_bias_init,
            )

    @property
    def n_heads(self) -> int | None:
        """Alias of ``n_blocks`` for the packed monoid kernels."""
        return self.n_blocks

    @property
    def d_head(self) -> int | None:
        """Alias of ``d_block`` for the packed monoid kernels."""
        return self.d_block

    @property
    def R_head(self) -> nn.Parameter | None:
        """Alias of ``R_block`` for the packed monoid kernels."""
        return self.R_block

    def extra_repr(self) -> str:
        s = f"{self.input_size}, {self.hidden_size}, mix={self.mix!r}"
        if self.n_blocks is not None:
            s += f", n_blocks={self.n_blocks}, d_block={self.d_block}"
        s += f", max_recurrent_norm={self.max_recurrent_norm}, eps={self.eps}"
        if self.recurrence != "exp":
            s += f", recurrence={self.recurrence!r}"
        if self.forget_bias_init is not None:
            s += f", forget_bias_init={self.forget_bias_init!r}"
        return s

    def reset_parameters(self) -> None:
        kaiming_uniform_linear_(self.W_x.weight)
        nn.init.zeros_(self.W_x.bias)
        self._init_forget_bias()
        if self.R is not None:
            xavier_gaussian_vec_(self.R)
        elif self.R_dense is not None:
            nn.init.orthogonal_(self.R_dense.weight, gain=0.25)
        elif self.R_block is not None:
            for g in range(4):
                for blk in range(self.n_blocks):
                    nn.init.orthogonal_(self.R_block[g, blk], gain=0.25)

    def _init_forget_bias(self) -> None:
        init = self.forget_bias_init
        if init is None:
            return
        sl = self.W_x.bias.data[self.d_h : 2 * self.d_h]
        if isinstance(init, (tuple, list)):
            if len(init) != 2:
                raise ValueError(
                    f"forget_bias_init pair needs two floats, got {init!r}"
                )
            start, end = float(init[0]), float(init[1])
            sl.copy_(
                torch.linspace(start, end, self.d_h, device=sl.device, dtype=sl.dtype)
            )
        else:
            sl.fill_(float(init))

    def clipped_r(self) -> Tensor:
        if self.R is None:
            raise TypeError("clipped_r is for mix='diag'")
        if self.max_recurrent_norm is None:
            return self.R
        return self.R.clamp(-self.max_recurrent_norm, self.max_recurrent_norm)

    def clipped_r_block(self) -> Tensor:
        if self.R_block is None:
            raise TypeError("clipped_r_block is for mix='block'")
        if self.max_recurrent_norm is None:
            return self.R_block
        return spectral_rescale(self.R_block, float(self.max_recurrent_norm))

    def clipped_r_head(self) -> Tensor:
        """Alias of ``clipped_r_block`` for the packed monoid kernels."""
        return self.clipped_r_block()

    def step(self, state_prev: Tensor, x: Tensor, *, wx: Tensor | None = None) -> Tensor:
        """Advance one sLSTM step.

        Parameters
        ----------
        state_prev : Tensor
            Previous state. Tensor of shape ``(..., 4, d_h)`` with slots
            ``(c, n, m, h)``.
        x : Tensor
            Input at this step. Tensor of shape ``(..., d_in)``. Used when
            ``wx`` is omitted.
        wx : Tensor or None, default=None
            Optional precomputed ``W_x(x)``. When set, ``x`` is ignored for
            the input projection.

        Returns
        -------
        state_new : Tensor
            Next state. Tensor of shape ``(..., 4, d_h)``.
        """
        if wx is None:
            wx = self.W_x(x)
        h = state_prev[..., SLSTM_HIDDEN, :]
        return self._acts_from_pre(state_prev, wx + self._recurrent(h)).state_new

    def step_with_jacobian(
        self, state_prev: Tensor, x: Tensor, *, wx: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Advance one step and return the structured Jacobian.

        Layout follows ``jac_structure``. The channelwise skeleton is
        ``mix='diag'``. The Jacobian also chains ``tanh`` of the candidate,
        ``σ`` of the output gate, and ``n + eps``. At ties,
        ``torch.maximum`` splits the subgradient ``0.5 / 0.5``.

        Parameters
        ----------
        state_prev : Tensor
            Previous state. Tensor of shape ``(..., 4, d_h)``.
        x : Tensor
            Input at this step. Tensor of shape ``(..., d_in)``.
        wx : Tensor or None, default=None
            Optional precomputed ``W_x(x)``.

        Returns
        -------
        state_new : Tensor
            Next state. Tensor of shape ``(..., 4, d_h)``.
        jac : Tensor
            Jacobian whose layout matches ``jac_structure``:

            - ``'block4'`` (``mix='diag'``): ``(..., 4, 4, d_h)``
            - ``'block'``: ``(..., n_blocks, 4*d_block, 4*d_block)``
            - ``'dense'``: ``(..., 4*d_h, 4*d_h)``
            - ``'woodbury'`` (``mix='lowrank'``): ``(..., 4*d_h, 4*d_h)``
              packed leaf (eager); fused SMW keeps ``U,V`` factors on-chip.
            - ``'tree'``: ``(..., n_trees, n_edges, 16, 16)`` ancestor blocks.
        """
        if wx is None:
            wx = self.W_x(x)
        h = state_prev[..., SLSTM_HIDDEN, :]
        acts = self._acts_from_pre(state_prev, wx + self._recurrent(h))
        if self.mix == "diag":
            jac = self._jac_diag(acts)
        elif self.mix == "block":
            jac = self._jac_head(acts)
        else:
            jac = self._jac_dense(acts)
        return acts.state_new, jac

    def step_head(self, state: Tensor, wx_head: Tensor, r: Tensor) -> Tensor:
        """Advance one head with packed head-local tensors.

        Parameters
        ----------
        state : Tensor
            Head state. Tensor of shape ``(4, d_head)``.
        wx_head : Tensor
            Head input pre-activations. Tensor of shape ``(4, d_head)``.
        r : Tensor
            Head recurrent mix. Tensor of shape ``(4, d_head, d_head)``.

        Returns
        -------
        state_new : Tensor
            Next head state. Tensor of shape ``(4, d_head)``.
        """
        h = state[SLSTM_HIDDEN]
        pre = wx_head + torch.einsum("d,gde->ge", h, r)
        return self._step_from_pre(state, pre.reshape(4 * state.shape[-1]))

    def _recurrent(self, h: Tensor) -> Tensor:
        if self.R is not None:
            return (self.clipped_r() * h.unsqueeze(-2)).reshape(*h.shape[:-1], 4 * self.d_h)
        if self.R_block is not None:
            h_v = h.reshape(*h.shape[:-1], self.n_blocks, self.d_block)
            rec = torch.einsum("...nd,gnde->...gne", h_v, self.clipped_r_block())
            return rec.reshape(*h.shape[:-1], 4 * self.d_h)
        return self.R_dense(h)

    def zero_hidden_init(
        self, x: Tensor, *, wx: Tensor | None = None, h0: Tensor | None = None
    ) -> Tensor:
        """Newton guess: running ``(c, n, m)`` with ``R h = 0``.

        See ``pararnn.solvers.slstm_picard.slstm_zero_hidden_init``.
        """
        from pararnn.solvers.slstm_picard import slstm_zero_hidden_init

        if wx is None:
            wx = self.W_x(x)
        return slstm_zero_hidden_init(
            wx,
            eps=self.eps,
            h0=h0,
            forget="logsigmoid" if self.recurrence == "sigmoid" else "exp",
        )

    def picard_init(
        self,
        x: Tensor,
        *,
        wx: Tensor | None = None,
        h0: Tensor | None = None,
        n_picard: int = 1,
    ) -> Tensor:
        """Zero-hidden, then ``n_picard`` frozen-gate scans.

        See ``pararnn.solvers.slstm_picard.slstm_picard_init``.
        """
        from pararnn.solvers.slstm_picard import slstm_picard_init

        if wx is None:
            wx = self.W_x(x)
        return slstm_picard_init(self, wx, h0=h0, n_picard=n_picard)

    def _step_from_pre(self, state_prev: Tensor, pre: Tensor) -> Tensor:
        return self._acts_from_pre(state_prev, pre).state_new

    def _acts_from_pre(self, state_prev: Tensor, pre: Tensor) -> _SLSTMActs:
        c = state_prev[..., SLSTM_CELL, :]
        n = state_prev[..., SLSTM_NORMALIZER, :]
        m = state_prev[..., SLSTM_STABILIZER, :]
        z_i, z_f, z_z, z_o = pre.chunk(4, dim=-1)
        if self.recurrence == "sigmoid":
            # flashrnn 1.0.6: logsigmoid forget, m=z_i when n==0, uncapped
            # exp(·-m), n=max(fn+i, 1), h=o*c/n. Per-element n==0 matches
            # triton_fused/slstm_fw.py.
            log_f = F.logsigmoid(z_f)
            left = log_f + m
            first = n == 0
            m_stab = torch.maximum(left, z_i)
            m_new = torch.where(first, z_i, m_stab)
            alpha = torch.where(
                first, torch.zeros_like(z_i), _maximum_subgrad_left(left, z_i)
            )
            i_t = torch.exp(z_i - m_new)
            f_t = torch.exp(left - m_new)
            z = torch.tanh(z_z)
            s_n = f_t * n + i_t
            n_new = s_n.clamp_min(1.0)
            # clamp_min(1) passes a unit slope on the tie. torch.maximum splits 0.5.
            n_scale = (s_n >= 1).to(s_n.dtype)
            c_new = f_t * c + i_t * z
            o = torch.sigmoid(z_o)
            denom = n_new
            h_new = o * (c_new / denom)
            dleft_dzf = torch.sigmoid(-z_f)
            return _SLSTMActs(
                state_new=torch.stack((c_new, n_new, m_new, h_new), dim=-2),
                c=c,
                n=n,
                m=m,
                c_new=c_new,
                n_new=n_new,
                i=i_t,
                f=f_t,
                z=z,
                o=o,
                denom=denom,
                alpha=alpha,
                dleft_dzf=dleft_dzf,
                n_scale=n_scale,
            )
        left = z_f + m
        m_new = torch.maximum(left, z_i)
        alpha = _maximum_subgrad_left(left, z_i)
        i_t = torch.exp(z_i - m_new)
        f_t = torch.exp(z_f + m - m_new)
        z = torch.tanh(z_z)
        n_new = f_t * n + i_t
        c_new = f_t * c + i_t * z
        o = torch.sigmoid(z_o)
        denom = n_new + self.eps
        h_new = o * (c_new / denom)
        return _SLSTMActs(
            state_new=torch.stack((c_new, n_new, m_new, h_new), dim=-2),
            c=c,
            n=n,
            m=m,
            c_new=c_new,
            n_new=n_new,
            i=i_t,
            f=f_t,
            z=z,
            o=o,
            denom=denom,
            alpha=alpha,
        )

    def _jac_diag(self, acts: _SLSTMActs) -> Tensor:
        r = self.clipped_r()
        return self._jac_channelwise(acts, r[0], r[1], r[2], r[3])

    def _jac_channelwise(
        self,
        acts: _SLSTMActs,
        r_i: Tensor,
        r_f: Tensor,
        r_z: Tensor,
        r_o: Tensor,
    ) -> Tensor:
        """4×4 per channel into one ``(..., 4, 4, d_h)`` buffer (no zero fill tensor)."""
        alpha = acts.alpha
        beta = 1.0 - alpha
        r_f_eff = r_f if acts.dleft_dzf is None else r_f * acts.dleft_dzf
        i_s = 1.0 if acts.i_scale is None else acts.i_scale
        f_s = 1.0 if acts.f_scale is None else acts.f_scale
        n_s = 1.0 if acts.n_scale is None else acts.n_scale
        dm_dh = alpha * r_f_eff + beta * r_i
        di_dm = i_s * (-acts.i * alpha)
        df_dm = f_s * (acts.f * beta)
        di_dh = i_s * acts.i * (r_i - dm_dh)
        df_dh = f_s * acts.f * (r_f_eff - dm_dh)
        dz_dh = (1.0 - acts.z.square()) * r_z
        do_dh = acts.o * (1.0 - acts.o) * r_o
        j_cm = df_dm * acts.c + di_dm * acts.z
        j_ch = df_dh * acts.c + di_dh * acts.z + acts.i * dz_dh
        j_nm = n_s * (df_dm * acts.n + di_dm)
        j_nh = n_s * (df_dh * acts.n + di_dh)
        inv = acts.o / acts.denom
        dn = -acts.o * acts.c_new / acts.denom.square()
        du = acts.c_new / acts.denom
        j_hc = inv * acts.f
        j_hn = dn * (n_s * acts.f)
        j_hm = inv * j_cm + dn * j_nm
        j_hh = inv * j_ch + dn * j_nh + du * do_dh
        # Structural zeros stay zero from the single allocation.
        jac = acts.f.new_zeros(*acts.f.shape[:-1], 4, 4, acts.f.shape[-1])
        jac[..., 0, 0, :] = acts.f
        jac[..., 0, 2, :] = j_cm
        jac[..., 0, 3, :] = j_ch
        jac[..., 1, 1, :] = n_s * acts.f
        jac[..., 1, 2, :] = j_nm
        jac[..., 1, 3, :] = j_nh
        jac[..., 2, 2, :] = alpha
        jac[..., 2, 3, :] = dm_dh
        jac[..., 3, 0, :] = j_hc
        jac[..., 3, 1, :] = j_hn
        jac[..., 3, 2, :] = j_hm
        jac[..., 3, 3, :] = j_hh
        return jac

    def _jac_head(self, acts: _SLSTMActs) -> Tensor:
        r = self.clipped_r_block()
        # R[g, block, in, out]; J_pre_g is (out, in).
        j_g = r.permute(0, 1, 3, 2)
        if self.n_blocks is None or self.d_block is None:
            raise TypeError(
                f"mix='block' needs n_blocks and d_block, got n_blocks={self.n_blocks!r}, "
                f"d_block={self.d_block!r}"
            )
        return self._jac_packed(acts, j_g, n_heads=self.n_blocks, d_head=self.d_block)

    def _jac_dense(self, acts: _SLSTMActs) -> Tensor:
        w = self.R_dense.weight.view(4, self.d_h, self.d_h)
        j_g = w.unsqueeze(1)
        packed = self._jac_packed(acts, j_g, n_heads=1, d_head=self.d_h)
        return packed.squeeze(-3)

    def _jac_packed(self, acts: _SLSTMActs, j_g: Tensor, *, n_heads: int, d_head: int) -> Tensor:
        """``j_g`` is ``(4, H, d_out, d_in)``. Result ``(..., H, 4 d, 4 d)``."""
        prefix = acts.f.shape[:-1]
        d = d_head
        sd = 4 * d

        def split(t: Tensor) -> Tensor:
            return t.reshape(*prefix, n_heads, d)

        alpha = split(acts.alpha)
        f = split(acts.f)
        i_t = split(acts.i)
        z = split(acts.z)
        o = split(acts.o)
        c = split(acts.c)
        n = split(acts.n)
        c_new = split(acts.c_new)
        denom = split(acts.denom)
        dleft = None if acts.dleft_dzf is None else split(acts.dleft_dzf)
        i_s = None if acts.i_scale is None else split(acts.i_scale)
        f_s = None if acts.f_scale is None else split(acts.f_scale)
        n_s = None if acts.n_scale is None else split(acts.n_scale)
        beta = 1.0 - alpha
        j_zi, j_zf, j_zz, j_zo = j_g[0], j_g[1], j_g[2], j_g[3]
        j_zf_eff = j_zf if dleft is None else dleft.unsqueeze(-1) * j_zf
        dm_dh = alpha.unsqueeze(-1) * j_zf_eff + beta.unsqueeze(-1) * j_zi
        i_w = i_t if i_s is None else i_s * i_t
        f_w = f if f_s is None else f_s * f
        di_dm = -i_w * alpha
        df_dm = f_w * beta
        di_dh = i_w.unsqueeze(-1) * (j_zi - dm_dh)
        df_dh = f_w.unsqueeze(-1) * (j_zf_eff - dm_dh)
        dz_dh = (1.0 - z.square()).unsqueeze(-1) * j_zz
        do_dh = (o * (1.0 - o)).unsqueeze(-1) * j_zo
        j_cm = df_dm * c + di_dm * z
        j_nm = df_dm * n + di_dm
        j_ch = df_dh * c.unsqueeze(-1) + di_dh * z.unsqueeze(-1) + i_t.unsqueeze(-1) * dz_dh
        j_nh = df_dh * n.unsqueeze(-1) + di_dh
        if n_s is not None:
            j_nm = n_s * j_nm
            j_nh = n_s.unsqueeze(-1) * j_nh
        inv = o / denom
        dn = -o * c_new / denom.square()
        du = c_new / denom
        j_hh = inv.unsqueeze(-1) * j_ch + dn.unsqueeze(-1) * j_nh + du.unsqueeze(-1) * do_dh
        j_hc = inv * f
        j_hn = dn * (f if n_s is None else n_s * f)
        j_hm = inv * j_cm + dn * j_nm
        jac = acts.f.new_zeros(*prefix, n_heads, sd, sd)

        def put_diag(out_s: int, in_s: int, diag: Tensor) -> None:
            jac[
                ...,
                out_s * d : (out_s + 1) * d,
                in_s * d : (in_s + 1) * d,
            ] = torch.diag_embed(diag)

        def put_h(out_s: int, mat: Tensor) -> None:
            jac[..., out_s * d : (out_s + 1) * d, 3 * d : 4 * d] = mat

        put_diag(0, 0, f)
        put_diag(0, 2, j_cm)
        put_h(0, j_ch)
        put_diag(1, 1, f if n_s is None else n_s * f)
        put_diag(1, 2, j_nm)
        put_h(1, j_nh)
        put_diag(2, 2, alpha)
        put_h(2, dm_dh)
        put_diag(3, 0, j_hc)
        put_diag(3, 1, j_hn)
        put_diag(3, 2, j_hm)
        put_h(3, j_hh)
        return jac


def _maximum_subgrad_left(left: Tensor, right: Tensor) -> Tensor:
    """∂maximum(left, right)/∂left. Ties split 0.5 (PyTorch ``maximum``).

    Compare masks stay in ``left.dtype`` so fp16/bf16 paths skip a float32
    ``where`` promote + ``.to`` downcast (Python ``1.0``/``0.5`` scalars).
    """
    return (left > right).to(left.dtype) + 0.5 * (left == right).to(left.dtype)


class _SLSTMActs(NamedTuple):
    state_new: Tensor
    c: Tensor
    n: Tensor
    m: Tensor
    c_new: Tensor
    n_new: Tensor
    i: Tensor
    f: Tensor
    z: Tensor
    o: Tensor
    denom: Tensor
    alpha: Tensor
    dleft_dzf: Tensor | None = None
    n_scale: Tensor | None = None
    i_scale: Tensor | None = None
    f_scale: Tensor | None = None
