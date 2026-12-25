"""HuggingFace-shaped config for ``ParaSLSTMForCausalLM``."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ParaSLSTMConfig:
    """Config for ``ParaSLSTMForCausalLM`` / vLLM ``ModelRegistry``.

    ``architectures`` is the registry name after ``register()``. Fields
    ``state_size``, ``conv_kernel``, … are Mamba-shaped placeholders so
    vLLM cache helpers can size a slot; the carry is
    ``(SLSTM_SLOTS, hidden_size)``.

    Attributes
    ----------
    model_type : str
        Default ``"paraslstm"``.
    architectures : list of str
        Default ``["ParaSLSTMForCausalLM"]``.
    vocab_size, hidden_size, num_hidden_layers : int
    mlp_ratio : float
        Sets ``intermediate_size`` when that field is ``None``.
    max_recurrent_norm : float or None
        App. C.1 clip on ``R`` (BabyLM default ``0.5``); ``None`` disables.
    mix : {"diag", "block", "dense", "tree"}
        ``"block"`` needs ``n_blocks`` or ``d_block``. ``"head"`` is stored
        as ``"block"``. ``"tree"`` is a block-tree forest;
        ``d_tree`` defaults to 3 and ``hidden_size`` must divide 28.
    n_blocks : int or None
        Block count for ``mix='block'``.
    d_block : int or None
        Block width for ``mix='block'``.
    d_tree : int or None
        Forest depth for ``mix='tree'``.
    causal_conv : bool
        Must stay ``False``. The cell has no causal Conv1d.
    n_heads : int or None
        Alias of ``n_blocks``.
    rms_norm_eps : float
    tie_word_embeddings : bool
    newton_iters : int
        Training / prefill ``K`` (App. A default 3). Decode uses ``decode_step``.
    scan_backend : str
    picard_iters : int or None
        ``None`` → ``slstm_auto_picard(T)`` envelope; ``0`` → zero-hidden only.
    intermediate_size : int or None
    state_size, conv_kernel, time_step_rank : int
        vLLM cache-layout placeholders.
    use_conv_bias, use_bias : bool
        Unused by ParaSLSTM algebra.
    hidden_act : str
        HF / vLLM config parity.
    layer_norm_epsilon : float or None
        Alias of ``rms_norm_eps`` after ``__post_init__``.
    """

    model_type: str = "paraslstm"
    architectures: list[str] = field(default_factory=lambda: ["ParaSLSTMForCausalLM"])
    vocab_size: int = 32000
    hidden_size: int = 512
    num_hidden_layers: int = 6
    mlp_ratio: float = 4.0
    # App. C.1 clip on R (Danieli et al. / this repo BabyLM default).
    max_recurrent_norm: float | None = 0.5
    mix: str = "diag"
    n_blocks: int | None = None
    d_block: int | None = None
    n_heads: int | None = None
    d_tree: int | None = None
    causal_conv: bool = False
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    # Newton K=3 (App. A). Serve/eval uses sequential ``decode_step``.
    newton_iters: int = 3
    scan_backend: str = "auto"
    picard_iters: int | None = None
    # Dummy Mamba-shaped fields so vLLM ``IsAttentionFree`` state calculators
    # can allocate a cache slot; ParaSLSTM does not use conv/SSM buffers.
    intermediate_size: int | None = None
    state_size: int = 16
    conv_kernel: int = 4
    time_step_rank: int = 1
    use_conv_bias: bool = False
    use_bias: bool = False
    hidden_act: str = "silu"
    layer_norm_epsilon: float | None = None

    def __post_init__(self) -> None:
        if self.intermediate_size is None:
            self.intermediate_size = int(self.mlp_ratio * self.hidden_size)
        if self.layer_norm_epsilon is None:
            self.layer_norm_epsilon = self.rms_norm_eps
        if self.causal_conv:
            raise ValueError(
                "causal_conv must be False. ParaSLSTM has no Conv1d."
            )
        if self.mix == "head":
            self.mix = "block"
        if self.n_blocks is None and self.n_heads is not None:
            self.n_blocks = self.n_heads
        if (
            self.mix == "block"
            and self.n_blocks is None
            and self.d_block is not None
        ):
            if int(self.d_block) < 1 or self.hidden_size % int(self.d_block) != 0:
                raise ValueError(
                    f"d_block={self.d_block} does not divide hidden_size={self.hidden_size}"
                )
            self.n_blocks = self.hidden_size // int(self.d_block)
        if self.n_heads is None and self.n_blocks is not None:
            self.n_heads = self.n_blocks
        if self.mix == "block" and self.n_blocks is None:
            raise ValueError("mix='block' requires n_blocks or d_block")
        if self.mix == "tree":
            raise ValueError("mix='tree' is archived in archive/slstm_lowrank_tree")
        if self.d_tree is not None:
            raise ValueError("d_tree is only used with mix='tree'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParaSLSTMConfig:
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    def save_pretrained(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> ParaSLSTMConfig:
        data = json.loads((Path(directory) / "config.json").read_text())
        return cls.from_dict(data)
