"""ParaCfC — Liquid-style CfC brick with irregular Δt and diagonal nonlinear mix.

Research-variant vs Hasani et al. 2022 eq. (10) / ``ncps.torch.CfCCell``.

``x[..., :-1]`` are features; ``x[..., -1:]`` is ``Δt`` (``d_in >= 2``).

Default ``update='convex'`` (paper CfC convex gate)::

    b_t = W_b(x_t)                               # input-conditioned time bias
    a_t = σ(-(softplus(f(x_t)) · Δt_t + b_t))
    h_t = a_t ⊙ h_{t-1} + (1-a_t) ⊙ tanh(W_c x_t + u ⊙ h_{t-1})

``update='no_gate'`` (paper CfC-noGate analogue for this brick)::

    h_t = a_t ⊙ h_{t-1} + tanh(W_c x_t + u ⊙ h_{t-1})

keeps liquid decay ``a(Δt)`` and drops the ``(1-a)`` brake on the candidate
(Hasani et al. ``CfC-noGate``; ``raminmh/CfC`` ``hparams['no_gate']``).

``W_b.bias`` timescale init (default ``timescale_init='auto'``): log-uniform
memory horizons tau in [tau_min, tau_max] mapped by b=-log(tau-1) so
a ~= sigmoid(-b) ~= 1-1/tau when the softplus rate is small (Orvieto et al. LRU;
Liquid-S4). Call :meth:`configure_timescales` with a Δt batch to set
Nyquist tau_min=2 (in steps) and tau_max from trajectory length. Scalar
``timescale_init='scalar'`` keeps the legacy constant ``time_bias_init=-3``
(a ~= 0.95 as Delta t -> 0).

``b_t`` depends on features only (no ``h``), so Newton Jacobian stays
channelwise diag. ``gate_mix='diag_h'`` adds ``v ⊙ h`` inside the softplus
rate. ``project_wx`` is one GEMM ``W_xb: feat → 3 d_h`` packing
``(f_pre, c_x, b)``; ``Δt`` stays on ``x`` (and as a separate fused-kernel
arg) so HBM does not store a ``d_h``-wide broadcast of the per-step scalar.
Fused Newton supports ``update='convex'`` and ``no_gate`` with
``gate_mix='input'``. Compat views ``W_x`` / ``W_b`` slice ``W_xb``.
"""

from __future__ import annotations

import logging
import math
from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pararnn.cells.protocol import resolve_layer_sizes
from pararnn.weight_init import kaiming_uniform_linear_, xavier_gaussian_vec_

log = logging.getLogger(__name__)

_DEFAULT_CAP = object()
_DT_EPS = 1e-4
# ncps time_b-style: σ(-b)≈0.95 at Δt=0 when bias≈-3 (Hasani / torch_cfc.py).
_DEFAULT_TIME_BIAS = -3.0
# LRU / Liquid-S4 log-uniform spectrum defaults (step-equivalent horizons).
_DEFAULT_TAU_MIN = 1.0
_DEFAULT_TAU_MAX = 1000.0
_TAU_FLOOR = 1.0 + 1e-3
GateMix = Literal["input", "diag_h"]
UpdateMode = Literal["convex", "no_gate"]
TimescaleInit = Literal["auto", "log_uniform", "scalar"]


class _AffineSlice:
    """Read-only view of an ``nn.Linear`` output slice (compat ``W_x`` / ``W_b``)."""

    __slots__ = ("_lin", "_start", "_end")

    def __init__(self, lin: nn.Linear, start: int, end: int) -> None:
        self._lin = lin
        self._start = int(start)
        self._end = int(end)

    @property
    def weight(self) -> Tensor:
        return self._lin.weight[self._start : self._end]

    @property
    def bias(self) -> Tensor | None:
        if self._lin.bias is None:
            return None
        return self._lin.bias[self._start : self._end]

    def __call__(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias)


def tau_to_time_bias(tau: Tensor) -> Tensor:
    """Map step-horizon tau to W_b bias so a ~= sigmoid(-b) ~= 1 - 1/tau.

    Source: discrete memory length with a**tau ~= e**-1 for large tau
    (Orvieto et al., LRU, ICML 2023 - log-spaced spectrum).
    """
    return -torch.log(tau.clamp_min(_TAU_FLOOR) - 1.0)


def log_uniform_time_bias(
    hidden_size: int,
    *,
    tau_min: float = _DEFAULT_TAU_MIN,
    tau_max: float = _DEFAULT_TAU_MAX,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Log-uniform tau grid to per-channel W_b.bias, shape (hidden_size,)."""
    if hidden_size < 1:
        raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
    if tau_max <= tau_min:
        raise ValueError(f"need tau_max > tau_min, got [{tau_min}, {tau_max}]")
    t_lo = max(float(tau_min), _TAU_FLOOR)
    t_hi = max(float(tau_max), t_lo * 1.01)
    tau = torch.exp(
        torch.linspace(math.log(t_lo), math.log(t_hi), int(hidden_size), device=device, dtype=dtype)
    )
    return tau_to_time_bias(tau)


def infer_tau_range_from_dt(dt: Tensor, *, seq_len: int) -> tuple[float, float]:
    """Data-driven (tau_min, tau_max) in step-equivalent units.

    Physical bounds (same units as Delta t):

    - tau_phys_min = 2 * median(dt)  (Nyquist)
    - tau_phys_max = T * mean(dt)    (full trajectory)

    Convert by tau = tau_phys / median(dt) so the bias map b=-log(tau-1)
    stays in the discrete-step form used by LRU.
    """
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    flat = dt.detach().float().reshape(-1)
    if flat.numel() == 0:
        raise ValueError("dt is empty")
    flat = flat.clamp_min(_DT_EPS)
    med = float(flat.median().item())
    mean = float(flat.mean().item())
    tau_phys_min = 2.0 * med
    tau_phys_max = float(seq_len) * mean
    tau_min = max(tau_phys_min / med, _TAU_FLOOR)
    tau_max = max(tau_phys_max / med, tau_min * 1.01)
    return float(tau_min), float(tau_max)


def _tanh_prime_from_act(act: Tensor) -> Tensor:
    return 1.0 - act.square()


class _CfCActs(NamedTuple):
    h_prev: Tensor
    a: Tensor
    n: Tensor
    u: Tensor
    v: Tensor | None
    soft: Tensor
    soft_prime: Tensor | None
    dt: Tensor
    h_new: Tensor


def split_cfc_input(x: Tensor) -> tuple[Tensor, Tensor]:
    if x.shape[-1] < 2:
        raise ValueError(f"ParaCfC needs d_in >= 2 (features + Δt), got {x.shape[-1]}")
    return x[..., :-1], x[..., -1:].clamp_min(_DT_EPS)


def _combine_update(a: Tensor, h_prev: Tensor, n: Tensor, update: UpdateMode) -> Tensor:
    if update == "no_gate":
        return a * h_prev + n
    return a * h_prev + (1.0 - a) * n


def _diag_jacobian(
    a: Tensor,
    n: Tensor,
    u: Tensor,
    update: UpdateMode,
    *,
    v: Tensor | None,
    h_prev: Tensor,
    dt: Tensor,
    soft_prime: Tensor | None,
) -> Tensor:
    n_p = _tanh_prime_from_act(n)
    if update == "no_gate":
        jac = a + n_p * u
        if v is not None:
            if soft_prime is None:
                raise ValueError("diag_h gate_mix needs soft_prime for ∂a/∂h")
            da_dh = a * (1.0 - a) * (-dt) * soft_prime * v
            jac = jac + da_dh * h_prev
        return jac
    jac = a + (1.0 - a) * n_p * u
    if v is not None:
        if soft_prime is None:
            raise ValueError("diag_h gate_mix needs soft_prime for ∂a/∂h")
        da_dh = a * (1.0 - a) * (-dt) * soft_prime * v
        jac = jac + da_dh * (h_prev - n)
    return jac


class ParaCfC(nn.Module):
    """Nonlinear CfC; Δt is the last channel of ``x``."""

    def __init__(
        self,
        input_size: int | None = None,
        hidden_size: int | None = None,
        *,
        d_in: int | None = None,
        d_h: int | None = None,
        gate_mix: GateMix = "input",
        update: UpdateMode = "convex",
        timescale_init: TimescaleInit = "auto",
        tau_min: float = _DEFAULT_TAU_MIN,
        tau_max: float = _DEFAULT_TAU_MAX,
        time_bias_init: float = _DEFAULT_TIME_BIAS,
        max_recurrent_norm: float | object | None = _DEFAULT_CAP,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        input_size, hidden_size = resolve_layer_sizes(input_size, hidden_size, d_in=d_in, d_h=d_h)
        if input_size < 2:
            raise ValueError(f"ParaCfC d_in must be >= 2, got {input_size}")
        if gate_mix not in ("input", "diag_h"):
            raise ValueError(f"gate_mix must be 'input' or 'diag_h', got {gate_mix!r}")
        if update not in ("convex", "no_gate"):
            raise ValueError(f"update must be 'convex' or 'no_gate', got {update!r}")
        if timescale_init not in ("auto", "log_uniform", "scalar"):
            raise ValueError(
                f"timescale_init must be 'auto', 'log_uniform', or 'scalar', got {timescale_init!r}"
            )
        factory_kwargs = {"device": device, "dtype": dtype}
        if max_recurrent_norm is _DEFAULT_CAP:
            max_recurrent_norm = 0.5
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.d_in = input_size
        self.d_h = hidden_size
        self.feature_size = input_size - 1
        self.state_slots = 1
        self.mix = "diag"
        self.gate_mix: GateMix = gate_mix
        self.update: UpdateMode = update
        self.jac_structure = "diag"
        self.max_recurrent_norm = max_recurrent_norm  # type: ignore[assignment]
        self.timescale_init: TimescaleInit = timescale_init
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.time_bias_init = float(time_bias_init)
        self.u = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        if gate_mix == "diag_h":
            self.v = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        else:
            self.register_parameter("v", None)
        # One GEMM: (f_pre, c_x, b). Compat views ``W_x`` / ``W_b`` slice this.
        self.W_xb = nn.Linear(self.feature_size, 3 * hidden_size, bias=True, **factory_kwargs)
        self.reset_parameters()
        log.info(
            "paracfc_init d_in=%s feature_size=%s d_h=%s gate_mix=%s update=%s "
            "timescale_init=%s tau_min=%s tau_max=%s time_bias_init=%s",
            input_size,
            self.feature_size,
            hidden_size,
            gate_mix,
            update,
            self.timescale_init,
            self.tau_min,
            self.tau_max,
            self.time_bias_init,
        )

    @property
    def W_x(self) -> _AffineSlice:
        """Compat: ``(f_pre, c_x)`` = first ``2 d_h`` of ``W_xb``."""
        return _AffineSlice(self.W_xb, 0, 2 * self.d_h)

    @property
    def W_b(self) -> _AffineSlice:
        """Compat: time-bias affine = last ``d_h`` of ``W_xb``."""
        return _AffineSlice(self.W_xb, 2 * self.d_h, 3 * self.d_h)

    def extra_repr(self) -> str:
        return (
            f"{self.input_size}, {self.hidden_size}, feature_size={self.feature_size}, "
            f"gate_mix={self.gate_mix}, update={self.update}, "
            f"timescale_init={self.timescale_init}, "
            f"tau_min={self.tau_min}, tau_max={self.tau_max}, "
            f"time_bias_init={self.time_bias_init}, "
            f"max_recurrent_norm={self.max_recurrent_norm}"
        )

    def reset_parameters(self) -> None:
        d_h = self.d_h
        # Kaiming on (f_pre, c_x) rows; zero weight on time-bias rows (ncps-style).
        with torch.no_grad():
            kaiming_uniform_linear_(self.W_xb.weight[: 2 * d_h])
            self.W_xb.weight[2 * d_h :].zero_()
            self.W_xb.bias[: 2 * d_h].zero_()
        xavier_gaussian_vec_(self.u)
        self._apply_time_bias_init()
        if self.v is not None:
            xavier_gaussian_vec_(self.v)

    def _apply_time_bias_init(self) -> None:
        bias_slice = self.W_xb.bias[2 * self.d_h :]
        with torch.no_grad():
            if self.timescale_init == "scalar":
                bias_slice.fill_(self.time_bias_init)
                return
            # ``auto`` and ``log_uniform``: per-channel log-uniform spectrum.
            # ``auto`` keeps these τ until :meth:`configure_timescales` sees Δt.
            bias = log_uniform_time_bias(
                self.d_h,
                tau_min=self.tau_min,
                tau_max=self.tau_max,
                device=self.W_xb.bias.device,
                dtype=self.W_xb.bias.dtype,
            )
            bias_slice.copy_(bias)

    @torch.no_grad()
    def configure_timescales(
        self,
        dt: Tensor | None = None,
        *,
        seq_len: int | None = None,
        tau_min: float | None = None,
        tau_max: float | None = None,
        x: Tensor | None = None,
    ) -> tuple[float, float]:
        """Set log-uniform W_b.bias from Δt metadata or explicit tau.

        Preferred for ``timescale_init='auto'``: pass a batch of Δt
        (or full ``x`` with Δt in the last channel) and ``seq_len``.

        Returns the applied ``(tau_min, tau_max)`` in step-equivalent units.
        """
        if self.timescale_init == "scalar":
            raise RuntimeError(
                "configure_timescales requires timescale_init='auto' or 'log_uniform'"
            )
        if dt is None and x is not None:
            _, dt = split_cfc_input(x)
        if tau_min is None or tau_max is None:
            if dt is None:
                raise ValueError(
                    "configure_timescales needs dt=... (or x=...) when tau_min/tau_max "
                    "are omitted"
                )
            if seq_len is None:
                # x/dt layouts: [B, T, 1], [B, T], [T, 1], [T]
                if dt.ndim >= 2 and dt.shape[-1] == 1:
                    seq_len = int(dt.shape[-2])
                elif dt.ndim >= 2:
                    seq_len = int(dt.shape[-2])
                else:
                    raise ValueError("seq_len is required when dt has no time axis")
            t_lo, t_hi = infer_tau_range_from_dt(dt, seq_len=int(seq_len))
            if tau_min is None:
                tau_min = t_lo
            if tau_max is None:
                tau_max = t_hi
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self._apply_time_bias_init()
        log.info(
            "paracfc_timescales d_h=%s tau_min=%.4g tau_max=%.4g timescale_init=%s",
            self.d_h,
            self.tau_min,
            self.tau_max,
            self.timescale_init,
        )
        return self.tau_min, self.tau_max

    def clipped_u(self) -> Tensor:
        if self.max_recurrent_norm is None:
            return self.u
        return self.u.clamp(-self.max_recurrent_norm, self.max_recurrent_norm)

    def clipped_v(self) -> Tensor | None:
        if self.v is None:
            return None
        if self.max_recurrent_norm is None:
            return self.v
        return self.v.clamp(-self.max_recurrent_norm, self.max_recurrent_norm)

    def project_wx(self, x: Tensor) -> Tensor:
        """One GEMM pack ``(f_pre, c_x, b)`` with shape ``(..., 3 d_h)``.

        ``Δt`` is read from ``x`` (last channel) in :meth:`step` / Newton; fused
        kernels take a separate ``(B, T)`` ``dt`` tensor.
        """
        feat, _dt = split_cfc_input(x)
        return self.W_xb(feat)

    def step(self, h_prev: Tensor, x: Tensor | None = None, *, wx: Tensor | None = None) -> Tensor:
        return self._recurrence(h_prev, x, wx=wx).h_new

    def step_with_jacobian(
        self, h_prev: Tensor, x: Tensor | None = None, *, wx: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        acts = self._recurrence(h_prev, x, wx=wx)
        jac = _diag_jacobian(
            acts.a,
            acts.n,
            acts.u,
            self.update,
            v=acts.v,
            h_prev=acts.h_prev,
            dt=acts.dt,
            soft_prime=acts.soft_prime,
        )
        return acts.h_new, jac

    def _recurrence(self, h_prev: Tensor, x: Tensor | None, *, wx: Tensor | None) -> _CfCActs:
        if x is None:
            raise ValueError("ParaCfC.step needs x (features + Δt in the last channel)")
        if wx is not None and wx.shape[-1] == 4 * self.d_h:
            raise ValueError(
                "ParaCfC wx pack is (f_pre, c_x, b)=3*d_h; Δt comes from x "
                f"(got 4*d_h={4 * self.d_h}, legacy expand pack)"
            )
        feat, dt = split_cfc_input(x)
        if wx is None:
            f_pre, cx, b = self.W_xb(feat).chunk(3, dim=-1)
        elif wx.shape[-1] == 2 * self.d_h:
            f_pre, cx = wx.chunk(2, dim=-1)
            b = self.W_b(feat)
        elif wx.shape[-1] == 3 * self.d_h:
            f_pre, cx, b = wx.chunk(3, dim=-1)
        else:
            raise ValueError(
                f"ParaCfC wx last dim must be 2*d_h or 3*d_h={self.d_h}, got {wx.shape[-1]}"
            )
        u = self.clipped_u()
        v = self.clipped_v()
        z = f_pre + v * h_prev if v is not None else f_pre
        soft = F.softplus(z)
        # soft_prime = σ(z) = ∂softplus/∂z; only needed for ∂a/∂h when gate_mix=diag_h.
        soft_prime = torch.sigmoid(z) if v is not None else None
        # dt is (..., 1); broadcasts over channels (no d_h materialization).
        a = torch.sigmoid(-(soft * dt + b))
        n = torch.tanh(cx + u * h_prev)
        h_new = _combine_update(a, h_prev, n, self.update)
        return _CfCActs(
            h_prev=h_prev,
            a=a,
            n=n,
            u=u,
            v=v,
            soft=soft,
            soft_prime=soft_prime,
            dt=dt,
            h_new=h_new,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Migrate legacy ``W_x`` / ``W_b`` keys into ``W_xb``."""
        wx_w, wx_b = prefix + "W_x.weight", prefix + "W_x.bias"
        wb_w, wb_b = prefix + "W_b.weight", prefix + "W_b.bias"
        out_w, out_b = prefix + "W_xb.weight", prefix + "W_xb.bias"
        if out_w not in state_dict and wx_w in state_dict and wb_w in state_dict:
            w = torch.cat((state_dict.pop(wx_w), state_dict.pop(wb_w)), dim=0)
            state_dict[out_w] = w
            if wx_b in state_dict and wb_b in state_dict:
                state_dict[out_b] = torch.cat((state_dict.pop(wx_b), state_dict.pop(wb_b)), dim=0)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
