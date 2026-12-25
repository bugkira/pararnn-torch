"""Packed cell VJP for eq. 2.6 (``h_prev`` detached).

The reverse scan already applied ``J^T``. This is ``∂L/∂(x, θ)`` from
``μ = ∇_H L`` through one batched ``f`` (eq. 2.6).

ParaGRU / ParaLSTM / ParaSLSTM ``mix='diag'|'block'`` (``recurrence``
``exp`` and ``sigmoid``) / ``ParaM2RNN``: closed-form elementwise or
factorized VJP + one ``W_x`` GEMM. Formulas live in ``pararnn.kernels.vjp_*``.
Custom cells use Autograd on ``step``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from pararnn.cells.para_cfc import ParaCfC, split_cfc_input
from pararnn.cells.para_gru import ParaGRU
from pararnn.cells.para_lstm import ParaLSTM
from pararnn.cells.para_nlru import ParaNLRU
from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.determinism import maybe_check_packed_vjp_once


def cell_vjp(
    cell: nn.Module,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    packed: bool,
    wx: Tensor | None = None,
) -> tuple[Tensor | None, tuple[Tensor | None, ...]]:
    """``(∇_x L, per-parameter grads)`` aligned with ``cell.parameters()``.

    ``wx``: optional precomputed input affine (CfC ``project_wx`` / ``W_x``)
    so eq. 2.6 can share one GEMM with Jacobian rematerialize.
    """
    grad_x, param_grads, _g_wx = cell_vjp_wx(
        cell, h_prev, x, mu, packed=packed, wx=wx
    )
    return grad_x, param_grads


def cell_vjp_wx(
    cell: nn.Module,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    packed: bool,
    wx: Tensor | None = None,
) -> tuple[Tensor | None, tuple[Tensor | None, ...], Tensor | None]:
    """``(∇_x L, per-parameter grads, ∇_{wx} L)`` for eq. 2.6 / ``extra``.

    ``∇_{wx} L`` is the VJP w.r.t. the affine preactivation (``W_x(x)`` /
    ``project_wx``), matching ``∂L/∂extra`` when ``pre = W_x(x) + extra``.
    Autograd fallback returns ``g_wx=None``.
    """
    maybe_check_packed_vjp_once(
        cell, h_prev, x, mu, packed=packed, vjp_fn=_cell_vjp_body, wx=wx
    )
    return _cell_vjp_wx_body(cell, h_prev, x, mu, packed=packed, wx=wx)


def _cell_vjp_body(
    cell: nn.Module,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    packed: bool,
    wx: Tensor | None = None,
) -> tuple[Tensor | None, tuple[Tensor | None, ...]]:
    grad_x, param_grads, _g_wx = _cell_vjp_wx_body(
        cell, h_prev, x, mu, packed=packed, wx=wx
    )
    return grad_x, param_grads


def _cell_vjp_wx_body(
    cell: nn.Module,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    packed: bool,
    wx: Tensor | None = None,
) -> tuple[Tensor | None, tuple[Tensor | None, ...], Tensor | None]:
    if packed and isinstance(cell, ParaGRU) and cell.mix == "diag":
        return _gru_vjp(cell, h_prev, x, mu, wx=wx)
    if packed and isinstance(cell, ParaGRU) and cell.mix == "head":
        return _gru_head_vjp(cell, h_prev, x, mu, wx=wx)
    if packed and isinstance(cell, ParaNLRU):
        return _nlru_vjp(cell, h_prev, x, mu, wx=wx)
    if packed and isinstance(cell, ParaCfC) and getattr(cell, "gate_mix", "input") == "input":
        if getattr(cell, "update", "convex") in ("convex", "no_gate"):
            return _cfc_vjp(cell, h_prev, x, mu, wx=wx)
    if packed and isinstance(cell, ParaLSTM):
        return _lstm_vjp(cell, h_prev, x, mu, wx=wx)
    if packed and isinstance(cell, ParaSLSTM) and cell.mix == "diag":
        return _slstm_vjp(cell, h_prev, x, mu, wx=wx)
    if packed and isinstance(cell, ParaSLSTM) and cell.mix == "block":
        return _slstm_head_vjp(cell, h_prev, x, mu, wx=wx)
    if packed and getattr(cell, "jac_structure", None) == "m2rnn":
        return _m2rnn_vjp(cell, h_prev, x, mu, wx=wx)
    grad_x, param_grads = _autograd_vjp(cell, h_prev, x, mu)
    return grad_x, param_grads, None


def uses_packed_vjp(cell: nn.Module) -> bool:
    """True when eq. 2.6 can skip Autograd on ``step``."""
    if isinstance(cell, ParaGRU):
        return cell.mix in ("diag", "head")
    if isinstance(cell, ParaNLRU):
        return True
    if isinstance(cell, ParaCfC):
        # Packed softplus·Δt VJP: gate_mix='input' + update in {convex, no_gate}.
        return (
            getattr(cell, "gate_mix", "input") == "input"
            and getattr(cell, "update", "convex") in ("convex", "no_gate")
        )
    if isinstance(cell, ParaLSTM):
        return True
    if getattr(cell, "jac_structure", None) == "m2rnn":
        return True
    return isinstance(cell, ParaSLSTM) and cell.mix in ("diag", "block")


def _autograd_vjp(
    cell: nn.Module,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
) -> tuple[Tensor | None, tuple[Tensor | None, ...]]:
    params = tuple(cell.parameters())
    x_in = x.detach().requires_grad_(True)
    param_leaves = [p for p in params if p.requires_grad]
    with torch.enable_grad():
        pred = cell.step(h_prev.detach(), x_in)
        grads = torch.autograd.grad(
            pred,
            (x_in, *param_leaves),
            grad_outputs=mu,
            retain_graph=False,
            allow_unused=True,
        )
    grad_x = grads[0]
    leaf_grads = {id(p): g for p, g in zip(param_leaves, grads[1:])}
    return grad_x, tuple(leaf_grads.get(id(p)) for p in params)


def _spectral_rescale_vjp(raw: Tensor, cap: float | None, grad: Tensor) -> Tensor:
    """Map a gradient from spectrally rescaled blocks back to ``raw``."""
    if cap is None:
        return grad
    from pararnn.cells.para_slstm import spectral_rescale

    leaf = raw.detach().requires_grad_(True)
    with torch.enable_grad():
        clipped = spectral_rescale(leaf, float(cap))
    (g_raw,) = torch.autograd.grad(clipped, leaf, grad)
    return g_raw


def _clip_mask(raw: Tensor, cap: float | None) -> Tensor:
    if cap is None:
        return raw.new_ones(raw.shape)
    return (raw.abs() <= cap).to(dtype=raw.dtype)


def _linear_vjp(lin: nn.Linear, x: Tensor, grad_y: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
    """VJP of ``y = x @ Wᵀ + b``. ``x`` may be a strided ``(B, T, d_in)`` view.

    ``reshape`` copies when the batch/time axes are not a dense ``(N, d_in)``
    layout (time skip, feature skip, permute round-trip through ``(B, D, T)``).
    """
    gy = grad_y.reshape(-1, grad_y.shape[-1])
    xx = x.reshape(-1, x.shape[-1])
    grad_x = (gy @ lin.weight).reshape(x.shape)
    grad_w = gy.t() @ xx
    grad_b = gy.sum(0) if lin.bias is not None else None
    return grad_x, grad_w, grad_b


def _align_grads(
    cell: nn.Module, grad_x: Tensor, by_name: dict[str, Tensor | None]
) -> tuple[Tensor, tuple[Tensor | None, ...]]:
    packed = []
    for n, p in cell.named_parameters():
        g = by_name.get(n)
        packed.append(None if g is None or not p.requires_grad else g)
    return grad_x, tuple(packed)


def _gru_vjp(
    cell: ParaGRU,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    wx: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor | None, ...], Tensor]:
    from pararnn.kernels.vjp_gru import gru_recurrence_vjp

    a_z, a_r, a_n = cell.clipped_a()
    if wx is None:
        wx = cell.W_x(x)
    g_wx, g_az, g_ar, g_an = gru_recurrence_vjp(h_prev, wx, a_z, a_r, a_n, mu)
    cap = cell.max_recurrent_norm
    g_az = g_az * _clip_mask(cell.a_z, cap)
    g_ar = g_ar * _clip_mask(cell.a_r, cap)
    g_an = g_an * _clip_mask(cell.a_n, cap)
    grad_x, grad_w, grad_b = _linear_vjp(cell.W_x, x, g_wx)
    grad_x, param_grads = _align_grads(
        cell,
        grad_x,
        {
            "a_z": g_az,
            "a_r": g_ar,
            "a_n": g_an,
            "W_x.weight": grad_w,
            "W_x.bias": grad_b,
        },
    )
    return grad_x, param_grads, g_wx


def _nlru_vjp(
    cell: ParaNLRU,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    wx: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor | None, ...], Tensor]:
    from pararnn.kernels.vjp_nlru import nlru_recurrence_vjp

    u = cell.clipped_u()
    if wx is None:
        wx = cell.W_x(x)
    g_wx, g_u = nlru_recurrence_vjp(h_prev, wx, u, mu)
    g_u = g_u * _clip_mask(cell.u, cell.max_recurrent_norm)
    grad_x, grad_w, grad_b = _linear_vjp(cell.W_x, x, g_wx)
    grad_x, param_grads = _align_grads(
        cell,
        grad_x,
        {
            "u": g_u,
            "W_x.weight": grad_w,
            "W_x.bias": grad_b,
        },
    )
    return grad_x, param_grads, g_wx


def _cfc_vjp(
    cell: ParaCfC,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    wx: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor | None, ...], Tensor]:
    """Eq. 2.6 cell VJP for ``ParaCfC`` (σ(-(soft·Δt+W_b(feat))); Δt last of ``x``)."""
    from pararnn.cells.para_cfc import _DT_EPS
    from pararnn.kernels.vjp_cfc import cfc_recurrence_vjp

    u = cell.clipped_u()
    feat, dt = split_cfc_input(x)
    if wx is None:
        wx = cell.project_wx(x)
    no_gate = getattr(cell, "update", "convex") == "no_gate"
    raw_dt = x[..., -1]
    g_wx, g_dt, g_u = cfc_recurrence_vjp(
        h_prev,
        wx,
        dt.squeeze(-1),
        u,
        mu,
        no_gate=no_gate,
        raw_dt=raw_dt,
        dt_eps=float(_DT_EPS),
    )
    g_u = g_u * _clip_mask(cell.u, cell.max_recurrent_norm)
    grad_feat, grad_w, grad_bias = _linear_vjp(cell.W_xb, feat, g_wx)
    grad_x = torch.cat((grad_feat, g_dt.unsqueeze(-1)), dim=-1)
    grad_x, param_grads = _align_grads(
        cell,
        grad_x,
        {
            "u": g_u,
            "W_xb.weight": grad_w,
            "W_xb.bias": grad_bias,
        },
    )
    return grad_x, param_grads, g_wx


def _gru_head_vjp(
    cell: ParaGRU,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    wx: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor | None, ...], Tensor]:
    """Eq. 2.6 cell VJP for ``ParaGRU(mix='head')`` (factorized ``∇A_*``).

    Calls :func:`pararnn.kernels.vjp_gru.gru_head_recurrence_vjp`, applies
    App. C.1 clip masks on ``A_*``, and packs grads in ``named_parameters``
    order via :func:`_align_grads`.
    """
    from pararnn.kernels.vjp_gru import gru_head_recurrence_vjp

    assert cell.n_heads is not None and cell.d_head is not None
    a_z, a_r, a_n = cell.clipped_a_head()
    if wx is None:
        wx = cell.W_x(x)
    g_wx, g_az, g_ar, g_an = gru_head_recurrence_vjp(
        h_prev,
        wx,
        a_z,
        a_r,
        a_n,
        mu,
        n_heads=cell.n_heads,
        d_head=cell.d_head,
    )
    cap = cell.max_recurrent_norm
    g_az = g_az * _clip_mask(cell.A_z, cap)
    g_ar = g_ar * _clip_mask(cell.A_r, cap)
    g_an = g_an * _clip_mask(cell.A_n, cap)
    grad_x, grad_w, grad_b = _linear_vjp(cell.W_x, x, g_wx)
    grad_x, param_grads = _align_grads(
        cell,
        grad_x,
        {
            "A_z": g_az,
            "A_r": g_ar,
            "A_n": g_an,
            "W_x.weight": grad_w,
            "W_x.bias": grad_b,
        },
    )
    return grad_x, param_grads, g_wx


def _lstm_vjp(
    cell: ParaLSTM,
    state_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    wx: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor | None, ...], Tensor]:
    from pararnn.kernels.vjp_lstm import lstm_recurrence_vjp

    a_f, a_z, a_o, c_f, c_o = cell.clipped_recurrent()
    if wx is None:
        wx = cell.W_x(x)
    g_wx, g_af, g_az, g_ao, g_cf, g_co = lstm_recurrence_vjp(
        state_prev, wx, a_f, a_z, a_o, c_f, c_o, mu
    )
    cap = cell.max_recurrent_norm
    g_af = g_af * _clip_mask(cell.a_f, cap)
    g_az = g_az * _clip_mask(cell.a_z, cap)
    g_ao = g_ao * _clip_mask(cell.a_o, cap)
    g_cf = g_cf * _clip_mask(cell.c_f, cap)
    g_co = g_co * _clip_mask(cell.c_o, cap)
    grad_x, grad_w, grad_b = _linear_vjp(cell.W_x, x, g_wx)
    grad_x, param_grads = _align_grads(
        cell,
        grad_x,
        {
            "a_f": g_af,
            "a_z": g_az,
            "a_o": g_ao,
            "c_f": g_cf,
            "c_o": g_co,
            "W_x.weight": grad_w,
            "W_x.bias": grad_b,
        },
    )
    return grad_x, param_grads, g_wx


def _slstm_vjp(
    cell: ParaSLSTM,
    state_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    wx: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor | None, ...], Tensor]:
    from pararnn.kernels.vjp_slstm import slstm_recurrence_vjp

    r = cell.clipped_r()
    if wx is None:
        wx = cell.W_x(x)
    g_wx, g_r = slstm_recurrence_vjp(
        state_prev, wx, r, mu, cell.eps, sigmoid=cell.recurrence == "sigmoid"
    )
    g_r = g_r * _clip_mask(cell.R, cell.max_recurrent_norm)
    grad_x, grad_w, grad_b = _linear_vjp(cell.W_x, x, g_wx)
    grad_x, param_grads = _align_grads(
        cell,
        grad_x,
        {
            "R": g_r,
            "W_x.weight": grad_w,
            "W_x.bias": grad_b,
        },
    )
    return grad_x, param_grads, g_wx


def _slstm_head_vjp(
    cell: ParaSLSTM,
    state_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    wx: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor | None, ...], Tensor]:
    """Eq. 2.6 cell VJP for ``ParaSLSTM(mix='head')`` (factorized ``∇R_head``)."""
    from pararnn.kernels.vjp_slstm import slstm_head_recurrence_vjp

    assert cell.n_heads is not None and cell.d_head is not None
    r = cell.clipped_r_head()
    if wx is None:
        wx = cell.W_x(x)
    g_wx, g_r = slstm_head_recurrence_vjp(
        state_prev,
        wx,
        r,
        mu,
        n_heads=cell.n_heads,
        d_head=cell.d_head,
        eps=cell.eps,
        sigmoid=cell.recurrence == "sigmoid",
    )
    g_r = _spectral_rescale_vjp(cell.R_head, cell.max_recurrent_norm, g_r)
    grad_x, grad_w, grad_b = _linear_vjp(cell.W_x, x, g_wx)
    grad_x, param_grads = _align_grads(
        cell,
        grad_x,
        {
            "R_block": g_r,
            "W_x.weight": grad_w,
            "W_x.bias": grad_b,
        },
    )
    return grad_x, param_grads, g_wx


def _m2rnn_vjp(
    cell: nn.Module,
    h_prev: Tensor,
    x: Tensor,
    mu: Tensor,
    *,
    wx: Tensor | None = None,
) -> tuple[Tensor | None, tuple[Tensor | None, ...], Tensor]:
    """Eq. 2.6 cell VJP for ``ParaM2RNN`` (closed-form ``∇W``, ``∇W_x``)."""
    from pararnn.kernels.vjp_m2rnn import m2rnn_recurrence_vjp

    k_dim = int(cell.k_dim)
    v_dim = int(cell.v_dim)
    if wx is None:
        wx = cell.W_x(x)
    k = wx[..., :k_dim]
    v = wx[..., k_dim : k_dim + v_dim]
    f_logit = wx[..., -1]
    f = torch.sigmoid(f_logit)
    _g_h, g_k, g_v, g_f, g_w = m2rnn_recurrence_vjp(h_prev.detach(), k, v, f, cell.W, mu)
    del _g_h  # reverse scan already applied Jᵀ into μ; unused here
    # f = σ(logit) ⇒ g_logit = g_f * f * (1-f)
    g_logit = g_f * f * (1.0 - f)
    g_wx = torch.cat([g_k, g_v, g_logit.unsqueeze(-1)], dim=-1)
    grad_x, grad_wx_w, grad_wx_b = _linear_vjp(cell.W_x, x, g_wx)
    grad_x, param_grads = _align_grads(
        cell,
        grad_x,
        {
            "W": g_w,
            "W_x.weight": grad_wx_w,
            "W_x.bias": grad_wx_b,
        },
    )
    return grad_x, param_grads, g_wx
