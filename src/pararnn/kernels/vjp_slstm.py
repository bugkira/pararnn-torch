"""Triton VJP of the ParaSLSTM recurrence (Beck et al. 2024).

``state_prev`` detached (eq. 2.6 already scanned ``J^T``). ``W_x`` GEMM stays
in PyTorch. ``mix='diag'``: channelwise Triton. ``mix='head'``: factorized
``∇R_head`` (SRAM loop-``T`` for ``d_head ≤ 32``, eager otherwise; zero
atomics — partial ``∇R`` per ``(B, head)`` then ``.sum(0)``). Dtype gate is
``validate_cuda_tensors`` (bf16 if CC ≥ 8.0).

Window lengths and chunk packs: ``slstm_eq26_window_fused`` /
``slstm_eq26_states_fused`` remat ``J``, run the eq. 2.6 reverse, and pack
the cell VJP in **one** launch (no ``(B,T,4,4,d)`` Jacobian HBM). ``sigmoid=True``
is the logsigmoid forget gate; the default is the exp gate. Packs use
``H*`` + ``h0`` strides (``PREPENDED=0``); no ``prepend_state`` / ``clone``.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda.libdevice import log1p as _nv_log1p
from triton.language.extra.cuda.libdevice import tanh as _nv_tanh

from pararnn.kernels.precision import load_acc, store_acc, validate_cuda_tensors
from pararnn.layout import (
    SLSTM_CELL,
    SLSTM_HIDDEN,
    SLSTM_NORMALIZER,
    SLSTM_SLOTS,
    SLSTM_STABILIZER,
)
from pararnn.solvers.newton.config import FUSED_WINDOW_LENS

log = logging.getLogger(__name__)

_BLOCK_T = 64
_BLOCK_D = 32
_EQ26_BLOCK_D = 32
SLOT_C = tl.constexpr(0)
SLOT_N = tl.constexpr(1)
SLOT_M = tl.constexpr(2)
SLOT_H = tl.constexpr(3)


def _vjp_block_t(time: int) -> int:
    """Single time tile when ``T`` is a fused window length."""
    if int(time) in FUSED_WINDOW_LENS:
        return int(time)
    return _BLOCK_T


@triton.jit
def _tanh(x):
    return _nv_tanh(x)


@triton.jit
def _softplus(x):
    """Threshold 20, matching ``F.softplus`` and the FlashRNN forward."""
    return tl.where(x > 20.0, x, _nv_log1p(tl.exp(x)))


@triton.jit
def _logsigmoid(x):
    return -_softplus(-x)


@triton.jit
def _load_state(s_ptr, pid_b, offs_t, offs_d, slot, mask, sb, st, ss, sd):
    return load_acc(
        s_ptr + pid_b * sb + offs_t[:, None] * st + slot * ss + offs_d[None, :] * sd,
        mask,
        0.0,
    )


@triton.jit
def _load_state_t(s_ptr, pid_b, t, offs_d, slot, dmask, sb, st, ss, sd):
    return load_acc(
        s_ptr + pid_b * sb + t * st + slot * ss + offs_d * sd,
        dmask,
        0.0,
    )


@triton.jit
def _slstm_vjp_kernel(
    s_ptr,
    wx_ptr,
    ri_ptr,
    rf_ptr,
    rz_ptr,
    ro_ptr,
    mu_ptr,
    gwx_ptr,
    gri_ptr,
    grf_ptr,
    grz_ptr,
    gro_ptr,
    time,
    d_h,
    eps,
    stride_sb,
    stride_st,
    stride_ss,
    stride_sd,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_mb,
    stride_mt,
    stride_ms,
    stride_md,
    stride_gb,
    stride_gt,
    stride_gd,
    stride_ab,
    stride_ac,
    stride_ad,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SIGMOID: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_d = tl.program_id(2)
    t0 = pid_c * BLOCK_T
    d0 = pid_d * BLOCK_D
    offs_t = t0 + tl.arange(0, BLOCK_T)
    offs_d = d0 + tl.arange(0, BLOCK_D)
    mask = (offs_t[:, None] < time) & (offs_d[None, :] < d_h)
    dmask = offs_d < d_h

    c_prev = _load_state(
        s_ptr, pid_b, offs_t, offs_d, SLOT_C, mask, stride_sb, stride_st, stride_ss, stride_sd
    )
    n_prev = _load_state(
        s_ptr, pid_b, offs_t, offs_d, SLOT_N, mask, stride_sb, stride_st, stride_ss, stride_sd
    )
    m_prev = _load_state(
        s_ptr, pid_b, offs_t, offs_d, SLOT_M, mask, stride_sb, stride_st, stride_ss, stride_sd
    )
    h_prev = _load_state(
        s_ptr, pid_b, offs_t, offs_d, SLOT_H, mask, stride_sb, stride_st, stride_ss, stride_sd
    )
    mu_c = _load_state(
        mu_ptr, pid_b, offs_t, offs_d, SLOT_C, mask, stride_mb, stride_mt, stride_ms, stride_md
    )
    mu_n = _load_state(
        mu_ptr, pid_b, offs_t, offs_d, SLOT_N, mask, stride_mb, stride_mt, stride_ms, stride_md
    )
    mu_m = _load_state(
        mu_ptr, pid_b, offs_t, offs_d, SLOT_M, mask, stride_mb, stride_mt, stride_ms, stride_md
    )
    mu_h = _load_state(
        mu_ptr, pid_b, offs_t, offs_d, SLOT_H, mask, stride_mb, stride_mt, stride_ms, stride_md
    )

    base = wx_ptr + pid_b * stride_wb + offs_t[:, None] * stride_wt
    wx_i = load_acc(base + offs_d[None, :] * stride_wd, mask, 0.0)
    wx_f = load_acc(base + (offs_d[None, :] + d_h) * stride_wd, mask, 0.0)
    wx_z = load_acc(base + (offs_d[None, :] + 2 * d_h) * stride_wd, mask, 0.0)
    wx_o = load_acc(base + (offs_d[None, :] + 3 * d_h) * stride_wd, mask, 0.0)
    r_i = load_acc(ri_ptr + offs_d, dmask, 0.0)
    r_f = load_acc(rf_ptr + offs_d, dmask, 0.0)
    r_z = load_acc(rz_ptr + offs_d, dmask, 0.0)
    r_o = load_acc(ro_ptr + offs_d, dmask, 0.0)

    z_i = wx_i + r_i * h_prev
    z_f = wx_f + r_f * h_prev
    z_z = wx_z + r_z * h_prev
    z_o = wx_o + r_o * h_prev
    if SIGMOID:
        # logsigmoid forget: ∂logsigmoid/∂z_f = sigmoid(-z_f) = 1 - sigmoid(z_f).
        left = _logsigmoid(z_f) + m_prev
        first = n_prev == 0.0
        alpha_tie = tl.where(left > z_i, 1.0, 0.0) + 0.5 * tl.where(left == z_i, 1.0, 0.0)
        alpha = tl.where(first, 0.0, alpha_tie)
        m_new = tl.where(first, z_i, tl.maximum(left, z_i))
        i_t = tl.exp(z_i - m_new)
        f_t = tl.exp(left - m_new)
        z = _tanh(z_z)
        s_n = f_t * n_prev + i_t
        n_new = tl.where(s_n >= 1.0, s_n, 1.0)
        n_scale = tl.where(s_n >= 1.0, 1.0, 0.0)
        c_new = f_t * c_prev + i_t * z
        o = 1.0 / (1.0 + tl.exp(-z_o))
        denom = n_new
    else:
        left = z_f + m_prev
        m_new = tl.maximum(left, z_i)
        # ∂maximum(left, z_i)/∂left; ties 0.5/0.5 like torch.maximum.
        alpha = tl.where(left > z_i, 1.0, 0.0) + 0.5 * tl.where(left == z_i, 1.0, 0.0)
        i_t = tl.exp(z_i - m_new)
        f_t = tl.exp(z_f + m_prev - m_new)
        z = _tanh(z_z)
        n_new = f_t * n_prev + i_t
        c_new = f_t * c_prev + i_t * z
        o = 1.0 / (1.0 + tl.exp(-z_o))
        denom = n_new + eps

    d_o = mu_h * (c_new / denom)
    d_cnew = mu_c + mu_h * (o / denom)
    d_nnew = mu_n + mu_h * (-o * c_new / (denom * denom))
    if SIGMOID:
        d_s = d_nnew * n_scale
        d_f = d_cnew * c_prev + d_s * n_prev
        d_i = d_cnew * z + d_s
    else:
        d_f = d_cnew * c_prev + d_nnew * n_prev
        d_i = d_cnew * z + d_nnew
    d_z = d_cnew * i_t
    d_zo = d_o * o * (1.0 - o)
    d_zz = d_z * (1.0 - z * z)
    d_mnew = mu_m - d_i * i_t - d_f * f_t
    d_zi = d_i * i_t + d_mnew * (1.0 - alpha)
    d_left = d_f * f_t + d_mnew * alpha
    if SIGMOID:
        d_zf = d_left * tl.sigmoid(-z_f)
    else:
        d_zf = d_left

    gout = gwx_ptr + pid_b * stride_gb + offs_t[:, None] * stride_gt
    store_acc(gout + offs_d[None, :] * stride_gd, d_zi, mask)
    store_acc(gout + (offs_d[None, :] + d_h) * stride_gd, d_zf, mask)
    store_acc(gout + (offs_d[None, :] + 2 * d_h) * stride_gd, d_zz, mask)
    store_acc(gout + (offs_d[None, :] + 3 * d_h) * stride_gd, d_zo, mask)

    off = pid_b * stride_ab + pid_c * stride_ac + offs_d * stride_ad
    store_acc(gri_ptr + off, tl.sum(tl.where(mask, d_zi * h_prev, 0.0), 0), dmask)
    store_acc(grf_ptr + off, tl.sum(tl.where(mask, d_zf * h_prev, 0.0), 0), dmask)
    store_acc(grz_ptr + off, tl.sum(tl.where(mask, d_zz * h_prev, 0.0), 0), dmask)
    store_acc(gro_ptr + off, tl.sum(tl.where(mask, d_zo * h_prev, 0.0), 0), dmask)


def _eq26_launch(
    state_buf: Tensor,
    wx: Tensor,
    r: Tensor,
    partial: Tensor,
    eps: float,
    *,
    prepended: bool,
    h0_in: Tensor | None = None,
    mu_carry: Tensor | None = None,
    sigmoid: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Launch eq. 2.6; strided views stay strided (no forced ``.contiguous()``)."""
    batch, time, slots, d_h = state_buf.shape
    if slots != SLSTM_SLOTS:
        raise ValueError(f"state slots {slots} != {SLSTM_SLOTS}")
    if time < 1:
        raise ValueError(f"eq26 needs T >= 1, got {time}")
    if wx.shape != (batch, time, 4 * d_h):
        raise ValueError(f"wx shape {tuple(wx.shape)} != {(batch, time, 4 * d_h)}")
    if r.shape != (4, d_h):
        raise ValueError(f"r shape {tuple(r.shape)} != {(4, d_h)}")
    if partial.shape != (batch, time, SLSTM_SLOTS, d_h):
        raise ValueError(
            f"partial shape {tuple(partial.shape)} != {(batch, time, SLSTM_SLOTS, d_h)}"
        )
    validate_cuda_tensors(state_buf, wx, r, partial, name="slstm_eq26")
    if h0_in is not None and h0_in.shape != (batch, SLSTM_SLOTS, d_h):
        raise ValueError(f"h0_in shape {tuple(h0_in.shape)} != {(batch, SLSTM_SLOTS, d_h)}")
    if mu_carry is not None and mu_carry.shape != (batch, SLSTM_SLOTS, d_h):
        raise ValueError(
            f"mu_carry shape {tuple(mu_carry.shape)} != {(batch, SLSTM_SLOTS, d_h)}"
        )
    from pararnn.kernels.vjp_slstm_remat import slstm_eq26_remat_vjp

    g = partial
    if mu_carry is not None:
        g = partial.clone()
        g[:, -1] = g[:, -1] + mu_carry
    return slstm_eq26_remat_vjp(
        state_buf.contiguous(),
        wx.contiguous(),
        r.contiguous(),
        g.contiguous(),
        float(eps),
        sigmoid=sigmoid,
        h0=h0_in,
        prepended=prepended,
    )


def slstm_eq26_window_fused(
    state_prev: Tensor,
    wx: Tensor,
    r: Tensor,
    partial: Tensor,
    eps: float,
    *,
    sigmoid: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused remat ``J`` + reverse + VJP for prepended ``h_prev``."""
    return _eq26_launch(state_prev, wx, r, partial, eps, prepended=True, sigmoid=sigmoid)


def slstm_eq26_states_fused(
    states: Tensor,
    h0: Tensor | None,
    wx: Tensor,
    r: Tensor,
    partial: Tensor,
    eps: float,
    *,
    mu_carry: Tensor | None = None,
    sigmoid: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Eq. 2.6 on solved ``H*`` — no ``prepend_state`` / ``partial.clone``."""
    return _eq26_launch(
        states,
        wx,
        r,
        partial,
        eps,
        prepended=False,
        h0_in=h0,
        mu_carry=mu_carry,
        sigmoid=sigmoid,
    )



def slstm_recurrence_vjp_eager(
    state_prev: Tensor,
    wx: Tensor,
    r: Tensor,
    mu: Tensor,
    eps: float,
    *,
    sigmoid: bool = False,
) -> tuple[Tensor, Tensor]:
    """Channelwise sLSTM VJP. fp32 algebra, fp32 ``(B, T)`` reduce, cast to ``wx.dtype``."""
    dt = wx.dtype
    state_prev = state_prev.float()
    wx = wx.float()
    r = r.float()
    mu = mu.float()
    c_prev = state_prev[..., SLSTM_CELL, :]
    n_prev = state_prev[..., SLSTM_NORMALIZER, :]
    m_prev = state_prev[..., SLSTM_STABILIZER, :]
    h_prev = state_prev[..., SLSTM_HIDDEN, :]
    mu_c = mu[..., SLSTM_CELL, :]
    mu_n = mu[..., SLSTM_NORMALIZER, :]
    mu_m = mu[..., SLSTM_STABILIZER, :]
    mu_h = mu[..., SLSTM_HIDDEN, :]
    wx_i, wx_f, wx_z, wx_o = wx.chunk(4, dim=-1)
    r_i, r_f, r_z, r_o = r.unbind(0)
    z_i = wx_i + r_i * h_prev
    z_f = wx_f + r_f * h_prev
    z_z = wx_z + r_z * h_prev
    z_o = wx_o + r_o * h_prev
    if sigmoid:
        log_f = torch.nn.functional.logsigmoid(z_f)
        left = log_f + m_prev
        first = n_prev == 0
        alpha_tie = (left > z_i).to(dtype=left.dtype) + 0.5 * (left == z_i).to(dtype=left.dtype)
        alpha = torch.where(first, torch.zeros_like(alpha_tie), alpha_tie)
        m_new = torch.where(first, z_i, torch.maximum(left, z_i))
        i_t = torch.exp(z_i - m_new)
        f_t = torch.exp(left - m_new)
        z = torch.tanh(z_z)
        s_n = f_t * n_prev + i_t
        n_new = s_n.clamp_min(1.0)
        n_scale = (s_n >= 1).to(dtype=s_n.dtype)
        c_new = f_t * c_prev + i_t * z
        o = torch.sigmoid(z_o)
        denom = n_new
        d_o = mu_h * (c_new / denom)
        d_cnew = mu_c + mu_h * (o / denom)
        d_nnew = mu_n + mu_h * (-o * c_new / denom.square())
        d_s = d_nnew * n_scale
        d_f = d_cnew * c_prev + d_s * n_prev
        d_i = d_cnew * z + d_s
        d_z = d_cnew * i_t
        d_zo = d_o * o * (1.0 - o)
        d_zz = d_z * (1.0 - z.square())
        d_mnew = mu_m - d_i * i_t - d_f * f_t
        d_zi = d_i * i_t + d_mnew * (1.0 - alpha)
        d_zf = (d_f * f_t + d_mnew * alpha) * torch.sigmoid(-z_f)
    else:
        left = z_f + m_prev
        m_new = torch.maximum(left, z_i)
        gt = (left > z_i).to(dtype=left.dtype)
        eq = (left == z_i).to(dtype=left.dtype)
        alpha = gt + 0.5 * eq
        i_t = torch.exp(z_i - m_new)
        f_t = torch.exp(z_f + m_prev - m_new)
        z = torch.tanh(z_z)
        n_new = f_t * n_prev + i_t
        c_new = f_t * c_prev + i_t * z
        o = torch.sigmoid(z_o)
        denom = n_new + eps
        d_o = mu_h * (c_new / denom)
        d_cnew = mu_c + mu_h * (o / denom)
        d_nnew = mu_n + mu_h * (-o * c_new / denom.square())
        d_f = d_cnew * c_prev + d_nnew * n_prev
        d_i = d_cnew * z + d_nnew
        d_z = d_cnew * i_t
        d_zo = d_o * o * (1.0 - o)
        d_zz = d_z * (1.0 - z.square())
        d_mnew = mu_m - d_i * i_t - d_f * f_t
        d_zi = d_i * i_t + d_mnew * (1.0 - alpha)
        d_zf = d_f * f_t + d_mnew * alpha
    g_wx = torch.cat((d_zi, d_zf, d_zz, d_zo), dim=-1)
    dims = (0, 1)
    g_r = torch.stack(
        (
            (d_zi * h_prev).sum(dim=dims),
            (d_zf * h_prev).sum(dim=dims),
            (d_zz * h_prev).sum(dim=dims),
            (d_zo * h_prev).sum(dim=dims),
        ),
        dim=0,
    )
    return g_wx.to(dt), g_r.to(dt)


def slstm_recurrence_vjp(
    state_prev: Tensor,
    wx: Tensor,
    r: Tensor,
    mu: Tensor,
    eps: float,
    *,
    sigmoid: bool = False,
) -> tuple[Tensor, Tensor]:
    if not state_prev.is_cuda:
        return slstm_recurrence_vjp_eager(state_prev, wx, r, mu, eps, sigmoid=sigmoid)
    validate_cuda_tensors(state_prev, wx, r, mu, name="slstm_recurrence_vjp")
    state_prev = state_prev.contiguous()
    wx = wx.contiguous()
    mu = mu.contiguous()
    r = r.contiguous()
    r_i, r_f, r_z, r_o = r.unbind(0)
    batch, time, _, d_h = state_prev.shape
    block_t = _vjp_block_t(time)
    n_chunks = (time + block_t - 1) // block_t
    n_dtiles = (d_h + _BLOCK_D - 1) // _BLOCK_D
    g_wx = wx.new_empty(wx.shape)
    acc_shape = (batch, n_chunks, d_h)
    g_ri = torch.zeros(acc_shape, device=state_prev.device, dtype=torch.float32)
    g_rf = torch.zeros(acc_shape, device=state_prev.device, dtype=torch.float32)
    g_rz = torch.zeros(acc_shape, device=state_prev.device, dtype=torch.float32)
    g_ro = torch.zeros(acc_shape, device=state_prev.device, dtype=torch.float32)
    _slstm_vjp_kernel[(batch, n_chunks, n_dtiles)](
        state_prev,
        wx,
        r_i,
        r_f,
        r_z,
        r_o,
        mu,
        g_wx,
        g_ri,
        g_rf,
        g_rz,
        g_ro,
        time,
        d_h,
        float(eps),
        *state_prev.stride(),
        *wx.stride(),
        *mu.stride(),
        *g_wx.stride(),
        *g_ri.stride(),
        BLOCK_T=block_t,
        BLOCK_D=_BLOCK_D,
        SIGMOID=sigmoid,
    )
    dt = r.dtype
    dims = (0, 1)
    g_r = torch.stack(
        (
            g_ri.sum(dim=dims),
            g_rf.sum(dim=dims),
            g_rz.sum(dim=dims),
            g_ro.sum(dim=dims),
        ),
        dim=0,
    )
    return g_wx, g_r.to(dt)


def slstm_head_recurrence_vjp_eager(
    state_prev: Tensor,
    wx: Tensor,
    r_head: Tensor,
    mu: Tensor,
    *,
    n_heads: int,
    d_head: int,
    eps: float,
    sigmoid: bool = False,
) -> tuple[Tensor, Tensor]:
    """Head-mix sLSTM VJP. ``r_head`` is ``(4, H, d_in, d_out)``; ``∇R`` via outer ``h⊗d_z``.

    fp32 algebra; reduce over ``(B, T)``; cast to ``wx.dtype``.
    """
    dt = wx.dtype
    state_prev = state_prev.float()
    wx = wx.float()
    r_head = r_head.float()
    mu = mu.float()
    prefix = state_prev.shape[:-2]
    d_h = n_heads * d_head
    c_prev = state_prev[..., SLSTM_CELL, :].reshape(*prefix, n_heads, d_head)
    n_prev = state_prev[..., SLSTM_NORMALIZER, :].reshape(*prefix, n_heads, d_head)
    m_prev = state_prev[..., SLSTM_STABILIZER, :].reshape(*prefix, n_heads, d_head)
    h_prev = state_prev[..., SLSTM_HIDDEN, :].reshape(*prefix, n_heads, d_head)
    mu_c = mu[..., SLSTM_CELL, :].reshape(*prefix, n_heads, d_head)
    mu_n = mu[..., SLSTM_NORMALIZER, :].reshape(*prefix, n_heads, d_head)
    mu_m = mu[..., SLSTM_STABILIZER, :].reshape(*prefix, n_heads, d_head)
    mu_h = mu[..., SLSTM_HIDDEN, :].reshape(*prefix, n_heads, d_head)
    wx_h = wx.reshape(*prefix, 4, n_heads, d_head)
    r_i, r_f, r_z, r_o = r_head.unbind(0)

    def mix(h: Tensor, r: Tensor) -> Tensor:
        return torch.matmul(h.unsqueeze(-2), r).squeeze(-2)

    z_i = mix(h_prev, r_i) + wx_h[..., 0, :, :]
    z_f = mix(h_prev, r_f) + wx_h[..., 1, :, :]
    z_z = mix(h_prev, r_z) + wx_h[..., 2, :, :]
    z_o = mix(h_prev, r_o) + wx_h[..., 3, :, :]
    if sigmoid:
        log_f = torch.nn.functional.logsigmoid(z_f)
        left = log_f + m_prev
        first = n_prev == 0
        alpha_tie = (left > z_i).to(dtype=left.dtype) + 0.5 * (left == z_i).to(dtype=left.dtype)
        alpha = torch.where(first, torch.zeros_like(alpha_tie), alpha_tie)
        m_new = torch.where(first, z_i, torch.maximum(left, z_i))
        i_t = torch.exp(z_i - m_new)
        f_t = torch.exp(left - m_new)
        z = torch.tanh(z_z)
        s_n = f_t * n_prev + i_t
        n_new = s_n.clamp_min(1.0)
        n_scale = (s_n >= 1).to(dtype=s_n.dtype)
        c_new = f_t * c_prev + i_t * z
        o = torch.sigmoid(z_o)
        denom = n_new
        d_o = mu_h * (c_new / denom)
        d_cnew = mu_c + mu_h * (o / denom)
        d_nnew = mu_n + mu_h * (-o * c_new / denom.square())
        d_s = d_nnew * n_scale
        d_f = d_cnew * c_prev + d_s * n_prev
        d_i = d_cnew * z + d_s
        d_z = d_cnew * i_t
        d_zo = d_o * o * (1.0 - o)
        d_zz = d_z * (1.0 - z.square())
        d_mnew = mu_m - d_i * i_t - d_f * f_t
        d_zi = d_i * i_t + d_mnew * (1.0 - alpha)
        d_zf = (d_f * f_t + d_mnew * alpha) * torch.sigmoid(-z_f)
    else:
        left = z_f + m_prev
        m_new = torch.maximum(left, z_i)
        gt = (left > z_i).to(dtype=left.dtype)
        eq = (left == z_i).to(dtype=left.dtype)
        alpha = gt + 0.5 * eq
        i_t = torch.exp(z_i - m_new)
        f_t = torch.exp(z_f + m_prev - m_new)
        z = torch.tanh(z_z)
        n_new = f_t * n_prev + i_t
        c_new = f_t * c_prev + i_t * z
        o = torch.sigmoid(z_o)
        denom = n_new + eps
        d_o = mu_h * (c_new / denom)
        d_cnew = mu_c + mu_h * (o / denom)
        d_nnew = mu_n + mu_h * (-o * c_new / denom.square())
        d_f = d_cnew * c_prev + d_nnew * n_prev
        d_i = d_cnew * z + d_nnew
        d_z = d_cnew * i_t
        d_zo = d_o * o * (1.0 - o)
        d_zz = d_z * (1.0 - z.square())
        d_mnew = mu_m - d_i * i_t - d_f * f_t
        d_zi = d_i * i_t + d_mnew * (1.0 - alpha)
        d_zf = d_f * f_t + d_mnew * alpha
    g_wx = torch.stack((d_zi, d_zf, d_zz, d_zo), dim=-3).reshape(*prefix, 4 * d_h)
    # ∇R_g[h,i,o] = Σ_{b,t} h[i] * d_zg[o]
    if h_prev.dim() == 4:
        g_r = torch.stack(
            [torch.einsum("bthi,btho->hio", h_prev, d) for d in (d_zi, d_zf, d_zz, d_zo)],
            dim=0,
        )
    else:
        red = tuple(range(h_prev.dim() - 2))
        g_r = torch.stack(
            [
                torch.einsum("...hi,...ho->hio", h_prev, d).sum(dim=red)
                for d in (d_zi, d_zf, d_zz, d_zo)
            ],
            dim=0,
        )
    return g_wx.to(dt), g_r.to(dt)


def slstm_head_recurrence_vjp(
    state_prev: Tensor,
    wx: Tensor,
    r_head: Tensor,
    mu: Tensor,
    *,
    n_heads: int,
    d_head: int,
    eps: float,
    sigmoid: bool = False,
    h0: Tensor | None = None,
    prepended: bool = True,
    inplace_dz: bool = False,
) -> tuple[Tensor, Tensor]:
    """CUDA when available; SRAM loop-``T`` Triton for ``d_head ≤ 32``, else eager.

    ``prepended=False`` is the CUDA kernel only: step 0 reads ``h0``, later
    steps read ``S*_{t-1}``. The eager map expects ``state_prev[:, t]`` to
    already be the incoming state.
    """
    if not state_prev.is_cuda or d_head > 32:
        if not prepended:
            raise ValueError(
                "head VJP on S* (prepended=False) is the CUDA kernel for d_head<=32"
            )
        return slstm_head_recurrence_vjp_eager(
            state_prev,
            wx,
            r_head,
            mu,
            n_heads=n_heads,
            d_head=d_head,
            eps=eps,
            sigmoid=sigmoid,
        )
    return _slstm_head_vjp_triton(
        state_prev,
        wx,
        r_head,
        mu,
        n_heads=n_heads,
        d_head=d_head,
        eps=eps,
        sigmoid=sigmoid,
        h0=h0,
        prepended=prepended,
        inplace_dz=inplace_dz,
    )


def _slstm_head_vjp_triton(
    state_prev: Tensor,
    wx: Tensor,
    r_head: Tensor,
    mu: Tensor,
    *,
    n_heads: int,
    d_head: int,
    eps: float,
    sigmoid: bool = False,
    h0: Tensor | None = None,
    prepended: bool = True,
    inplace_dz: bool = False,
) -> tuple[Tensor, Tensor]:
    """One program per ``(B, head)``: loop ``T``, ``∇R`` in regs (GRU head SRAM pattern)."""
    validate_cuda_tensors(state_prev, wx, r_head, mu, name="slstm_head_recurrence_vjp")
    batch, time, _, d_h = state_prev.shape
    if d_h != n_heads * d_head:
        raise ValueError(f"d_h={d_h} != n_heads*d_head={n_heads * d_head}")
    state_prev = state_prev.contiguous()
    wx = wx.contiguous()
    mu = mu.contiguous()
    r_head = r_head.contiguous()
    if h0 is None:
        hin = state_prev.new_zeros(batch, 4, d_h)
    else:
        if tuple(h0.shape) != (batch, 4, d_h):
            raise ValueError(f"h0 shape {tuple(h0.shape)} != {(batch, 4, d_h)}")
        hin = h0.contiguous()
    if inplace_dz:
        if mu.dtype != wx.dtype or not mu.is_contiguous():
            raise ValueError("inplace_dz needs contiguous mu with wx.dtype")
        g_wx = mu.view(batch, time, 4 * d_h)
    else:
        g_wx = wx.new_empty(wx.shape)
    # Partial ∇R per batch row — host ``.sum(0)`` (zero ``tl.atomic*``).
    g_r_b = torch.zeros(
        batch, 4, n_heads, d_head, d_head, device=r_head.device, dtype=torch.float32
    )
    block = 1 << (d_head - 1).bit_length()
    block = min(max(block, 16), 32)
    _slstm_head_vjp_sram_kernel[(batch * n_heads,)](
        state_prev,
        wx,
        r_head,
        mu,
        g_wx,
        g_r_b,
        n_heads,
        time,
        d_head,
        d_h,
        float(eps),
        *state_prev.stride(),
        *wx.stride(),
        *mu.stride(),
        *g_wx.stride(),
        *g_r_b.stride(),
        *r_head.stride(),
        hin,
        hin.stride(0),
        hin.stride(1),
        hin.stride(2),
        BLOCK_D=block,
        SIGMOID=sigmoid,
        PREPENDED=prepended,
    )
    return g_wx, g_r_b.sum(0).to(r_head.dtype)


@triton.jit
def _slstm_head_vjp_sram_kernel(
    s_ptr,
    wx_ptr,
    r_ptr,
    mu_ptr,
    gwx_ptr,
    gr_ptr,
    n_heads,
    time,
    d,
    d_h,
    eps,
    stride_s_b,
    stride_s_t,
    stride_s_s,
    stride_s_d,
    stride_wx_b,
    stride_wx_t,
    stride_wx_d,
    stride_mu_b,
    stride_mu_t,
    stride_mu_s,
    stride_mu_d,
    stride_gwx_b,
    stride_gwx_t,
    stride_gwx_d,
    stride_gr_b,
    stride_gr_g,
    stride_gr_h,
    stride_gr_in,
    stride_gr_out,
    stride_r_g,
    stride_r_h,
    stride_r_in,
    stride_r_out,
    hin_ptr,
    stride_hin_b,
    stride_hin_s,
    stride_hin_d,
    BLOCK_D: tl.constexpr,
    SIGMOID: tl.constexpr,
    PREPENDED: tl.constexpr,
):
    """One ``(batch, head)``: serial ``T``, accumulate ``∇R_g += h ⊗ ∂z_g`` in regs."""
    pid = tl.program_id(0)
    b = pid // n_heads
    head = pid % n_heads
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d
    mask_ij = mask[:, None] & mask[None, :]
    head_off = head * d

    ri = load_acc(
        r_ptr
        + 0 * stride_r_g
        + head * stride_r_h
        + offs[:, None] * stride_r_in
        + offs[None, :] * stride_r_out,
        mask_ij,
        0.0,
    )
    rf = load_acc(
        r_ptr
        + 1 * stride_r_g
        + head * stride_r_h
        + offs[:, None] * stride_r_in
        + offs[None, :] * stride_r_out,
        mask_ij,
        0.0,
    )
    rz = load_acc(
        r_ptr
        + 2 * stride_r_g
        + head * stride_r_h
        + offs[:, None] * stride_r_in
        + offs[None, :] * stride_r_out,
        mask_ij,
        0.0,
    )
    ro = load_acc(
        r_ptr
        + 3 * stride_r_g
        + head * stride_r_h
        + offs[:, None] * stride_r_in
        + offs[None, :] * stride_r_out,
        mask_ij,
        0.0,
    )

    gri = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)
    grf = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)
    grz = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)
    gro = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

    for t in range(0, time):
        if PREPENDED:
            c = load_acc(
                s_ptr + b * stride_s_b + t * stride_s_t + SLOT_C * stride_s_s
                + (head_off + offs) * stride_s_d,
                mask, 0.0,
            )
            n = load_acc(
                s_ptr + b * stride_s_b + t * stride_s_t + SLOT_N * stride_s_s
                + (head_off + offs) * stride_s_d,
                mask, 0.0,
            )
            m = load_acc(
                s_ptr + b * stride_s_b + t * stride_s_t + SLOT_M * stride_s_s
                + (head_off + offs) * stride_s_d,
                mask, 0.0,
            )
            h = load_acc(
                s_ptr + b * stride_s_b + t * stride_s_t + SLOT_H * stride_s_s
                + (head_off + offs) * stride_s_d,
                mask, 0.0,
            )
        elif t == 0:
            c = load_acc(
                hin_ptr + b * stride_hin_b + SLOT_C * stride_hin_s
                + (head_off + offs) * stride_hin_d,
                mask, 0.0,
            )
            n = load_acc(
                hin_ptr + b * stride_hin_b + SLOT_N * stride_hin_s
                + (head_off + offs) * stride_hin_d,
                mask, 0.0,
            )
            m = load_acc(
                hin_ptr + b * stride_hin_b + SLOT_M * stride_hin_s
                + (head_off + offs) * stride_hin_d,
                mask, 0.0,
            )
            h = load_acc(
                hin_ptr + b * stride_hin_b + SLOT_H * stride_hin_s
                + (head_off + offs) * stride_hin_d,
                mask, 0.0,
            )
        else:
            c = load_acc(
                s_ptr + b * stride_s_b + (t - 1) * stride_s_t + SLOT_C * stride_s_s
                + (head_off + offs) * stride_s_d,
                mask, 0.0,
            )
            n = load_acc(
                s_ptr + b * stride_s_b + (t - 1) * stride_s_t + SLOT_N * stride_s_s
                + (head_off + offs) * stride_s_d,
                mask, 0.0,
            )
            m = load_acc(
                s_ptr + b * stride_s_b + (t - 1) * stride_s_t + SLOT_M * stride_s_s
                + (head_off + offs) * stride_s_d,
                mask, 0.0,
            )
            h = load_acc(
                s_ptr + b * stride_s_b + (t - 1) * stride_s_t + SLOT_H * stride_s_s
                + (head_off + offs) * stride_s_d,
                mask, 0.0,
            )
        mu_c = load_acc(
            mu_ptr
            + b * stride_mu_b
            + t * stride_mu_t
            + SLOT_C * stride_mu_s
            + (head_off + offs) * stride_mu_d,
            mask,
            0.0,
        )
        mu_n = load_acc(
            mu_ptr
            + b * stride_mu_b
            + t * stride_mu_t
            + SLOT_N * stride_mu_s
            + (head_off + offs) * stride_mu_d,
            mask,
            0.0,
        )
        mu_m = load_acc(
            mu_ptr
            + b * stride_mu_b
            + t * stride_mu_t
            + SLOT_M * stride_mu_s
            + (head_off + offs) * stride_mu_d,
            mask,
            0.0,
        )
        mu_h = load_acc(
            mu_ptr
            + b * stride_mu_b
            + t * stride_mu_t
            + SLOT_H * stride_mu_s
            + (head_off + offs) * stride_mu_d,
            mask,
            0.0,
        )
        wxi = load_acc(
            wx_ptr
            + b * stride_wx_b
            + t * stride_wx_t
            + (0 * d_h + head_off + offs) * stride_wx_d,
            mask,
            0.0,
        )
        wxf = load_acc(
            wx_ptr
            + b * stride_wx_b
            + t * stride_wx_t
            + (1 * d_h + head_off + offs) * stride_wx_d,
            mask,
            0.0,
        )
        wxz = load_acc(
            wx_ptr
            + b * stride_wx_b
            + t * stride_wx_t
            + (2 * d_h + head_off + offs) * stride_wx_d,
            mask,
            0.0,
        )
        wxo = load_acc(
            wx_ptr
            + b * stride_wx_b
            + t * stride_wx_t
            + (3 * d_h + head_off + offs) * stride_wx_d,
            mask,
            0.0,
        )
        zi = tl.sum(h[:, None] * ri, axis=0) + wxi
        zf = tl.sum(h[:, None] * rf, axis=0) + wxf
        zz = tl.sum(h[:, None] * rz, axis=0) + wxz
        zo = tl.sum(h[:, None] * ro, axis=0) + wxo
        if SIGMOID:
            left = _logsigmoid(zf) + m
            first = n == 0.0
            alpha_tie = tl.where(left > zi, 1.0, 0.0) + 0.5 * tl.where(left == zi, 1.0, 0.0)
            alpha = tl.where(first, 0.0, alpha_tie)
            m_new = tl.where(first, zi, tl.maximum(left, zi))
            i_t = tl.exp(zi - m_new)
            f_t = tl.exp(left - m_new)
            z = _tanh(zz)
            s_n = f_t * n + i_t
            n_new = tl.where(s_n >= 1.0, s_n, 1.0)
            n_scale = tl.where(s_n >= 1.0, 1.0, 0.0)
            c_new = f_t * c + i_t * z
            o = tl.sigmoid(zo)
            denom = n_new
            d_o = mu_h * (c_new / denom)
            d_cnew = mu_c + mu_h * (o / denom)
            d_nnew = mu_n + mu_h * (-o * c_new / (denom * denom))
            d_s = d_nnew * n_scale
            d_f = d_cnew * c + d_s * n
            d_i = d_cnew * z + d_s
            d_z = d_cnew * i_t
            d_zo = d_o * o * (1.0 - o)
            d_zz = d_z * (1.0 - z * z)
            d_mnew = mu_m - d_i * i_t - d_f * f_t
            d_zi = d_i * i_t + d_mnew * (1.0 - alpha)
            d_zf = (d_f * f_t + d_mnew * alpha) * tl.sigmoid(-zf)
        else:
            left = zf + m
            m_new = tl.maximum(left, zi)
            alpha = tl.where(left > zi, 1.0, 0.0) + 0.5 * tl.where(left == zi, 1.0, 0.0)
            i_t = tl.exp(zi - m_new)
            f_t = tl.exp(zf + m - m_new)
            z = _tanh(zz)
            n_new = f_t * n + i_t
            c_new = f_t * c + i_t * z
            o = tl.sigmoid(zo)
            denom = n_new + eps
            d_o = mu_h * (c_new / denom)
            d_cnew = mu_c + mu_h * (o / denom)
            d_nnew = mu_n + mu_h * (-o * c_new / (denom * denom))
            d_f = d_cnew * c + d_nnew * n
            d_i = d_cnew * z + d_nnew
            d_z = d_cnew * i_t
            d_zo = d_o * o * (1.0 - o)
            d_zz = d_z * (1.0 - z * z)
            d_mnew = mu_m - d_i * i_t - d_f * f_t
            d_zi = d_i * i_t + d_mnew * (1.0 - alpha)
            d_zf = d_f * f_t + d_mnew * alpha
        store_acc(
            gwx_ptr
            + b * stride_gwx_b
            + t * stride_gwx_t
            + (0 * d_h + head_off + offs) * stride_gwx_d,
            d_zi,
            mask,
        )
        store_acc(
            gwx_ptr
            + b * stride_gwx_b
            + t * stride_gwx_t
            + (1 * d_h + head_off + offs) * stride_gwx_d,
            d_zf,
            mask,
        )
        store_acc(
            gwx_ptr
            + b * stride_gwx_b
            + t * stride_gwx_t
            + (2 * d_h + head_off + offs) * stride_gwx_d,
            d_zz,
            mask,
        )
        store_acc(
            gwx_ptr
            + b * stride_gwx_b
            + t * stride_gwx_t
            + (3 * d_h + head_off + offs) * stride_gwx_d,
            d_zo,
            mask,
        )
        # ∇R[in,out] += h[in] * ∂z[out]
        gri += h[:, None] * d_zi[None, :]
        grf += h[:, None] * d_zf[None, :]
        grz += h[:, None] * d_zz[None, :]
        gro += h[:, None] * d_zo[None, :]

    gr_base = b * stride_gr_b + head * stride_gr_h
    store_acc(
        gr_ptr + gr_base + 0 * stride_gr_g + offs[:, None] * stride_gr_in + offs[None, :] * stride_gr_out,
        gri,
        mask_ij,
    )
    store_acc(
        gr_ptr + gr_base + 1 * stride_gr_g + offs[:, None] * stride_gr_in + offs[None, :] * stride_gr_out,
        grf,
        mask_ij,
    )
    store_acc(
        gr_ptr + gr_base + 2 * stride_gr_g + offs[:, None] * stride_gr_in + offs[None, :] * stride_gr_out,
        grz,
        mask_ij,
    )
    store_acc(
        gr_ptr + gr_base + 3 * stride_gr_g + offs[:, None] * stride_gr_in + offs[None, :] * stride_gr_out,
        gro,
        mask_ij,
    )
