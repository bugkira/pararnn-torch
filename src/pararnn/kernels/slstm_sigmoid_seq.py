"""Sequential FlashRNN-gate sLSTM: one Triton T-walk + explicit reverse VJP.

``recurrence='sigmoid'`` ``mix='diag'``. GEMM ``W_x`` stays in PyTorch.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn

from pararnn.kernels._fused_common import _softplus, _tanh
from pararnn.kernels.precision import load_acc, store_acc, validate_cuda_tensors
from pararnn.layout import (
    SLSTM_CELL,
    SLSTM_HIDDEN,
    SLSTM_NORMALIZER,
    SLSTM_SLOTS,
    SLSTM_STABILIZER,
)

log = logging.getLogger(__name__)

_BLOCK_D = 128


@triton.jit
def _logsigmoid(x):
    return -_softplus(-x)


@triton.jit
def _sigmoid_seq_fwd_kernel(
    wx_ptr,
    r_ptr,
    h0_ptr,
    out_ptr,
    time,
    d_h,
    cap,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rd,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_ob,
    stride_ot,
    stride_os,
    stride_od,
    SLOT_C: tl.constexpr,
    SLOT_N: tl.constexpr,
    SLOT_M: tl.constexpr,
    SLOT_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_CAP: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < d_h
    c = load_acc(h0_ptr + pid_b * stride_h0b + SLOT_C * stride_h0s + offs_d * stride_h0d, mask, 0.0)
    n = load_acc(h0_ptr + pid_b * stride_h0b + SLOT_N * stride_h0s + offs_d * stride_h0d, mask, 0.0)
    m = load_acc(h0_ptr + pid_b * stride_h0b + SLOT_M * stride_h0s + offs_d * stride_h0d, mask, 0.0)
    h = load_acc(h0_ptr + pid_b * stride_h0b + SLOT_H * stride_h0s + offs_d * stride_h0d, mask, 0.0)
    r_i = load_acc(r_ptr + 0 * stride_rg + offs_d * stride_rd, mask, 0.0)
    r_f = load_acc(r_ptr + 1 * stride_rg + offs_d * stride_rd, mask, 0.0)
    r_z = load_acc(r_ptr + 2 * stride_rg + offs_d * stride_rd, mask, 0.0)
    r_o = load_acc(r_ptr + 3 * stride_rg + offs_d * stride_rd, mask, 0.0)
    if HAS_CAP:
        r_i = tl.minimum(tl.maximum(r_i, -cap), cap)
        r_f = tl.minimum(tl.maximum(r_f, -cap), cap)
        r_z = tl.minimum(tl.maximum(r_z, -cap), cap)
        r_o = tl.minimum(tl.maximum(r_o, -cap), cap)
    for t in range(0, time):
        base = wx_ptr + pid_b * stride_wb + t * stride_wt
        z_i = r_i * h + load_acc(base + offs_d * stride_wd, mask, 0.0)
        z_f = r_f * h + load_acc(base + (offs_d + d_h) * stride_wd, mask, 0.0)
        z_z = r_z * h + load_acc(base + (offs_d + 2 * d_h) * stride_wd, mask, 0.0)
        z_o = r_o * h + load_acc(base + (offs_d + 3 * d_h) * stride_wd, mask, 0.0)
        log_f = _logsigmoid(z_f)
        left = log_f + m
        first = n == 0.0
        m_stab = tl.where(left > z_i, left, z_i)
        m_new = tl.where(first, z_i, m_stab)
        i_t = tl.exp(z_i - m_new)
        f_t = tl.exp(left - m_new)
        z = _tanh(z_z)
        s_n = f_t * n + i_t
        n_new = tl.maximum(s_n, 1.0)
        c_new = f_t * c + i_t * z
        o = tl.sigmoid(z_o)
        h_new = o * (c_new / n_new)
        ob = out_ptr + pid_b * stride_ob + t * stride_ot
        store_acc(ob + SLOT_C * stride_os + offs_d * stride_od, c_new, mask)
        store_acc(ob + SLOT_N * stride_os + offs_d * stride_od, n_new, mask)
        store_acc(ob + SLOT_M * stride_os + offs_d * stride_od, m_new, mask)
        store_acc(ob + SLOT_H * stride_os + offs_d * stride_od, h_new, mask)
        c = c_new
        n = n_new
        m = m_new
        h = h_new


@triton.jit
def _sigmoid_seq_bwd_kernel(
    wx_ptr,
    r_ptr,
    h0_ptr,
    states_ptr,
    gst_ptr,
    gwx_ptr,
    gr_ptr,
    gh0_ptr,
    time,
    d_h,
    cap,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rd,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_sb,
    stride_st,
    stride_ss,
    stride_sd,
    stride_gb,
    stride_gt,
    stride_gs,
    stride_gd,
    stride_gwb,
    stride_gwt,
    stride_gwd,
    stride_grb,
    stride_grs,
    stride_grd,
    stride_h0gb,
    stride_h0gs,
    stride_h0gd,
    SLOT_C: tl.constexpr,
    SLOT_N: tl.constexpr,
    SLOT_M: tl.constexpr,
    SLOT_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_CAP: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < d_h
    r_i = load_acc(r_ptr + 0 * stride_rg + offs_d * stride_rd, mask, 0.0)
    r_f = load_acc(r_ptr + 1 * stride_rg + offs_d * stride_rd, mask, 0.0)
    r_z = load_acc(r_ptr + 2 * stride_rg + offs_d * stride_rd, mask, 0.0)
    r_o = load_acc(r_ptr + 3 * stride_rg + offs_d * stride_rd, mask, 0.0)
    if HAS_CAP:
        r_i = tl.minimum(tl.maximum(r_i, -cap), cap)
        r_f = tl.minimum(tl.maximum(r_f, -cap), cap)
        r_z = tl.minimum(tl.maximum(r_z, -cap), cap)
        r_o = tl.minimum(tl.maximum(r_o, -cap), cap)
    acc_ri = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_rf = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_rz = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_ro = tl.zeros([BLOCK_D], dtype=tl.float32)
    mu_c = tl.zeros([BLOCK_D], dtype=tl.float32)
    mu_n = tl.zeros([BLOCK_D], dtype=tl.float32)
    mu_m = tl.zeros([BLOCK_D], dtype=tl.float32)
    mu_h = tl.zeros([BLOCK_D], dtype=tl.float32)
    for k in range(0, time):
        t = time - 1 - k
        gs = gst_ptr + pid_b * stride_gb + t * stride_gt
        mu_c += load_acc(gs + SLOT_C * stride_gs + offs_d * stride_gd, mask, 0.0)
        mu_n += load_acc(gs + SLOT_N * stride_gs + offs_d * stride_gd, mask, 0.0)
        mu_m += load_acc(gs + SLOT_M * stride_gs + offs_d * stride_gd, mask, 0.0)
        mu_h += load_acc(gs + SLOT_H * stride_gs + offs_d * stride_gd, mask, 0.0)
        if t == 0:
            c = load_acc(h0_ptr + pid_b * stride_h0b + SLOT_C * stride_h0s + offs_d * stride_h0d, mask, 0.0)
            n = load_acc(h0_ptr + pid_b * stride_h0b + SLOT_N * stride_h0s + offs_d * stride_h0d, mask, 0.0)
            m = load_acc(h0_ptr + pid_b * stride_h0b + SLOT_M * stride_h0s + offs_d * stride_h0d, mask, 0.0)
            h = load_acc(h0_ptr + pid_b * stride_h0b + SLOT_H * stride_h0s + offs_d * stride_h0d, mask, 0.0)
        else:
            sp = states_ptr + pid_b * stride_sb + (t - 1) * stride_st
            c = load_acc(sp + SLOT_C * stride_ss + offs_d * stride_sd, mask, 0.0)
            n = load_acc(sp + SLOT_N * stride_ss + offs_d * stride_sd, mask, 0.0)
            m = load_acc(sp + SLOT_M * stride_ss + offs_d * stride_sd, mask, 0.0)
            h = load_acc(sp + SLOT_H * stride_ss + offs_d * stride_sd, mask, 0.0)
        base = wx_ptr + pid_b * stride_wb + t * stride_wt
        z_i = r_i * h + load_acc(base + offs_d * stride_wd, mask, 0.0)
        z_f = r_f * h + load_acc(base + (offs_d + d_h) * stride_wd, mask, 0.0)
        z_z = r_z * h + load_acc(base + (offs_d + 2 * d_h) * stride_wd, mask, 0.0)
        z_o = r_o * h + load_acc(base + (offs_d + 3 * d_h) * stride_wd, mask, 0.0)
        log_f = _logsigmoid(z_f)
        left = log_f + m
        first = n == 0.0
        m_stab = tl.where(left > z_i, left, z_i)
        m_new = tl.where(first, z_i, m_stab)
        gt = (left > z_i).to(tl.float32)
        eq = (left == z_i).to(tl.float32)
        alpha = tl.where(first, 0.0, gt + 0.5 * eq)
        i_t = tl.exp(z_i - m_new)
        f_t = tl.exp(left - m_new)
        z = _tanh(z_z)
        s_n = f_t * n + i_t
        n_new = tl.maximum(s_n, 1.0)
        n_scale = (s_n >= 1.0).to(tl.float32)
        c_new = f_t * c + i_t * z
        o = tl.sigmoid(z_o)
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
        beta = 1.0 - alpha
        d_left = d_f * f_t + d_mnew * alpha
        d_zi = d_i * i_t + d_mnew * beta
        dleft_dzf = tl.sigmoid(-z_f)
        d_zf = d_left * dleft_dzf
        gwb = gwx_ptr + pid_b * stride_gwb + t * stride_gwt
        store_acc(gwb + offs_d * stride_gwd, d_zi, mask)
        store_acc(gwb + (offs_d + d_h) * stride_gwd, d_zf, mask)
        store_acc(gwb + (offs_d + 2 * d_h) * stride_gwd, d_zz, mask)
        store_acc(gwb + (offs_d + 3 * d_h) * stride_gwd, d_zo, mask)
        acc_ri += d_zi * h
        acc_rf += d_zf * h
        acc_rz += d_zz * h
        acc_ro += d_zo * h
        mu_c = d_cnew * f_t
        mu_n = d_s * f_t
        mu_m = d_left
        mu_h = d_zi * r_i + d_zf * r_f + d_zz * r_z + d_zo * r_o
    store_acc(gh0_ptr + pid_b * stride_h0gb + SLOT_C * stride_h0gs + offs_d * stride_h0gd, mu_c, mask)
    store_acc(gh0_ptr + pid_b * stride_h0gb + SLOT_N * stride_h0gs + offs_d * stride_h0gd, mu_n, mask)
    store_acc(gh0_ptr + pid_b * stride_h0gb + SLOT_M * stride_h0gs + offs_d * stride_h0gd, mu_m, mask)
    store_acc(gh0_ptr + pid_b * stride_h0gb + SLOT_H * stride_h0gs + offs_d * stride_h0gd, mu_h, mask)
    store_acc(gr_ptr + pid_b * stride_grb + 0 * stride_grs + offs_d * stride_grd, acc_ri, mask)
    store_acc(gr_ptr + pid_b * stride_grb + 1 * stride_grs + offs_d * stride_grd, acc_rf, mask)
    store_acc(gr_ptr + pid_b * stride_grb + 2 * stride_grs + offs_d * stride_grd, acc_rz, mask)
    store_acc(gr_ptr + pid_b * stride_grb + 3 * stride_grs + offs_d * stride_grd, acc_ro, mask)


def _sigmoid_seq_fwd(wx: Tensor, r: Tensor, h0: Tensor, cap: float | None) -> Tensor:
    batch, time, four_d = wx.shape
    d_h = four_d // 4
    out = wx.new_empty(batch, time, SLSTM_SLOTS, d_h)
    has_cap = cap is not None
    cap_v = float(cap) if has_cap else 0.0
    _sigmoid_seq_fwd_kernel[(batch, (d_h + _BLOCK_D - 1) // _BLOCK_D)](
        wx,
        r,
        h0,
        out,
        time,
        d_h,
        cap_v,
        *wx.stride(),
        *r.stride(),
        *h0.stride(),
        *out.stride(),
        SLOT_C=SLSTM_CELL,
        SLOT_N=SLSTM_NORMALIZER,
        SLOT_M=SLSTM_STABILIZER,
        SLOT_H=SLSTM_HIDDEN,
        BLOCK_D=_BLOCK_D,
        HAS_CAP=has_cap,
    )
    return out


def _sigmoid_seq_bwd(
    wx: Tensor,
    r: Tensor,
    h0: Tensor,
    states: Tensor,
    g_states: Tensor,
    cap: float | None,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, time, four_d = wx.shape
    d_h = four_d // 4
    wx = wx.contiguous()
    r = r.contiguous()
    h0 = h0.contiguous()
    states = states.contiguous()
    g_states = g_states.contiguous()
    g_wx = torch.empty_like(wx)
    g_r_b = wx.new_empty(batch, 4, d_h)
    g_h0 = torch.empty_like(h0)
    has_cap = cap is not None
    cap_v = float(cap) if has_cap else 0.0
    _sigmoid_seq_bwd_kernel[(batch, (d_h + _BLOCK_D - 1) // _BLOCK_D)](
        wx,
        r,
        h0,
        states,
        g_states,
        g_wx,
        g_r_b,
        g_h0,
        time,
        d_h,
        cap_v,
        *wx.stride(),
        *r.stride(),
        *h0.stride(),
        *states.stride(),
        *g_states.stride(),
        *g_wx.stride(),
        *g_r_b.stride(),
        *g_h0.stride(),
        SLOT_C=SLSTM_CELL,
        SLOT_N=SLSTM_NORMALIZER,
        SLOT_M=SLSTM_STABILIZER,
        SLOT_H=SLSTM_HIDDEN,
        BLOCK_D=_BLOCK_D,
        HAS_CAP=has_cap,
    )
    g_r = g_r_b.sum(dim=0)
    if has_cap:
        g_r = g_r * (r.abs() <= cap).to(g_r.dtype)
    return g_wx, g_r, g_h0


def sigmoid_step_vjp(
    state_prev: Tensor,
    wx_t: Tensor,
    r: Tensor,
    mu: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """One-step VJP. ``wx_t`` is ``(B, 4 d)``, ``r`` is ``(4, d)``, slots ``(B, 4, d)``."""
    dt = wx_t.dtype
    sp = state_prev.float()
    wx_t = wx_t.float()
    r = r.float()
    mu = mu.float()
    c = sp[..., SLSTM_CELL, :]
    n = sp[..., SLSTM_NORMALIZER, :]
    m = sp[..., SLSTM_STABILIZER, :]
    h = sp[..., SLSTM_HIDDEN, :]
    mu_c = mu[..., SLSTM_CELL, :]
    mu_n = mu[..., SLSTM_NORMALIZER, :]
    mu_m = mu[..., SLSTM_STABILIZER, :]
    mu_h = mu[..., SLSTM_HIDDEN, :]
    wx_i, wx_f, wx_z, wx_o = wx_t.chunk(4, dim=-1)
    r_i, r_f, r_z, r_o = r.unbind(0)
    z_i = wx_i + r_i * h
    z_f = wx_f + r_f * h
    z_z = wx_z + r_z * h
    z_o = wx_o + r_o * h
    log_f = F.logsigmoid(z_f)
    left = log_f + m
    first = n == 0
    m_stab = torch.maximum(left, z_i)
    m_new = torch.where(first, z_i, m_stab)
    alpha = torch.where(first, torch.zeros_like(z_i), (left > z_i).to(z_i.dtype) + 0.5 * (left == z_i).to(z_i.dtype))
    i_t = torch.exp(z_i - m_new)
    f_t = torch.exp(left - m_new)
    z = torch.tanh(z_z)
    s_n = f_t * n + i_t
    n_new = s_n.clamp_min(1.0)
    n_scale = (s_n >= 1).to(s_n.dtype)
    c_new = f_t * c + i_t * z
    o = torch.sigmoid(z_o)
    denom = n_new
    d_o = mu_h * (c_new / denom)
    d_cnew = mu_c + mu_h * (o / denom)
    d_nnew = mu_n + mu_h * (-o * c_new / denom.square())
    d_s = d_nnew * n_scale
    d_f = d_cnew * c + d_s * n
    d_i = d_cnew * z + d_s
    d_z = d_cnew * i_t
    d_zo = d_o * o * (1.0 - o)
    d_zz = d_z * (1.0 - z.square())
    d_mnew = mu_m - d_i * i_t - d_f * f_t
    beta = 1.0 - alpha
    d_left = d_f * f_t + d_mnew * alpha
    d_zi = d_i * i_t + d_mnew * beta
    dleft_dzf = torch.sigmoid(-z_f)
    d_zf = d_left * dleft_dzf
    d_m = d_left
    g_wx = torch.cat((d_zi, d_zf, d_zz, d_zo), dim=-1)
    g_h = d_zi * r_i + d_zf * r_f + d_zz * r_z + d_zo * r_o
    g_c = d_cnew * f_t
    g_n = d_s * f_t
    g_sp = torch.stack((g_c, g_n, d_m, g_h), dim=-2)
    g_r = torch.stack(
        (
            (d_zi * h).sum(dim=0),
            (d_zf * h).sum(dim=0),
            (d_zz * h).sum(dim=0),
            (d_zo * h).sum(dim=0),
        ),
        dim=0,
    )
    return g_wx.to(dt), g_r.to(dt), g_sp.to(dt)


class _SigmoidSeqFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, wx: Tensor, r: Tensor, h0: Tensor, cap: float) -> Tensor:
        cap_opt = None if cap < 0.0 else cap
        states = _sigmoid_seq_fwd(wx.contiguous(), r.contiguous(), h0.contiguous(), cap_opt)
        ctx.save_for_backward(wx, r, h0, states)
        ctx.cap = cap_opt
        return states

    @staticmethod
    def backward(ctx, g_states: Tensor):
        wx, r, h0, states = ctx.saved_tensors
        g_wx, g_r, g_h0 = _sigmoid_seq_bwd(wx, r, h0, states, g_states, ctx.cap)
        return g_wx, g_r, g_h0, None


def sigmoid_seq_apply(cell: nn.Module, x: Tensor, h0: Tensor | None) -> Tensor:
    """``(B, T, d_in) → (B, T, 4, d_h)`` sequential FlashRNN-gate diag sLSTM."""
    wx = cell.W_x(x)
    r = cell.R
    if r is None:
        raise TypeError("sigmoid_seq_apply needs mix='diag'")
    batch = int(x.shape[0])
    if h0 is None:
        h0 = x.new_zeros(batch, SLSTM_SLOTS, cell.d_h)
    cap = cell.max_recurrent_norm
    cap_v = -1.0 if cap is None else float(cap)
    validate_cuda_tensors(wx, r, h0, name="sigmoid_seq")
    if log.isEnabledFor(logging.DEBUG) and not torch.compiler.is_compiling():
        log.debug(
            "slstm_sigmoid_seq_triton",
            extra={"batch": batch, "seq_len": int(x.shape[1]), "d_h": int(cell.d_h)},
        )
    return _SigmoidSeqFn.apply(wx, r, h0, cap_v)
