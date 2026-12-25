"""Picard for ``ParaSLSTM(recurrence='sigmoid', mix='diag')``.

The global path is a parallel max-plus scan for ``m`` and a floored
``(f, i, 1, i tanh z)`` scan for ``(n, c)``. ``logsigmoid`` and ``R h``
stay inside those tile kernels. ``serial_ref=True`` keeps the serial kernel.

Same tile and global schedule as ``picard_slstm.py``. The step is the
flashrnn 1.0.6 map: ``logsigmoid`` forget, ``m = z_i`` when ``n = 0``,
uncapped ``exp(· - m)`` gates, ``n ≥ 1``, readout ``o c / n``.

The exp-gate kernels stay in ``picard_slstm.py`` and remain the
``recurrence='exp'`` path. ``R`` is ``cell.clipped_r()`` (cap already applied).
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
from torch import Tensor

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

_PICARD_TILE = 128
_PICARD_TILE_D = 32
_SERIAL_BLOCK_D = 32


@triton.jit
def _logsigmoid(x):
    return -_softplus(-x)


@triton.jit
def _sigmoid_picard_step(z_i, z_f, z_z, z_o, c, n, m):
    """One FlashRNN transition. ``n_new ≥ 1``, so the readout denominator is live."""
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
    return c_new, n_new, m_new, h_new


@triton.jit
def _sigmoid_picard_tiles_kernel(
    wx_ptr,
    r_ptr,
    h0_ptr,
    h_prev_ptr,
    h_curr_ptr,
    out_ptr,
    time,
    d_h,
    n_picard,
    tile,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rd,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_hpb,
    stride_hpt,
    stride_hpd,
    stride_hcb,
    stride_hct,
    stride_hcd,
    stride_ob,
    stride_ot,
    stride_os,
    stride_od,
    SLOT_C: tl.constexpr,
    SLOT_N: tl.constexpr,
    SLOT_M: tl.constexpr,
    SLOT_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One launch: every tile runs ``1 + n_picard`` FlashRNN passes. Carry in regs."""
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = offs_d < d_h
    r_i = load_acc(r_ptr + 0 * stride_rd + offs_d, dmask, 0.0)
    r_f = load_acc(r_ptr + 1 * stride_rd + offs_d, dmask, 0.0)
    r_z = load_acc(r_ptr + 2 * stride_rd + offs_d, dmask, 0.0)
    r_o = load_acc(r_ptr + 3 * stride_rd + offs_d, dmask, 0.0)
    c = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_C * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    n = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_N * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    m = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_M * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    h_carry = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_H * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    n_passes = n_picard + 1
    for t0 in range(0, time, tile):
        rem = time - t0
        tile_len = tl.minimum(tile, rem)
        c_b = c
        n_b = n
        m_b = m
        h_b = h_carry
        c = c_b
        n = n_b
        m = m_b
        h = h_carry
        for ti in range(0, tile_len):
            t = t0 + ti
            base = wx_ptr + pid_b * stride_wb + t * stride_wt
            z_i = load_acc(base + offs_d * stride_wd, dmask, 0.0)
            z_f = load_acc(base + (offs_d + d_h) * stride_wd, dmask, 0.0)
            z_z = load_acc(base + (offs_d + 2 * d_h) * stride_wd, dmask, 0.0)
            z_o = load_acc(base + (offs_d + 3 * d_h) * stride_wd, dmask, 0.0)
            c, n, m, h = _sigmoid_picard_step(z_i, z_f, z_z, z_o, c, n, m)
            store_acc(
                h_prev_ptr + pid_b * stride_hpb + ti * stride_hpt + offs_d * stride_hpd,
                h,
                dmask,
            )
            if n_passes == 1:
                base_o = out_ptr + pid_b * stride_ob + t * stride_ot + offs_d * stride_od
                store_acc(base_o + SLOT_C * stride_os, c, dmask)
                store_acc(base_o + SLOT_N * stride_os, n, dmask)
                store_acc(base_o + SLOT_M * stride_os, m, dmask)
                store_acc(base_o + SLOT_H * stride_os, h, dmask)
        for p in range(1, n_passes):
            c = c_b
            n = n_b
            m = m_b
            last = p == n_picard
            src_is_prev = (p & 1) == 1
            for ti in range(0, tile_len):
                t = t0 + ti
                if ti == 0:
                    h_prev = h_b
                elif src_is_prev:
                    h_prev = load_acc(
                        h_prev_ptr
                        + pid_b * stride_hpb
                        + (ti - 1) * stride_hpt
                        + offs_d * stride_hpd,
                        dmask,
                        0.0,
                    )
                else:
                    h_prev = load_acc(
                        h_curr_ptr
                        + pid_b * stride_hcb
                        + (ti - 1) * stride_hct
                        + offs_d * stride_hcd,
                        dmask,
                        0.0,
                    )
                base = wx_ptr + pid_b * stride_wb + t * stride_wt
                z_i = load_acc(base + offs_d * stride_wd, dmask, 0.0) + r_i * h_prev
                z_f = load_acc(base + (offs_d + d_h) * stride_wd, dmask, 0.0) + r_f * h_prev
                z_z = load_acc(base + (offs_d + 2 * d_h) * stride_wd, dmask, 0.0) + r_z * h_prev
                z_o = load_acc(base + (offs_d + 3 * d_h) * stride_wd, dmask, 0.0) + r_o * h_prev
                c, n, m, h = _sigmoid_picard_step(z_i, z_f, z_z, z_o, c, n, m)
                if src_is_prev:
                    store_acc(
                        h_curr_ptr
                        + pid_b * stride_hcb
                        + ti * stride_hct
                        + offs_d * stride_hcd,
                        h,
                        dmask,
                    )
                else:
                    store_acc(
                        h_prev_ptr
                        + pid_b * stride_hpb
                        + ti * stride_hpt
                        + offs_d * stride_hpd,
                        h,
                        dmask,
                    )
                if last:
                    base_o = out_ptr + pid_b * stride_ob + t * stride_ot + offs_d * stride_od
                    store_acc(base_o + SLOT_C * stride_os, c, dmask)
                    store_acc(base_o + SLOT_N * stride_os, n, dmask)
                    store_acc(base_o + SLOT_M * stride_os, m, dmask)
                    store_acc(base_o + SLOT_H * stride_os, h, dmask)
        h_carry = h


@triton.jit
def _sigmoid_picard_serial_kernel(
    pre_ptr,
    h0_ptr,
    out_ptr,
    h_prev_ptr,
    r_ptr,
    time,
    d_h,
    stride_pb,
    stride_pt,
    stride_pd,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_ob,
    stride_ot,
    stride_os,
    stride_od,
    stride_hpb,
    stride_hpt,
    stride_hpd,
    stride_rd,
    SLOT_C: tl.constexpr,
    SLOT_N: tl.constexpr,
    SLOT_M: tl.constexpr,
    SLOT_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_RH: tl.constexpr,
):
    """Full-T FlashRNN scan. ``USE_RH`` adds ``R ⊙ h_prev`` onto raw ``wx``."""
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = offs_d < d_h
    m = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_M * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    n = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_N * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    c = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_C * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    if USE_RH:
        r_i = load_acc(r_ptr + 0 * stride_rd + offs_d, dmask, 0.0)
        r_f = load_acc(r_ptr + 1 * stride_rd + offs_d, dmask, 0.0)
        r_z = load_acc(r_ptr + 2 * stride_rd + offs_d, dmask, 0.0)
        r_o = load_acc(r_ptr + 3 * stride_rd + offs_d, dmask, 0.0)
    for t in range(0, time):
        base = pre_ptr + pid_b * stride_pb + t * stride_pt
        z_i = load_acc(base + offs_d * stride_pd, dmask, 0.0)
        z_f = load_acc(base + (offs_d + d_h) * stride_pd, dmask, 0.0)
        z_z = load_acc(base + (offs_d + 2 * d_h) * stride_pd, dmask, 0.0)
        z_o = load_acc(base + (offs_d + 3 * d_h) * stride_pd, dmask, 0.0)
        if USE_RH:
            hp = load_acc(
                h_prev_ptr + pid_b * stride_hpb + t * stride_hpt + offs_d * stride_hpd,
                dmask,
                0.0,
            )
            z_i = z_i + r_i * hp
            z_f = z_f + r_f * hp
            z_z = z_z + r_z * hp
            z_o = z_o + r_o * hp
        c, n, m, h = _sigmoid_picard_step(z_i, z_f, z_z, z_o, c, n, m)
        base_o = out_ptr + pid_b * stride_ob + t * stride_ot + offs_d * stride_od
        store_acc(base_o + SLOT_C * stride_os, c, dmask)
        store_acc(base_o + SLOT_N * stride_os, n, dmask)
        store_acc(base_o + SLOT_M * stride_os, m, dmask)
        store_acc(base_o + SLOT_H * stride_os, h, dmask)


def _prepare_h0(wx: Tensor, h0: Tensor | None, batch: int, d_h: int) -> Tensor:
    if h0 is None:
        return wx.new_zeros(batch, SLSTM_SLOTS, d_h)
    h0_buf = h0.contiguous()
    if h0_buf.shape != (batch, SLSTM_SLOTS, d_h):
        raise ValueError(f"h0 shape {tuple(h0_buf.shape)} != {(batch, SLSTM_SLOTS, d_h)}")
    if h0_buf.dtype != wx.dtype:
        h0_buf = h0_buf.to(dtype=wx.dtype)
    return h0_buf


def _prepare_out(wx: Tensor, out: Tensor | None, batch: int, time: int, d_h: int) -> Tensor:
    if out is None:
        return wx.new_empty(batch, time, SLSTM_SLOTS, d_h)
    if out.shape != (batch, time, SLSTM_SLOTS, d_h):
        raise ValueError(f"out shape {tuple(out.shape)} != {(batch, time, SLSTM_SLOTS, d_h)}")
    if out.dtype != wx.dtype:
        raise ValueError(f"out dtype {out.dtype} != wx dtype {wx.dtype}")
    return out


def picard_diag_sigmoid_windowed_triton(
    wx: Tensor,
    r: Tensor,
    *,
    n_picard: int,
    h0: Tensor | None = None,
    chunk_len: int = _PICARD_TILE,
    out: Tensor | None = None,
) -> Tensor:
    """Windowed FlashRNN Picard: one launch, ``1 + n_picard`` passes per tile."""
    wx = wx.contiguous()
    batch, time, four_d = wx.shape
    if four_d % 4 != 0:
        raise ValueError(f"wx last dim {four_d} is not 4 * d_h")
    d_h = four_d // 4
    if n_picard < 0:
        raise ValueError(f"n_picard must be >= 0, got {n_picard!r}")
    if chunk_len < 1:
        raise ValueError(f"chunk_len must be >= 1, got {chunk_len!r}")
    r = r.contiguous()
    if r.shape != (SLSTM_SLOTS, d_h):
        raise ValueError(f"r shape {tuple(r.shape)} != {(SLSTM_SLOTS, d_h)}")
    h0_buf = _prepare_h0(wx, h0, batch, d_h)
    validate_cuda_tensors(wx, r, h0_buf, name="picard_diag_sigmoid_windowed_triton")
    out = _prepare_out(wx, out, batch, time, d_h)
    tile = min(int(chunk_len), time)
    h_prev = wx.new_empty(batch, tile, d_h)
    h_curr = wx.new_empty(batch, tile, d_h)
    n_dtiles = triton.cdiv(d_h, _PICARD_TILE_D)
    _sigmoid_picard_tiles_kernel[(batch, n_dtiles)](
        wx,
        r,
        h0_buf,
        h_prev,
        h_curr,
        out,
        time,
        d_h,
        int(n_picard),
        tile,
        *wx.stride(),
        r.stride(0),
        *h0_buf.stride(),
        *h_prev.stride(),
        *h_curr.stride(),
        *out.stride(),
        SLOT_C=SLSTM_CELL,
        SLOT_N=SLSTM_NORMALIZER,
        SLOT_M=SLSTM_STABILIZER,
        SLOT_H=SLSTM_HIDDEN,
        BLOCK_D=_PICARD_TILE_D,
    )
    if not torch.compiler.is_compiling() and log.isEnabledFor(logging.DEBUG):
        log.debug(
            "picard_diag_sigmoid_windowed",
            extra={
                "seq_len": time,
                "batch": batch,
                "d_h": d_h,
                "n_picard": int(n_picard),
                "chunk_len": tile,
            },
        )
    return out


def _sigmoid_serial_launch(
    wx: Tensor,
    h0: Tensor,
    out: Tensor,
    *,
    r: Tensor | None,
    h_prev: Tensor | None,
) -> None:
    batch, time, four_d = wx.shape
    d_h = four_d // 4
    use_rh = r is not None
    if use_rh:
        if h_prev is None:
            raise ValueError("sigmoid serial Picard: h_prev is required with r")
        validate_cuda_tensors(wx, h0, r, h_prev, name="picard_diag_sigmoid_serial")
        rh_hpb, rh_hpt, rh_hpd = h_prev.stride()
        rh_rd = r.stride(0)
        r_arg: Tensor = r
        hp_arg: Tensor = h_prev
    else:
        validate_cuda_tensors(wx, h0, name="picard_diag_sigmoid_serial")
        r_arg = wx
        hp_arg = wx
        rh_hpb = rh_hpt = rh_hpd = rh_rd = 0
    n_dtiles = triton.cdiv(d_h, _SERIAL_BLOCK_D)
    _sigmoid_picard_serial_kernel[(batch, n_dtiles)](
        wx,
        h0,
        out,
        hp_arg,
        r_arg,
        time,
        d_h,
        *wx.stride(),
        *h0.stride(),
        *out.stride(),
        rh_hpb,
        rh_hpt,
        rh_hpd,
        rh_rd,
        SLOT_C=SLSTM_CELL,
        SLOT_N=SLSTM_NORMALIZER,
        SLOT_M=SLSTM_STABILIZER,
        SLOT_H=SLSTM_HIDDEN,
        BLOCK_D=_SERIAL_BLOCK_D,
        USE_RH=use_rh,
    )


_SIGMOID_BT = 128
_SIGMOID_BD = 16
_SIGMOID_PAD = 128
_SIGMOID_NEG = -1.0e30


@triton.jit
def _compose_floor(a_l, b_l, d_l, c_l, a_r, b_r, d_r, c_r):
    """``n ↦ max(a n + b, d)`` and ``c ↦ a c + c_res``. Left is earlier."""
    a = a_r * a_l
    b = a_r * b_l + b_r
    d = tl.maximum(a_r * d_l + b_r, d_r)
    c = a_r * c_l + c_r
    return a, b, d, c


@triton.jit
def _compose_maxplus(a_l, b_l, a_r, b_r):
    """``m ↦ max(a + m, b)``. Left is earlier."""
    return a_r + a_l, tl.maximum(a_r + b_l, b_r)


@triton.jit
def _load_wx_gate(wx_ptr, pid_b, offs_t, offs_d, d_h, gate, mask, sb, st, sd):
    idx = offs_d + gate * d_h
    return load_acc(
        wx_ptr + pid_b * sb + offs_t[:, None] * st + idx[None, :] * sd,
        mask,
        0.0,
    )


@triton.jit
def _sigmoid_m_local_kernel(
    wx_ptr,
    r_ptr,
    h_prev_ptr,
    h0_ptr,
    a_ptr,
    b_ptr,
    agg_a_ptr,
    agg_b_ptr,
    time,
    d_h,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rd,
    stride_hpb,
    stride_hpt,
    stride_hpd,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_ab,
    stride_at,
    stride_ad,
    stride_aab,
    stride_aac,
    stride_aad,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEG: tl.constexpr,
    SLOT_N: tl.constexpr,
    USE_RH: tl.constexpr,
):
    """Max-plus tile scan. ``a = logsigmoid(z_f)``; ``n_0 = 0`` forces ``m = z_i``."""
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_d = tl.program_id(2)
    t0 = pid_c * BLOCK_T
    offs_t = t0 + tl.arange(0, BLOCK_T)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_t[:, None] < time) & (offs_d[None, :] < d_h)
    dmask = offs_d < d_h
    z_i = _load_wx_gate(
        wx_ptr, pid_b, offs_t, offs_d, d_h, 0, mask, stride_wb, stride_wt, stride_wd
    )
    z_f = _load_wx_gate(
        wx_ptr, pid_b, offs_t, offs_d, d_h, 1, mask, stride_wb, stride_wt, stride_wd
    )
    if USE_RH:
        hp = load_acc(
            h_prev_ptr
            + pid_b * stride_hpb
            + offs_t[:, None] * stride_hpt
            + offs_d[None, :] * stride_hpd,
            mask,
            0.0,
        )
        r_i = load_acc(r_ptr + 0 * stride_rg + offs_d * stride_rd, dmask, 0.0)
        r_f = load_acc(r_ptr + 1 * stride_rg + offs_d * stride_rd, dmask, 0.0)
        z_i = z_i + r_i[None, :] * hp
        z_f = z_f + r_f[None, :] * hp
    log_f = -_softplus(-z_f)
    n0 = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_N * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    origin = (pid_c == 0) & (offs_t[:, None] == 0)
    a = tl.where(origin & (n0[None, :] == 0.0), NEG, log_f)
    a = tl.where(mask, a, 0.0)
    b = tl.where(mask, z_i, NEG)
    a_s, b_s = tl.associative_scan((a, b), 0, _compose_maxplus)
    store_acc(
        a_ptr + pid_b * stride_ab + offs_t[:, None] * stride_at + offs_d[None, :] * stride_ad,
        a_s,
        mask,
    )
    store_acc(
        b_ptr + pid_b * stride_ab + offs_t[:, None] * stride_at + offs_d[None, :] * stride_ad,
        b_s,
        mask,
    )
    last = (tl.arange(0, BLOCK_T) == (BLOCK_T - 1))[:, None]
    agg_base = pid_b * stride_aab + pid_c * stride_aac + offs_d * stride_aad
    store_acc(agg_a_ptr + agg_base, tl.sum(tl.where(last, a_s, 0.0), axis=0), dmask)
    store_acc(agg_b_ptr + agg_base, tl.sum(tl.where(last, b_s, 0.0), axis=0), dmask)


@triton.jit
def _sigmoid_floor_local_kernel(
    wx_ptr,
    r_ptr,
    h_prev_ptr,
    m_ptr,
    h0_ptr,
    a_ptr,
    b_ptr,
    d_ptr,
    c_ptr,
    agg_a_ptr,
    agg_b_ptr,
    agg_d_ptr,
    agg_c_ptr,
    time,
    d_h,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rd,
    stride_hpb,
    stride_hpt,
    stride_hpd,
    stride_mb,
    stride_mt,
    stride_md,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_agb,
    stride_agc,
    stride_agd,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEG: tl.constexpr,
    SLOT_M: tl.constexpr,
    USE_RH: tl.constexpr,
):
    """Inclusive floor monoid from the tile start. Padding lanes are the identity."""
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_d = tl.program_id(2)
    t0 = pid_c * BLOCK_T
    offs_t = t0 + tl.arange(0, BLOCK_T)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_t[:, None] < time) & (offs_d[None, :] < d_h)
    dmask = offs_d < d_h
    z_i = _load_wx_gate(
        wx_ptr, pid_b, offs_t, offs_d, d_h, 0, mask, stride_wb, stride_wt, stride_wd
    )
    z_f = _load_wx_gate(
        wx_ptr, pid_b, offs_t, offs_d, d_h, 1, mask, stride_wb, stride_wt, stride_wd
    )
    z_z = _load_wx_gate(
        wx_ptr, pid_b, offs_t, offs_d, d_h, 2, mask, stride_wb, stride_wt, stride_wd
    )
    if USE_RH:
        hp = load_acc(
            h_prev_ptr
            + pid_b * stride_hpb
            + offs_t[:, None] * stride_hpt
            + offs_d[None, :] * stride_hpd,
            mask,
            0.0,
        )
        r_i = load_acc(r_ptr + 0 * stride_rg + offs_d * stride_rd, dmask, 0.0)
        r_f = load_acc(r_ptr + 1 * stride_rg + offs_d * stride_rd, dmask, 0.0)
        r_z = load_acc(r_ptr + 2 * stride_rg + offs_d * stride_rd, dmask, 0.0)
        z_i = z_i + r_i[None, :] * hp
        z_f = z_f + r_f[None, :] * hp
        z_z = z_z + r_z[None, :] * hp
    log_f = -_softplus(-z_f)
    m = load_acc(
        m_ptr + pid_b * stride_mb + offs_t[:, None] * stride_mt + offs_d[None, :] * stride_md,
        mask,
        0.0,
    )
    offs_tm1 = offs_t - 1
    mask_prev = (offs_tm1[:, None] >= 0) & (offs_tm1[:, None] < time) & (offs_d[None, :] < d_h)
    m_prev = load_acc(
        m_ptr + pid_b * stride_mb + offs_tm1[:, None] * stride_mt + offs_d[None, :] * stride_md,
        mask_prev,
        0.0,
    )
    m0 = load_acc(
        h0_ptr + pid_b * stride_h0b + SLOT_M * stride_h0s + offs_d * stride_h0d,
        dmask,
        0.0,
    )
    m_prev = tl.where((offs_t == 0)[:, None], m0[None, :], m_prev)
    i_t = tl.exp(z_i - m)
    f_t = tl.exp(log_f + m_prev - m)
    z = _tanh(z_z)
    a = tl.where(mask, f_t, 1.0)
    b = tl.where(mask, i_t, 0.0)
    d = tl.where(mask, 1.0, NEG)
    c = tl.where(mask, i_t * z, 0.0)
    a_s, b_s, d_s, c_s = tl.associative_scan((a, b, d, c), 0, _compose_floor)
    base = pid_b * stride_mb + offs_t[:, None] * stride_mt + offs_d[None, :] * stride_md
    store_acc(a_ptr + base, a_s, mask)
    store_acc(b_ptr + base, b_s, mask)
    store_acc(d_ptr + base, d_s, mask)
    store_acc(c_ptr + base, c_s, mask)
    last = (tl.arange(0, BLOCK_T) == (BLOCK_T - 1))[:, None]
    agg_base = pid_b * stride_agb + pid_c * stride_agc + offs_d * stride_agd
    store_acc(agg_a_ptr + agg_base, tl.sum(tl.where(last, a_s, 0.0), axis=0), dmask)
    store_acc(agg_b_ptr + agg_base, tl.sum(tl.where(last, b_s, 0.0), axis=0), dmask)
    store_acc(agg_d_ptr + agg_base, tl.sum(tl.where(last, d_s, 0.0), axis=0), dmask)
    store_acc(agg_c_ptr + agg_base, tl.sum(tl.where(last, c_s, 0.0), axis=0), dmask)


@triton.jit
def _sigmoid_floor_chunk_kernel(
    agg_a_ptr,
    agg_b_ptr,
    agg_d_ptr,
    agg_c_ptr,
    n0_ptr,
    c0_ptr,
    end_n_ptr,
    end_c_ptr,
    n_chunks,
    d_h,
    stride_agb,
    stride_agc,
    stride_agd,
    stride_n0b,
    stride_n0d,
    stride_enb,
    stride_enc,
    stride_end,
    CHUNK_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEG: tl.constexpr,
):
    """Inclusive floor-monoid over chunks, applied to ``(n_0, c_0)``."""
    pid_b = tl.program_id(0)
    d0 = tl.program_id(1) * BLOCK_D
    offs_c = tl.arange(0, CHUNK_PAD)
    offs_d = d0 + tl.arange(0, BLOCK_D)
    mask = (offs_c[:, None] < n_chunks) & (offs_d[None, :] < d_h)
    dmask = offs_d < d_h
    base = pid_b * stride_agb + offs_c[:, None] * stride_agc + offs_d[None, :] * stride_agd
    a = load_acc(agg_a_ptr + base, mask, 1.0)
    b = load_acc(agg_b_ptr + base, mask, 0.0)
    d = load_acc(agg_d_ptr + base, mask, NEG)
    c = load_acc(agg_c_ptr + base, mask, 0.0)
    a_s, b_s, d_s, c_s = tl.associative_scan((a, b, d, c), 0, _compose_floor)
    n0 = load_acc(n0_ptr + pid_b * stride_n0b + offs_d * stride_n0d, dmask, 0.0)
    c0 = load_acc(c0_ptr + pid_b * stride_n0b + offs_d * stride_n0d, dmask, 0.0)
    end_n = tl.maximum(a_s * n0[None, :] + b_s, d_s)
    end_c = a_s * c0[None, :] + c_s
    out_base = pid_b * stride_enb + offs_c[:, None] * stride_enc + offs_d[None, :] * stride_end
    store_acc(end_n_ptr + out_base, end_n, mask)
    store_acc(end_c_ptr + out_base, end_c, mask)


@triton.jit
def _sigmoid_floor_apply_kernel(
    wx_ptr,
    r_ptr,
    h_prev_ptr,
    a_ptr,
    b_ptr,
    d_ptr,
    c_ptr,
    carry_n_ptr,
    carry_c_ptr,
    out_ptr,
    time,
    d_h,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rd,
    stride_hpb,
    stride_hpt,
    stride_hpd,
    stride_mb,
    stride_mt,
    stride_md,
    stride_cnb,
    stride_cnc,
    stride_cnd,
    stride_ob,
    stride_ot,
    stride_os,
    stride_od,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SLOT_C: tl.constexpr,
    SLOT_N: tl.constexpr,
    SLOT_H: tl.constexpr,
    USE_RH: tl.constexpr,
):
    """Apply the tile monoid to the carry from the previous chunk."""
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_d = tl.program_id(2)
    t0 = pid_c * BLOCK_T
    offs_t = t0 + tl.arange(0, BLOCK_T)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_t[:, None] < time) & (offs_d[None, :] < d_h)
    dmask = offs_d < d_h
    base = pid_b * stride_mb + offs_t[:, None] * stride_mt + offs_d[None, :] * stride_md
    a = load_acc(a_ptr + base, mask, 1.0)
    b = load_acc(b_ptr + base, mask, 0.0)
    d = load_acc(d_ptr + base, mask, 0.0)
    c = load_acc(c_ptr + base, mask, 0.0)
    cn = load_acc(
        carry_n_ptr + pid_b * stride_cnb + pid_c * stride_cnc + offs_d * stride_cnd,
        dmask,
        0.0,
    )
    cc = load_acc(
        carry_c_ptr + pid_b * stride_cnb + pid_c * stride_cnc + offs_d * stride_cnd,
        dmask,
        0.0,
    )
    n_new = tl.maximum(a * cn[None, :] + b, d)
    c_new = a * cc[None, :] + c
    z_o = _load_wx_gate(
        wx_ptr, pid_b, offs_t, offs_d, d_h, 3, mask, stride_wb, stride_wt, stride_wd
    )
    if USE_RH:
        hp = load_acc(
            h_prev_ptr
            + pid_b * stride_hpb
            + offs_t[:, None] * stride_hpt
            + offs_d[None, :] * stride_hpd,
            mask,
            0.0,
        )
        r_o = load_acc(r_ptr + 3 * stride_rg + offs_d * stride_rd, dmask, 0.0)
        z_o = z_o + r_o[None, :] * hp
    h = tl.sigmoid(z_o) * (c_new / n_new)
    base_o = (
        out_ptr
        + pid_b * stride_ob
        + offs_t[:, None] * stride_ot
        + offs_d[None, :] * stride_od
    )
    store_acc(base_o + SLOT_C * stride_os, c_new, mask)
    store_acc(base_o + SLOT_N * stride_os, n_new, mask)
    store_acc(base_o + SLOT_H * stride_os, h, mask)


def _hillis_floor(agg_a: Tensor, agg_b: Tensor, agg_d: Tensor, agg_c: Tensor):
    """Inclusive floor-monoid over chunks. ``log2(n_chunks)`` rounds."""
    a = agg_a.clone()
    b = agg_b.clone()
    d = agg_d.clone()
    c = agg_c.clone()
    n_chunks = a.shape[1]
    step = 1
    while step < n_chunks:
        a_l, b_l, d_l, c_l = a[:, :-step], b[:, :-step], d[:, :-step], c[:, :-step]
        a_r, b_r, d_r, c_r = a[:, step:], b[:, step:], d[:, step:], c[:, step:]
        a2 = a_r * a_l
        b2 = a_r * b_l + b_r
        d2 = torch.maximum(a_r * d_l + b_r, d_r)
        c2 = a_r * c_l + c_r
        a = a.clone()
        b = b.clone()
        d = d.clone()
        c = c.clone()
        a[:, step:] = a2
        b[:, step:] = b2
        d[:, step:] = d2
        c[:, step:] = c2
        step *= 2
    return a, b, d, c


def _exclusive_carry(
    end_n: Tensor, end_c: Tensor, n0: Tensor, c0: Tensor
) -> tuple[Tensor, Tensor]:
    """Chunk-end states → the carry that enters each chunk."""
    carry_n = end_n.new_empty(end_n.shape)
    carry_c = end_c.new_empty(end_c.shape)
    carry_n[:, 0] = n0
    carry_c[:, 0] = c0
    if end_n.shape[1] > 1:
        carry_n[:, 1:] = end_n[:, :-1]
        carry_c[:, 1:] = end_c[:, :-1]
    return carry_n, carry_c


def _sigmoid_parallel_one(
    wx: Tensor,
    h0: Tensor,
    out: Tensor,
    *,
    r: Tensor | None,
    h_prev: Tensor | None,
) -> None:
    """One pass: max-plus ``m``, then the floored ``(n, c)`` scan.

    ``logsigmoid`` and ``R h`` are applied in the tile kernels. The exp
    ``(n, c)`` scan is not run.
    """
    from pararnn.kernels.picard_slstm import (
        _CHUNK_PAD,
        _hillis_maxplus,
        _m_apply_kernel,
        _m_chunk_kernel,
    )

    batch, time, _four_d = wx.shape
    d_h = wx.shape[-1] // 4
    use_rh = r is not None
    if use_rh and h_prev is None:
        raise ValueError("sigmoid Picard Rh pass needs h_prev")
    r_ptr = r if use_rh else wx
    hp_ptr = h_prev if use_rh else wx
    r_strides = r.stride() if use_rh else (0, 0)
    hp_strides = h_prev.stride() if use_rh else (0, 0, 0)
    n_chunks = triton.cdiv(time, _SIGMOID_BT)
    n_dtiles = triton.cdiv(d_h, _SIGMOID_BD)
    grid = (batch, n_chunks, n_dtiles)
    grid_d = (batch, n_dtiles)

    a_loc = wx.new_empty(batch, time, d_h)
    b_loc = wx.new_empty(batch, time, d_h)
    agg_a = wx.new_empty(batch, n_chunks, d_h)
    agg_b = wx.new_empty(batch, n_chunks, d_h)
    m = wx.new_empty(batch, time, d_h)
    incl_m = wx.new_empty(batch, n_chunks, d_h)
    m0 = h0[:, SLSTM_STABILIZER, :].contiguous()
    _sigmoid_m_local_kernel[grid](
        wx,
        r_ptr,
        hp_ptr,
        h0,
        a_loc,
        b_loc,
        agg_a,
        agg_b,
        time,
        d_h,
        *wx.stride(),
        *r_strides,
        *hp_strides,
        *h0.stride(),
        *a_loc.stride(),
        *agg_a.stride(),
        BLOCK_T=_SIGMOID_BT,
        BLOCK_D=_SIGMOID_BD,
        NEG=_SIGMOID_NEG,
        SLOT_N=SLSTM_NORMALIZER,
        USE_RH=use_rh,
    )
    if n_chunks == 1:
        incl_m.zero_()
    elif n_chunks <= _CHUNK_PAD:
        _m_chunk_kernel[grid_d](
            agg_a,
            agg_b,
            m0,
            incl_m,
            n_chunks,
            d_h,
            *agg_a.stride(),
            *agg_b.stride(),
            m0.stride(0),
            m0.stride(1),
            *incl_m.stride(),
            CHUNK_PAD=_CHUNK_PAD,
            BLOCK_D=_SIGMOID_BD,
            NEG_INF=_SIGMOID_NEG,
        )
    else:
        incl_m.copy_(_hillis_maxplus(agg_a, agg_b, m0))
    _m_apply_kernel[grid](
        a_loc,
        b_loc,
        m0,
        incl_m,
        m,
        time,
        d_h,
        *a_loc.stride(),
        *b_loc.stride(),
        m0.stride(0),
        m0.stride(1),
        *incl_m.stride(),
        *m.stride(),
        BLOCK_T=_SIGMOID_BT,
        BLOCK_D=_SIGMOID_BD,
        NEG_INF=_SIGMOID_NEG,
    )
    out[:, :, SLSTM_STABILIZER, :] = m

    d_loc = wx.new_empty(batch, time, d_h)
    c_loc = wx.new_empty(batch, time, d_h)
    agg_d = wx.new_empty(batch, n_chunks, d_h)
    agg_c = wx.new_empty(batch, n_chunks, d_h)
    _sigmoid_floor_local_kernel[grid](
        wx,
        r_ptr,
        hp_ptr,
        m,
        h0,
        a_loc,
        b_loc,
        d_loc,
        c_loc,
        agg_a,
        agg_b,
        agg_d,
        agg_c,
        time,
        d_h,
        *wx.stride(),
        *r_strides,
        *hp_strides,
        *m.stride(),
        *h0.stride(),
        *agg_a.stride(),
        BLOCK_T=_SIGMOID_BT,
        BLOCK_D=_SIGMOID_BD,
        NEG=_SIGMOID_NEG,
        SLOT_M=SLSTM_STABILIZER,
        USE_RH=use_rh,
    )
    n0 = h0[:, SLSTM_NORMALIZER, :].contiguous()
    c0 = h0[:, SLSTM_CELL, :].contiguous()
    if n_chunks == 1:
        carry_n = n0.unsqueeze(1).contiguous()
        carry_c = c0.unsqueeze(1).contiguous()
    elif n_chunks <= _CHUNK_PAD:
        end_n = incl_m
        end_c = wx.new_empty(batch, n_chunks, d_h)
        _sigmoid_floor_chunk_kernel[grid_d](
            agg_a,
            agg_b,
            agg_d,
            agg_c,
            n0,
            c0,
            end_n,
            end_c,
            n_chunks,
            d_h,
            *agg_a.stride(),
            n0.stride(0),
            n0.stride(1),
            *end_n.stride(),
            CHUNK_PAD=_CHUNK_PAD,
            BLOCK_D=_SIGMOID_BD,
            NEG=_SIGMOID_NEG,
        )
        carry_n, carry_c = _exclusive_carry(end_n, end_c, n0, c0)
    else:
        incl_a, incl_b, incl_d, incl_c = _hillis_floor(agg_a, agg_b, agg_d, agg_c)
        end_n = torch.maximum(incl_a * n0.unsqueeze(1) + incl_b, incl_d)
        end_c = incl_a * c0.unsqueeze(1) + incl_c
        carry_n, carry_c = _exclusive_carry(end_n, end_c, n0, c0)
    _sigmoid_floor_apply_kernel[grid](
        wx,
        r_ptr,
        hp_ptr,
        a_loc,
        b_loc,
        d_loc,
        c_loc,
        carry_n,
        carry_c,
        out,
        time,
        d_h,
        *wx.stride(),
        *r_strides,
        *hp_strides,
        *a_loc.stride(),
        *carry_n.stride(),
        *out.stride(),
        BLOCK_T=_SIGMOID_BT,
        BLOCK_D=_SIGMOID_BD,
        SLOT_C=SLSTM_CELL,
        SLOT_N=SLSTM_NORMALIZER,
        SLOT_H=SLSTM_HIDDEN,
        USE_RH=use_rh,
    )


def picard_diag_sigmoid_global_triton(
    wx: Tensor,
    r: Tensor,
    *,
    n_picard: int,
    h0: Tensor | None = None,
    out: Tensor | None = None,
    serial_ref: bool = False,
) -> Tensor:
    """Global FlashRNN Picard. Default is the parallel max-plus + floored scan."""
    wx = wx.contiguous()
    batch, time, four_d = wx.shape
    if four_d % 4 != 0:
        raise ValueError(f"wx last dim {four_d} is not 4 * d_h")
    if serial_ref and time <= _PICARD_TILE:
        return picard_diag_sigmoid_windowed_triton(
            wx,
            r,
            n_picard=n_picard,
            h0=h0,
            chunk_len=time,
            out=out,
        )
    d_h = four_d // 4
    if n_picard < 0:
        raise ValueError(f"n_picard must be >= 0, got {n_picard!r}")
    r = r.contiguous()
    if r.shape != (SLSTM_SLOTS, d_h):
        raise ValueError(f"r shape {tuple(r.shape)} != {(SLSTM_SLOTS, d_h)}")
    h0_buf = _prepare_h0(wx, h0, batch, d_h)
    out = _prepare_out(wx, out, batch, time, d_h)
    if serial_ref:
        _sigmoid_serial_launch(wx, h0_buf, out, r=None, h_prev=None)
    else:
        _sigmoid_parallel_one(wx, h0_buf, out, r=None, h_prev=None)
    if n_picard == 0:
        return out
    h_prev = wx.new_empty(batch, time, d_h)
    for _ in range(int(n_picard)):
        h_prev[:, 0].copy_(h0_buf[:, SLSTM_HIDDEN])
        h_prev[:, 1:].copy_(out[:, :-1, SLSTM_HIDDEN, :])
        if serial_ref:
            _sigmoid_serial_launch(wx, h0_buf, out, r=r, h_prev=h_prev)
        else:
            _sigmoid_parallel_one(wx, h0_buf, out, r=r, h_prev=h_prev)
    if not torch.compiler.is_compiling() and log.isEnabledFor(logging.DEBUG):
        log.debug(
            "picard_diag_sigmoid_global",
            extra={
                "seq_len": time,
                "batch": batch,
                "d_h": d_h,
                "n_picard": int(n_picard),
                "path": "serial" if serial_ref else "parallel_floor",
            },
        )
    return out
