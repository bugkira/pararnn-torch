"""Eq. 2.6 reverse with register rematerialization of ``J``.

Three passes, no ``(B,T,4,4,d)`` Jacobian in HBM:

1. Local reduce: build ``J_{t+1}^T`` from ``S*`` / ``wx`` in registers, scan the
   tile, store only chunk aggregates.
2. Inclusive scan of aggregates (same leaf as ``scan_block4``).
3. Re-read ``S*`` / ``wx``, rebuild the leaf, scan with the chunk carry, emit
   ``μ`` and the packed gate VJP in the same launch.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
from torch import Tensor

from pararnn.kernels._fused_common import _load_h0, _load_state
from pararnn.kernels._scan_common import _store_agg_j, incl_block_aggregates
from pararnn.kernels.newton_slstm import (
    _load_r_gate,
    _load_wx,
    _slstm_pred_j,
    _slstm_pred_j_sigmoid,
)
from pararnn.kernels.precision import load_acc, store_acc, validate_cuda_tensors
from pararnn.kernels.scan_slstm_block import _chunk_incl_kernel, _compose_block4
from pararnn.kernels.vjp_slstm import _logsigmoid, _tanh
from pararnn.layout import SLSTM_SLOTS

log = logging.getLogger(__name__)

_BLOCK_T = 32
_BLOCK_D = 16
_CHUNK_D = 8
_CHUNK_PAD = 64


@triton.jit
def _load_incoming(
    h_ptr,
    h0_ptr,
    pid_b,
    t,
    offs_d,
    slot,
    mask,
    dmask,
    sb,
    st,
    ss,
    sd,
    h0b,
    h0s,
    h0d,
    PREPENDED: tl.constexpr,
):
    """Incoming state at prepended index ``t``.

    ``PREPENDED``: ``h_ptr[:, t]`` is already ``h_0`` / ``S*_{t-1}``.
    Otherwise ``h_ptr`` is ``S*`` and ``t == 0`` reads ``h0``.
    """
    if PREPENDED:
        return _load_state(h_ptr, pid_b, t, offs_d, slot, mask, sb, st, ss, sd)
    prev = tl.maximum(t - 1, 0)
    mask_prev = (t[:, None] > 0) & mask
    loaded = _load_state(h_ptr, pid_b, prev, offs_d, slot, mask_prev, sb, st, ss, sd)
    h0v = _load_h0(h0_ptr, pid_b, offs_d, slot, dmask, h0b, h0s, h0d, h0_ptr, False)
    return tl.where((t[:, None] == 0) & mask, h0v[None, :], loaded)


@triton.jit
def _rev_leaf_jt(
    h_ptr,
    wx_ptr,
    r_ptr,
    part_ptr,
    pid_b,
    offs_scan,
    offs_d,
    time,
    d_h,
    eps,
    mask,
    dmask,
    stride_hb,
    stride_ht,
    stride_hs,
    stride_hd,
    h0_ptr,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rd,
    stride_pb,
    stride_pt,
    stride_ps,
    stride_pd,
    SIGMOID: tl.constexpr,
    PREPENDED: tl.constexpr,
):
    """Reverse-index leaf ``(J_{t+1}^T, g_t)``. Identity ``J`` at scan ``s = 0``."""
    offs_r = tl.maximum(time - 1 - offs_scan, 0)
    offs_j = tl.minimum(tl.maximum(time - offs_scan, 0), time - 1)
    mask_j = (offs_scan[:, None] > 0) & mask
    r0 = _load_state(
        part_ptr, pid_b, offs_r, offs_d, 0, mask, stride_pb, stride_pt, stride_ps, stride_pd
    )
    r1 = _load_state(
        part_ptr, pid_b, offs_r, offs_d, 1, mask, stride_pb, stride_pt, stride_ps, stride_pd
    )
    r2 = _load_state(
        part_ptr, pid_b, offs_r, offs_d, 2, mask, stride_pb, stride_pt, stride_ps, stride_pd
    )
    r3 = _load_state(
        part_ptr, pid_b, offs_r, offs_d, 3, mask, stride_pb, stride_pt, stride_ps, stride_pd
    )
    c_prev = _load_incoming(
        h_ptr, h0_ptr, pid_b, offs_j, offs_d, 0, mask_j, dmask,
        stride_hb, stride_ht, stride_hs, stride_hd, stride_h0b, stride_h0s, stride_h0d, PREPENDED,
    )
    n_prev = _load_incoming(
        h_ptr, h0_ptr, pid_b, offs_j, offs_d, 1, mask_j, dmask,
        stride_hb, stride_ht, stride_hs, stride_hd, stride_h0b, stride_h0s, stride_h0d, PREPENDED,
    )
    m_prev = _load_incoming(
        h_ptr, h0_ptr, pid_b, offs_j, offs_d, 2, mask_j, dmask,
        stride_hb, stride_ht, stride_hs, stride_hd, stride_h0b, stride_h0s, stride_h0d, PREPENDED,
    )
    h_prev = _load_incoming(
        h_ptr, h0_ptr, pid_b, offs_j, offs_d, 3, mask_j, dmask,
        stride_hb, stride_ht, stride_hs, stride_hd, stride_h0b, stride_h0s, stride_h0d, PREPENDED,
    )
    zi, zf, zz, zo = _load_wx(
        wx_ptr, pid_b, offs_j, offs_d, d_h, mask_j, stride_wb, stride_wt, stride_wd
    )
    r_i = _load_r_gate(r_ptr, 0, offs_d, dmask, stride_rg, stride_rd)
    r_f = _load_r_gate(r_ptr, 1, offs_d, dmask, stride_rg, stride_rd)
    r_z = _load_r_gate(r_ptr, 2, offs_d, dmask, stride_rg, stride_rd)
    r_o = _load_r_gate(r_ptr, 3, offs_d, dmask, stride_rg, stride_rd)
    (
        _,
        _,
        _,
        _,
        j00,
        j01,
        j02,
        j03,
        j10,
        j11,
        j12,
        j13,
        j20,
        j21,
        j22,
        j23,
        j30,
        j31,
        j32,
        j33,
    ) = (
        _slstm_pred_j_sigmoid(c_prev, n_prev, m_prev, h_prev, zi, zf, zz, zo, r_i, r_f, r_z, r_o, eps)
        if SIGMOID
        else _slstm_pred_j(c_prev, n_prev, m_prev, h_prev, zi, zf, zz, zo, r_i, r_f, r_z, r_o, eps)
    )
    # Store ``J^T``: destination ``(out, in)`` reads ``J[in, out]``.
    t00 = tl.where(mask_j, j00, 1.0)
    t01 = tl.where(mask_j, j10, 0.0)
    t02 = tl.where(mask_j, j20, 0.0)
    t03 = tl.where(mask_j, j30, 0.0)
    t10 = tl.where(mask_j, j01, 0.0)
    t11 = tl.where(mask_j, j11, 1.0)
    t12 = tl.where(mask_j, j21, 0.0)
    t13 = tl.where(mask_j, j31, 0.0)
    t20 = tl.where(mask_j, j02, 0.0)
    t21 = tl.where(mask_j, j12, 0.0)
    t22 = tl.where(mask_j, j22, 1.0)
    t23 = tl.where(mask_j, j32, 0.0)
    t30 = tl.where(mask_j, j03, 0.0)
    t31 = tl.where(mask_j, j13, 0.0)
    t32 = tl.where(mask_j, j23, 0.0)
    t33 = tl.where(mask_j, j33, 1.0)
    r0 = tl.where(mask, r0, 0.0)
    r1 = tl.where(mask, r1, 0.0)
    r2 = tl.where(mask, r2, 0.0)
    r3 = tl.where(mask, r3, 0.0)
    return (
        t00,
        t01,
        t02,
        t03,
        t10,
        t11,
        t12,
        t13,
        t20,
        t21,
        t22,
        t23,
        t30,
        t31,
        t32,
        t33,
        r0,
        r1,
        r2,
        r3,
        offs_r,
    )


@triton.jit
def _rev_reduce_kernel(
    h_ptr,
    wx_ptr,
    r_ptr,
    part_ptr,
    agg_j_ptr,
    agg_r_ptr,
    time,
    d_h,
    eps,
    stride_hb,
    stride_ht,
    stride_hs,
    stride_hd,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rd,
    stride_pb,
    stride_pt,
    stride_ps,
    stride_pd,
    stride_ajb,
    stride_ajc,
    stride_ajk,
    stride_ajd,
    stride_arb,
    stride_arc,
    stride_ars,
    stride_ard,
    hin_ptr,
    stride_hinb,
    stride_hins,
    stride_hind,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SIGMOID: tl.constexpr,
    PREPENDED: tl.constexpr,
):
    """Pass 1: tile reduce of rematerialized ``(J^T, g)``. Aggregates only."""
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_d = tl.program_id(2)
    t0 = pid_c * BLOCK_T
    offs_scan = t0 + tl.arange(0, BLOCK_T)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_scan[:, None] < time) & (offs_d[None, :] < d_h)
    dmask = offs_d < d_h
    (
        j00,
        j01,
        j02,
        j03,
        j10,
        j11,
        j12,
        j13,
        j20,
        j21,
        j22,
        j23,
        j30,
        j31,
        j32,
        j33,
        r0,
        r1,
        r2,
        r3,
        _offs_r,
    ) = _rev_leaf_jt(
        h_ptr,
        wx_ptr,
        r_ptr,
        part_ptr,
        pid_b,
        offs_scan,
        offs_d,
        time,
        d_h,
        eps,
        mask,
        dmask,
        stride_hb,
        stride_ht,
        stride_hs,
        stride_hd,
        hin_ptr,
        stride_hinb,
        stride_hins,
        stride_hind,
        stride_wb,
        stride_wt,
        stride_wd,
        stride_rg,
        stride_rd,
        stride_pb,
        stride_pt,
        stride_ps,
        stride_pd,
        SIGMOID,
        PREPENDED,
    )
    (
        s00,
        s01,
        s02,
        s03,
        s10,
        s11,
        s12,
        s13,
        s20,
        s21,
        s22,
        s23,
        s30,
        s31,
        s32,
        s33,
        u0,
        u1,
        u2,
        u3,
    ) = tl.associative_scan(
        (
            j00,
            j01,
            j02,
            j03,
            j10,
            j11,
            j12,
            j13,
            j20,
            j21,
            j22,
            j23,
            j30,
            j31,
            j32,
            j33,
            r0,
            r1,
            r2,
            r3,
        ),
        0,
        _compose_block4,
    )
    last = (tl.arange(0, BLOCK_T) == (BLOCK_T - 1))[:, None]
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s00, 0.0), 0), pid_b, pid_c, offs_d, 0, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s01, 0.0), 0), pid_b, pid_c, offs_d, 1, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s02, 0.0), 0), pid_b, pid_c, offs_d, 2, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s03, 0.0), 0), pid_b, pid_c, offs_d, 3, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s10, 0.0), 0), pid_b, pid_c, offs_d, 4, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s11, 0.0), 0), pid_b, pid_c, offs_d, 5, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s12, 0.0), 0), pid_b, pid_c, offs_d, 6, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s13, 0.0), 0), pid_b, pid_c, offs_d, 7, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s20, 0.0), 0), pid_b, pid_c, offs_d, 8, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s21, 0.0), 0), pid_b, pid_c, offs_d, 9, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s22, 0.0), 0), pid_b, pid_c, offs_d, 10, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s23, 0.0), 0), pid_b, pid_c, offs_d, 11, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s30, 0.0), 0), pid_b, pid_c, offs_d, 12, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s31, 0.0), 0), pid_b, pid_c, offs_d, 13, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s32, 0.0), 0), pid_b, pid_c, offs_d, 14, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    _store_agg_j(
        agg_j_ptr, tl.sum(tl.where(last, s33, 0.0), 0), pid_b, pid_c, offs_d, 15, dmask,
        stride_ajb, stride_ajc, stride_ajk, stride_ajd,
    )
    store_acc(
        agg_r_ptr + pid_b * stride_arb + pid_c * stride_arc + 0 * stride_ars + offs_d * stride_ard,
        tl.sum(tl.where(last, u0, 0.0), 0),
        dmask,
    )
    store_acc(
        agg_r_ptr + pid_b * stride_arb + pid_c * stride_arc + 1 * stride_ars + offs_d * stride_ard,
        tl.sum(tl.where(last, u1, 0.0), 0),
        dmask,
    )
    store_acc(
        agg_r_ptr + pid_b * stride_arb + pid_c * stride_arc + 2 * stride_ars + offs_d * stride_ard,
        tl.sum(tl.where(last, u2, 0.0), 0),
        dmask,
    )
    store_acc(
        agg_r_ptr + pid_b * stride_arb + pid_c * stride_arc + 3 * stride_ars + offs_d * stride_ard,
        tl.sum(tl.where(last, u3, 0.0), 0),
        dmask,
    )


@triton.jit
def _rev_apply_vjp_kernel(
    h_ptr,
    wx_ptr,
    r_ptr,
    part_ptr,
    incl_r_ptr,
    gwx_ptr,
    gri_ptr,
    grf_ptr,
    grz_ptr,
    gro_ptr,
    h0_vjp_ptr,
    time,
    d_h,
    eps,
    stride_hb,
    stride_ht,
    stride_hs,
    stride_hd,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rd,
    stride_pb,
    stride_pt,
    stride_ps,
    stride_pd,
    stride_ib,
    stride_ic,
    stride_is,
    stride_id,
    stride_gb,
    stride_gt,
    stride_gd,
    stride_ab,
    stride_ac,
    stride_ad,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    hin_ptr,
    stride_hinb,
    stride_hins,
    stride_hind,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SIGMOID: tl.constexpr,
    PREPENDED: tl.constexpr,
):
    """Pass 3: remat local scan + carry → ``μ``, then packed gate VJP."""
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_d = tl.program_id(2)
    t0 = pid_c * BLOCK_T
    offs_scan = t0 + tl.arange(0, BLOCK_T)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (offs_scan[:, None] < time) & (offs_d[None, :] < d_h)
    dmask = offs_d < d_h
    (
        j00,
        j01,
        j02,
        j03,
        j10,
        j11,
        j12,
        j13,
        j20,
        j21,
        j22,
        j23,
        j30,
        j31,
        j32,
        j33,
        r0,
        r1,
        r2,
        r3,
        offs_t,
    ) = _rev_leaf_jt(
        h_ptr,
        wx_ptr,
        r_ptr,
        part_ptr,
        pid_b,
        offs_scan,
        offs_d,
        time,
        d_h,
        eps,
        mask,
        dmask,
        stride_hb,
        stride_ht,
        stride_hs,
        stride_hd,
        hin_ptr,
        stride_hinb,
        stride_hins,
        stride_hind,
        stride_wb,
        stride_wt,
        stride_wd,
        stride_rg,
        stride_rd,
        stride_pb,
        stride_pt,
        stride_ps,
        stride_pd,
        SIGMOID,
        PREPENDED,
    )
    (
        s00,
        s01,
        s02,
        s03,
        s10,
        s11,
        s12,
        s13,
        s20,
        s21,
        s22,
        s23,
        s30,
        s31,
        s32,
        s33,
        u0,
        u1,
        u2,
        u3,
    ) = tl.associative_scan(
        (
            j00,
            j01,
            j02,
            j03,
            j10,
            j11,
            j12,
            j13,
            j20,
            j21,
            j22,
            j23,
            j30,
            j31,
            j32,
            j33,
            r0,
            r1,
            r2,
            r3,
        ),
        0,
        _compose_block4,
    )
    idx_c = tl.where(pid_c > 0, pid_c - 1, 0)
    c0 = load_acc(
        incl_r_ptr + pid_b * stride_ib + idx_c * stride_ic + 0 * stride_is + offs_d * stride_id,
        dmask,
        0.0,
    )
    c1 = load_acc(
        incl_r_ptr + pid_b * stride_ib + idx_c * stride_ic + 1 * stride_is + offs_d * stride_id,
        dmask,
        0.0,
    )
    c2 = load_acc(
        incl_r_ptr + pid_b * stride_ib + idx_c * stride_ic + 2 * stride_is + offs_d * stride_id,
        dmask,
        0.0,
    )
    c3 = load_acc(
        incl_r_ptr + pid_b * stride_ib + idx_c * stride_ic + 3 * stride_is + offs_d * stride_id,
        dmask,
        0.0,
    )
    c0 = tl.where(pid_c > 0, c0, 0.0)
    c1 = tl.where(pid_c > 0, c1, 0.0)
    c2 = tl.where(pid_c > 0, c2, 0.0)
    c3 = tl.where(pid_c > 0, c3, 0.0)
    mu0 = s00 * c0[None, :] + s01 * c1[None, :] + s02 * c2[None, :] + s03 * c3[None, :] + u0
    mu1 = s10 * c0[None, :] + s11 * c1[None, :] + s12 * c2[None, :] + s13 * c3[None, :] + u1
    mu2 = s20 * c0[None, :] + s21 * c1[None, :] + s22 * c2[None, :] + s23 * c3[None, :] + u2
    mu3 = s30 * c0[None, :] + s31 * c1[None, :] + s32 * c2[None, :] + s33 * c3[None, :] + u3

    # Rematerialize the step at forward time ``offs_t`` for the cell VJP.
    c_prev = _load_incoming(
        h_ptr, hin_ptr, pid_b, offs_t, offs_d, 0, mask, dmask,
        stride_hb, stride_ht, stride_hs, stride_hd, stride_hinb, stride_hins, stride_hind, PREPENDED,
    )
    n_prev = _load_incoming(
        h_ptr, hin_ptr, pid_b, offs_t, offs_d, 1, mask, dmask,
        stride_hb, stride_ht, stride_hs, stride_hd, stride_hinb, stride_hins, stride_hind, PREPENDED,
    )
    m_prev = _load_incoming(
        h_ptr, hin_ptr, pid_b, offs_t, offs_d, 2, mask, dmask,
        stride_hb, stride_ht, stride_hs, stride_hd, stride_hinb, stride_hins, stride_hind, PREPENDED,
    )
    h_prev = _load_incoming(
        h_ptr, hin_ptr, pid_b, offs_t, offs_d, 3, mask, dmask,
        stride_hb, stride_ht, stride_hs, stride_hd, stride_hinb, stride_hins, stride_hind, PREPENDED,
    )
    zi, zf, zz, zo = _load_wx(
        wx_ptr, pid_b, offs_t, offs_d, d_h, mask, stride_wb, stride_wt, stride_wd
    )
    r_i = _load_r_gate(r_ptr, 0, offs_d, dmask, stride_rg, stride_rd)
    r_f = _load_r_gate(r_ptr, 1, offs_d, dmask, stride_rg, stride_rd)
    r_z = _load_r_gate(r_ptr, 2, offs_d, dmask, stride_rg, stride_rd)
    r_o = _load_r_gate(r_ptr, 3, offs_d, dmask, stride_rg, stride_rd)
    z_i = zi + r_i * h_prev
    z_f = zf + r_f * h_prev
    z_z = zz + r_z * h_prev
    z_o = zo + r_o * h_prev
    if SIGMOID:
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
        alpha = tl.where(left > z_i, 1.0, 0.0) + 0.5 * tl.where(left == z_i, 1.0, 0.0)
        i_t = tl.exp(z_i - m_new)
        f_t = tl.exp(z_f + m_prev - m_new)
        z = _tanh(z_z)
        n_new = f_t * n_prev + i_t
        c_new = f_t * c_prev + i_t * z
        o = 1.0 / (1.0 + tl.exp(-z_o))
        denom = n_new + eps
        n_scale = 1.0
    d_o = mu3 * (c_new / denom)
    d_cnew = mu0 + mu3 * (o / denom)
    d_nnew = mu1 + mu3 * (-o * c_new / (denom * denom))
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
    d_mnew = mu2 - d_i * i_t - d_f * f_t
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

    # ``∇_{h0} = J_0^T μ_0``. Only the reverse chunk that owns ``t = 0``
    # contributes; other chunks atomic-add zero.
    is_t0 = (offs_t == 0)[:, None] & mask
    (
        _,
        _,
        _,
        _,
        j00,
        j01,
        j02,
        j03,
        j10,
        j11,
        j12,
        j13,
        j20,
        j21,
        j22,
        j23,
        j30,
        j31,
        j32,
        j33,
    ) = (
        _slstm_pred_j_sigmoid(c_prev, n_prev, m_prev, h_prev, zi, zf, zz, zo, r_i, r_f, r_z, r_o, eps)
        if SIGMOID
        else _slstm_pred_j(c_prev, n_prev, m_prev, h_prev, zi, zf, zz, zo, r_i, r_f, r_z, r_o, eps)
    )
    h0_0 = j00 * mu0 + j10 * mu1 + j20 * mu2 + j30 * mu3
    h0_1 = j01 * mu0 + j11 * mu1 + j21 * mu2 + j31 * mu3
    h0_2 = j02 * mu0 + j12 * mu1 + j22 * mu2 + j32 * mu3
    h0_3 = j03 * mu0 + j13 * mu1 + j23 * mu2 + j33 * mu3
    tl.atomic_add(
        h0_vjp_ptr + pid_b * stride_h0b + 0 * stride_h0s + offs_d * stride_h0d,
        tl.sum(tl.where(is_t0, h0_0, 0.0), 0),
        mask=dmask,
    )
    tl.atomic_add(
        h0_vjp_ptr + pid_b * stride_h0b + 1 * stride_h0s + offs_d * stride_h0d,
        tl.sum(tl.where(is_t0, h0_1, 0.0), 0),
        mask=dmask,
    )
    tl.atomic_add(
        h0_vjp_ptr + pid_b * stride_h0b + 2 * stride_h0s + offs_d * stride_h0d,
        tl.sum(tl.where(is_t0, h0_2, 0.0), 0),
        mask=dmask,
    )
    tl.atomic_add(
        h0_vjp_ptr + pid_b * stride_h0b + 3 * stride_h0s + offs_d * stride_h0d,
        tl.sum(tl.where(is_t0, h0_3, 0.0), 0),
        mask=dmask,
    )


def slstm_eq26_remat_vjp(
    h_prev: Tensor,
    wx: Tensor,
    r: Tensor,
    partial: Tensor,
    eps: float,
    *,
    sigmoid: bool = False,
    h0: Tensor | None = None,
    prepended: bool = True,
    inplace_dz: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Eq. 2.6 reverse + packed VJP. Peak scratch is chunk aggregates only.

    ``prepended=False``: ``h_prev`` is ``S*`` and the incoming state is loaded
    as ``h0`` at ``t=0`` and ``S*_{t-1}`` otherwise. ``inplace_dz`` writes the
    packed gate VJP over ``partial`` (same ``(B,T,4,d_h)`` layout).
    """
    batch, time, slots, d_h = h_prev.shape
    if slots != SLSTM_SLOTS:
        raise ValueError(f"h_prev slots {slots} != {SLSTM_SLOTS}")
    if wx.shape != (batch, time, 4 * d_h):
        raise ValueError(f"wx shape {tuple(wx.shape)} != {(batch, time, 4 * d_h)}")
    if r.shape != (4, d_h):
        raise ValueError(f"r shape {tuple(r.shape)} != {(4, d_h)}")
    if partial.shape != (batch, time, SLSTM_SLOTS, d_h):
        raise ValueError(
            f"partial shape {tuple(partial.shape)} != {(batch, time, SLSTM_SLOTS, d_h)}"
        )
    validate_cuda_tensors(h_prev, wx, r, partial, name="slstm_eq26_remat_vjp")
    h_prev = h_prev.contiguous()
    wx = wx.contiguous()
    r = r.contiguous()
    partial = partial.contiguous()
    if h0 is None:
        hin = h_prev.new_zeros(batch, SLSTM_SLOTS, d_h)
    else:
        if h0.shape != (batch, SLSTM_SLOTS, d_h):
            raise ValueError(f"h0 shape {tuple(h0.shape)} != {(batch, SLSTM_SLOTS, d_h)}")
        hin = h0.contiguous()
    if time <= 1:
        # Degenerate: ``μ = g``, then packed VJP + ``J_0^T μ_0``.
        from pararnn.kernels.newton_slstm import slstm_block4_jacobian
        from pararnn.kernels.vjp_slstm import slstm_recurrence_vjp

        incoming = h_prev if prepended else hin.view(batch, 1, SLSTM_SLOTS, d_h).expand_as(h_prev).contiguous()
        mu = partial
        g_wx, g_r = slstm_recurrence_vjp(incoming, wx, r, mu, float(eps), sigmoid=sigmoid)
        jac = slstm_block4_jacobian(incoming, wx, r, eps=float(eps), sigmoid=sigmoid)
        h0_vjp = torch.einsum("boid,bod->bid", jac[:, 0], mu[:, 0])
        return g_wx, g_r, h0_vjp.to(dtype=r.dtype)

    n_chunks = triton.cdiv(time, _BLOCK_T)
    n_dtiles = triton.cdiv(d_h, _BLOCK_D)
    grid = (batch, n_chunks, n_dtiles)
    agg_j = wx.new_empty(batch, n_chunks, 16, d_h)
    agg_r = wx.new_empty(batch, n_chunks, 4, d_h)
    _rev_reduce_kernel[grid](
        h_prev,
        wx,
        r,
        partial,
        agg_j,
        agg_r,
        time,
        d_h,
        float(eps),
        *h_prev.stride(),
        *wx.stride(),
        *r.stride(),
        *partial.stride(),
        *agg_j.stride(),
        *agg_r.stride(),
        hin,
        hin.stride(0),
        hin.stride(1),
        hin.stride(2),
        BLOCK_T=_BLOCK_T,
        BLOCK_D=_BLOCK_D,
        SIGMOID=sigmoid,
        PREPENDED=prepended,
    )
    if n_chunks == 1:
        incl_r = agg_r.new_zeros(batch, 1, 4, d_h)
    else:
        incl_r = incl_block_aggregates(
            agg_j,
            agg_r,
            n_state=4,
            chunk_incl_kernel=_chunk_incl_kernel,
            chunk_pad=_CHUNK_PAD,
            block_d=_CHUNK_D,
            logger=log,
        )
    if inplace_dz:
        g_wx = partial.view(batch, time, 4 * d_h)
    else:
        g_wx = wx.new_empty(wx.shape)
    g_ri = torch.zeros(batch, n_chunks, d_h, device=wx.device, dtype=torch.float32)
    g_rf = torch.zeros_like(g_ri)
    g_rz = torch.zeros_like(g_ri)
    g_ro = torch.zeros_like(g_ri)
    h0_vjp = h_prev.new_zeros(batch, SLSTM_SLOTS, d_h)
    _rev_apply_vjp_kernel[grid](
        h_prev,
        wx,
        r,
        partial,
        incl_r,
        g_wx,
        g_ri,
        g_rf,
        g_rz,
        g_ro,
        h0_vjp,
        time,
        d_h,
        float(eps),
        *h_prev.stride(),
        *wx.stride(),
        *r.stride(),
        *partial.stride(),
        *incl_r.stride(),
        *g_wx.stride(),
        *g_ri.stride(),
        *h0_vjp.stride(),
        hin,
        hin.stride(0),
        hin.stride(1),
        hin.stride(2),
        BLOCK_T=_BLOCK_T,
        BLOCK_D=_BLOCK_D,
        SIGMOID=sigmoid,
        PREPENDED=prepended,
    )
    # Multiple D-tiles each wrote the full ``h0_vjp`` for their slice; the
    # store is already masked to ``offs_d``. Sum gate ``∇R`` over chunks.
    g_r = torch.stack(
        (g_ri.sum((0, 1)), g_rf.sum((0, 1)), g_rz.sum((0, 1)), g_ro.sum((0, 1))),
        dim=0,
    ).to(dtype=r.dtype)
    if not torch.compiler.is_compiling() and log.isEnabledFor(logging.DEBUG):
        log.debug(
            "slstm_eq26_remat_vjp",
            extra={
                "batch": batch,
                "seq_len": time,
                "d_h": d_h,
                "n_chunks": n_chunks,
                "sigmoid": sigmoid,
            },
        )
    return g_wx, g_r, h0_vjp.to(dtype=r.dtype)
