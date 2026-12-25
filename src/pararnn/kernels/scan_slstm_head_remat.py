"""Rematerialized 3-pass head monoid scan for ``d_block=4``.

Peak scratch is chunk aggregates ``(N, n_chunks, 16, 16)`` — no ``(B,T,16,16)``
Jacobian in HBM. Local tile width is ``BLOCK_T=32``; global linkage is exclusive
Blelloch of those aggregates. Grid is ``(N, n_chunks)`` so the time axis is
visible to the parallel-span watchdog.

``serial_ref`` stays on the TILE=128 walk / serial reverse in ``scan_slstm_head``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from pararnn.kernels.scan_slstm_head import (
    _exclusive_carry16_,
    _jtv,
    _jv,
    _jv_basis,
    _leaf_factors,
    _load_head4,
    _load_incoming_head4,
    _load_r4,
    _load_wx4,
    _mm16,
    _mv16,
    _pack4,
    _place_rows,
    _reverse_hin_mu,
    _store_head4,
)
from pararnn.solvers.scan import _fill_ident_dense

_BLOCK_T = 32
_SD = 16


@triton.jit
def _head_fwd_reduce_kernel(
    states_ptr,
    wx_ptr,
    r_ptr,
    h0_ptr,
    cj_ptr,
    cr_ptr,
    time,
    n_heads,
    d_h,
    eps,
    stride_sb,
    stride_st,
    stride_ss,
    stride_sd,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rh,
    stride_rin,
    stride_rout,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_cjn,
    stride_cjt,
    stride_crn,
    stride_crt,
    BLOCK_T: tl.constexpr,
    SIGMOID: tl.constexpr,
):
    """Pass 1: remat leaf, fold ``BLOCK_T``, store dense aggregate only."""
    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    batch = row // n_heads
    head = row - batch * n_heads
    t0 = tile_id * BLOCK_T
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    b = i16[:, None]
    r_i = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 0)
    r_f = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 1)
    r_z = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 2)
    r_o = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 3)
    jc = tl.where((b < 4) & (i4[None, :] == b), 1.0, 0.0)
    jn = tl.where((b >= 4) & (b < 8) & (i4[None, :] == b - 4), 1.0, 0.0)
    jm = tl.where((b >= 8) & (b < 12) & (i4[None, :] == b - 8), 1.0, 0.0)
    jh = tl.where((b >= 12) & (i4[None, :] == b - 12), 1.0, 0.0)
    rc = tl.zeros((4,), dtype=tl.float32)
    rn = tl.zeros((4,), dtype=tl.float32)
    rm = tl.zeros((4,), dtype=tl.float32)
    rh = tl.zeros((4,), dtype=tl.float32)
    for k in range(BLOCK_T):
        t = t0 + k
        if t < time:
            if t == 0:
                base_prev = batch * stride_h0b
                c = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 0)
                n = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 1)
                m = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 2)
                h = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 3)
            else:
                base_prev = batch * stride_sb + (t - 1) * stride_st
                c = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 0)
                n = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 1)
                m = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 2)
                h = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 3)
            base_now = batch * stride_sb + t * stride_st
            gc = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 0)
            gn = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 1)
            gm = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 2)
            gh = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 3)
            base_wx = batch * stride_wb + t * stride_wt
            (
                fc,
                fn,
                j_cm,
                j_nm,
                alpha,
                j_hc,
                j_hn,
                j_hm,
                j_ch,
                j_nh,
                dm,
                j_hh,
                c_new,
                n_new,
                m_new,
                h_new,
            ) = _leaf_factors(
                c,
                n,
                m,
                h,
                r_i,
                r_f,
                r_z,
                r_o,
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 0),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 1),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 2),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 3),
                eps,
                SIGMOID,
            )
            jc, jn, jm, jh = _jv_basis(
                fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, jc, jn, jm, jh
            )
            rc, rn, rm, rh = _jv(
                fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, rc, rn, rm, rh
            )
            rc = rc + c_new - gc
            rn = rn + n_new - gn
            rm = rm + m_new - gm
            rh = rh + h_new - gh
    acc_j = (
        _place_rows(tl.trans(jc), 0)
        + _place_rows(tl.trans(jn), 1)
        + _place_rows(tl.trans(jm), 2)
        + _place_rows(tl.trans(jh), 3)
    )
    acc_r = _pack4(rc, rn, rm, rh)
    tl.store(
        cj_ptr + row * stride_cjn + tile_id * stride_cjt + i16[:, None] * 16 + i16[None, :],
        acc_j,
    )
    tl.store(cr_ptr + row * stride_crn + tile_id * stride_crt + i16, acc_r)


@triton.jit
def _head_fwd_apply_kernel(
    states_ptr,
    wx_ptr,
    r_ptr,
    h0_ptr,
    prefix_ptr,
    out_ptr,
    time,
    n_heads,
    d_h,
    eps,
    stride_sb,
    stride_st,
    stride_ss,
    stride_sd,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rh,
    stride_rin,
    stride_rout,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_pn,
    stride_pt,
    stride_pd,
    stride_on,
    stride_ot,
    stride_od,
    BLOCK_T: tl.constexpr,
    SIGMOID: tl.constexpr,
):
    """Pass 3: remat + exclusive carry → ``δ``."""
    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    batch = row // n_heads
    head = row - batch * n_heads
    t0 = tile_id * BLOCK_T
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    r_i = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 0)
    r_f = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 1)
    r_z = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 2)
    r_o = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 3)
    prefix = tl.load(
        prefix_ptr + row * stride_pn + tile_id * stride_pt + i16 * stride_pd
    ).to(tl.float32)
    vc = tl.sum(tl.where(i16[None, :] == i4[:, None], prefix[None, :], 0.0), 1)
    vn = tl.sum(tl.where(i16[None, :] == (4 + i4)[:, None], prefix[None, :], 0.0), 1)
    vm = tl.sum(tl.where(i16[None, :] == (8 + i4)[:, None], prefix[None, :], 0.0), 1)
    vh = tl.sum(tl.where(i16[None, :] == (12 + i4)[:, None], prefix[None, :], 0.0), 1)
    for k in range(BLOCK_T):
        t = t0 + k
        if t < time:
            if t == 0:
                base_prev = batch * stride_h0b
                c = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 0)
                n = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 1)
                m = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 2)
                h = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 3)
            else:
                base_prev = batch * stride_sb + (t - 1) * stride_st
                c = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 0)
                n = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 1)
                m = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 2)
                h = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 3)
            base_now = batch * stride_sb + t * stride_st
            gc = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 0)
            gn = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 1)
            gm = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 2)
            gh = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 3)
            base_wx = batch * stride_wb + t * stride_wt
            (
                fc,
                fn,
                j_cm,
                j_nm,
                alpha,
                j_hc,
                j_hn,
                j_hm,
                j_ch,
                j_nh,
                dm,
                j_hh,
                c_new,
                n_new,
                m_new,
                h_new,
            ) = _leaf_factors(
                c,
                n,
                m,
                h,
                r_i,
                r_f,
                r_z,
                r_o,
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 0),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 1),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 2),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 3),
                eps,
                SIGMOID,
            )
            vc, vn, vm, vh = _jv(
                fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, vc, vn, vm, vh
            )
            vc = vc + c_new - gc
            vn = vn + n_new - gn
            vm = vm + m_new - gm
            vh = vh + h_new - gh
            base_o = out_ptr + row * stride_on + t * stride_ot
            tl.store(base_o + i4 * stride_od, vc)
            tl.store(base_o + (4 + i4) * stride_od, vn)
            tl.store(base_o + (8 + i4) * stride_od, vm)
            tl.store(base_o + (12 + i4) * stride_od, vh)


@triton.jit
def _head_rev_reduce_kernel(
    h_ptr,
    wx_ptr,
    r_ptr,
    g_ptr,
    cj_ptr,
    cr_ptr,
    time,
    n_heads,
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
    stride_rh,
    stride_rin,
    stride_rout,
    stride_gb,
    stride_gt,
    stride_gs,
    stride_gd,
    stride_cjn,
    stride_cjt,
    stride_crn,
    stride_crt,
    BLOCK_T: tl.constexpr,
    SIGMOID: tl.constexpr,
    PREPENDED: tl.constexpr,
):
    """Pass 1 reverse: remat ``J^T`` via ``tl.dot(trans(J), ·)``, fold tile."""
    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    batch = row // n_heads
    head = row - batch * n_heads
    s0 = tile_id * BLOCK_T
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    b = i16[:, None]
    r_i = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 0)
    r_f = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 1)
    r_z = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 2)
    r_o = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 3)
    # Dense accumulator for ``J^T`` product (fp32 ``tl.dot``, ieee).
    acc_j = tl.where(i16[:, None] == i16[None, :], 1.0, 0.0)
    rc = tl.zeros((4,), dtype=tl.float32)
    rn = tl.zeros((4,), dtype=tl.float32)
    rm = tl.zeros((4,), dtype=tl.float32)
    rh = tl.zeros((4,), dtype=tl.float32)
    for k in range(BLOCK_T):
        s = s0 + k
        if s < time:
            t = time - 1 - s
            j_t = time - s
            if s > 0 and j_t < time:
                src = j_t if PREPENDED else j_t - 1
                base = batch * stride_hb + src * stride_ht
                c = _load_head4(h_ptr, base, stride_hs, stride_hd, head, 0)
                n = _load_head4(h_ptr, base, stride_hs, stride_hd, head, 1)
                m = _load_head4(h_ptr, base, stride_hs, stride_hd, head, 2)
                h = _load_head4(h_ptr, base, stride_hs, stride_hd, head, 3)
                base_wx = batch * stride_wb + j_t * stride_wt
                (
                    fc,
                    fn,
                    j_cm,
                    j_nm,
                    alpha,
                    j_hc,
                    j_hn,
                    j_hm,
                    j_ch,
                    j_nh,
                    dm,
                    j_hh,
                    _c,
                    _n,
                    _m,
                    _h,
                ) = _leaf_factors(
                    c,
                    n,
                    m,
                    h,
                    r_i,
                    r_f,
                    r_z,
                    r_o,
                    _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 0),
                    _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 1),
                    _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 2),
                    _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 3),
                    eps,
                    SIGMOID,
                )
                # One-step ``J`` on the identity basis, then ``J^T`` via transpose.
                jc = tl.where((b < 4) & (i4[None, :] == b), 1.0, 0.0)
                jn = tl.where((b >= 4) & (b < 8) & (i4[None, :] == b - 4), 1.0, 0.0)
                jm = tl.where((b >= 8) & (b < 12) & (i4[None, :] == b - 8), 1.0, 0.0)
                jh = tl.where((b >= 12) & (i4[None, :] == b - 12), 1.0, 0.0)
                jc, jn, jm, jh = _jv_basis(
                    fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, jc, jn, jm, jh
                )
                leaf = (
                    _place_rows(tl.trans(jc), 0)
                    + _place_rows(tl.trans(jn), 1)
                    + _place_rows(tl.trans(jm), 2)
                    + _place_rows(tl.trans(jh), 3)
                )
                jt = tl.trans(leaf)
                acc_j = _mm16(jt, acc_j)
                packed = _mv16(jt, _pack4(rc, rn, rm, rh))
                rc = tl.sum(tl.where(i16[None, :] == i4[:, None], packed[None, :], 0.0), 1)
                rn = tl.sum(tl.where(i16[None, :] == (4 + i4)[:, None], packed[None, :], 0.0), 1)
                rm = tl.sum(tl.where(i16[None, :] == (8 + i4)[:, None], packed[None, :], 0.0), 1)
                rh = tl.sum(tl.where(i16[None, :] == (12 + i4)[:, None], packed[None, :], 0.0), 1)
            base_g = batch * stride_gb + t * stride_gt
            rc = rc + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 0)
            rn = rn + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 1)
            rm = rm + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 2)
            rh = rh + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 3)
    tl.store(
        cj_ptr + row * stride_cjn + tile_id * stride_cjt + i16[:, None] * 16 + i16[None, :],
        acc_j,
    )
    tl.store(cr_ptr + row * stride_crn + tile_id * stride_crt + i16, _pack4(rc, rn, rm, rh))


@triton.jit
def _head_rev_apply_kernel(
    h_ptr,
    wx_ptr,
    r_ptr,
    g_ptr,
    prefix_ptr,
    mu_ptr,
    h0_ptr,
    time,
    n_heads,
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
    stride_rh,
    stride_rin,
    stride_rout,
    stride_gb,
    stride_gt,
    stride_gs,
    stride_gd,
    stride_pn,
    stride_pt,
    stride_pd,
    stride_mb,
    stride_mt,
    stride_ms,
    stride_md,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    hin_ptr,
    stride_hinb,
    stride_hins,
    stride_hind,
    BLOCK_T: tl.constexpr,
    SIGMOID: tl.constexpr,
    PREPENDED: tl.constexpr,
):
    """Pass 3 reverse: remat + exclusive carry → ``μ``; ``J_0^T μ_0`` at ``t=0``."""
    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    batch = row // n_heads
    head = row - batch * n_heads
    s0 = tile_id * BLOCK_T
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    r_i = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 0)
    r_f = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 1)
    r_z = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 2)
    r_o = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 3)
    prefix = tl.load(
        prefix_ptr + row * stride_pn + tile_id * stride_pt + i16 * stride_pd
    ).to(tl.float32)
    mc = tl.sum(tl.where(i16[None, :] == i4[:, None], prefix[None, :], 0.0), 1)
    mn = tl.sum(tl.where(i16[None, :] == (4 + i4)[:, None], prefix[None, :], 0.0), 1)
    mm = tl.sum(tl.where(i16[None, :] == (8 + i4)[:, None], prefix[None, :], 0.0), 1)
    mh = tl.sum(tl.where(i16[None, :] == (12 + i4)[:, None], prefix[None, :], 0.0), 1)
    for k in range(BLOCK_T):
        s = s0 + k
        if s < time:
            t = time - 1 - s
            j_t = time - s
            if s > 0 and j_t < time:
                src = j_t if PREPENDED else j_t - 1
                base = batch * stride_hb + src * stride_ht
                c = _load_head4(h_ptr, base, stride_hs, stride_hd, head, 0)
                n = _load_head4(h_ptr, base, stride_hs, stride_hd, head, 1)
                m = _load_head4(h_ptr, base, stride_hs, stride_hd, head, 2)
                h = _load_head4(h_ptr, base, stride_hs, stride_hd, head, 3)
                base_wx = batch * stride_wb + j_t * stride_wt
                (
                    fc,
                    fn,
                    j_cm,
                    j_nm,
                    alpha,
                    j_hc,
                    j_hn,
                    j_hm,
                    j_ch,
                    j_nh,
                    dm,
                    j_hh,
                    _c,
                    _n,
                    _m,
                    _h,
                ) = _leaf_factors(
                    c,
                    n,
                    m,
                    h,
                    r_i,
                    r_f,
                    r_z,
                    r_o,
                    _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 0),
                    _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 1),
                    _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 2),
                    _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 3),
                    eps,
                    SIGMOID,
                )
                mc, mn, mm, mh = _jtv(
                    fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, mc, mn, mm, mh
                )
            base_g = batch * stride_gb + t * stride_gt
            mc = mc + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 0)
            mn = mn + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 1)
            mm = mm + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 2)
            mh = mh + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 3)
            base_m = batch * stride_mb + t * stride_mt
            _store_head4(mu_ptr, mc, base_m, stride_ms, stride_md, head, 0)
            _store_head4(mu_ptr, mn, base_m, stride_ms, stride_md, head, 1)
            _store_head4(mu_ptr, mm, base_m, stride_ms, stride_md, head, 2)
            _store_head4(mu_ptr, mh, base_m, stride_ms, stride_md, head, 3)
            if t == 0:
                c0 = _load_incoming_head4(
                    h_ptr, hin_ptr, batch, 0,
                    stride_hb, stride_ht, stride_hs, stride_hd,
                    stride_hinb, stride_hins, stride_hind, head, 0, PREPENDED,
                )
                n0 = _load_incoming_head4(
                    h_ptr, hin_ptr, batch, 0,
                    stride_hb, stride_ht, stride_hs, stride_hd,
                    stride_hinb, stride_hins, stride_hind, head, 1, PREPENDED,
                )
                m0 = _load_incoming_head4(
                    h_ptr, hin_ptr, batch, 0,
                    stride_hb, stride_ht, stride_hs, stride_hd,
                    stride_hinb, stride_hins, stride_hind, head, 2, PREPENDED,
                )
                h0v = _load_incoming_head4(
                    h_ptr, hin_ptr, batch, 0,
                    stride_hb, stride_ht, stride_hs, stride_hd,
                    stride_hinb, stride_hins, stride_hind, head, 3, PREPENDED,
                )
                base_wx0 = batch * stride_wb
                (
                    fc0,
                    fn0,
                    j_cm0,
                    j_nm0,
                    alpha0,
                    j_hc0,
                    j_hn0,
                    j_hm0,
                    j_ch0,
                    j_nh0,
                    dm0,
                    j_hh0,
                    _c0,
                    _n0,
                    _m0,
                    _h0s,
                ) = _leaf_factors(
                    c0,
                    n0,
                    m0,
                    h0v,
                    r_i,
                    r_f,
                    r_z,
                    r_o,
                    _load_wx4(wx_ptr, base_wx0, stride_wd, d_h, head, 0),
                    _load_wx4(wx_ptr, base_wx0, stride_wd, d_h, head, 1),
                    _load_wx4(wx_ptr, base_wx0, stride_wd, d_h, head, 2),
                    _load_wx4(wx_ptr, base_wx0, stride_wd, d_h, head, 3),
                    eps,
                    SIGMOID,
                )
                hc, hn, hm, hh = _jtv(
                    fc0,
                    fn0,
                    j_cm0,
                    j_nm0,
                    alpha0,
                    j_hc0,
                    j_hn0,
                    j_hm0,
                    j_ch0,
                    j_nh0,
                    dm0,
                    j_hh0,
                    mc,
                    mn,
                    mm,
                    mh,
                )
                base_h0 = batch * stride_h0b
                _store_head4(h0_ptr, hc, base_h0, stride_h0s, stride_h0d, head, 0)
                _store_head4(h0_ptr, hn, base_h0, stride_h0s, stride_h0d, head, 1)
                _store_head4(h0_ptr, hm, base_h0, stride_h0s, stride_h0d, head, 2)
                _store_head4(h0_ptr, hh, base_h0, stride_h0s, stride_h0d, head, 3)


def _r_strides(r_head: Tensor, out_in: bool) -> tuple[int, int]:
    stride_in, stride_out = r_head.stride(2), r_head.stride(3)
    if out_in:
        stride_in, stride_out = stride_out, stride_in
    return stride_in, stride_out


def scan_head_remat(
    states: Tensor,
    wx: Tensor,
    r_head: Tensor,
    h0: Tensor,
    eps: float,
    *,
    sigmoid: bool = False,
    out_in: bool = False,
) -> Tensor:
    """Inclusive head Newton correction. Grid is ``(N, n_chunks)``."""
    batch, time, _slots, d_h = states.shape
    n_heads = int(r_head.shape[1])
    stride_in, stride_out = _r_strides(r_head, out_in)
    n = batch * n_heads
    ntiles = triton.cdiv(time, _BLOCK_T)
    width = 1 << (ntiles - 1).bit_length()
    carry_j = states.new_empty(n, width, _SD, _SD)
    carry_r = states.new_empty(n, width, _SD)
    grid = (n, ntiles)
    common = (
        states,
        wx,
        r_head,
        h0,
        time,
        n_heads,
        d_h,
        float(eps),
        states.stride(0),
        states.stride(1),
        states.stride(2),
        states.stride(3),
        wx.stride(0),
        wx.stride(1),
        wx.stride(2),
        r_head.stride(0),
        r_head.stride(1),
        stride_in,
        stride_out,
        h0.stride(0),
        h0.stride(1),
        h0.stride(2),
    )
    _head_fwd_reduce_kernel[grid](
        *common[:4],
        carry_j,
        carry_r,
        *common[4:],
        carry_j.stride(0),
        carry_j.stride(1),
        carry_r.stride(0),
        carry_r.stride(1),
        BLOCK_T=_BLOCK_T,
        SIGMOID=sigmoid,
        num_warps=1,
    )
    if width > ntiles:
        _fill_ident_dense(carry_j[:, ntiles:])
        carry_r[:, ntiles:] = 0
    _exclusive_carry16_(carry_j, carry_r)
    prefix = carry_r[:, :ntiles]
    out = states.new_empty(n, time, _SD)
    _head_fwd_apply_kernel[grid](
        *common[:4],
        prefix,
        out,
        *common[4:],
        prefix.stride(0),
        prefix.stride(1),
        prefix.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_T=_BLOCK_T,
        SIGMOID=sigmoid,
        num_warps=1,
    )
    return out


def reverse_head_remat(
    h_prev: Tensor,
    wx: Tensor,
    r_head: Tensor,
    partial: Tensor,
    eps: float,
    *,
    sigmoid: bool = False,
    out_in: bool = False,
    h0: Tensor | None = None,
    prepended: bool = True,
    inplace_mu: bool = False,
) -> tuple[Tensor, Tensor]:
    """Eq. 2.6 reverse. Returns ``μ`` and ``J_0^T μ_0``.

    ``prepended=False`` reads ``h0`` at step 0 and ``S*_{t-1}`` otherwise.
    ``inplace_mu`` writes ``μ`` over a contiguous fp32 ``partial``.
    """
    batch, time, _slots, d_h = h_prev.shape
    n_heads = int(r_head.shape[1])
    stride_in, stride_out = _r_strides(r_head, out_in)
    h_prev = h_prev.contiguous()
    wx = wx.contiguous()
    partial = partial.contiguous()
    r_head = r_head.contiguous()
    n = batch * n_heads
    ntiles = max(triton.cdiv(time, _BLOCK_T), 1)
    width = 1 << (ntiles - 1).bit_length()
    if time < 1:
        raise ValueError("reverse_head_remat needs T >= 1")
    hin, mu = _reverse_hin_mu(h_prev, partial, h0, prepended=prepended, inplace_mu=inplace_mu)
    h0_vjp = torch.zeros(batch, 4, d_h, device=h_prev.device, dtype=torch.float32)
    grid = (n, ntiles)
    common_meta = (
        time,
        n_heads,
        d_h,
        float(eps),
        *h_prev.stride(),
        *wx.stride(),
        r_head.stride(0),
        r_head.stride(1),
        stride_in,
        stride_out,
        *partial.stride(),
    )
    if ntiles == 1:
        prefix = h_prev.new_zeros(n, 1, _SD)
    else:
        carry_j = h_prev.new_empty(n, width, _SD, _SD)
        carry_r = h_prev.new_empty(n, width, _SD)
        _head_rev_reduce_kernel[grid](
            h_prev,
            wx,
            r_head,
            partial,
            carry_j,
            carry_r,
            *common_meta,
            carry_j.stride(0),
            carry_j.stride(1),
            carry_r.stride(0),
            carry_r.stride(1),
            BLOCK_T=_BLOCK_T,
            SIGMOID=sigmoid,
            PREPENDED=prepended,
            num_warps=1,
        )
        if width > ntiles:
            _fill_ident_dense(carry_j[:, ntiles:])
            carry_r[:, ntiles:] = 0
        _exclusive_carry16_(carry_j, carry_r)
        prefix = carry_r[:, :ntiles]
    _head_rev_apply_kernel[grid](
        h_prev,
        wx,
        r_head,
        partial,
        prefix,
        mu,
        h0_vjp,
        *common_meta,
        prefix.stride(0),
        prefix.stride(1),
        prefix.stride(2),
        *mu.stride(),
        *h0_vjp.stride(),
        hin,
        hin.stride(0),
        hin.stride(1),
        hin.stride(2),
        BLOCK_T=_BLOCK_T,
        SIGMOID=sigmoid,
        PREPENDED=prepended,
        num_warps=1,
    )
    dt = partial.dtype
    if dt == torch.float32:
        return mu, h0_vjp
    return mu.to(dt), h0_vjp.to(dt)
