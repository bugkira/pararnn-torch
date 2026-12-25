"""Tile-checkpoint reverse for canonical three-slot sLSTM.

The forward solver keeps only tile-input boundaries. Reverse recomputes the
32 states of one tile into shared memory, then walks that tile backwards.
"""

from __future__ import annotations

import torch
import triton
import triton.experimental.gluon as gluon
import triton.experimental.gluon.language as gl
import triton.language as tl

from pararnn.kernels.picard_stream import _batch_grid, _batch_row
from pararnn.kernels.slstm3_pred import fwd_step3, gate_vjp3, pred_j3
from pararnn.kernels.slstm3_tile import TILE, n_tiles
from pararnn.layout import SLSTM3_NEG_INF, SLSTM3_SLOTS

_NEG_INF = tl.constexpr(SLSTM3_NEG_INF)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _tile_reverse_kernel(
    Bound, WX, R, H0, DY, DW, GR, DH0, SC, SN, SH,
    T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    """Sequential over T/M. Not the parallel solver."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < D
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    mu_c = tl.zeros((BLOCK_D,), tl.float32)
    mu_n = tl.zeros((BLOCK_D,), tl.float32)
    mu_h = tl.zeros((BLOCK_D,), tl.float32)
    gr_i = tl.zeros((BLOCK_D,), tl.float32)
    gr_f = tl.zeros((BLOCK_D,), tl.float32)
    gr_z = tl.zeros((BLOCK_D,), tl.float32)
    gr_o = tl.zeros((BLOCK_D,), tl.float32)
    scratch = (b * TILE) * D + d
    for rev in tl.range(0, M, num_stages=1):
        m = M - 1 - rev
        if m == 0:
            if H0 is None:
                prev_c = tl.zeros((BLOCK_D,), tl.float32)
                prev_n = tl.full((BLOCK_D,), _NEG_INF, tl.float32)
                prev_h = tl.zeros((BLOCK_D,), tl.float32)
            else:
                src = b * 3 * D + d
                prev_c = tl.load(H0 + src, mask, 0.0)
                prev_n = tl.load(H0 + src + D, mask, _NEG_INF)
                prev_h = tl.load(H0 + src + 2 * D, mask, 0.0)
        else:
            src = ((b * M + m) * 3) * D + d
            prev_c = tl.load(Bound + src, mask, 0.0)
            prev_n = tl.load(Bound + src + D, mask, _NEG_INF)
            prev_h = tl.load(Bound + src + 2 * D, mask, 0.0)
        t0 = m * TILE
        t1 = tl.minimum(T, t0 + TILE)
        c, nu, h = prev_c, prev_n, prev_h
        for t in tl.range(t0, t1, num_stages=1):
            wx = ((b * T + t) * 4) * D + d
            c, nu, h = fwd_step3(
                c, nu, h,
                tl.load(WX + wx, mask, 0.0),
                tl.load(WX + wx + D, mask, 0.0),
                tl.load(WX + wx + 2 * D, mask, 0.0),
                tl.load(WX + wx + 3 * D, mask, 0.0),
                ri, rf, rz, ro,
            )
            slot = t - t0
            tl.store(SC + scratch + slot * D, c, mask)
            tl.store(SN + scratch + slot * D, nu, mask)
            tl.store(SH + scratch + slot * D, h, mask)
        length = t1 - t0
        for rev_t in tl.range(0, length, num_stages=1):
            slot = length - 1 - rev_t
            t = t0 + slot
            if slot == 0:
                prev_c_t, prev_n_t, prev_h_t = prev_c, prev_n, prev_h
            else:
                prev_c_t = tl.load(SC + scratch + (slot - 1) * D, mask, 0.0)
                prev_n_t = tl.load(SN + scratch + (slot - 1) * D, mask, _NEG_INF)
                prev_h_t = tl.load(SH + scratch + (slot - 1) * D, mask, 0.0)
            mu_h = mu_h + tl.load(DY + (b * T + t) * D + d, mask, 0.0)
            wx = ((b * T + t) * 4) * D + d
            xi = tl.load(WX + wx, mask, 0.0)
            xf = tl.load(WX + wx + D, mask, 0.0)
            xz = tl.load(WX + wx + 2 * D, mask, 0.0)
            xo = tl.load(WX + wx + 3 * D, mask, 0.0)
            packed = pred_j3(prev_c_t, prev_n_t, prev_h_t, xi, xf, xz, xo, ri, rf, rz, ro)
            j00, j01, j02 = packed[3], packed[4], packed[5]
            j10, j11, j12 = packed[6], packed[7], packed[8]
            j20, j21, j22 = packed[9], packed[10], packed[11]
            gates = gate_vjp3(
                (prev_c_t, prev_n_t, prev_h_t), (xi, xf, xz, xo), (ri, rf, rz, ro),
                (mu_c, mu_n, mu_h),
            )
            tl.store(DW + wx, gates[0], mask)
            tl.store(DW + wx + D, gates[1], mask)
            tl.store(DW + wx + 2 * D, gates[2], mask)
            tl.store(DW + wx + 3 * D, gates[3], mask)
            gr_i += gates[0] * prev_h_t
            gr_f += gates[1] * prev_h_t
            gr_z += gates[2] * prev_h_t
            gr_o += gates[3] * prev_h_t
            next_c = j00 * mu_c + j10 * mu_n + j20 * mu_h
            next_n = j01 * mu_c + j11 * mu_n + j21 * mu_h
            next_h = j02 * mu_c + j12 * mu_n + j22 * mu_h
            mu_c, mu_n, mu_h = next_c, next_n, next_h
    dst = b * 3 * D + d
    tl.store(DH0 + dst, mu_c, mask)
    tl.store(DH0 + dst + D, mu_n, mask)
    tl.store(DH0 + dst + 2 * D, mu_h, mask)
    tl.store(GR + (b * 4) * D + d, gr_i, mask)
    tl.store(GR + (b * 4 + 1) * D + d, gr_f, mask)
    tl.store(GR + (b * 4 + 2) * D + d, gr_z, mask)
    tl.store(GR + (b * 4 + 3) * D + d, gr_o, mask)


@gluon.jit
def _tile_reverse_smem_kernel(
    Bound, WX, R, H0, DY, DW, GR, DH0,
    T, M, D: gl.constexpr, TILE: gl.constexpr, BLOCK_D: gl.constexpr, WARPS: gl.constexpr,
    batch=None,
):
    """Sequential over T/M. Not the parallel solver."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    smem_c = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    smem_n = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    smem_h = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    b = gl.program_id(2).to(gl.int64) * gl.num_programs(1) + gl.program_id(1)
    if batch is not None:
        if b >= batch:
            return
    d = gl.program_id(0) * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
    mask = d < D
    ri = gl.load(R + d, mask, 0.0)
    rf = gl.load(R + D + d, mask, 0.0)
    rz = gl.load(R + 2 * D + d, mask, 0.0)
    ro = gl.load(R + 3 * D + d, mask, 0.0)
    mu_c = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    mu_n = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    mu_h = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    gr_i = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    gr_f = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    gr_z = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    gr_o = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    for rev in range(M):
        m = M - 1 - rev
        if m == 0:
            if H0 is None:
                prev_c = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
                prev_n = gl.full((BLOCK_D,), -1.0e30, gl.float32, layout=layout)
                prev_h = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
            else:
                src = b * 3 * D + d
                prev_c = gl.load(H0 + src, mask, 0.0)
                prev_n = gl.load(H0 + src + D, mask, -1.0e30)
                prev_h = gl.load(H0 + src + 2 * D, mask, 0.0)
        else:
            src = ((b * M + m) * 3) * D + d
            prev_c = gl.load(Bound + src, mask, 0.0)
            prev_n = gl.load(Bound + src + D, mask, -1.0e30)
            prev_h = gl.load(Bound + src + 2 * D, mask, 0.0)
        t0 = m * TILE
        c, nu, h = prev_c, prev_n, prev_h
        for slot in range(TILE):
            t = t0 + slot
            live = mask & (t < T)
            wx = ((b * T + t) * 4) * D + d
            nc, nn, nh = fwd_step3(
                c, nu, h,
                gl.load(WX + wx, live, 0.0),
                gl.load(WX + wx + D, live, 0.0),
                gl.load(WX + wx + 2 * D, live, 0.0),
                gl.load(WX + wx + 3 * D, live, 0.0),
                ri, rf, rz, ro,
            )
            c = gl.where(live, nc, c)
            nu = gl.where(live, nn, nu)
            h = gl.where(live, nh, h)
            idx = slot * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
            smem_c.scatter(c, idx, 0)
            smem_n.scatter(nu, idx, 0)
            smem_h.scatter(h, idx, 0)
        gl.barrier()
        for rev_t in range(TILE):
            slot = TILE - 1 - rev_t
            t = t0 + slot
            live = mask & (t < T)
            idx = gl.maximum(slot - 1, 0) * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
            prev_c_t = gl.where(slot == 0, prev_c, smem_c.gather(idx, 0))
            prev_n_t = gl.where(slot == 0, prev_n, smem_n.gather(idx, 0))
            prev_h_t = gl.where(slot == 0, prev_h, smem_h.gather(idx, 0))
            mu_h = mu_h + gl.load(DY + (b * T + t) * D + d, live, 0.0)
            wx = ((b * T + t) * 4) * D + d
            xi = gl.load(WX + wx, live, 0.0)
            xf = gl.load(WX + wx + D, live, 0.0)
            xz = gl.load(WX + wx + 2 * D, live, 0.0)
            xo = gl.load(WX + wx + 3 * D, live, 0.0)
            packed = pred_j3(prev_c_t, prev_n_t, prev_h_t, xi, xf, xz, xo, ri, rf, rz, ro)
            gates = gate_vjp3(
                (prev_c_t, prev_n_t, prev_h_t), (xi, xf, xz, xo), (ri, rf, rz, ro),
                (mu_c, mu_n, mu_h),
            )
            gl.store(DW + wx, gates[0], live)
            gl.store(DW + wx + D, gates[1], live)
            gl.store(DW + wx + 2 * D, gates[2], live)
            gl.store(DW + wx + 3 * D, gates[3], live)
            gr_i += gl.where(live, gates[0] * prev_h_t, 0.0)
            gr_f += gl.where(live, gates[1] * prev_h_t, 0.0)
            gr_z += gl.where(live, gates[2] * prev_h_t, 0.0)
            gr_o += gl.where(live, gates[3] * prev_h_t, 0.0)
            next_c = packed[3] * mu_c + packed[6] * mu_n + packed[9] * mu_h
            next_n = packed[4] * mu_c + packed[7] * mu_n + packed[10] * mu_h
            next_h = packed[5] * mu_c + packed[8] * mu_n + packed[11] * mu_h
            mu_c = gl.where(live, next_c, mu_c)
            mu_n = gl.where(live, next_n, mu_n)
            mu_h = gl.where(live, next_h, mu_h)
    dst = b * 3 * D + d
    gl.store(DH0 + dst, mu_c, mask)
    gl.store(DH0 + dst + D, mu_n, mask)
    gl.store(DH0 + dst + 2 * D, mu_h, mask)
    gl.store(GR + (b * 4) * D + d, gr_i, mask)
    gl.store(GR + (b * 4 + 1) * D + d, gr_f, mask)
    gl.store(GR + (b * 4 + 2) * D + d, gr_z, mask)
    gl.store(GR + (b * 4 + 3) * D + d, gr_o, mask)


@gluon.jit
def _tile_reverse_agg_smem_par(
    Bound, WX, R, DY, JacT, G, T, M, D: gl.constexpr, TILE: gl.constexpr, BLOCK_D: gl.constexpr,
    WARPS: gl.constexpr, batch=None,
):
    """One tile: store the trajectory in shared memory, then form ``J^T`` and local ``g``."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    smem_c = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    smem_n = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    smem_h = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    b = gl.program_id(2).to(gl.int64) * gl.num_programs(1) + gl.program_id(1)
    if batch is not None:
        if b >= batch:
            return
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    flat = gl.program_id(0)
    m = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
    mask = (m < M) & (d < D)
    src = ((b * M + m) * 3) * D + d
    prev_c = gl.load(Bound + src, mask, 0.0)
    prev_n = gl.load(Bound + src + D, mask, -1.0e30)
    prev_h = gl.load(Bound + src + 2 * D, mask, 0.0)
    ri = gl.load(R + d, mask, 0.0)
    rf = gl.load(R + D + d, mask, 0.0)
    rz = gl.load(R + 2 * D + d, mask, 0.0)
    ro = gl.load(R + 3 * D + d, mask, 0.0)
    j00 = gl.full((BLOCK_D,), 1.0, gl.float32, layout=layout)
    j01 = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    j02 = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    j10 = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    j11 = gl.full((BLOCK_D,), 1.0, gl.float32, layout=layout)
    j12 = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    j20 = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    j21 = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    j22 = gl.full((BLOCK_D,), 1.0, gl.float32, layout=layout)
    t0 = m * TILE
    c, nu, h = prev_c, prev_n, prev_h
    for slot in range(TILE):
        t = t0 + slot
        live = mask & (t < T)
        wx = ((b * T + t) * 4) * D + d
        packed = pred_j3(
            c, nu, h,
            gl.load(WX + wx, live, 0.0),
            gl.load(WX + wx + D, live, 0.0),
            gl.load(WX + wx + 2 * D, live, 0.0),
            gl.load(WX + wx + 3 * D, live, 0.0),
            ri, rf, rz, ro,
        )
        nc, nn, nh = packed[0], packed[1], packed[2]
        a00, a01, a02 = packed[3], packed[4], packed[5]
        a10, a11, a12 = packed[6], packed[7], packed[8]
        a20, a21, a22 = packed[9], packed[10], packed[11]
        n00 = a00 * j00 + a01 * j10 + a02 * j20
        n01 = a00 * j01 + a01 * j11 + a02 * j21
        n02 = a00 * j02 + a01 * j12 + a02 * j22
        n10 = a10 * j00 + a11 * j10 + a12 * j20
        n11 = a10 * j01 + a11 * j11 + a12 * j21
        n12 = a10 * j02 + a11 * j12 + a12 * j22
        n20 = a20 * j00 + a21 * j10 + a22 * j20
        n21 = a20 * j01 + a21 * j11 + a22 * j21
        n22 = a20 * j02 + a21 * j12 + a22 * j22
        c = gl.where(live, nc, c)
        nu = gl.where(live, nn, nu)
        h = gl.where(live, nh, h)
        j00 = gl.where(live, n00, j00)
        j01 = gl.where(live, n01, j01)
        j02 = gl.where(live, n02, j02)
        j10 = gl.where(live, n10, j10)
        j11 = gl.where(live, n11, j11)
        j12 = gl.where(live, n12, j12)
        j20 = gl.where(live, n20, j20)
        j21 = gl.where(live, n21, j21)
        j22 = gl.where(live, n22, j22)
        idx = slot * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
        smem_c.scatter(c, idx, 0)
        smem_n.scatter(nu, idx, 0)
        smem_h.scatter(h, idx, 0)
    gl.barrier()
    mu_c = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    mu_n = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    mu_h = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    for rev_t in range(TILE):
        slot = TILE - 1 - rev_t
        t = t0 + slot
        live = mask & (t < T)
        idx = gl.maximum(slot - 1, 0) * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
        prev_c_t = gl.where(slot == 0, prev_c, smem_c.gather(idx, 0))
        prev_n_t = gl.where(slot == 0, prev_n, smem_n.gather(idx, 0))
        prev_h_t = gl.where(slot == 0, prev_h, smem_h.gather(idx, 0))
        mu_h = mu_h + gl.load(DY + (b * T + t) * D + d, live, 0.0)
        wx = ((b * T + t) * 4) * D + d
        packed = pred_j3(
            prev_c_t, prev_n_t, prev_h_t,
            gl.load(WX + wx, live, 0.0),
            gl.load(WX + wx + D, live, 0.0),
            gl.load(WX + wx + 2 * D, live, 0.0),
            gl.load(WX + wx + 3 * D, live, 0.0),
            ri, rf, rz, ro,
        )
        next_c = packed[3] * mu_c + packed[6] * mu_n + packed[9] * mu_h
        next_n = packed[4] * mu_c + packed[7] * mu_n + packed[10] * mu_h
        next_h = packed[5] * mu_c + packed[8] * mu_n + packed[11] * mu_h
        mu_c = gl.where(live, next_c, mu_c)
        mu_n = gl.where(live, next_n, mu_n)
        mu_h = gl.where(live, next_h, mu_h)
    jdst = ((b * M + m) * 9) * D + d
    gl.store(JacT + jdst + 0 * D, j00, mask)
    gl.store(JacT + jdst + 1 * D, j10, mask)
    gl.store(JacT + jdst + 2 * D, j20, mask)
    gl.store(JacT + jdst + 3 * D, j01, mask)
    gl.store(JacT + jdst + 4 * D, j11, mask)
    gl.store(JacT + jdst + 5 * D, j21, mask)
    gl.store(JacT + jdst + 6 * D, j02, mask)
    gl.store(JacT + jdst + 7 * D, j12, mask)
    gl.store(JacT + jdst + 8 * D, j22, mask)
    gdst = ((b * M + m) * 3) * D + d
    gl.store(G + gdst, mu_c, mask)
    gl.store(G + gdst + D, mu_n, mask)
    gl.store(G + gdst + 2 * D, mu_h, mask)


@gluon.jit
def _tile_reverse_vjp_smem_par(
    Bound, WX, R, DY, MuIn, DW, GR, T, M, D: gl.constexpr, TILE: gl.constexpr, BLOCK_D: gl.constexpr,
    WARPS: gl.constexpr, batch=None,
):
    """VJP of one tile from shared-memory states. Incoming adjoint is the next tile boundary."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    smem_c = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    smem_n = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    smem_h = gl.allocate_shared_memory(gl.float32, [TILE * BLOCK_D], shared)
    b = gl.program_id(2).to(gl.int64) * gl.num_programs(1) + gl.program_id(1)
    if batch is not None:
        if b >= batch:
            return
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    flat = gl.program_id(0)
    m = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
    mask = (m < M) & (d < D)
    src = ((b * M + m) * 3) * D + d
    prev_c = gl.load(Bound + src, mask, 0.0)
    prev_n = gl.load(Bound + src + D, mask, -1.0e30)
    prev_h = gl.load(Bound + src + 2 * D, mask, 0.0)
    ri = gl.load(R + d, mask, 0.0)
    rf = gl.load(R + D + d, mask, 0.0)
    rz = gl.load(R + 2 * D + d, mask, 0.0)
    ro = gl.load(R + 3 * D + d, mask, 0.0)
    has_next = mask & (m + 1 < M)
    ms = ((b * M + m + 1) * 3) * D + d
    mu_c = gl.load(MuIn + ms, has_next, 0.0)
    mu_n = gl.load(MuIn + ms + D, has_next, 0.0)
    mu_h = gl.load(MuIn + ms + 2 * D, has_next, 0.0)
    t0 = m * TILE
    c, nu, h = prev_c, prev_n, prev_h
    for slot in range(TILE):
        t = t0 + slot
        live = mask & (t < T)
        wx = ((b * T + t) * 4) * D + d
        nc, nn, nh = fwd_step3(
            c, nu, h,
            gl.load(WX + wx, live, 0.0),
            gl.load(WX + wx + D, live, 0.0),
            gl.load(WX + wx + 2 * D, live, 0.0),
            gl.load(WX + wx + 3 * D, live, 0.0),
            ri, rf, rz, ro,
        )
        c = gl.where(live, nc, c)
        nu = gl.where(live, nn, nu)
        h = gl.where(live, nh, h)
        idx = slot * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
        smem_c.scatter(c, idx, 0)
        smem_n.scatter(nu, idx, 0)
        smem_h.scatter(h, idx, 0)
    gl.barrier()
    gr_i = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    gr_f = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    gr_z = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    gr_o = gl.zeros((BLOCK_D,), gl.float32, layout=layout)
    for rev_t in range(TILE):
        slot = TILE - 1 - rev_t
        t = t0 + slot
        live = mask & (t < T)
        idx = gl.maximum(slot - 1, 0) * BLOCK_D + gl.arange(0, BLOCK_D, layout=layout)
        prev_c_t = gl.where(slot == 0, prev_c, smem_c.gather(idx, 0))
        prev_n_t = gl.where(slot == 0, prev_n, smem_n.gather(idx, 0))
        prev_h_t = gl.where(slot == 0, prev_h, smem_h.gather(idx, 0))
        mu_h = mu_h + gl.load(DY + (b * T + t) * D + d, live, 0.0)
        wx = ((b * T + t) * 4) * D + d
        xi = gl.load(WX + wx, live, 0.0)
        xf = gl.load(WX + wx + D, live, 0.0)
        xz = gl.load(WX + wx + 2 * D, live, 0.0)
        xo = gl.load(WX + wx + 3 * D, live, 0.0)
        packed = pred_j3(prev_c_t, prev_n_t, prev_h_t, xi, xf, xz, xo, ri, rf, rz, ro)
        gates = gate_vjp3(
            (prev_c_t, prev_n_t, prev_h_t), (xi, xf, xz, xo), (ri, rf, rz, ro),
            (mu_c, mu_n, mu_h),
        )
        gl.store(DW + wx, gates[0], live)
        gl.store(DW + wx + D, gates[1], live)
        gl.store(DW + wx + 2 * D, gates[2], live)
        gl.store(DW + wx + 3 * D, gates[3], live)
        gr_i += gl.where(live, gates[0] * prev_h_t, 0.0)
        gr_f += gl.where(live, gates[1] * prev_h_t, 0.0)
        gr_z += gl.where(live, gates[2] * prev_h_t, 0.0)
        gr_o += gl.where(live, gates[3] * prev_h_t, 0.0)
        next_c = packed[3] * mu_c + packed[6] * mu_n + packed[9] * mu_h
        next_n = packed[4] * mu_c + packed[7] * mu_n + packed[10] * mu_h
        next_h = packed[5] * mu_c + packed[8] * mu_n + packed[11] * mu_h
        mu_c = gl.where(live, next_c, mu_c)
        mu_n = gl.where(live, next_n, mu_n)
        mu_h = gl.where(live, next_h, mu_h)
    gl.store(GR + ((b * M + m) * 4) * D + d, gr_i, mask)
    gl.store(GR + ((b * M + m) * 4 + 1) * D + d, gr_f, mask)
    gl.store(GR + ((b * M + m) * 4 + 2) * D + d, gr_z, mask)
    gl.store(GR + ((b * M + m) * 4 + 3) * D + d, gr_o, mask)


def tile_reverse_par(bound, wx, dy, r, h0=None, *, tile=TILE):
    """Parallel reverse: tile aggregates, reverse scan of mu, tile VJP."""
    from pararnn.kernels.slstm3_scan_par import incl_scan3_par

    b, m, slots, d = bound.shape
    t = wx.shape[1]
    bound, wx, dy, r = bound.contiguous(), wx.contiguous(), dy.contiguous(), r.contiguous()
    if h0 is not None:
        bound = bound.clone()
        bound[:, 0] = h0
    dw = wx.new_empty(wx.shape)
    jac_t = wx.new_empty(b, m, 9, d)
    g = wx.new_empty(b, m, SLSTM3_SLOTS, d)
    block = 64
    warps = 2
    d_tiles = triton.cdiv(d, block)
    with torch.cuda.device(bound.device):
        _tile_reverse_agg_smem_par[_batch_grid(m * d_tiles, b)](
            bound, wx, r, dy, jac_t, g, t, m, d, TILE=tile, BLOCK_D=block, WARPS=warps, batch=b,
            num_warps=warps,
        )
        jac_rev = jac_t.flip(1).contiguous()
        g_rev = g.flip(1).contiguous()
        _, mu_rev = incl_scan3_par(jac_rev, g_rev)
        mu_in = mu_rev.flip(1).contiguous()
        gr_tiles = wx.new_empty(b, m, 4, d)
        _tile_reverse_vjp_smem_par[_batch_grid(m * d_tiles, b)](
            bound, wx, r, dy, mu_in, dw, gr_tiles, t, m, d, TILE=tile, BLOCK_D=block, WARPS=warps, batch=b,
            num_warps=warps,
        )
    gr = gr_tiles.sum(1)
    dh0 = mu_in[:, 0].contiguous()
    return dw, gr, dh0


def tile_reverse(bound, wx, dy, r, h0=None, *, tile=TILE, mode="parallel"):
    """Return dWX, per-batch dR and dh0 from tile-input boundaries."""
    if mode not in ("parallel", "seq_fast"):
        raise ValueError('mode must be "parallel" or "seq_fast"')
    b, m, slots, d = bound.shape
    t = wx.shape[1]
    if slots != SLSTM3_SLOTS or m != n_tiles(t, tile) or wx.shape != (b, t, 4 * d):
        raise ValueError("Expected tile boundaries [B,M,3,D] and gates [B,T,4D]")
    if dy.shape != (b, t, d) or r.shape != (4, d):
        raise ValueError("Expected hidden gradient [B,T,D] and weights [4,D]")
    for x in (bound, wx, dy, r, h0):
        if x is not None and (not x.is_cuda or x.dtype != torch.float32 or x.device != bound.device):
            raise ValueError("Tile reverse requires FP32 tensors on one CUDA device")
    if mode == "parallel":
        return tile_reverse_par(bound, wx, dy, r, h0, tile=tile)
    bound, wx, dy, r = bound.contiguous(), wx.contiguous(), dy.contiguous(), r.contiguous()
    h0_ptr = None if h0 is None else h0.contiguous()
    dw = wx.new_empty(wx.shape)
    gr = wx.new_empty(b, 4, d)
    dh0 = wx.new_empty(b, SLSTM3_SLOTS, d)
    block = 64
    warps = 2
    with torch.cuda.device(bound.device):
        _tile_reverse_smem_kernel[_batch_grid(triton.cdiv(d, block), b)](
            bound, wx, r, h0_ptr, dy, dw, gr, dh0,
            t, m, d, TILE=tile, BLOCK_D=block, WARPS=warps, batch=b,
            num_warps=warps,
        )
    return dw, gr, dh0


def reverse(cell, wx, dy, bound, r, h0=None, *, tile=TILE, mode="parallel"):
    """Return dWX, masked dR, db and dh0 from tile-input boundaries."""
    dw, gr, dh0 = tile_reverse(bound, wx, dy, r, h0, tile=tile, mode=mode)
    dr = gr.sum(0)
    if cell.max_recurrent_norm is not None:
        dr *= cell.R.abs() <= cell.max_recurrent_norm
    return dw, dr, dw.sum((0, 1)), dh0
