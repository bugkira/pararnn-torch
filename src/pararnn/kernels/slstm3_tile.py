"""Tile-exact Newton for canonical three-slot sLSTM.

Time is cut into tiles of ``TILE`` tokens. Newton updates only the free
tile inputs ``S_bd[1:]``. Inside a tile the cell is unrolled exactly, so
the nonlinear residual lives on the tile boundaries.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from pararnn.kernels.picard_stream import _batch_grid, _batch_row
from pararnn.kernels.slstm3_pred import fwd_step3, pred_j3
from pararnn.kernels.slstm_register import ResidualWorkspace
from pararnn.layout import SLSTM3_NEG_INF, SLSTM3_SLOTS

TILE = 32
BLOCK_D = 32
_NEG_INF = tl.constexpr(SLSTM3_NEG_INF)


def n_tiles(time: int, tile: int = TILE) -> int:
    return (time + tile - 1) // tile


@triton.jit
def _tile_channel(D: tl.constexpr, BLOCK_D: tl.constexpr):
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    flat = tl.program_id(0)
    tile = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    return tile, d, d < D


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _gather_kernel(
    States, H0, Bound, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    m, d, mask = _tile_channel(D, BLOCK_D)
    out = ((b * M + m) * 3) * D + d
    if m == 0:
        if H0 is None:
            tl.store(Bound + out, 0.0, mask)
            tl.store(Bound + out + D, _NEG_INF, mask)
            tl.store(Bound + out + 2 * D, 0.0, mask)
        else:
            src = b * 3 * D + d
            tl.store(Bound + out, tl.load(H0 + src, mask, 0.0), mask)
            tl.store(Bound + out + D, tl.load(H0 + src + D, mask, _NEG_INF), mask)
            tl.store(Bound + out + 2 * D, tl.load(H0 + src + 2 * D, mask, 0.0), mask)
    else:
        t = m * TILE - 1
        src = ((b * T + t) * 3) * D + d
        tl.store(Bound + out, tl.load(States + src, mask, 0.0), mask)
        tl.store(Bound + out + D, tl.load(States + src + D, mask, _NEG_INF), mask)
        tl.store(Bound + out + 2 * D, tl.load(States + src + 2 * D, mask, 0.0), mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _tile_agg_kernel(
    Bound, WX, R, Jac, Resid, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    m, d, mask = _tile_channel(D, BLOCK_D)
    src = ((b * M + m) * 3) * D + d
    c = tl.load(Bound + src, mask, 0.0)
    nu = tl.load(Bound + src + D, mask, _NEG_INF)
    h = tl.load(Bound + src + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    j00 = tl.full((BLOCK_D,), 1.0, tl.float32)
    j01 = tl.zeros((BLOCK_D,), tl.float32)
    j02 = tl.zeros((BLOCK_D,), tl.float32)
    j10 = tl.zeros((BLOCK_D,), tl.float32)
    j11 = tl.full((BLOCK_D,), 1.0, tl.float32)
    j12 = tl.zeros((BLOCK_D,), tl.float32)
    j20 = tl.zeros((BLOCK_D,), tl.float32)
    j21 = tl.zeros((BLOCK_D,), tl.float32)
    j22 = tl.full((BLOCK_D,), 1.0, tl.float32)
    t0 = m * TILE
    t1 = tl.minimum(T, t0 + TILE)
    for t in tl.range(t0, t1, num_stages=1):
        wx = ((b * T + t) * 4) * D + d
        c, nu, h, a00, a01, a02, a10, a11, a12, a20, a21, a22 = pred_j3(
            c, nu, h,
            tl.load(WX + wx, mask, 0.0),
            tl.load(WX + wx + D, mask, 0.0),
            tl.load(WX + wx + 2 * D, mask, 0.0),
            tl.load(WX + wx + 3 * D, mask, 0.0),
            ri, rf, rz, ro,
        )
        n00 = a00 * j00 + a01 * j10 + a02 * j20
        n01 = a00 * j01 + a01 * j11 + a02 * j21
        n02 = a00 * j02 + a01 * j12 + a02 * j22
        n10 = a10 * j00 + a11 * j10 + a12 * j20
        n11 = a10 * j01 + a11 * j11 + a12 * j21
        n12 = a10 * j02 + a11 * j12 + a12 * j22
        n20 = a20 * j00 + a21 * j10 + a22 * j20
        n21 = a20 * j01 + a21 * j11 + a22 * j21
        n22 = a20 * j02 + a21 * j12 + a22 * j22
        j00, j01, j02 = n00, n01, n02
        j10, j11, j12 = n10, n11, n12
        j20, j21, j22 = n20, n21, n22
    nxt = ((b * M + m + 1) * 3) * D + d
    dst = ((b * (M - 1) + m) * 3) * D + d
    tl.store(Resid + dst, c - tl.load(Bound + nxt, mask, 0.0), mask)
    tl.store(Resid + dst + D, nu - tl.load(Bound + nxt + D, mask, 0.0), mask)
    tl.store(Resid + dst + 2 * D, h - tl.load(Bound + nxt + 2 * D, mask, 0.0), mask)
    jdst = ((b * (M - 1) + m) * 9) * D + d
    tl.store(Jac + jdst + 0 * D, j00, mask)
    tl.store(Jac + jdst + 1 * D, j01, mask)
    tl.store(Jac + jdst + 2 * D, j02, mask)
    tl.store(Jac + jdst + 3 * D, j10, mask)
    tl.store(Jac + jdst + 4 * D, j11, mask)
    tl.store(Jac + jdst + 5 * D, j12, mask)
    tl.store(Jac + jdst + 6 * D, j20, mask)
    tl.store(Jac + jdst + 7 * D, j21, mask)
    tl.store(Jac + jdst + 8 * D, j22, mask)


@triton.jit
def _project_bounds(Bound, WX, R, b, d, mask, T, M, D: tl.constexpr, TILE: tl.constexpr):
    """Sequential over T/M. Not the parallel solver.

    Clamp free tile inputs: c̄ and h in [-1, 1], ν inside the reachable box.
    """
    ri = tl.load(R + d, mask, 0.0)
    rad = tl.abs(ri)
    run_max = tl.zeros_like(ri) - 1.0e30
    for t in tl.range(0, T, num_stages=1):
        zi = tl.load(WX + ((b * T + t) * 4) * D + d, mask, 0.0)
        run_max = tl.maximum(run_max, zi + rad)
        at_bound = ((t + 1) % TILE) == 0
        m = (t + 1) // TILE
        free = at_bound & (m < M) & mask
        src = ((b * M + m) * 3) * D + d
        c = tl.load(Bound + src, free, 0.0)
        nu = tl.load(Bound + src + D, free, 0.0)
        h = tl.load(Bound + src + 2 * D, free, 0.0)
        zmin = zi - rad
        upper = run_max + tl.log((t + 1).to(tl.float32))
        tl.store(Bound + src, tl.minimum(tl.maximum(c, -1.0), 1.0), free)
        tl.store(Bound + src + D, tl.minimum(tl.maximum(nu, zmin), upper), free)
        tl.store(Bound + src + 2 * D, tl.minimum(tl.maximum(h, -1.0), 1.0), free)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _project_bound_kernel(
    Bound, WX, R, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    """Sequential over T/M. Not the parallel solver.

    Walks the full sequence to rebuild the running max before clamping bounds.
    """
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    _project_bounds(Bound, WX, R, b, d, d < D, T, M, D, TILE)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_apply_kernel(
    Bound, Jac, Resid, M, D: tl.constexpr, omega, BLOCK_D: tl.constexpr, batch=None,
):
    """Sequential over T/M. Not the parallel solver.

    Inclusive monoid scan and boundary update. Prefix stays in registers.
    """
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < D
    n = M - 1
    base = (b * n * 3) * D + d
    dc = tl.load(Resid + base, mask, 0.0)
    dn = tl.load(Resid + base + D, mask, 0.0)
    dh = tl.load(Resid + base + 2 * D, mask, 0.0)
    jbase = (b * n * 9) * D + d
    a00 = tl.load(Jac + jbase + 0 * D, mask, 1.0)
    a01 = tl.load(Jac + jbase + 1 * D, mask, 0.0)
    a02 = tl.load(Jac + jbase + 2 * D, mask, 0.0)
    a10 = tl.load(Jac + jbase + 3 * D, mask, 0.0)
    a11 = tl.load(Jac + jbase + 4 * D, mask, 1.0)
    a12 = tl.load(Jac + jbase + 5 * D, mask, 0.0)
    a20 = tl.load(Jac + jbase + 6 * D, mask, 0.0)
    a21 = tl.load(Jac + jbase + 7 * D, mask, 0.0)
    a22 = tl.load(Jac + jbase + 8 * D, mask, 1.0)
    dst = ((b * M + 1) * 3) * D + d
    tl.store(Bound + dst, tl.load(Bound + dst, mask, 0.0) + omega * dc, mask)
    tl.store(Bound + dst + D, tl.load(Bound + dst + D, mask, 0.0) + omega * dn, mask)
    tl.store(Bound + dst + 2 * D, tl.load(Bound + dst + 2 * D, mask, 0.0) + omega * dh, mask)
    for m in tl.range(1, n, num_stages=1):
        rbase = ((b * n + m) * 3) * D + d
        uc = tl.load(Resid + rbase, mask, 0.0)
        un = tl.load(Resid + rbase + D, mask, 0.0)
        uh = tl.load(Resid + rbase + 2 * D, mask, 0.0)
        jb = ((b * n + m) * 9) * D + d
        j00 = tl.load(Jac + jb + 0 * D, mask, 1.0)
        j01 = tl.load(Jac + jb + 1 * D, mask, 0.0)
        j02 = tl.load(Jac + jb + 2 * D, mask, 0.0)
        j10 = tl.load(Jac + jb + 3 * D, mask, 0.0)
        j11 = tl.load(Jac + jb + 4 * D, mask, 1.0)
        j12 = tl.load(Jac + jb + 5 * D, mask, 0.0)
        j20 = tl.load(Jac + jb + 6 * D, mask, 0.0)
        j21 = tl.load(Jac + jb + 7 * D, mask, 0.0)
        j22 = tl.load(Jac + jb + 8 * D, mask, 1.0)
        nc = j00 * dc + j01 * dn + j02 * dh + uc
        nn = j10 * dc + j11 * dn + j12 * dh + un
        nh = j20 * dc + j21 * dn + j22 * dh + uh
        n00 = j00 * a00 + j01 * a10 + j02 * a20
        n01 = j00 * a01 + j01 * a11 + j02 * a21
        n02 = j00 * a02 + j01 * a12 + j02 * a22
        n10 = j10 * a00 + j11 * a10 + j12 * a20
        n11 = j10 * a01 + j11 * a11 + j12 * a21
        n12 = j10 * a02 + j11 * a12 + j12 * a22
        n20 = j20 * a00 + j21 * a10 + j22 * a20
        n21 = j20 * a01 + j21 * a11 + j22 * a21
        n22 = j20 * a02 + j21 * a12 + j22 * a22
        dc, dn, dh = nc, nn, nh
        a00, a01, a02 = n00, n01, n02
        a10, a11, a12 = n10, n11, n12
        a20, a21, a22 = n20, n21, n22
        dst = ((b * M + m + 1) * 3) * D + d
        tl.store(Bound + dst, tl.load(Bound + dst, mask, 0.0) + omega * dc, mask)
        tl.store(Bound + dst + D, tl.load(Bound + dst + D, mask, 0.0) + omega * dn, mask)
        tl.store(Bound + dst + 2 * D, tl.load(Bound + dst + 2 * D, mask, 0.0) + omega * dh, mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _materialize_kernel(
    Bound, WX, R, Out, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    m, d, mask = _tile_channel(D, BLOCK_D)
    src = ((b * M + m) * 3) * D + d
    c = tl.load(Bound + src, mask, 0.0)
    nu = tl.load(Bound + src + D, mask, _NEG_INF)
    h = tl.load(Bound + src + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    t0 = m * TILE
    t1 = tl.minimum(T, t0 + TILE)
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
        tl.store(Out + (b * T + t) * D + d, h, mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _boundary_residual_kernel(
    Bound, WX, R, H0, Peak, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr,
    n_dtiles, batch=None,
):
    """Sequential over T/M. Not the parallel solver.

    Pointwise residual by unrolling tiles from boundaries, without a stored trajectory.
    """
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d_tile = tl.program_id(0)
    d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < D
    if H0 is None:
        prev_c = tl.zeros((BLOCK_D,), tl.float32)
        prev_n = tl.full((BLOCK_D,), _NEG_INF, tl.float32)
        prev_h = tl.zeros((BLOCK_D,), tl.float32)
    else:
        src = b * 3 * D + d
        prev_c = tl.load(H0 + src, mask, 0.0)
        prev_n = tl.load(H0 + src + D, mask, _NEG_INF)
        prev_h = tl.load(H0 + src + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    peak = tl.zeros((BLOCK_D,), tl.float32)
    hit_nan = tl.zeros((BLOCK_D,), tl.int1)
    for m in tl.range(0, M, num_stages=1):
        src = ((b * M + m) * 3) * D + d
        c = tl.load(Bound + src, mask, 0.0)
        nu = tl.load(Bound + src + D, mask, _NEG_INF)
        h = tl.load(Bound + src + 2 * D, mask, 0.0)
        t0 = m * TILE
        t1 = tl.minimum(T, t0 + TILE)
        for t in tl.range(t0, t1, num_stages=1):
            wx = ((b * T + t) * 4) * D + d
            zi = tl.load(WX + wx, mask, 0.0)
            zf = tl.load(WX + wx + D, mask, 0.0)
            zz = tl.load(WX + wx + 2 * D, mask, 0.0)
            zo = tl.load(WX + wx + 3 * D, mask, 0.0)
            c, nu, h = fwd_step3(c, nu, h, zi, zf, zz, zo, ri, rf, rz, ro)
            rc, rn, rh = fwd_step3(prev_c, prev_n, prev_h, zi, zf, zz, zo, ri, rf, rz, ro)
            err = tl.maximum(tl.abs(rc - c), tl.maximum(tl.abs(rn - nu), tl.abs(rh - h)))
            hit_nan = hit_nan | (mask & (err != err))
            peak = tl.maximum(peak, tl.where(mask & (err == err), err, 0.0))
            prev_c, prev_n, prev_h = c, nu, h
    stored = tl.max(peak, 0)
    stored = tl.where(tl.max(hit_nan.to(tl.int32), 0) != 0, float("nan"), stored)
    tl.store(Peak + b * n_dtiles + d_tile, stored)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _residual_kernel(
    States, WX, R, H0, Peak, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr,
    n_dtiles, batch=None,
):
    """Pointwise residual, one tile per program. ``prev`` is the materialized state."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    m, d, mask = _tile_channel(D, BLOCK_D)
    d_tile = tl.program_id(0) % n_dtiles
    if m == 0:
        if H0 is None:
            c = tl.zeros((BLOCK_D,), tl.float32)
            nu = tl.full((BLOCK_D,), _NEG_INF, tl.float32)
            h = tl.zeros((BLOCK_D,), tl.float32)
        else:
            src = b * 3 * D + d
            c = tl.load(H0 + src, mask, 0.0)
            nu = tl.load(H0 + src + D, mask, _NEG_INF)
            h = tl.load(H0 + src + 2 * D, mask, 0.0)
    else:
        prev = ((b * T + (m * TILE - 1)) * 3) * D + d
        c = tl.load(States + prev, mask, 0.0)
        nu = tl.load(States + prev + D, mask, _NEG_INF)
        h = tl.load(States + prev + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    peak = tl.zeros((BLOCK_D,), tl.float32)
    hit_nan = tl.zeros((BLOCK_D,), tl.int1)
    t0 = m * TILE
    t1 = tl.minimum(T, t0 + TILE)
    for t in tl.range(t0, t1, num_stages=1):
        wx = ((b * T + t) * 4) * D + d
        pc, pn, ph = fwd_step3(
            c, nu, h,
            tl.load(WX + wx, mask, 0.0),
            tl.load(WX + wx + D, mask, 0.0),
            tl.load(WX + wx + 2 * D, mask, 0.0),
            tl.load(WX + wx + 3 * D, mask, 0.0),
            ri, rf, rz, ro,
        )
        dst = ((b * T + t) * 3) * D + d
        c = tl.load(States + dst, mask, 0.0)
        nu = tl.load(States + dst + D, mask, _NEG_INF)
        h = tl.load(States + dst + 2 * D, mask, 0.0)
        err = tl.maximum(tl.abs(pc - c), tl.maximum(tl.abs(pn - nu), tl.abs(ph - h)))
        hit_nan = hit_nan | (mask & (err != err))
        peak = tl.maximum(peak, tl.where(mask & (err == err), err, 0.0))
    stored = tl.max(peak, 0)
    stored = tl.where(tl.max(hit_nan.to(tl.int32), 0) != 0, float("nan"), stored)
    tl.store(Peak + (b * M + m) * n_dtiles + d_tile, stored)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _fused_materialize_residual_kernel(
    Bound, WX, R, H0, Out, Peak, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr,
    n_dtiles, batch=None,
):
    """Sequential over T/M. Not the parallel solver.

    Materialize every tile and measure the pointwise residual in one walk.
    """
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d_tile = tl.program_id(0)
    d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < D
    if H0 is None:
        prev_c = tl.zeros((BLOCK_D,), tl.float32)
        prev_n = tl.full((BLOCK_D,), _NEG_INF, tl.float32)
        prev_h = tl.zeros((BLOCK_D,), tl.float32)
    else:
        src = b * 3 * D + d
        prev_c = tl.load(H0 + src, mask, 0.0)
        prev_n = tl.load(H0 + src + D, mask, _NEG_INF)
        prev_h = tl.load(H0 + src + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    peak = tl.zeros((BLOCK_D,), tl.float32)
    hit_nan = tl.zeros((BLOCK_D,), tl.int1)
    for m in tl.range(0, M, num_stages=1):
        src = ((b * M + m) * 3) * D + d
        c = tl.load(Bound + src, mask, 0.0)
        nu = tl.load(Bound + src + D, mask, _NEG_INF)
        h = tl.load(Bound + src + 2 * D, mask, 0.0)
        t0 = m * TILE
        t1 = tl.minimum(T, t0 + TILE)
        for t in tl.range(t0, t1, num_stages=1):
            wx = ((b * T + t) * 4) * D + d
            zi = tl.load(WX + wx, mask, 0.0)
            zf = tl.load(WX + wx + D, mask, 0.0)
            zz = tl.load(WX + wx + 2 * D, mask, 0.0)
            zo = tl.load(WX + wx + 3 * D, mask, 0.0)
            c, nu, h = fwd_step3(c, nu, h, zi, zf, zz, zo, ri, rf, rz, ro)
            rc, rn, rh = fwd_step3(prev_c, prev_n, prev_h, zi, zf, zz, zo, ri, rf, rz, ro)
            tl.store(Out + (b * T + t) * D + d, h, mask)
            err = tl.maximum(tl.abs(rc - c), tl.maximum(tl.abs(rn - nu), tl.abs(rh - h)))
            hit_nan = hit_nan | (mask & (err != err))
            peak = tl.maximum(peak, tl.where(mask & (err == err), err, 0.0))
            prev_c, prev_n, prev_h = c, nu, h
    stored = tl.max(peak, 0)
    stored = tl.where(tl.max(hit_nan.to(tl.int32), 0) != 0, float("nan"), stored)
    tl.store(Peak + b * n_dtiles + d_tile, stored)


@triton.jit(do_not_specialize=["batch", "T", "M"], do_not_specialize_on_alignment=["batch"])
def _fused_seq_kernel(
    WX, R, H0, Bound, Prefix, Out, Peak, T, M, steps, D: tl.constexpr, TILE: tl.constexpr,
    BLOCK_D: tl.constexpr, omega, n_dtiles, batch=None,
):
    """Sequential over T/M. Not the parallel solver.

    One channel tile: Newton steps from tile boundaries, then materialize h.
    """
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d_tile = tl.program_id(0)
    d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = d < D
    if H0 is None:
        prev_c = tl.zeros((BLOCK_D,), tl.float32)
        prev_n = tl.full((BLOCK_D,), _NEG_INF, tl.float32)
        prev_h = tl.zeros((BLOCK_D,), tl.float32)
    else:
        src = b * 3 * D + d
        prev_c = tl.load(H0 + src, mask, 0.0)
        prev_n = tl.load(H0 + src + D, mask, _NEG_INF)
        prev_h = tl.load(H0 + src + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    n_free = M - 1
    for _step in tl.range(steps, num_stages=1):
        if n_free > 0:
            src = (b * M * 3) * D + d
            c = tl.load(Bound + src, mask, 0.0)
            nu = tl.load(Bound + src + D, mask, _NEG_INF)
            h = tl.load(Bound + src + 2 * D, mask, 0.0)
            j00 = tl.full((BLOCK_D,), 1.0, tl.float32)
            j01 = tl.zeros((BLOCK_D,), tl.float32)
            j02 = tl.zeros((BLOCK_D,), tl.float32)
            j10 = tl.zeros((BLOCK_D,), tl.float32)
            j11 = tl.full((BLOCK_D,), 1.0, tl.float32)
            j12 = tl.zeros((BLOCK_D,), tl.float32)
            j20 = tl.zeros((BLOCK_D,), tl.float32)
            j21 = tl.zeros((BLOCK_D,), tl.float32)
            j22 = tl.full((BLOCK_D,), 1.0, tl.float32)
            t1 = tl.minimum(T, TILE)
            for t in tl.range(0, t1, num_stages=1):
                wx = ((b * T + t) * 4) * D + d
                c, nu, h, p00, p01, p02, p10, p11, p12, p20, p21, p22 = pred_j3(
                    c, nu, h,
                    tl.load(WX + wx, mask, 0.0),
                    tl.load(WX + wx + D, mask, 0.0),
                    tl.load(WX + wx + 2 * D, mask, 0.0),
                    tl.load(WX + wx + 3 * D, mask, 0.0),
                    ri, rf, rz, ro,
                )
                n00 = p00 * j00 + p01 * j10 + p02 * j20
                n01 = p00 * j01 + p01 * j11 + p02 * j21
                n02 = p00 * j02 + p01 * j12 + p02 * j22
                n10 = p10 * j00 + p11 * j10 + p12 * j20
                n11 = p10 * j01 + p11 * j11 + p12 * j21
                n12 = p10 * j02 + p11 * j12 + p12 * j22
                n20 = p20 * j00 + p21 * j10 + p22 * j20
                n21 = p20 * j01 + p21 * j11 + p22 * j21
                n22 = p20 * j02 + p21 * j12 + p22 * j22
                j00, j01, j02 = n00, n01, n02
                j10, j11, j12 = n10, n11, n12
                j20, j21, j22 = n20, n21, n22
            nxt = ((b * M + 1) * 3) * D + d
            dc = c - tl.load(Bound + nxt, mask, 0.0)
            dn = nu - tl.load(Bound + nxt + D, mask, 0.0)
            dh = h - tl.load(Bound + nxt + 2 * D, mask, 0.0)
            a00, a01, a02 = j00, j01, j02
            a10, a11, a12 = j10, j11, j12
            a20, a21, a22 = j20, j21, j22
            pbase = (b * n_free * 3) * D + d
            tl.store(Prefix + pbase, dc, mask)
            tl.store(Prefix + pbase + D, dn, mask)
            tl.store(Prefix + pbase + 2 * D, dh, mask)
            for m in tl.range(1, n_free, num_stages=1):
                src = ((b * M + m) * 3) * D + d
                c = tl.load(Bound + src, mask, 0.0)
                nu = tl.load(Bound + src + D, mask, _NEG_INF)
                h = tl.load(Bound + src + 2 * D, mask, 0.0)
                j00 = tl.full((BLOCK_D,), 1.0, tl.float32)
                j01 = tl.zeros((BLOCK_D,), tl.float32)
                j02 = tl.zeros((BLOCK_D,), tl.float32)
                j10 = tl.zeros((BLOCK_D,), tl.float32)
                j11 = tl.full((BLOCK_D,), 1.0, tl.float32)
                j12 = tl.zeros((BLOCK_D,), tl.float32)
                j20 = tl.zeros((BLOCK_D,), tl.float32)
                j21 = tl.zeros((BLOCK_D,), tl.float32)
                j22 = tl.full((BLOCK_D,), 1.0, tl.float32)
                t0 = m * TILE
                t1 = tl.minimum(T, t0 + TILE)
                for t in tl.range(t0, t1, num_stages=1):
                    wx = ((b * T + t) * 4) * D + d
                    c, nu, h, p00, p01, p02, p10, p11, p12, p20, p21, p22 = pred_j3(
                        c, nu, h,
                        tl.load(WX + wx, mask, 0.0),
                        tl.load(WX + wx + D, mask, 0.0),
                        tl.load(WX + wx + 2 * D, mask, 0.0),
                        tl.load(WX + wx + 3 * D, mask, 0.0),
                        ri, rf, rz, ro,
                    )
                    n00 = p00 * j00 + p01 * j10 + p02 * j20
                    n01 = p00 * j01 + p01 * j11 + p02 * j21
                    n02 = p00 * j02 + p01 * j12 + p02 * j22
                    n10 = p10 * j00 + p11 * j10 + p12 * j20
                    n11 = p10 * j01 + p11 * j11 + p12 * j21
                    n12 = p10 * j02 + p11 * j12 + p12 * j22
                    n20 = p20 * j00 + p21 * j10 + p22 * j20
                    n21 = p20 * j01 + p21 * j11 + p22 * j21
                    n22 = p20 * j02 + p21 * j12 + p22 * j22
                    j00, j01, j02 = n00, n01, n02
                    j10, j11, j12 = n10, n11, n12
                    j20, j21, j22 = n20, n21, n22
                nxt = ((b * M + m + 1) * 3) * D + d
                uc = c - tl.load(Bound + nxt, mask, 0.0)
                un = nu - tl.load(Bound + nxt + D, mask, 0.0)
                uh = h - tl.load(Bound + nxt + 2 * D, mask, 0.0)
                nc = j00 * dc + j01 * dn + j02 * dh + uc
                nn = j10 * dc + j11 * dn + j12 * dh + un
                nh = j20 * dc + j21 * dn + j22 * dh + uh
                n00 = j00 * a00 + j01 * a10 + j02 * a20
                n01 = j00 * a01 + j01 * a11 + j02 * a21
                n02 = j00 * a02 + j01 * a12 + j02 * a22
                n10 = j10 * a00 + j11 * a10 + j12 * a20
                n11 = j10 * a01 + j11 * a11 + j12 * a21
                n12 = j10 * a02 + j11 * a12 + j12 * a22
                n20 = j20 * a00 + j21 * a10 + j22 * a20
                n21 = j20 * a01 + j21 * a11 + j22 * a21
                n22 = j20 * a02 + j21 * a12 + j22 * a22
                dc, dn, dh = nc, nn, nh
                a00, a01, a02 = n00, n01, n02
                a10, a11, a12 = n10, n11, n12
                a20, a21, a22 = n20, n21, n22
                pbase = ((b * n_free + m) * 3) * D + d
                tl.store(Prefix + pbase, dc, mask)
                tl.store(Prefix + pbase + D, dn, mask)
                tl.store(Prefix + pbase + 2 * D, dh, mask)
            for m in tl.range(0, n_free, num_stages=1):
                dst = ((b * M + m + 1) * 3) * D + d
                pbase = ((b * n_free + m) * 3) * D + d
                tl.store(Bound + dst, tl.load(Bound + dst, mask, 0.0) + omega * tl.load(Prefix + pbase, mask, 0.0), mask)
                tl.store(
                    Bound + dst + D,
                    tl.load(Bound + dst + D, mask, 0.0) + omega * tl.load(Prefix + pbase + D, mask, 0.0),
                    mask,
                )
                tl.store(
                    Bound + dst + 2 * D,
                    tl.load(Bound + dst + 2 * D, mask, 0.0) + omega * tl.load(Prefix + pbase + 2 * D, mask, 0.0),
                    mask,
                )
            _project_bounds(Bound, WX, R, b, d, mask, T, M, D, TILE)
    peak = tl.zeros((BLOCK_D,), tl.float32)
    hit_nan = tl.zeros((BLOCK_D,), tl.int1)
    if H0 is None:
        prev_c = tl.zeros((BLOCK_D,), tl.float32)
        prev_n = tl.full((BLOCK_D,), _NEG_INF, tl.float32)
        prev_h = tl.zeros((BLOCK_D,), tl.float32)
    else:
        src = b * 3 * D + d
        prev_c = tl.load(H0 + src, mask, 0.0)
        prev_n = tl.load(H0 + src + D, mask, _NEG_INF)
        prev_h = tl.load(H0 + src + 2 * D, mask, 0.0)
    for m in tl.range(0, M, num_stages=1):
        src = ((b * M + m) * 3) * D + d
        c = tl.load(Bound + src, mask, 0.0)
        nu = tl.load(Bound + src + D, mask, _NEG_INF)
        h = tl.load(Bound + src + 2 * D, mask, 0.0)
        t0 = m * TILE
        t1 = tl.minimum(T, t0 + TILE)
        for t in tl.range(t0, t1, num_stages=1):
            wx = ((b * T + t) * 4) * D + d
            zi = tl.load(WX + wx, mask, 0.0)
            zf = tl.load(WX + wx + D, mask, 0.0)
            zz = tl.load(WX + wx + 2 * D, mask, 0.0)
            zo = tl.load(WX + wx + 3 * D, mask, 0.0)
            c, nu, h = fwd_step3(c, nu, h, zi, zf, zz, zo, ri, rf, rz, ro)
            rc, rn, rh = fwd_step3(prev_c, prev_n, prev_h, zi, zf, zz, zo, ri, rf, rz, ro)
            tl.store(Out + (b * T + t) * D + d, h, mask)
            err = tl.maximum(tl.abs(rc - c), tl.maximum(tl.abs(rn - nu), tl.abs(rh - h)))
            hit_nan = hit_nan | (mask & (err != err))
            peak = tl.maximum(peak, tl.where(mask & (err == err), err, 0.0))
            prev_c, prev_n, prev_h = c, nu, h
    stored = tl.max(peak, 0)
    stored = tl.where(tl.max(hit_nan.to(tl.int32), 0) != 0, float("nan"), stored)
    tl.store(Peak + b * n_dtiles + d_tile, stored)


_SEQ_MIN_PROGRAMS = 128
_WIDE_MIN_PROGRAMS = 32


def _launch_plan(batch, hidden, time):
    """Dispatch used only by ``mode="seq_fast"``. Parallel mode never calls this."""
    wide = triton.cdiv(hidden, 64)
    programs = batch * wide
    sequential = programs >= _SEQ_MIN_PROGRAMS and (
        hidden >= 2048 or (hidden >= 1024 and time <= 2048)
    )
    fused = sequential or hidden >= 512 or (hidden >= 256 and time <= 1024 and programs >= _WIDE_MIN_PROGRAMS)
    return 64, 2, sequential, fused


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _tile_runmax_par(
    WX, R, TileMax, TileZi, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    """Local max of ``zi + |ri|`` and the last ``zi`` of one tile."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    m, d, mask = _tile_channel(D, BLOCK_D)
    rad = tl.abs(tl.load(R + d, mask, 0.0))
    run = tl.full((BLOCK_D,), -1.0e30, tl.float32)
    zi_last = tl.zeros((BLOCK_D,), tl.float32)
    t0 = m * TILE
    t1 = tl.minimum(T, t0 + TILE)
    for t in tl.range(t0, t1, num_stages=1):
        zi = tl.load(WX + ((b * T + t) * 4) * D + d, mask, 0.0)
        run = tl.maximum(run, zi + rad)
        zi_last = zi
    dst = (b * M + m) * D + d
    tl.store(TileMax + dst, run, mask)
    tl.store(TileZi + dst, zi_last, mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _apply_delta_par(
    Bound, Delta, M, D: tl.constexpr, omega, BLOCK_D: tl.constexpr, batch=None,
):
    """Add the inclusive Newton correction to one free boundary."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    n = M - 1
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < n) & (d < D)
    src = ((b * n + i) * 3) * D + d
    dst = ((b * M + i + 1) * 3) * D + d
    tl.store(Bound + dst, tl.load(Bound + dst, mask, 0.0) + omega * tl.load(Delta + src, mask, 0.0), mask)
    tl.store(Bound + dst + D, tl.load(Bound + dst + D, mask, 0.0) + omega * tl.load(Delta + src + D, mask, 0.0), mask)
    tl.store(Bound + dst + 2 * D, tl.load(Bound + dst + 2 * D, mask, 0.0) + omega * tl.load(Delta + src + 2 * D, mask, 0.0), mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _project_bound_par(
    Bound, R, RunMax, TileZi, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    """Clamp one free boundary with a precomputed run-max box."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    n = M - 1
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    m = i + 1
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < n) & (d < D)
    rad = tl.abs(tl.load(R + d, mask, 0.0))
    t_end = m * TILE - 1
    zi = tl.load(TileZi + (b * M + (m - 1)) * D + d, mask, 0.0)
    run = tl.load(RunMax + (b * M + (m - 1)) * D + d, mask, -1.0e30)
    src = ((b * M + m) * 3) * D + d
    c = tl.load(Bound + src, mask, 0.0)
    nu = tl.load(Bound + src + D, mask, 0.0)
    h = tl.load(Bound + src + 2 * D, mask, 0.0)
    zmin = zi - rad
    upper = run + tl.log((t_end + 1).to(tl.float32))
    tl.store(Bound + src, tl.minimum(tl.maximum(c, -1.0), 1.0), mask)
    tl.store(Bound + src + D, tl.minimum(tl.maximum(nu, zmin), upper), mask)
    tl.store(Bound + src + 2 * D, tl.minimum(tl.maximum(h, -1.0), 1.0), mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _tile_end_par(
    Bound, WX, R, End, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    """Unroll one tile from its boundary and store the end state."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    m, d, mask = _tile_channel(D, BLOCK_D)
    src = ((b * M + m) * 3) * D + d
    c = tl.load(Bound + src, mask, 0.0)
    nu = tl.load(Bound + src + D, mask, _NEG_INF)
    h = tl.load(Bound + src + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    t0 = m * TILE
    t1 = tl.minimum(T, t0 + TILE)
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
    dst = ((b * M + m) * 3) * D + d
    tl.store(End + dst, c, mask)
    tl.store(End + dst + D, nu, mask)
    tl.store(End + dst + 2 * D, h, mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _materialize_residual_par(
    Bound, WX, R, H0, Out, Peak, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr,
    n_dtiles, batch=None,
):
    """Materialize one tile and score its residual in the same parallel launch."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    m, d, mask = _tile_channel(D, BLOCK_D)
    d_tile = tl.program_id(0) % n_dtiles
    src = ((b * M + m) * 3) * D + d
    c = tl.load(Bound + src, mask, 0.0)
    nu = tl.load(Bound + src + D, mask, _NEG_INF)
    h = tl.load(Bound + src + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    if m == 0:
        if H0 is None:
            prev_c = tl.zeros((BLOCK_D,), tl.float32)
            prev_n = tl.full((BLOCK_D,), _NEG_INF, tl.float32)
            prev_h = tl.zeros((BLOCK_D,), tl.float32)
        else:
            hsrc = b * 3 * D + d
            prev_c = tl.load(H0 + hsrc, mask, 0.0)
            prev_n = tl.load(H0 + hsrc + D, mask, _NEG_INF)
            prev_h = tl.load(H0 + hsrc + 2 * D, mask, 0.0)
    else:
        psrc = ((b * M + m - 1) * 3) * D + d
        prev_c = tl.load(Bound + psrc, mask, 0.0)
        prev_n = tl.load(Bound + psrc + D, mask, _NEG_INF)
        prev_h = tl.load(Bound + psrc + 2 * D, mask, 0.0)
        pt0 = (m - 1) * TILE
        pt1 = tl.minimum(T, pt0 + TILE)
        for t in tl.range(pt0, pt1, num_stages=1):
            wx = ((b * T + t) * 4) * D + d
            prev_c, prev_n, prev_h = fwd_step3(
                prev_c, prev_n, prev_h,
                tl.load(WX + wx, mask, 0.0),
                tl.load(WX + wx + D, mask, 0.0),
                tl.load(WX + wx + 2 * D, mask, 0.0),
                tl.load(WX + wx + 3 * D, mask, 0.0),
                ri, rf, rz, ro,
            )
    t0 = m * TILE
    t1 = tl.minimum(T, t0 + TILE)
    peak = tl.zeros((BLOCK_D,), tl.float32)
    hit_nan = tl.zeros((BLOCK_D,), tl.int1)
    for t in tl.range(t0, t1, num_stages=1):
        wx = ((b * T + t) * 4) * D + d
        zi = tl.load(WX + wx, mask, 0.0)
        zf = tl.load(WX + wx + D, mask, 0.0)
        zz = tl.load(WX + wx + 2 * D, mask, 0.0)
        zo = tl.load(WX + wx + 3 * D, mask, 0.0)
        c, nu, h = fwd_step3(c, nu, h, zi, zf, zz, zo, ri, rf, rz, ro)
        rc, rn, rh = fwd_step3(prev_c, prev_n, prev_h, zi, zf, zz, zo, ri, rf, rz, ro)
        tl.store(Out + (b * T + t) * D + d, h, mask)
        err = tl.maximum(tl.abs(rc - c), tl.maximum(tl.abs(rn - nu), tl.abs(rh - h)))
        hit_nan = hit_nan | (mask & (err != err))
        peak = tl.maximum(peak, tl.where(mask & (err == err), err, 0.0))
        prev_c, prev_n, prev_h = rc, rn, rh
    stored = tl.max(peak, 0)
    stored = tl.where(tl.max(hit_nan.to(tl.int32), 0) != 0, float("nan"), stored)
    tl.store(Peak + (b * M + m) * n_dtiles + d_tile, stored)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _residual_tile_par(
    Bound, End, WX, R, H0, Peak, T, M, D: tl.constexpr, TILE: tl.constexpr, BLOCK_D: tl.constexpr,
    n_dtiles, batch=None,
):
    """Pointwise residual of one tile. Previous state is h0 or the previous tile end."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    m, d, mask = _tile_channel(D, BLOCK_D)
    d_tile = tl.program_id(0) % n_dtiles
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
        src = ((b * M + m - 1) * 3) * D + d
        prev_c = tl.load(End + src, mask, 0.0)
        prev_n = tl.load(End + src + D, mask, _NEG_INF)
        prev_h = tl.load(End + src + 2 * D, mask, 0.0)
    src = ((b * M + m) * 3) * D + d
    c = tl.load(Bound + src, mask, 0.0)
    nu = tl.load(Bound + src + D, mask, _NEG_INF)
    h = tl.load(Bound + src + 2 * D, mask, 0.0)
    ri = tl.load(R + d, mask, 0.0)
    rf = tl.load(R + D + d, mask, 0.0)
    rz = tl.load(R + 2 * D + d, mask, 0.0)
    ro = tl.load(R + 3 * D + d, mask, 0.0)
    peak = tl.zeros((BLOCK_D,), tl.float32)
    hit_nan = tl.zeros((BLOCK_D,), tl.int1)
    t0 = m * TILE
    t1 = tl.minimum(T, t0 + TILE)
    for t in tl.range(t0, t1, num_stages=1):
        wx = ((b * T + t) * 4) * D + d
        zi = tl.load(WX + wx, mask, 0.0)
        zf = tl.load(WX + wx + D, mask, 0.0)
        zz = tl.load(WX + wx + 2 * D, mask, 0.0)
        zo = tl.load(WX + wx + 3 * D, mask, 0.0)
        c, nu, h = fwd_step3(c, nu, h, zi, zf, zz, zo, ri, rf, rz, ro)
        rc, rn, rh = fwd_step3(prev_c, prev_n, prev_h, zi, zf, zz, zo, ri, rf, rz, ro)
        err = tl.maximum(tl.abs(rc - c), tl.maximum(tl.abs(rn - nu), tl.abs(rh - h)))
        hit_nan = hit_nan | (mask & (err != err))
        peak = tl.maximum(peak, tl.where(mask & (err == err), err, 0.0))
        prev_c, prev_n, prev_h = c, nu, h
    stored = tl.max(peak, 0)
    stored = tl.where(tl.max(hit_nan.to(tl.int32), 0) != 0, float("nan"), stored)
    tl.store(Peak + (b * M + m) * n_dtiles + d_tile, stored)


def _check_mode(mode):
    if mode not in ("parallel", "seq_fast"):
        raise ValueError('mode must be "parallel" or "seq_fast"')


def tile_newton_solve(bound, wx, r, h0, *, eps=None, steps=3, omega=1.0, residual_workspace=None, tile=TILE, mode="parallel"):
    """Run tile-exact Newton on tile boundaries and materialize hidden states."""
    del eps
    _check_mode(mode)
    b, m, slots, d = bound.shape
    t = wx.shape[1]
    if slots != SLSTM3_SLOTS or m != n_tiles(t, tile) or not t or wx.shape != (b, t, 4 * d) or r.shape != (4, d):
        raise ValueError("Expected tile boundaries [B,M,3,D] and nonempty diagonal sLSTM inputs")
    if h0 is not None and h0.shape != (b, SLSTM3_SLOTS, d):
        raise ValueError("Expected h0 of shape (B,3,H)")
    for x in (bound, wx, r, h0):
        if x is not None and (not x.is_cuda or x.device != bound.device or x.dtype != torch.float32):
            raise ValueError("Three-slot Newton requires FP32 tensors on one CUDA device")
    if residual_workspace is not None and not isinstance(residual_workspace, ResidualWorkspace):
        raise TypeError("Expected a ResidualWorkspace")
    if residual_workspace is not None:
        residual_workspace._for(wx)
    bound, wx, r = bound.contiguous(), wx.contiguous(), r.contiguous()
    h0_ptr = None if h0 is None else h0.contiguous()
    n_free = m - 1
    if mode == "seq_fast":
        block, warps, sequential, fused = _launch_plan(b, d, t)
    else:
        block, warps, sequential, fused = 64, 2, False, False
    d_tiles = triton.cdiv(d, block)
    hidden = wx.new_empty(b, t, d)
    launch = dict(num_warps=warps, num_stages=1)
    with torch.cuda.device(bound.device):
        if mode == "seq_fast" and sequential:
            peaks = wx.new_empty(b, d_tiles)
            prefix = wx.new_empty(b, max(n_free, 1), SLSTM3_SLOTS, d)
            _fused_seq_kernel[_batch_grid(d_tiles, b)](
                wx, r, h0_ptr, bound, prefix, hidden, peaks, t, m, steps, d,
                TILE=tile, BLOCK_D=block, omega=float(omega), n_dtiles=d_tiles, batch=b, **launch,
            )
            peak = peaks.amax()
        elif mode == "seq_fast":
            peaks = wx.new_empty(b, d_tiles)
            if n_free:
                jac = wx.new_empty(b, n_free, 9, d)
                resid = wx.new_empty(b, n_free, SLSTM3_SLOTS, d)
                for _ in range(steps):
                    _tile_agg_kernel[_batch_grid(n_free * d_tiles, b)](
                        bound, wx, r, jac, resid, t, m, d, TILE=tile, BLOCK_D=block, batch=b, **launch,
                    )
                    _scan_apply_kernel[_batch_grid(d_tiles, b)](
                        bound, jac, resid, m, d, float(omega), BLOCK_D=block, batch=b, **launch,
                    )
                    _project_bound_kernel[_batch_grid(d_tiles, b)](
                        bound, wx, r, t, m, d, TILE=tile, BLOCK_D=block, batch=b, **launch,
                    )
            if fused:
                _fused_materialize_residual_kernel[_batch_grid(d_tiles, b)](
                    bound, wx, r, h0_ptr, hidden, peaks, t, m, d, TILE=tile, BLOCK_D=block,
                    n_dtiles=d_tiles, batch=b, **launch,
                )
            else:
                _materialize_kernel[_batch_grid(m * d_tiles, b)](
                    bound, wx, r, hidden, t, m, d, TILE=tile, BLOCK_D=block, batch=b, **launch,
                )
                _boundary_residual_kernel[_batch_grid(d_tiles, b)](
                    bound, wx, r, h0_ptr, peaks, t, m, d, TILE=tile, BLOCK_D=block,
                    n_dtiles=d_tiles, batch=b, **launch,
                )
            peak = peaks.amax()
        else:
            from pararnn.kernels.slstm3_scan_par import incl_scan3_par, incl_scan_max_par

            peaks = wx.new_empty(b, m, d_tiles)
            tile_max = wx.new_empty(b, m, d)
            tile_zi = wx.new_empty(b, m, d)
            _tile_runmax_par[_batch_grid(m * d_tiles, b)](
                wx, r, tile_max, tile_zi, t, m, d, TILE=tile, BLOCK_D=block, batch=b, **launch,
            )
            run_max = incl_scan_max_par(tile_max)
            if n_free:
                jac = wx.new_empty(b, n_free, 9, d)
                resid = wx.new_empty(b, n_free, SLSTM3_SLOTS, d)
                for _ in range(steps):
                    _tile_agg_kernel[_batch_grid(n_free * d_tiles, b)](
                        bound, wx, r, jac, resid, t, m, d, TILE=tile, BLOCK_D=block, batch=b, **launch,
                    )
                    _, delta = incl_scan3_par(jac, resid)
                    _apply_delta_par[_batch_grid(n_free * d_tiles, b)](
                        bound, delta, m, d, float(omega), BLOCK_D=block, batch=b, **launch,
                    )
                    _project_bound_par[_batch_grid(n_free * d_tiles, b)](
                        bound, r, run_max, tile_zi, t, m, d, TILE=tile, BLOCK_D=block, batch=b, **launch,
                    )
            _materialize_residual_par[_batch_grid(m * d_tiles, b)](
                bound, wx, r, h0_ptr, hidden, peaks, t, m, d, TILE=tile, BLOCK_D=block,
                n_dtiles=d_tiles, batch=b, **launch,
            )
            peak = peaks.amax()
    return hidden, peak, bound
