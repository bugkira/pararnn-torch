"""Parallel inclusive scans for three-slot TE3C.

Each scan has depth ``O(log N)``. Short axes stay in registers; longer axes
scan 32-wide chunks and then the chunk totals. Sequential prefix kernels do
not belong in this module.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from pararnn.kernels.picard_stream import _batch_grid, _batch_row


def _next_pow2_steps(n: int) -> int:
    steps = 0
    span = 1
    while span < n:
        span *= 2
        steps += 1
    return steps


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan3_step_par(
    JacIn, RIn, JacOut, ROut, N, D: tl.constexpr, OFFSET, BLOCK_D: tl.constexpr, batch=None,
):
    """One Hillis-Steele step of the 3x3 tile monoid. Later tile is the right factor."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < N) & (d < D)
    src = ((b * N + i) * 9) * D + d
    rsrc = ((b * N + i) * 3) * D + d
    j00 = tl.load(JacIn + src + 0 * D, mask, 1.0)
    j01 = tl.load(JacIn + src + 1 * D, mask, 0.0)
    j02 = tl.load(JacIn + src + 2 * D, mask, 0.0)
    j10 = tl.load(JacIn + src + 3 * D, mask, 0.0)
    j11 = tl.load(JacIn + src + 4 * D, mask, 1.0)
    j12 = tl.load(JacIn + src + 5 * D, mask, 0.0)
    j20 = tl.load(JacIn + src + 6 * D, mask, 0.0)
    j21 = tl.load(JacIn + src + 7 * D, mask, 0.0)
    j22 = tl.load(JacIn + src + 8 * D, mask, 1.0)
    r0 = tl.load(RIn + rsrc, mask, 0.0)
    r1 = tl.load(RIn + rsrc + D, mask, 0.0)
    r2 = tl.load(RIn + rsrc + 2 * D, mask, 0.0)
    take = mask & (i >= OFFSET)
    prev = ((b * N + i - OFFSET) * 9) * D + d
    rprev = ((b * N + i - OFFSET) * 3) * D + d
    p00 = tl.load(JacIn + prev + 0 * D, take, 1.0)
    p01 = tl.load(JacIn + prev + 1 * D, take, 0.0)
    p02 = tl.load(JacIn + prev + 2 * D, take, 0.0)
    p10 = tl.load(JacIn + prev + 3 * D, take, 0.0)
    p11 = tl.load(JacIn + prev + 4 * D, take, 1.0)
    p12 = tl.load(JacIn + prev + 5 * D, take, 0.0)
    p20 = tl.load(JacIn + prev + 6 * D, take, 0.0)
    p21 = tl.load(JacIn + prev + 7 * D, take, 0.0)
    p22 = tl.load(JacIn + prev + 8 * D, take, 1.0)
    q0 = tl.load(RIn + rprev, take, 0.0)
    q1 = tl.load(RIn + rprev + D, take, 0.0)
    q2 = tl.load(RIn + rprev + 2 * D, take, 0.0)
    n00 = j00 * p00 + j01 * p10 + j02 * p20
    n01 = j00 * p01 + j01 * p11 + j02 * p21
    n02 = j00 * p02 + j01 * p12 + j02 * p22
    n10 = j10 * p00 + j11 * p10 + j12 * p20
    n11 = j10 * p01 + j11 * p11 + j12 * p21
    n12 = j10 * p02 + j11 * p12 + j12 * p22
    n20 = j20 * p00 + j21 * p10 + j22 * p20
    n21 = j20 * p01 + j21 * p11 + j22 * p21
    n22 = j20 * p02 + j21 * p12 + j22 * p22
    s0 = j00 * q0 + j01 * q1 + j02 * q2 + r0
    s1 = j10 * q0 + j11 * q1 + j12 * q2 + r1
    s2 = j20 * q0 + j21 * q1 + j22 * q2 + r2
    # Sequential tile apply keeps a zero carry at zero even after the composed
    # Jacobian overflows. Inf * 0 must not poison that carry.
    tiny_q = take & (tl.abs(q0) < 1.0e-8) & (tl.abs(q1) < 1.0e-8) & (tl.abs(q2) < 1.0e-8)
    bad0 = (s0 != s0) | (tl.abs(s0) == float("inf"))
    bad1 = (s1 != s1) | (tl.abs(s1) == float("inf"))
    bad2 = (s2 != s2) | (tl.abs(s2) == float("inf"))
    s0 = tl.where(tiny_q & bad0, 0.0, s0)
    s1 = tl.where(tiny_q & bad1, 0.0, s1)
    s2 = tl.where(tiny_q & bad2, 0.0, s2)
    j00 = tl.where(take, n00, j00)
    j01 = tl.where(take, n01, j01)
    j02 = tl.where(take, n02, j02)
    j10 = tl.where(take, n10, j10)
    j11 = tl.where(take, n11, j11)
    j12 = tl.where(take, n12, j12)
    j20 = tl.where(take, n20, j20)
    j21 = tl.where(take, n21, j21)
    j22 = tl.where(take, n22, j22)
    r0 = tl.where(take, s0, r0)
    r1 = tl.where(take, s1, r1)
    r2 = tl.where(take, s2, r2)
    tl.store(JacOut + src + 0 * D, j00, mask)
    tl.store(JacOut + src + 1 * D, j01, mask)
    tl.store(JacOut + src + 2 * D, j02, mask)
    tl.store(JacOut + src + 3 * D, j10, mask)
    tl.store(JacOut + src + 4 * D, j11, mask)
    tl.store(JacOut + src + 5 * D, j12, mask)
    tl.store(JacOut + src + 6 * D, j20, mask)
    tl.store(JacOut + src + 7 * D, j21, mask)
    tl.store(JacOut + src + 8 * D, j22, mask)
    tl.store(ROut + rsrc, r0, mask)
    tl.store(ROut + rsrc + D, r1, mask)
    tl.store(ROut + rsrc + 2 * D, r2, mask)


@triton.jit
def _logaddexp(a, b):
    mx = tl.maximum(a, b)
    return mx + tl.log(tl.exp(a - mx) + tl.exp(b - mx))


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_nu_step_par(AIn, BIn, AOut, BOut, N, D: tl.constexpr, OFFSET, BLOCK_D: tl.constexpr, batch=None):
    """One Hillis-Steele step of the nu monoid ``(a, b)``."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < N) & (d < D)
    src = (b * N + i) * D + d
    a = tl.load(AIn + src, mask, 0.0)
    bb = tl.load(BIn + src, mask, -1.0e30)
    take = mask & (i >= OFFSET)
    prev = (b * N + i - OFFSET) * D + d
    pa = tl.load(AIn + prev, take, 0.0)
    pb = tl.load(BIn + prev, take, -1.0e30)
    na = a + pa
    nb = _logaddexp(a + pb, bb)
    tl.store(AOut + src, tl.where(take, na, a), mask)
    tl.store(BOut + src, tl.where(take, nb, bb), mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_affine_step_par(GIn, UIn, GOut, UOut, N, D: tl.constexpr, OFFSET, BLOCK_D: tl.constexpr, batch=None):
    """One Hillis-Steele step of the affine monoid ``c <- g c + u``."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < N) & (d < D)
    src = (b * N + i) * D + d
    g = tl.load(GIn + src, mask, 1.0)
    u = tl.load(UIn + src, mask, 0.0)
    take = mask & (i >= OFFSET)
    prev = (b * N + i - OFFSET) * D + d
    pg = tl.load(GIn + prev, take, 1.0)
    pu = tl.load(UIn + prev, take, 0.0)
    tl.store(GOut + src, tl.where(take, g * pg, g), mask)
    tl.store(UOut + src, tl.where(take, g * pu + u, u), mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_max_step_par(In, Out, N, D: tl.constexpr, OFFSET, BLOCK_D: tl.constexpr, batch=None):
    """One Hillis-Steele step of prefix maximum."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < N) & (d < D)
    src = (b * N + i) * D + d
    val = tl.load(In + src, mask, -1.0e30)
    take = mask & (i >= OFFSET)
    prev = tl.load(In + (b * N + i - OFFSET) * D + d, take, -1.0e30)
    tl.store(Out + src, tl.where(take, tl.maximum(val, prev), val), mask)


def _hillis(n, launch):
    offset = 1
    src_is_in = True
    while offset < n:
        launch(offset, src_is_in)
        src_is_in = not src_is_in
        offset *= 2
    return src_is_in


_SCAN_CHUNK = 32
_SCAN_WARPS = 4


def _next_pow2(n):
    pad = 1
    while pad < n:
        pad *= 2
    return pad


@triton.jit
def _shift_excl(q, eye, OFFSET: tl.constexpr, N: tl.constexpr, BLOCK_D: tl.constexpr):
    offs = tl.arange(0, N)
    idx = tl.maximum(offs - OFFSET, 0)[:, None] + tl.zeros((N, BLOCK_D), dtype=tl.int32)
    take = (offs >= OFFSET)[:, None]
    return tl.where(take, tl.gather(q, idx, axis=0), eye)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan3_reg_par(
    JacIn, RIn, JacOut, ROut, N, D: tl.constexpr, N_PAD: tl.constexpr, BLOCK_D: tl.constexpr,
    REVERSE: tl.constexpr, STORE_JAC: tl.constexpr, batch=None,
):
    """Inclusive Hillis-Steele scan of a short 3x3 axis in registers."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = d < D
    offs = tl.arange(0, N_PAD)
    live = (offs[:, None] < N) & mask_d[None, :]
    idx = tl.where(REVERSE, N - 1 - offs, offs)
    src = ((b * N + idx[:, None]) * 9) * D + d[None, :]
    rsrc = ((b * N + idx[:, None]) * 3) * D + d[None, :]
    j00 = tl.load(JacIn + src + 0 * D, live, 1.0)
    j01 = tl.load(JacIn + src + 1 * D, live, 0.0)
    j02 = tl.load(JacIn + src + 2 * D, live, 0.0)
    j10 = tl.load(JacIn + src + 3 * D, live, 0.0)
    j11 = tl.load(JacIn + src + 4 * D, live, 1.0)
    j12 = tl.load(JacIn + src + 5 * D, live, 0.0)
    j20 = tl.load(JacIn + src + 6 * D, live, 0.0)
    j21 = tl.load(JacIn + src + 7 * D, live, 0.0)
    j22 = tl.load(JacIn + src + 8 * D, live, 1.0)
    r0 = tl.load(RIn + rsrc, live, 0.0)
    r1 = tl.load(RIn + rsrc + D, live, 0.0)
    r2 = tl.load(RIn + rsrc + 2 * D, live, 0.0)
    offset = 1
    while offset < N_PAD:
        p00 = _shift_excl(j00, 1.0, offset, N_PAD, BLOCK_D)
        p01 = _shift_excl(j01, 0.0, offset, N_PAD, BLOCK_D)
        p02 = _shift_excl(j02, 0.0, offset, N_PAD, BLOCK_D)
        p10 = _shift_excl(j10, 0.0, offset, N_PAD, BLOCK_D)
        p11 = _shift_excl(j11, 1.0, offset, N_PAD, BLOCK_D)
        p12 = _shift_excl(j12, 0.0, offset, N_PAD, BLOCK_D)
        p20 = _shift_excl(j20, 0.0, offset, N_PAD, BLOCK_D)
        p21 = _shift_excl(j21, 0.0, offset, N_PAD, BLOCK_D)
        p22 = _shift_excl(j22, 1.0, offset, N_PAD, BLOCK_D)
        q0 = _shift_excl(r0, 0.0, offset, N_PAD, BLOCK_D)
        q1 = _shift_excl(r1, 0.0, offset, N_PAD, BLOCK_D)
        q2 = _shift_excl(r2, 0.0, offset, N_PAD, BLOCK_D)
        n00 = j00 * p00 + j01 * p10 + j02 * p20
        n01 = j00 * p01 + j01 * p11 + j02 * p21
        n02 = j00 * p02 + j01 * p12 + j02 * p22
        n10 = j10 * p00 + j11 * p10 + j12 * p20
        n11 = j10 * p01 + j11 * p11 + j12 * p21
        n12 = j10 * p02 + j11 * p12 + j12 * p22
        n20 = j20 * p00 + j21 * p10 + j22 * p20
        n21 = j20 * p01 + j21 * p11 + j22 * p21
        n22 = j20 * p02 + j21 * p12 + j22 * p22
        s0 = j00 * q0 + j01 * q1 + j02 * q2 + r0
        s1 = j10 * q0 + j11 * q1 + j12 * q2 + r1
        s2 = j20 * q0 + j21 * q1 + j22 * q2 + r2
        take = (offs >= offset)[:, None]
        tiny_q = take & (tl.abs(q0) < 1.0e-8) & (tl.abs(q1) < 1.0e-8) & (tl.abs(q2) < 1.0e-8)
        s0 = tl.where(tiny_q & ((s0 != s0) | (tl.abs(s0) == float("inf"))), 0.0, s0)
        s1 = tl.where(tiny_q & ((s1 != s1) | (tl.abs(s1) == float("inf"))), 0.0, s1)
        s2 = tl.where(tiny_q & ((s2 != s2) | (tl.abs(s2) == float("inf"))), 0.0, s2)
        j00 = tl.where(take, n00, j00)
        j01 = tl.where(take, n01, j01)
        j02 = tl.where(take, n02, j02)
        j10 = tl.where(take, n10, j10)
        j11 = tl.where(take, n11, j11)
        j12 = tl.where(take, n12, j12)
        j20 = tl.where(take, n20, j20)
        j21 = tl.where(take, n21, j21)
        j22 = tl.where(take, n22, j22)
        r0 = tl.where(take, s0, r0)
        r1 = tl.where(take, s1, r1)
        r2 = tl.where(take, s2, r2)
        offset *= 2
    if STORE_JAC:
        tl.store(JacOut + src + 0 * D, j00, live)
        tl.store(JacOut + src + 1 * D, j01, live)
        tl.store(JacOut + src + 2 * D, j02, live)
        tl.store(JacOut + src + 3 * D, j10, live)
        tl.store(JacOut + src + 4 * D, j11, live)
        tl.store(JacOut + src + 5 * D, j12, live)
        tl.store(JacOut + src + 6 * D, j20, live)
        tl.store(JacOut + src + 7 * D, j21, live)
        tl.store(JacOut + src + 8 * D, j22, live)
    tl.store(ROut + rsrc, r0, live)
    tl.store(ROut + rsrc + D, r1, live)
    tl.store(ROut + rsrc + 2 * D, r2, live)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan3_chunk_reg_par(
    JacIn, RIn, JacOut, ROut, TotJ, TotR, N, D: tl.constexpr,
    CHUNK: tl.constexpr, BLOCK_D: tl.constexpr, REVERSE: tl.constexpr, batch=None,
):
    """Inclusive register scan of one chunk, plus the chunk total."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    flat = tl.program_id(0)
    chunk = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = d < D
    offs = tl.arange(0, CHUNK)
    i = chunk * CHUNK + offs
    live = (i[:, None] < N) & mask_d[None, :]
    idx = tl.where(REVERSE, N - 1 - i, i)
    src = ((b * N + idx[:, None]) * 9) * D + d[None, :]
    rsrc = ((b * N + idx[:, None]) * 3) * D + d[None, :]
    j00 = tl.load(JacIn + src + 0 * D, live, 1.0)
    j01 = tl.load(JacIn + src + 1 * D, live, 0.0)
    j02 = tl.load(JacIn + src + 2 * D, live, 0.0)
    j10 = tl.load(JacIn + src + 3 * D, live, 0.0)
    j11 = tl.load(JacIn + src + 4 * D, live, 1.0)
    j12 = tl.load(JacIn + src + 5 * D, live, 0.0)
    j20 = tl.load(JacIn + src + 6 * D, live, 0.0)
    j21 = tl.load(JacIn + src + 7 * D, live, 0.0)
    j22 = tl.load(JacIn + src + 8 * D, live, 1.0)
    r0 = tl.load(RIn + rsrc, live, 0.0)
    r1 = tl.load(RIn + rsrc + D, live, 0.0)
    r2 = tl.load(RIn + rsrc + 2 * D, live, 0.0)
    offset = 1
    while offset < CHUNK:
        p00 = _shift_excl(j00, 1.0, offset, CHUNK, BLOCK_D)
        p01 = _shift_excl(j01, 0.0, offset, CHUNK, BLOCK_D)
        p02 = _shift_excl(j02, 0.0, offset, CHUNK, BLOCK_D)
        p10 = _shift_excl(j10, 0.0, offset, CHUNK, BLOCK_D)
        p11 = _shift_excl(j11, 1.0, offset, CHUNK, BLOCK_D)
        p12 = _shift_excl(j12, 0.0, offset, CHUNK, BLOCK_D)
        p20 = _shift_excl(j20, 0.0, offset, CHUNK, BLOCK_D)
        p21 = _shift_excl(j21, 0.0, offset, CHUNK, BLOCK_D)
        p22 = _shift_excl(j22, 1.0, offset, CHUNK, BLOCK_D)
        q0 = _shift_excl(r0, 0.0, offset, CHUNK, BLOCK_D)
        q1 = _shift_excl(r1, 0.0, offset, CHUNK, BLOCK_D)
        q2 = _shift_excl(r2, 0.0, offset, CHUNK, BLOCK_D)
        n00 = j00 * p00 + j01 * p10 + j02 * p20
        n01 = j00 * p01 + j01 * p11 + j02 * p21
        n02 = j00 * p02 + j01 * p12 + j02 * p22
        n10 = j10 * p00 + j11 * p10 + j12 * p20
        n11 = j10 * p01 + j11 * p11 + j12 * p21
        n12 = j10 * p02 + j11 * p12 + j12 * p22
        n20 = j20 * p00 + j21 * p10 + j22 * p20
        n21 = j20 * p01 + j21 * p11 + j22 * p21
        n22 = j20 * p02 + j21 * p12 + j22 * p22
        s0 = j00 * q0 + j01 * q1 + j02 * q2 + r0
        s1 = j10 * q0 + j11 * q1 + j12 * q2 + r1
        s2 = j20 * q0 + j21 * q1 + j22 * q2 + r2
        take = (offs >= offset)[:, None]
        tiny_q = take & (tl.abs(q0) < 1.0e-8) & (tl.abs(q1) < 1.0e-8) & (tl.abs(q2) < 1.0e-8)
        s0 = tl.where(tiny_q & ((s0 != s0) | (tl.abs(s0) == float("inf"))), 0.0, s0)
        s1 = tl.where(tiny_q & ((s1 != s1) | (tl.abs(s1) == float("inf"))), 0.0, s1)
        s2 = tl.where(tiny_q & ((s2 != s2) | (tl.abs(s2) == float("inf"))), 0.0, s2)
        j00 = tl.where(take, n00, j00)
        j01 = tl.where(take, n01, j01)
        j02 = tl.where(take, n02, j02)
        j10 = tl.where(take, n10, j10)
        j11 = tl.where(take, n11, j11)
        j12 = tl.where(take, n12, j12)
        j20 = tl.where(take, n20, j20)
        j21 = tl.where(take, n21, j21)
        j22 = tl.where(take, n22, j22)
        r0 = tl.where(take, s0, r0)
        r1 = tl.where(take, s1, r1)
        r2 = tl.where(take, s2, r2)
        offset *= 2
    tl.store(JacOut + src + 0 * D, j00, live)
    tl.store(JacOut + src + 1 * D, j01, live)
    tl.store(JacOut + src + 2 * D, j02, live)
    tl.store(JacOut + src + 3 * D, j10, live)
    tl.store(JacOut + src + 4 * D, j11, live)
    tl.store(JacOut + src + 5 * D, j12, live)
    tl.store(JacOut + src + 6 * D, j20, live)
    tl.store(JacOut + src + 7 * D, j21, live)
    tl.store(JacOut + src + 8 * D, j22, live)
    tl.store(ROut + rsrc, r0, live)
    tl.store(ROut + rsrc + D, r1, live)
    tl.store(ROut + rsrc + 2 * D, r2, live)
    last = tl.minimum(N - chunk * CHUNK, CHUNK) - 1
    n_chunks = (N + CHUNK - 1) // CHUNK
    tdst = ((b * n_chunks + chunk) * 9) * D + d
    trdst = ((b * n_chunks + chunk) * 3) * D + d
    pick = offs[:, None] == last
    tl.store(TotJ + tdst + 0 * D, tl.sum(tl.where(pick, j00, 0.0), 0), mask_d)
    tl.store(TotJ + tdst + 1 * D, tl.sum(tl.where(pick, j01, 0.0), 0), mask_d)
    tl.store(TotJ + tdst + 2 * D, tl.sum(tl.where(pick, j02, 0.0), 0), mask_d)
    tl.store(TotJ + tdst + 3 * D, tl.sum(tl.where(pick, j10, 0.0), 0), mask_d)
    tl.store(TotJ + tdst + 4 * D, tl.sum(tl.where(pick, j11, 0.0), 0), mask_d)
    tl.store(TotJ + tdst + 5 * D, tl.sum(tl.where(pick, j12, 0.0), 0), mask_d)
    tl.store(TotJ + tdst + 6 * D, tl.sum(tl.where(pick, j20, 0.0), 0), mask_d)
    tl.store(TotJ + tdst + 7 * D, tl.sum(tl.where(pick, j21, 0.0), 0), mask_d)
    tl.store(TotJ + tdst + 8 * D, tl.sum(tl.where(pick, j22, 0.0), 0), mask_d)
    tl.store(TotR + trdst, tl.sum(tl.where(pick, r0, 0.0), 0), mask_d)
    tl.store(TotR + trdst + D, tl.sum(tl.where(pick, r1, 0.0), 0), mask_d)
    tl.store(TotR + trdst + 2 * D, tl.sum(tl.where(pick, r2, 0.0), 0), mask_d)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan3_apply_chunk_par(
    Jac, Resid, PrefJ, PrefR, N, D: tl.constexpr, CHUNK: tl.constexpr, BLOCK_D: tl.constexpr,
    REVERSE: tl.constexpr, STORE_JAC: tl.constexpr, batch=None,
):
    """Compose each tile with the exclusive prefix of its chunk."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < N) & (d < D)
    chunk = i // CHUNK
    take = mask & (chunk > 0)
    idx = tl.where(REVERSE, N - 1 - i, i)
    src = ((b * N + idx) * 9) * D + d
    rsrc = ((b * N + idx) * 3) * D + d
    j00 = tl.load(Jac + src + 0 * D, mask, 1.0)
    j01 = tl.load(Jac + src + 1 * D, mask, 0.0)
    j02 = tl.load(Jac + src + 2 * D, mask, 0.0)
    j10 = tl.load(Jac + src + 3 * D, mask, 0.0)
    j11 = tl.load(Jac + src + 4 * D, mask, 1.0)
    j12 = tl.load(Jac + src + 5 * D, mask, 0.0)
    j20 = tl.load(Jac + src + 6 * D, mask, 0.0)
    j21 = tl.load(Jac + src + 7 * D, mask, 0.0)
    j22 = tl.load(Jac + src + 8 * D, mask, 1.0)
    r0 = tl.load(Resid + rsrc, mask, 0.0)
    r1 = tl.load(Resid + rsrc + D, mask, 0.0)
    r2 = tl.load(Resid + rsrc + 2 * D, mask, 0.0)
    n_chunks = (N + CHUNK - 1) // CHUNK
    prev = ((b * n_chunks + chunk - 1) * 9) * D + d
    rprev = ((b * n_chunks + chunk - 1) * 3) * D + d
    p00 = tl.load(PrefJ + prev + 0 * D, take, 1.0)
    p01 = tl.load(PrefJ + prev + 1 * D, take, 0.0)
    p02 = tl.load(PrefJ + prev + 2 * D, take, 0.0)
    p10 = tl.load(PrefJ + prev + 3 * D, take, 0.0)
    p11 = tl.load(PrefJ + prev + 4 * D, take, 1.0)
    p12 = tl.load(PrefJ + prev + 5 * D, take, 0.0)
    p20 = tl.load(PrefJ + prev + 6 * D, take, 0.0)
    p21 = tl.load(PrefJ + prev + 7 * D, take, 0.0)
    p22 = tl.load(PrefJ + prev + 8 * D, take, 1.0)
    q0 = tl.load(PrefR + rprev, take, 0.0)
    q1 = tl.load(PrefR + rprev + D, take, 0.0)
    q2 = tl.load(PrefR + rprev + 2 * D, take, 0.0)
    n00 = j00 * p00 + j01 * p10 + j02 * p20
    n01 = j00 * p01 + j01 * p11 + j02 * p21
    n02 = j00 * p02 + j01 * p12 + j02 * p22
    n10 = j10 * p00 + j11 * p10 + j12 * p20
    n11 = j10 * p01 + j11 * p11 + j12 * p21
    n12 = j10 * p02 + j11 * p12 + j12 * p22
    n20 = j20 * p00 + j21 * p10 + j22 * p20
    n21 = j20 * p01 + j21 * p11 + j22 * p21
    n22 = j20 * p02 + j21 * p12 + j22 * p22
    s0 = j00 * q0 + j01 * q1 + j02 * q2 + r0
    s1 = j10 * q0 + j11 * q1 + j12 * q2 + r1
    s2 = j20 * q0 + j21 * q1 + j22 * q2 + r2
    tiny_q = take & (tl.abs(q0) < 1.0e-8) & (tl.abs(q1) < 1.0e-8) & (tl.abs(q2) < 1.0e-8)
    s0 = tl.where(tiny_q & ((s0 != s0) | (tl.abs(s0) == float("inf"))), 0.0, s0)
    s1 = tl.where(tiny_q & ((s1 != s1) | (tl.abs(s1) == float("inf"))), 0.0, s1)
    s2 = tl.where(tiny_q & ((s2 != s2) | (tl.abs(s2) == float("inf"))), 0.0, s2)
    if STORE_JAC:
        tl.store(Jac + src + 0 * D, tl.where(take, n00, j00), mask)
        tl.store(Jac + src + 1 * D, tl.where(take, n01, j01), mask)
        tl.store(Jac + src + 2 * D, tl.where(take, n02, j02), mask)
        tl.store(Jac + src + 3 * D, tl.where(take, n10, j10), mask)
        tl.store(Jac + src + 4 * D, tl.where(take, n11, j11), mask)
        tl.store(Jac + src + 5 * D, tl.where(take, n12, j12), mask)
        tl.store(Jac + src + 6 * D, tl.where(take, n20, j20), mask)
        tl.store(Jac + src + 7 * D, tl.where(take, n21, j21), mask)
        tl.store(Jac + src + 8 * D, tl.where(take, n22, j22), mask)
    tl.store(Resid + rsrc, tl.where(take, s0, r0), mask)
    tl.store(Resid + rsrc + D, tl.where(take, s1, r1), mask)
    tl.store(Resid + rsrc + 2 * D, tl.where(take, s2, r2), mask)


def _scan3_reg(jac, resid, block, *, reverse=False, store_jac=True):
    b, n, _, d = jac.shape
    jac_out = torch.empty_like(jac) if store_jac else jac
    r_out = torch.empty_like(resid)
    _scan3_reg_par[_batch_grid(triton.cdiv(d, block), b)](
        jac, resid, jac_out, r_out, n, d,
        N_PAD=_next_pow2(n), BLOCK_D=block, REVERSE=reverse, STORE_JAC=store_jac,
        batch=b, num_warps=_SCAN_WARPS, num_stages=1,
    )
    return jac_out, r_out


def incl_scan3_par(jac, resid, *, block=16, reverse=False, store_jac=True):
    """Inclusive scan of tile aggregates ``[B,N,9,D]`` and residuals ``[B,N,3,D]``.

    ``reverse=True`` walks the tile axis from the last tile to the first and
    writes the result in the original tile order. ``store_jac=False`` keeps the
    composed residual and skips stores of the scanned Jacobian.
    """
    b, n, nine, d = jac.shape
    if n == 0:
        return jac, resid
    if nine != 9 or resid.shape != (b, n, 3, d):
        raise ValueError("Expected 3x3 tile aggregates")
    jac, resid = jac.contiguous(), resid.contiguous()
    if n <= _SCAN_CHUNK:
        return _scan3_reg(jac, resid, block, reverse=reverse, store_jac=store_jac)
    n_chunks = triton.cdiv(n, _SCAN_CHUNK)
    jac_out = torch.empty_like(jac)
    r_out = torch.empty_like(resid)
    tot_j = jac.new_empty(b, n_chunks, 9, d)
    tot_r = resid.new_empty(b, n_chunks, 3, d)
    d_tiles = triton.cdiv(d, block)
    _scan3_chunk_reg_par[_batch_grid(n_chunks * d_tiles, b)](
        jac, resid, jac_out, r_out, tot_j, tot_r, n, d,
        CHUNK=_SCAN_CHUNK, BLOCK_D=block, REVERSE=reverse, batch=b,
        num_warps=_SCAN_WARPS, num_stages=1,
    )
    tot_j, tot_r = incl_scan3_par(tot_j, tot_r, block=block)
    _scan3_apply_chunk_par[_batch_grid(n * d_tiles, b)](
        jac_out, r_out, tot_j, tot_r, n, d,
        CHUNK=_SCAN_CHUNK, BLOCK_D=block, REVERSE=reverse, STORE_JAC=store_jac,
        batch=b, num_warps=2, num_stages=1,
    )
    return jac_out, r_out


def incl_scan3_f64_par(jac, resid):
    """Inclusive 3x3 scan in FP64 so composed tile Jacobians overflow later than FP32."""
    b, n, _, d = jac.shape
    if n == 0:
        return jac, resid
    j = jac.contiguous().to(torch.float64).view(b, n, 3, 3, d)
    r = resid.contiguous().to(torch.float64)
    offset = 1
    while offset < n:
        j_prev = j[:, :-offset]
        r_prev = r[:, :-offset]
        j_cur = j[:, offset:]
        r_cur = r[:, offset:]
        j_new = torch.matmul(j_cur.permute(0, 1, 4, 2, 3), j_prev.permute(0, 1, 4, 2, 3))
        r_new = torch.matmul(
            j_cur.permute(0, 1, 4, 2, 3), r_prev.permute(0, 1, 3, 2).unsqueeze(-1),
        ).squeeze(-1)
        r_new = r_new.permute(0, 1, 3, 2) + r_cur
        j = torch.cat((j[:, :offset], j_new.permute(0, 1, 3, 4, 2)), dim=1)
        r = torch.cat((r[:, :offset], r_new), dim=1)
        offset *= 2
    return j.reshape(b, n, 9, d).to(jac.dtype), r.to(resid.dtype)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_nu_reg_par(
    AIn, BIn, AOut, BOut, TotA, TotB, N, D: tl.constexpr, N_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr, STORE_TOT: tl.constexpr, CHUNKED: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    if CHUNKED:
        d_tiles = (D + BLOCK_D - 1) // BLOCK_D
        flat = tl.program_id(0)
        chunk = flat // d_tiles
        d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
        offs = tl.arange(0, N_PAD)
        i = chunk * N_PAD + offs
    else:
        chunk = 0
        d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
        offs = tl.arange(0, N_PAD)
        i = offs
    live = (i[:, None] < N) & (d[None, :] < D)
    src = (b * N + i[:, None]) * D + d[None, :]
    a = tl.load(AIn + src, live, 0.0)
    bb = tl.load(BIn + src, live, -1.0e30)
    offset = 1
    while offset < N_PAD:
        pa = _shift_excl(a, 0.0, offset, N_PAD, BLOCK_D)
        pb = _shift_excl(bb, -1.0e30, offset, N_PAD, BLOCK_D)
        take = (offs >= offset)[:, None]
        na = a + pa
        nb = _logaddexp(a + pb, bb)
        a = tl.where(take, na, a)
        bb = tl.where(take, nb, bb)
        offset *= 2
    tl.store(AOut + src, a, live)
    tl.store(BOut + src, bb, live)
    if STORE_TOT:
        last = tl.minimum(N - chunk * N_PAD, N_PAD) - 1
        n_chunks = (N + N_PAD - 1) // N_PAD
        pick = offs[:, None] == last
        dst = (b * n_chunks + chunk) * D + d
        tl.store(TotA + dst, tl.sum(tl.where(pick, a, 0.0), 0), d < D)
        tl.store(TotB + dst, tl.sum(tl.where(pick, bb, 0.0), 0), d < D)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_nu_apply_chunk_par(
    A, B, PrefA, PrefB, N, D: tl.constexpr, CHUNK: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < N) & (d < D)
    chunk = i // CHUNK
    take = mask & (chunk > 0)
    src = (b * N + i) * D + d
    a = tl.load(A + src, mask, 0.0)
    bb = tl.load(B + src, mask, -1.0e30)
    n_chunks = (N + CHUNK - 1) // CHUNK
    prev = (b * n_chunks + chunk - 1) * D + d
    pa = tl.load(PrefA + prev, take, 0.0)
    pb = tl.load(PrefB + prev, take, -1.0e30)
    tl.store(A + src, tl.where(take, a + pa, a), mask)
    tl.store(B + src, tl.where(take, _logaddexp(a + pb, bb), bb), mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_affine_reg_par(
    GIn, UIn, GOut, UOut, TotG, TotU, N, D: tl.constexpr, N_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr, STORE_TOT: tl.constexpr, CHUNKED: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    if CHUNKED:
        d_tiles = (D + BLOCK_D - 1) // BLOCK_D
        flat = tl.program_id(0)
        chunk = flat // d_tiles
        d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
        offs = tl.arange(0, N_PAD)
        i = chunk * N_PAD + offs
    else:
        chunk = 0
        d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
        offs = tl.arange(0, N_PAD)
        i = offs
    live = (i[:, None] < N) & (d[None, :] < D)
    src = (b * N + i[:, None]) * D + d[None, :]
    g = tl.load(GIn + src, live, 1.0)
    u = tl.load(UIn + src, live, 0.0)
    offset = 1
    while offset < N_PAD:
        pg = _shift_excl(g, 1.0, offset, N_PAD, BLOCK_D)
        pu = _shift_excl(u, 0.0, offset, N_PAD, BLOCK_D)
        take = (offs >= offset)[:, None]
        ng = g * pg
        nu = g * pu + u
        g = tl.where(take, ng, g)
        u = tl.where(take, nu, u)
        offset *= 2
    tl.store(GOut + src, g, live)
    tl.store(UOut + src, u, live)
    if STORE_TOT:
        last = tl.minimum(N - chunk * N_PAD, N_PAD) - 1
        n_chunks = (N + N_PAD - 1) // N_PAD
        pick = offs[:, None] == last
        dst = (b * n_chunks + chunk) * D + d
        tl.store(TotG + dst, tl.sum(tl.where(pick, g, 0.0), 0), d < D)
        tl.store(TotU + dst, tl.sum(tl.where(pick, u, 0.0), 0), d < D)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_affine_apply_chunk_par(
    G, U, PrefG, PrefU, N, D: tl.constexpr, CHUNK: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < N) & (d < D)
    chunk = i // CHUNK
    take = mask & (chunk > 0)
    src = (b * N + i) * D + d
    g = tl.load(G + src, mask, 1.0)
    u = tl.load(U + src, mask, 0.0)
    n_chunks = (N + CHUNK - 1) // CHUNK
    prev = (b * n_chunks + chunk - 1) * D + d
    pg = tl.load(PrefG + prev, take, 1.0)
    pu = tl.load(PrefU + prev, take, 0.0)
    tl.store(G + src, tl.where(take, g * pg, g), mask)
    tl.store(U + src, tl.where(take, g * pu + u, u), mask)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_max_reg_par(
    In, Out, Tot, N, D: tl.constexpr, N_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr, STORE_TOT: tl.constexpr, CHUNKED: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    if CHUNKED:
        d_tiles = (D + BLOCK_D - 1) // BLOCK_D
        flat = tl.program_id(0)
        chunk = flat // d_tiles
        d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
        offs = tl.arange(0, N_PAD)
        i = chunk * N_PAD + offs
    else:
        chunk = 0
        d = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
        offs = tl.arange(0, N_PAD)
        i = offs
    live = (i[:, None] < N) & (d[None, :] < D)
    src = (b * N + i[:, None]) * D + d[None, :]
    val = tl.load(In + src, live, -1.0e30)
    offset = 1
    while offset < N_PAD:
        prev = _shift_excl(val, -1.0e30, offset, N_PAD, BLOCK_D)
        take = (offs >= offset)[:, None]
        val = tl.where(take, tl.maximum(val, prev), val)
        offset *= 2
    tl.store(Out + src, val, live)
    if STORE_TOT:
        last = tl.minimum(N - chunk * N_PAD, N_PAD) - 1
        n_chunks = (N + N_PAD - 1) // N_PAD
        pick = offs[:, None] == last
        dst = (b * n_chunks + chunk) * D + d
        tl.store(Tot + dst, tl.sum(tl.where(pick, val, 0.0), 0), d < D)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _scan_max_apply_chunk_par(
    X, Pref, N, D: tl.constexpr, CHUNK: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    flat = tl.program_id(0)
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    i = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (i < N) & (d < D)
    chunk = i // CHUNK
    take = mask & (chunk > 0)
    src = (b * N + i) * D + d
    val = tl.load(X + src, mask, -1.0e30)
    n_chunks = (N + CHUNK - 1) // CHUNK
    prev = tl.load(Pref + (b * n_chunks + chunk - 1) * D + d, take, -1.0e30)
    tl.store(X + src, tl.where(take, tl.maximum(val, prev), val), mask)


def incl_scan_nu_par(a, b, *, block=16):
    """Inclusive scan of nu monoid pairs ``[B,N,D]``."""
    batch, n, d = a.shape
    if n == 0:
        return a, b
    a, b = a.contiguous(), b.contiguous()
    if n <= _SCAN_CHUNK:
        a_out, b_out = torch.empty_like(a), torch.empty_like(b)
        dummy = a_out
        _scan_nu_reg_par[_batch_grid(triton.cdiv(d, block), batch)](
            a, b, a_out, b_out, dummy, dummy, n, d,
            N_PAD=_next_pow2(n), BLOCK_D=block, STORE_TOT=False, CHUNKED=False,
            batch=batch, num_warps=_SCAN_WARPS, num_stages=1,
        )
        return a_out, b_out
    n_chunks = triton.cdiv(n, _SCAN_CHUNK)
    a_out, b_out = torch.empty_like(a), torch.empty_like(b)
    tot_a, tot_b = a.new_empty(batch, n_chunks, d), b.new_empty(batch, n_chunks, d)
    d_tiles = triton.cdiv(d, block)
    _scan_nu_reg_par[_batch_grid(n_chunks * d_tiles, batch)](
        a, b, a_out, b_out, tot_a, tot_b, n, d,
        N_PAD=_SCAN_CHUNK, BLOCK_D=block, STORE_TOT=True, CHUNKED=True,
        batch=batch, num_warps=_SCAN_WARPS, num_stages=1,
    )
    tot_a, tot_b = incl_scan_nu_par(tot_a, tot_b, block=block)
    _scan_nu_apply_chunk_par[_batch_grid(n * d_tiles, batch)](
        a_out, b_out, tot_a, tot_b, n, d,
        CHUNK=_SCAN_CHUNK, BLOCK_D=block, batch=batch, num_warps=2, num_stages=1,
    )
    return a_out, b_out


def incl_scan_affine_par(g, u, *, block=16):
    """Inclusive scan of affine pairs ``[B,N,D]``."""
    batch, n, d = g.shape
    if n == 0:
        return g, u
    g, u = g.contiguous(), u.contiguous()
    if n <= _SCAN_CHUNK:
        g_out, u_out = torch.empty_like(g), torch.empty_like(u)
        dummy = g_out
        _scan_affine_reg_par[_batch_grid(triton.cdiv(d, block), batch)](
            g, u, g_out, u_out, dummy, dummy, n, d,
            N_PAD=_next_pow2(n), BLOCK_D=block, STORE_TOT=False, CHUNKED=False,
            batch=batch, num_warps=_SCAN_WARPS, num_stages=1,
        )
        return g_out, u_out
    n_chunks = triton.cdiv(n, _SCAN_CHUNK)
    g_out, u_out = torch.empty_like(g), torch.empty_like(u)
    tot_g, tot_u = g.new_empty(batch, n_chunks, d), u.new_empty(batch, n_chunks, d)
    d_tiles = triton.cdiv(d, block)
    _scan_affine_reg_par[_batch_grid(n_chunks * d_tiles, batch)](
        g, u, g_out, u_out, tot_g, tot_u, n, d,
        N_PAD=_SCAN_CHUNK, BLOCK_D=block, STORE_TOT=True, CHUNKED=True,
        batch=batch, num_warps=_SCAN_WARPS, num_stages=1,
    )
    tot_g, tot_u = incl_scan_affine_par(tot_g, tot_u, block=block)
    _scan_affine_apply_chunk_par[_batch_grid(n * d_tiles, batch)](
        g_out, u_out, tot_g, tot_u, n, d,
        CHUNK=_SCAN_CHUNK, BLOCK_D=block, batch=batch, num_warps=2, num_stages=1,
    )
    return g_out, u_out


def incl_scan_max_par(x, *, block=16):
    """Inclusive prefix maximum of ``[B,N,D]``."""
    batch, n, d = x.shape
    if n == 0:
        return x
    x = x.contiguous()
    if n <= _SCAN_CHUNK:
        out = torch.empty_like(x)
        _scan_max_reg_par[_batch_grid(triton.cdiv(d, block), batch)](
            x, out, out, n, d,
            N_PAD=_next_pow2(n), BLOCK_D=block, STORE_TOT=False, CHUNKED=False,
            batch=batch, num_warps=_SCAN_WARPS, num_stages=1,
        )
        return out
    n_chunks = triton.cdiv(n, _SCAN_CHUNK)
    out = torch.empty_like(x)
    tot = x.new_empty(batch, n_chunks, d)
    d_tiles = triton.cdiv(d, block)
    _scan_max_reg_par[_batch_grid(n_chunks * d_tiles, batch)](
        x, out, tot, n, d,
        N_PAD=_SCAN_CHUNK, BLOCK_D=block, STORE_TOT=True, CHUNKED=True,
        batch=batch, num_warps=_SCAN_WARPS, num_stages=1,
    )
    tot = incl_scan_max_par(tot, block=block)
    _scan_max_apply_chunk_par[_batch_grid(n * d_tiles, batch)](
        out, tot, n, d,
        CHUNK=_SCAN_CHUNK, BLOCK_D=block, batch=batch, num_warps=2, num_stages=1,
    )
    return out
