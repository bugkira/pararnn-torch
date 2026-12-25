"""Parallel inclusive scans for three-slot TE3C.

Each scan has depth ``O(log N)``. A Hillis-Steele step is one launch over the
scan axis. Sequential prefix kernels do not belong in this module.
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


def incl_scan3_par(jac, resid, *, block=16):
    """Inclusive scan of tile aggregates ``[B,N,9,D]`` and residuals ``[B,N,3,D]``."""
    b, n, nine, d = jac.shape
    if n == 0:
        return jac, resid
    if nine != 9 or resid.shape != (b, n, 3, d):
        raise ValueError("Expected 3x3 tile aggregates")
    jac_a, jac_b = jac.contiguous(), torch.empty_like(jac)
    r_a, r_b = resid.contiguous(), torch.empty_like(resid)
    d_tiles = triton.cdiv(d, block)
    grid = _batch_grid(n * d_tiles, b)

    def launch(offset, src_is_in):
        jin, rin = (jac_a, r_a) if src_is_in else (jac_b, r_b)
        jout, rout = (jac_b, r_b) if src_is_in else (jac_a, r_a)
        _scan3_step_par[grid](
            jin, rin, jout, rout, n, d, offset, BLOCK_D=block, batch=b, num_warps=2, num_stages=1,
        )

    src_is_in = _hillis(n, launch)
    return (jac_a, r_a) if src_is_in else (jac_b, r_b)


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


def incl_scan_nu_par(a, b, *, block=16):
    """Inclusive scan of nu monoid pairs ``[B,N,D]``."""
    batch, n, d = a.shape
    if n == 0:
        return a, b
    a0, b0 = a.contiguous(), b.contiguous()
    a1, b1 = torch.empty_like(a0), torch.empty_like(b0)
    grid = _batch_grid(n * triton.cdiv(d, block), batch)

    def launch(offset, src_is_in):
        ain, bin_ = (a0, b0) if src_is_in else (a1, b1)
        aout, bout = (a1, b1) if src_is_in else (a0, b0)
        _scan_nu_step_par[grid](
            ain, bin_, aout, bout, n, d, offset, BLOCK_D=block, batch=batch, num_warps=2, num_stages=1,
        )

    src_is_in = _hillis(n, launch)
    return (a0, b0) if src_is_in else (a1, b1)


def incl_scan_affine_par(g, u, *, block=16):
    """Inclusive scan of affine pairs ``[B,N,D]``."""
    batch, n, d = g.shape
    if n == 0:
        return g, u
    g0, u0 = g.contiguous(), u.contiguous()
    g1, u1 = torch.empty_like(g0), torch.empty_like(u0)
    grid = _batch_grid(n * triton.cdiv(d, block), batch)

    def launch(offset, src_is_in):
        gin, uin = (g0, u0) if src_is_in else (g1, u1)
        gout, uout = (g1, u1) if src_is_in else (g0, u0)
        _scan_affine_step_par[grid](
            gin, uin, gout, uout, n, d, offset, BLOCK_D=block, batch=batch, num_warps=2, num_stages=1,
        )

    src_is_in = _hillis(n, launch)
    return (g0, u0) if src_is_in else (g1, u1)


def incl_scan_max_par(x, *, block=16):
    """Inclusive prefix maximum of ``[B,N,D]``."""
    batch, n, d = x.shape
    if n == 0:
        return x
    a, b = x.contiguous(), torch.empty_like(x)
    grid = _batch_grid(n * triton.cdiv(d, block), batch)

    def launch(offset, src_is_in):
        inn, out = (a, b) if src_is_in else (b, a)
        _scan_max_step_par[grid](
            inn, out, n, d, offset, BLOCK_D=block, batch=batch, num_warps=2, num_stages=1,
        )

    src_is_in = _hillis(n, launch)
    return a if src_is_in else b
