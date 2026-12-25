"""Warp-local Picard for canonical no-floor sLSTM slots ``(c̄, ν, h)``."""

import torch
import triton
import triton.language as tl

from pararnn.kernels._fused_common import _tanh
from pararnn.kernels.picard_slstm_sigmoid import _logsigmoid
from pararnn.kernels.picard_stream import _batch_grid, _batch_row, _load_r4
from pararnn.layout import SLSTM3_SLOTS


@triton.jit
def _logaddexp(a, b):
    mx = tl.maximum(a, b)
    return mx + tl.log(tl.exp(a - mx) + tl.exp(b - mx))


@triton.jit
def _compose_nu(a_lhs, b_lhs, a_rhs, b_rhs):
    # Earlier window fragment is lhs; later fragment is rhs.
    return a_rhs + a_lhs, _logaddexp(a_rhs + b_lhs, b_rhs)


@triton.jit
def _compose_affine(g_lhs, u_lhs, g_rhs, u_rhs):
    return g_rhs * g_lhs, g_rhs * u_lhs + u_rhs


@triton.jit
def _window3(xi, xf, xz, xo, c0, nu0, row, prev):
    log_f = _logsigmoid(xf)
    a_scan, nu_scan = tl.associative_scan((log_f, xi), 0, _compose_nu)
    nu = _logaddexp(a_scan + nu0, nu_scan)
    nu_prev = tl.where(row == 0, nu0, tl.gather(nu, prev, axis=0))
    g = tl.sigmoid(log_f + nu_prev - xi)
    u = (1.0 - g) * _tanh(xz)
    g_scan, u_scan = tl.associative_scan((g, u), 0, _compose_affine)
    c = g_scan * c0 + u_scan
    h = tl.sigmoid(xo) * c
    return c, nu, h


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _picard_stream3_kernel(
    WX, R, H0, Hidden, Out, Bound, T, M, D: tl.constexpr, FINAL: tl.constexpr,
    W: tl.constexpr, C: tl.constexpr, PASSES: tl.constexpr, TILE: tl.constexpr,
    Clipped=None, clip=None, batch=None,
):
    """Sequential over T/M. Not the parallel solver."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    row = tl.arange(0, W)[:, None] + tl.full((1, C), 0, tl.int32)
    d = tl.program_id(0) * C + tl.arange(0, C)[None, :]
    prev = tl.maximum(row - 1, 0)
    last = tl.full((W, C), W - 1, tl.int32)
    zero = tl.full((W, C), 0.0, tl.float32)
    neg = tl.full((W, C), -1.0e30, tl.float32)
    if H0 is None:
        c0, nu0, h0 = zero, neg, zero
    else:
        init = b * 3 * D + d + row * 0
        c0 = tl.load(H0 + init, d < D, 0.0)
        nu0 = tl.load(H0 + init + D, d < D, -1.0e30)
        h0 = tl.load(H0 + init + 2 * D, d < D, 0.0)
    boundaries = ()
    for k in tl.static_range(PASSES):
        boundaries += ((c0, nu0, h0),)
    if FINAL:
        init0 = (b * M * 3) * D + d + row * 0
        first = row == 0
        tl.store(Bound + init0, c0, first & (d < D))
        tl.store(Bound + init0 + D, nu0, first & (d < D))
        tl.store(Bound + init0 + 2 * D, h0, first & (d < D))
    if Hidden is not None or PASSES > 1:
        ri, rf, rz, ro = _load_r4(R, Clipped, clip, d, b == 0, D)
    for start in tl.range(0, T, W, num_stages=1):
        t = start + row
        mask = (t < T) & (d < D)
        off = (b * T + t) * (4 * D) + d
        xi = tl.load(WX + off, mask, 0.0).to(tl.float32)
        xf = tl.load(WX + off + D, mask, 0.0).to(tl.float32)
        xz = tl.load(WX + off + 2 * D, mask, 0.0).to(tl.float32)
        xo = tl.load(WX + off + 3 * D, mask, 0.0).to(tl.float32)
        updated = ()
        for p in tl.static_range(PASSES):
            c_in, nu_in, h_in = boundaries[p]
            if Hidden is not None:
                hp = tl.load(Hidden + (b * T + t - 1) * D + d, mask & (t > 0), 0.0)
                hp = tl.where(t == 0, h0, hp)
            if Hidden is not None or p > 0:
                zi, zf, zz, zo = xi + ri * hp, xf + rf * hp, xz + rz * hp, xo + ro * hp
            else:
                zi, zf, zz, zo = xi, xf, xz, xo
            c, nu, h = _window3(zi, zf, zz, zo, c_in, nu_in, row, prev)
            if p + 1 < PASSES:
                hp = tl.where(row == 0, h_in, tl.gather(h, prev, axis=0))
            updated += ((tl.gather(c, last, axis=0), tl.gather(nu, last, axis=0),
                         tl.gather(h, last, axis=0)),)
        boundaries = updated
        if FINAL:
            end = start + W
            tile_m = end // TILE
            take = (row == W - 1) & ((end % TILE) == 0) & (end <= T) & (tile_m < M) & (d < D)
            dst = ((b * M + tile_m) * 3) * D + d + row * 0
            tl.store(Bound + dst, c, take)
            tl.store(Bound + dst + D, nu, take)
            tl.store(Bound + dst + 2 * D, h, take)
        else:
            tl.store(Out + (b * T + t) * D + d, h, mask)


def _prepare_h0_3(h0, batch, d_h, template):
    if h0 is None:
        return None
    h0_buf = h0.contiguous()
    if h0_buf.shape != (batch, SLSTM3_SLOTS, d_h):
        raise ValueError(f"h0 shape {tuple(h0_buf.shape)} != {(batch, SLSTM3_SLOTS, d_h)}")
    if h0_buf.dtype != torch.float32:
        h0_buf = h0_buf.to(dtype=torch.float32)
    if h0_buf.device != template.device:
        raise ValueError("Expected h0 on the same GPU")
    return h0_buf


def stream_picard3(wx, r, h0, n_picard, out, fused_passes, window=None, *, clip=None, tile=32, mode="parallel"):
    """Return tile-input boundaries ``[B,M,3,H]`` for the canonical Picard start."""
    if mode not in ("parallel", "seq_fast"):
        raise ValueError('mode must be "parallel" or "seq_fast"')
    if mode == "parallel":
        from pararnn.kernels.picard_stream3_par import stream_picard3_par

        return stream_picard3_par(
            wx, r, h0, n_picard, out, fused_passes, window, clip=clip, tile=tile,
        )
    b, t, gates = wx.shape
    d = gates // 4
    m = (t + tile - 1) // tile
    if fused_passes != 1 and not (fused_passes == 4 and n_picard == 3):
        raise ValueError("Use fused_passes=1, or fused_passes=4 with n_picard=3")
    if wx.dtype != torch.float32:
        raise ValueError("Three-slot Picard currently requires FP32 projections")
    if r.shape != (4, d):
        raise ValueError("Expected FP32 Picard inputs and diagonal weights")
    if clip is not None:
        if fused_passes != 4:
            raise ValueError("Inline clipping requires the four-pass Picard kernel")
        if not (b and t and d) or gates % 4 or r.dtype != torch.float32 or r.device != wx.device:
            raise ValueError("Inline clipping requires nonempty [B,T,4D] inputs and matching weights")
    wx, r = wx.contiguous(), r.contiguous()
    clipped = None if clip is None else torch.empty_like(r)
    if out is None:
        out = wx.new_empty(b, m, SLSTM3_SLOTS, d)
    elif out.shape != (b, m, SLSTM3_SLOTS, d) or out.dtype != torch.float32:
        raise ValueError(f"out shape {tuple(out.shape)} != {(b, m, SLSTM3_SLOTS, d)}")
    if not out.is_contiguous():
        raise ValueError("Expected contiguous Picard output")
    h0 = _prepare_h0_3(h0, b, d, wx)
    launches = (n_picard + 1) // fused_passes
    scratch = [wx.new_empty(b, t, d) for _ in range(min(2, launches - 1))]
    hidden = None
    if window is None:
        lanes = b * d
        window = 16 if lanes <= 2048 else 8 if lanes <= 8192 else 4 if lanes <= 32768 else 2
    if window not in (2, 4, 8, 16, 32):
        raise ValueError("Expected a power-of-two Picard window in [2, 32]")
    if tile % window:
        raise ValueError("Picard window must divide the tile length")
    channels = 32 // window
    with torch.cuda.device(wx.device):
        for p in range(launches):
            final = p == launches - 1
            dst = out if final else scratch[p % 2]
            kernel = _picard_stream3_kernel[_batch_grid(triton.cdiv(d, channels), b)](
                wx, r, h0, hidden, dst, out, t, m, d, final, window, channels, fused_passes, tile,
                clipped, clip, batch=b, num_warps=1, num_stages=1,
            )
            if kernel.n_spills:
                raise RuntimeError(f"Picard spilled {kernel.n_spills} words")
            hidden = dst
    return out if clipped is None else (out, clipped)
