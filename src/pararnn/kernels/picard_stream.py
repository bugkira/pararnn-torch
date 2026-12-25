"""Warp-local parallel Picard for the diagonal sigmoid recurrence."""

import torch
import triton
import triton.language as tl

from pararnn.kernels._fused_common import _tanh
from pararnn.kernels.picard_slstm_sigmoid import (
    _compose_floor,
    _compose_maxplus,
    _logsigmoid,
    _prepare_h0,
    _prepare_out,
)


def _batch_grid(groups, batch):
    if batch < 1:
        raise ValueError("Expected a positive batch size")
    # CUDA limits grid.y to 65535. Pad only the last plane of rows.
    planes = triton.cdiv(batch, 65535)
    return groups, triton.cdiv(batch, planes), planes


@triton.jit
def _batch_row():
    return tl.program_id(2).to(tl.int64) * tl.num_programs(1) + tl.program_id(1)


@triton.jit
def _window(xi, xf, xz, xo, c0, n0, m0, row, prev):
    logf = _logsigmoid(xf)
    a = tl.where((row == 0) & (n0 == 0.0), -float("inf"), logf)
    ma, mb = tl.associative_scan((a, xi), 0, _compose_maxplus)
    m = tl.maximum(ma + m0, mb)
    prior = tl.where(row == 0, m0, tl.gather(m, prev, axis=0))
    i = tl.exp(xi - m)
    f = tl.exp(logf + prior - m)
    coeff = (f, i, tl.full(i.shape, 1.0, tl.float32), i * _tanh(xz))
    aa, bb, dd, cc = tl.associative_scan(coeff, 0, _compose_floor)
    n = tl.maximum(aa * n0 + bb, dd)
    c = aa * c0 + cc
    return c, n, m, tl.sigmoid(xo) * (c / n)


@triton.jit
def _load_r4(R, Clipped, clip, d, writer, D: tl.constexpr):
    valid = d < D
    weights = ()
    for k in tl.static_range(4):
        offset = d + k * D
        value = tl.load(R + offset, valid, 0.0)
        if Clipped is not None:
            # Ordered comparisons leave NaN weights unchanged.
            value = tl.where(value < -clip, -clip, value)
            value = tl.where(value > clip, clip, value)
            tl.store(Clipped + offset, value, valid & writer)
        weights += (value,)
    return weights


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _picard_stream_kernel(WX, R, H0, Hidden, Out, T, D: tl.constexpr, FINAL: tl.constexpr,
                          W: tl.constexpr, C: tl.constexpr, PASSES: tl.constexpr,
                          Clipped=None, clip=None, batch=None):
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    row = tl.arange(0, W)[:, None] + tl.full((1, C), 0, tl.int32)
    d = tl.program_id(0) * C + tl.arange(0, C)[None, :]
    prev = tl.maximum(row - 1, 0)
    last = tl.full((W, C), W - 1, tl.int32)
    zero = tl.full((W, C), 0.0, tl.float32)
    if H0 is None:
        c0, n0, m0, h0 = zero, zero, zero, zero
    else:
        init = b * 4 * D + d + row * 0
        c0 = tl.load(H0 + init, d < D, 0.0)
        n0 = tl.load(H0 + init + D, d < D, 0.0)
        m0 = tl.load(H0 + init + 2 * D, d < D, 0.0)
        h0 = tl.load(H0 + init + 3 * D, d < D, 0.0)
    boundaries = ()
    for k in tl.static_range(PASSES):
        boundaries += ((c0, n0, m0, h0),)
    if Hidden is not None or PASSES > 1:
        # d has a single time row. Only batch zero publishes weights for later kernels.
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
            c_in, n_in, m_in, h_in = boundaries[p]
            if Hidden is not None:
                hp = tl.load(Hidden + (b * T + t - 1) * D + d, mask & (t > 0), 0.0)
                hp = tl.where(t == 0, h0, hp)
            if Hidden is not None or p > 0:
                zi, zf, zz, zo = xi + ri * hp, xf + rf * hp, xz + rz * hp, xo + ro * hp
            else:
                zi, zf, zz, zo = xi, xf, xz, xo
            c, n, m, h = _window(zi, zf, zz, zo, c_in, n_in, m_in, row, prev)
            if p + 1 < PASSES:
                # The next pass needs h[t-1] from this pass, including the window seam.
                hp = tl.where(row == 0, h_in, tl.gather(h, prev, axis=0))
            updated += ((tl.gather(c, last, axis=0), tl.gather(n, last, axis=0),
                         tl.gather(m, last, axis=0), tl.gather(h, last, axis=0)),)
        boundaries = updated
        if FINAL:
            tl.store(Out + off, c, mask)
            tl.store(Out + off + D, n, mask)
            tl.store(Out + off + 2 * D, m, mask)
            tl.store(Out + off + 3 * D, h, mask)
        else:
            tl.store(Out + (b * T + t) * D + d, h, mask)


def stream_picard(wx, r, h0, n_picard, out, fused_passes, window=None, *, clip=None):
    """Return the Picard trajectory and, when clipping inline, the clipped weights."""
    b, t, gates = wx.shape
    d = gates // 4
    if fused_passes != 1 and not (fused_passes == 4 and n_picard == 3):
        raise ValueError("Use fused_passes=1, or fused_passes=4 with n_picard=3")
    if wx.dtype == torch.bfloat16:
        if fused_passes != 4 or out is not None or r.dtype != torch.float32:
            raise ValueError("BF16 projections require fused Picard and FP32 weights")
    elif wx.dtype != torch.float32:
        raise ValueError("Unsupported Picard storage")
    if r.shape != (4, d):
        raise ValueError("Expected FP32 Picard inputs and diagonal weights")
    if clip is not None:
        if fused_passes != 4:
            raise ValueError("Inline clipping requires the four-pass Picard kernel")
        if not (b and t and d) or gates % 4 or r.dtype != torch.float32 or r.device != wx.device:
            raise ValueError("Inline clipping requires nonempty [B,T,4D] inputs and matching weights")
    wx, r = wx.contiguous(), r.contiguous()
    clipped = None if clip is None else torch.empty_like(r)
    template = r if wx.dtype == torch.bfloat16 else wx
    out = _prepare_out(template, out, b, t, d)
    if not out.is_contiguous():
        raise ValueError("Expected contiguous Picard output")
    if h0 is not None:
        h0 = _prepare_h0(r, h0, b, d)
    launches = (n_picard + 1) // fused_passes
    scratch = [wx.new_empty(b, t, d) for _ in range(min(2, launches - 1))]
    hidden = None
    # Wide batches fill the GPU even with more channels per warp.
    if window is None:
        lanes = b * d
        window = 16 if lanes <= 2048 else 8 if lanes <= 8192 else 4 if lanes <= 32768 else 2
    if window not in (2, 4, 8, 16, 32):
        raise ValueError("Expected a power-of-two Picard window in [2, 32]")
    channels = 32 // window
    with torch.cuda.device(wx.device):
        for p in range(launches):
            final = p == launches - 1
            dst = out if final else scratch[p % 2]
            kernel = _picard_stream_kernel[_batch_grid(triton.cdiv(d, channels), b)](
                wx, r, h0, hidden, dst, t, d, final, window, channels, fused_passes,
                clipped, clip, batch=b, num_warps=1, num_stages=1
            )
            if kernel.n_spills:
                raise RuntimeError(f"Picard spilled {kernel.n_spills} words")
            hidden = dst
    return out if clipped is None else (out, clipped)
