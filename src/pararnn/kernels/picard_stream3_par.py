"""Two-level parallel Picard for canonical three-slot sLSTM.

Each pass scans windows of length ``W``. Local work inside a window is
``O(W)``. Window boundaries are closed by an inclusive scan of depth
``O(log(T/W))``. Sequential carry across windows is not used.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from pararnn.kernels._fused_common import _tanh
from pararnn.kernels.picard_slstm_sigmoid import _logsigmoid
from pararnn.kernels.picard_stream import _batch_grid, _batch_row, _load_r4
from pararnn.kernels.picard_stream3 import _prepare_h0_3
from pararnn.kernels.slstm3_scan_par import incl_scan_affine_par, incl_scan_nu_par
from pararnn.layout import SLSTM3_SLOTS

_NEG = tl.constexpr(-1.0e30)


@triton.jit
def _logaddexp(a, b):
    mx = tl.maximum(a, b)
    return mx + tl.log(tl.exp(a - mx) + tl.exp(b - mx))


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _picard_window_nu_par(
    WX, R, H0, Hidden, A, B, T, NWin, D: tl.constexpr, W: tl.constexpr,
    MIX: tl.constexpr, BLOCK_D: tl.constexpr, Clipped=None, clip=None, batch=None,
):
    """Window aggregate of the nu monoid. One program owns one window."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    flat = tl.program_id(0)
    w = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = d < D
    ri, rf, rz, ro = _load_r4(R, Clipped, clip, d, (b == 0) & (w == 0), D)
    if H0 is None:
        h0 = tl.zeros((BLOCK_D,), tl.float32)
    else:
        h0 = tl.load(H0 + b * 3 * D + 2 * D + d, mask_d, 0.0)
    a = tl.zeros((BLOCK_D,), tl.float32)
    bb = tl.full((BLOCK_D,), _NEG, tl.float32)
    t0 = w * W
    for k in tl.range(0, W, num_stages=1):
        t = t0 + k
        live = (t < T) & mask_d
        off = (b * T + t) * (4 * D) + d
        xi = tl.load(WX + off, live, 0.0)
        xf = tl.load(WX + off + D, live, 0.0)
        if MIX:
            hp = tl.load(Hidden + (b * T + t - 1) * D + d, live & (t > 0), 0.0)
            hp = tl.where(t == 0, h0, hp)
            zi = xi + ri * hp
            zf = xf + rf * hp
        else:
            zi = xi
            zf = xf
        log_f = _logsigmoid(zf)
        na = log_f + a
        nb = _logaddexp(log_f + bb, zi)
        a = tl.where(live, na, a)
        bb = tl.where(live, nb, bb)
    dst = (b * NWin + w) * D + d
    tl.store(A + dst, a, mask_d)
    tl.store(B + dst, bb, mask_d)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _picard_window_affine_par(
    WX, R, H0, Hidden, NuA, NuB, G, U, NuOut, T, NWin, D: tl.constexpr, W: tl.constexpr,
    MIX: tl.constexpr, BLOCK_D: tl.constexpr, batch=None,
):
    """After the nu scan, form the affine window aggregate and write nu."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    flat = tl.program_id(0)
    w = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = d < D
    ri, rf, rz, ro = _load_r4(R, None, None, d, False, D)
    if H0 is None:
        nu0 = tl.full((BLOCK_D,), _NEG, tl.float32)
        h0 = tl.zeros((BLOCK_D,), tl.float32)
    else:
        nu0 = tl.load(H0 + b * 3 * D + D + d, mask_d, _NEG)
        h0 = tl.load(H0 + b * 3 * D + 2 * D + d, mask_d, 0.0)
    if w == 0:
        nu_start = nu0
    else:
        prev = (b * NWin + w - 1) * D + d
        nu_start = _logaddexp(tl.load(NuA + prev, mask_d, 0.0) + nu0, tl.load(NuB + prev, mask_d, _NEG))
    g_acc = tl.full((BLOCK_D,), 1.0, tl.float32)
    u_acc = tl.zeros((BLOCK_D,), tl.float32)
    nu_prev = nu_start
    t0 = w * W
    for k in tl.range(0, W, num_stages=1):
        t = t0 + k
        live = (t < T) & mask_d
        off = (b * T + t) * (4 * D) + d
        xi = tl.load(WX + off, live, 0.0)
        xf = tl.load(WX + off + D, live, 0.0)
        xz = tl.load(WX + off + 2 * D, live, 0.0)
        if MIX:
            hp = tl.load(Hidden + (b * T + t - 1) * D + d, live & (t > 0), 0.0)
            hp = tl.where(t == 0, h0, hp)
            zi = xi + ri * hp
            zf = xf + rf * hp
            zz = xz + rz * hp
        else:
            zi = xi
            zf = xf
            zz = xz
        log_f = _logsigmoid(zf)
        nu = _logaddexp(log_f + nu_prev, zi)
        g = tl.sigmoid(log_f + nu_prev - zi)
        u = (1.0 - g) * _tanh(zz)
        g_acc = tl.where(live, g * g_acc, g_acc)
        u_acc = tl.where(live, g * u_acc + u, u_acc)
        tl.store(NuOut + (b * T + t) * D + d, nu, live)
        nu_prev = tl.where(live, nu, nu_prev)
    dst = (b * NWin + w) * D + d
    tl.store(G + dst, g_acc, mask_d)
    tl.store(U + dst, u_acc, mask_d)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _picard_window_apply_par(
    WX, R, H0, Hidden, NuSeq, AffG, AffU, Out, Bound, T, M, NWin, D: tl.constexpr,
    W: tl.constexpr, TILE: tl.constexpr, MIX: tl.constexpr, FINAL: tl.constexpr,
    BLOCK_D: tl.constexpr, batch=None,
):
    """Apply scanned carries inside each window and write hidden states."""
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d_tiles = (D + BLOCK_D - 1) // BLOCK_D
    flat = tl.program_id(0)
    w = flat // d_tiles
    d = (flat % d_tiles) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = d < D
    ri, rf, rz, ro = _load_r4(R, None, None, d, False, D)
    if H0 is None:
        c0 = tl.zeros((BLOCK_D,), tl.float32)
        nu0 = tl.full((BLOCK_D,), _NEG, tl.float32)
        h0 = tl.zeros((BLOCK_D,), tl.float32)
    else:
        c0 = tl.load(H0 + b * 3 * D + d, mask_d, 0.0)
        nu0 = tl.load(H0 + b * 3 * D + D + d, mask_d, _NEG)
        h0 = tl.load(H0 + b * 3 * D + 2 * D + d, mask_d, 0.0)
    if w == 0:
        c = c0
        nu_prev = nu0
    else:
        prev = (b * NWin + w - 1) * D + d
        c = tl.load(AffG + prev, mask_d, 1.0) * c0 + tl.load(AffU + prev, mask_d, 0.0)
        nu_prev = tl.load(NuSeq + (b * T + w * W - 1) * D + d, mask_d, _NEG)
    t0 = w * W
    last_c = c
    last_nu = nu_prev
    last_h = h0
    for k in tl.range(0, W, num_stages=1):
        t = t0 + k
        live = (t < T) & mask_d
        off = (b * T + t) * (4 * D) + d
        xi = tl.load(WX + off, live, 0.0)
        xf = tl.load(WX + off + D, live, 0.0)
        xz = tl.load(WX + off + 2 * D, live, 0.0)
        xo = tl.load(WX + off + 3 * D, live, 0.0)
        if MIX:
            hp = tl.load(Hidden + (b * T + t - 1) * D + d, live & (t > 0), 0.0)
            hp = tl.where(t == 0, h0, hp)
            zi = xi + ri * hp
            zf = xf + rf * hp
            zz = xz + rz * hp
            zo = xo + ro * hp
        else:
            zi, zf, zz, zo = xi, xf, xz, xo
        log_f = _logsigmoid(zf)
        nu = _logaddexp(log_f + nu_prev, zi)
        g = tl.sigmoid(log_f + nu_prev - zi)
        c = g * c + (1.0 - g) * _tanh(zz)
        h = tl.sigmoid(zo) * c
        tl.store(Out + (b * T + t) * D + d, h, live)
        last_c = tl.where(live, c, last_c)
        last_nu = tl.where(live, nu, last_nu)
        last_h = tl.where(live, h, last_h)
        nu_prev = tl.where(live, nu, nu_prev)
        c = tl.where(live, c, c)
    if FINAL:
        end = t0 + W
        tile_m = end // TILE
        take = mask_d & ((end % TILE) == 0) & (end <= T) & (tile_m < M)
        dst = ((b * M + tile_m) * 3) * D + d
        tl.store(Bound + dst, last_c, take)
        tl.store(Bound + dst + D, last_nu, take)
        tl.store(Bound + dst + 2 * D, last_h, take)
        if w == 0:
            init = (b * M * 3) * D + d
            tl.store(Bound + init, c0, mask_d)
            tl.store(Bound + init + D, nu0, mask_d)
            tl.store(Bound + init + 2 * D, h0, mask_d)


def _window_for(batch, hidden):
    """Parallel Picard scans window aggregates, so the longest legal window wins."""
    del batch, hidden
    return 32


def stream_picard3_par(wx, r, h0, n_picard, out, fused_passes, window=None, *, clip=None, tile=32):
    """Parallel Picard. Returns tile-input boundaries ``[B,M,3,H]``."""
    b, t, gates = wx.shape
    d = gates // 4
    m = (t + tile - 1) // tile
    if fused_passes != 1 and not (fused_passes == 4 and n_picard == 3):
        raise ValueError("Use fused_passes=1, or fused_passes=4 with n_picard=3")
    if wx.dtype != torch.float32:
        raise ValueError("Three-slot Picard currently requires FP32 projections")
    if r.shape != (4, d):
        raise ValueError("Expected FP32 Picard inputs and diagonal weights")
    wx, r = wx.contiguous(), r.contiguous()
    clipped = None if clip is None else torch.empty_like(r)
    if out is None:
        out = wx.new_empty(b, m, SLSTM3_SLOTS, d)
    elif out.shape != (b, m, SLSTM3_SLOTS, d) or out.dtype != torch.float32:
        raise ValueError(f"out shape {tuple(out.shape)} != {(b, m, SLSTM3_SLOTS, d)}")
    h0 = _prepare_h0_3(h0, b, d, wx)
    if window is None:
        window = _window_for(b, d)
    if window not in (2, 4, 8, 16, 32) or tile % window:
        raise ValueError("Picard window must divide the tile length")
    n_win = (t + window - 1) // window
    hidden = None
    block = 64
    d_tiles = triton.cdiv(d, block)
    with torch.cuda.device(wx.device):
        for p in range(fused_passes):
            mix = hidden is not None
            a = wx.new_empty(b, n_win, d)
            bb = wx.new_empty(b, n_win, d)
            _picard_window_nu_par[_batch_grid(n_win * d_tiles, b)](
                wx, r, h0, hidden if mix else wx, a, bb, t, n_win, d,
                W=window, MIX=mix, BLOCK_D=block, Clipped=clipped if p == 0 else None,
                clip=None if clip is None else float(clip), batch=b, num_warps=2, num_stages=1,
            )
            a, bb = incl_scan_nu_par(a, bb)
            g = wx.new_empty(b, n_win, d)
            u = wx.new_empty(b, n_win, d)
            nu_seq = wx.new_empty(b, t, d)
            _picard_window_affine_par[_batch_grid(n_win * d_tiles, b)](
                wx, r, h0, hidden if mix else wx, a, bb, g, u, nu_seq, t, n_win, d,
                W=window, MIX=mix, BLOCK_D=block, batch=b, num_warps=2, num_stages=1,
            )
            g, u = incl_scan_affine_par(g, u)
            nxt = wx.new_empty(b, t, d)
            final = p == fused_passes - 1
            _picard_window_apply_par[_batch_grid(n_win * d_tiles, b)](
                wx, r, h0, hidden if mix else wx, nu_seq, g, u, nxt, out, t, m, n_win, d,
                W=window, TILE=tile, MIX=mix, FINAL=final, BLOCK_D=block, batch=b, num_warps=2, num_stages=1,
            )
            hidden = nxt
    return out if clipped is None else (out, clipped)
