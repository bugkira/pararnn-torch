"""Guarded G4 adjoint for losses on the hidden output of diagonal sigmoid sLSTM."""

import torch
import triton
import triton.language as tl

from pararnn.kernels.picard_stream import _batch_grid
from pararnn.kernels.slstm_block_jacobi import _jacobi_kernel


@triton.jit
def _sum_batch(X, col, mask, D: tl.constexpr, batch):
    # Sum each 16-row block in the original order, then compensate across blocks.
    total = tl.full(col.shape, 0.0, tl.float32)
    correction = tl.full(col.shape, 0.0, tl.float32)
    for start in tl.range(0, batch, 16, num_stages=1):
        block = tl.full(col.shape, 0.0, tl.float32)
        for i in tl.static_range(4):
            row = start.to(tl.int64) + i
            partial = tl.load(X + row * D + col, mask & (row < batch), 0.0)
            for j in tl.static_range(4, 16, 4):
                partial += tl.load(X + (row + j) * D + col, mask & (row + j < batch), 0.0)
            block += partial
        value = block - correction
        updated = total + value
        correction = (updated - total) - value
        total = updated
    return total


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _reduce_batch(Gr, Gb, R, Dr, Db, clip, D: tl.constexpr, batch, BLOCK: tl.constexpr):
    col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    total = _sum_batch(Gr, col, mask, D, batch)
    if clip is not None:
        total *= tl.abs(tl.load(R + col, mask, 0.0)) <= clip
    tl.store(Dr + col, total, mask)
    if Gb is not None:
        tl.store(Db + col, _sum_batch(Gb, col, mask, D, batch), mask)


def reverse(cell, wx, dy, states, r, h0=None, *, fuse_r=False, fuse_bias=False, guard_variant=0,
            batch_reduce=False):
    if guard_variant not in (0, 6, 27):
        raise ValueError("Expected a hidden adjoint guard variant of 0, 6 or 27")
    b, t, slots, d = states.shape
    if not (cell.mix == "diag" and cell.recurrence == "sigmoid" and slots == 4 and t > 0):
        raise ValueError("Expected nonempty diagonal sigmoid sLSTM")
    if wx.shape != (b, t, 4 * d) or dy.shape != (b, t, d) or r.shape != (4, d):
        raise ValueError("Expected projected gates [B,T,4D], hidden gradient [B,T,D], R [4,D]")
    if h0 is not None and h0.shape != (b, 4, d):
        raise ValueError("Expected initial state [B,4,D]")
    inputs = (states, wx, dy, r, cell.R, h0)
    if wx.dtype == torch.bfloat16:
        if dy.dtype != wx.dtype or states.dtype != torch.float32:
            raise ValueError("Expected BF16 dy and FP32 states")
        if wx.device != states.device or dy.device != states.device:
            raise ValueError("Expected colocated inputs")
        checked = (r, cell.R, h0)
    else:
        checked = inputs
    for x in checked:
        if x is not None and (x.dtype != torch.float32 or not x.is_cuda or x.device != states.device):
            raise ValueError("Expected FP32 tensors on the same GPU")
    if batch_reduce:
        if not (b > 0 and fuse_r and fuse_bias):
            raise ValueError("Batch reduction requires a positive batch size and fast mode")
        if cell.R.shape != (4, d) or any(not x.is_contiguous() for x in inputs if x is not None):
            raise ValueError("Batch reduction requires contiguous inputs and weights [4,D]")
    dw = states.new_empty(wx.shape)
    gr = states.new_empty((b, 4, d))
    dh = torch.empty_like(gr)
    gb = torch.empty_like(gr) if fuse_bias else None
    dr = states.new_empty((4, d)) if fuse_r else None
    db = states.new_empty((4 * d,)) if dr is not None and fuse_bias else None
    with torch.cuda.device(states.device):
        _jacobi_kernel[_batch_grid(triton.cdiv(d, 8), b)](
            states.contiguous(), wx.contiguous(), r.contiguous(),
            None if h0 is None else h0.contiguous(), dy.contiguous(),
            dw, gr, dh, t, float(cell.eps), 1.0, d, True, 4,
            SCALED=True, GUARD=True, HIDDEN_ONLY=True, GradBias=gb, GUARD_VARIANT=guard_variant,
            batch=b, num_warps=1, num_stages=1,
            ptx_options="--warn-on-spills --warning-as-error",
        )
        if dr is not None:
            _reduce_batch[(triton.cdiv(4 * d, 128),)](
                gr, gb, cell.R.contiguous(), dr, db, cell.max_recurrent_norm, 4 * d, b, 128,
                num_warps=4, ptx_options="--warn-on-spills --warning-as-error",
            )
            return dw, dr, db if fuse_bias else dw.sum((0, 1)), dh
    dr = gr.sum(0)
    if cell.max_recurrent_norm is not None:
        dr *= cell.R.abs() <= cell.max_recurrent_norm
    return dw, dr, gb.sum(0).flatten() if fuse_bias else dw.sum((0, 1)), dh


def fused_r(cell, wx, dy, states, r):
    return reverse(cell, wx, dy, states, r, fuse_r=True)


def fused_bias(cell, wx, dy, states, r):
    return reverse(cell, wx, dy, states, r, fuse_r=True, fuse_bias=True)
