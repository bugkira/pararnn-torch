"""Guarded G4 adjoint for hidden-only losses of canonical three-slot sLSTM."""

import torch
import triton

from pararnn.kernels.picard_stream import _batch_grid
from pararnn.kernels.slstm3_jacobi import _jacobi3_kernel
from pararnn.kernels.slstm_dy import _reduce_batch
from pararnn.layout import SLSTM3_SLOTS


def reverse(cell, wx, dy, states, r, h0=None, *, fuse_r=False, fuse_bias=False, guard_variant=27,
            batch_reduce=False):
    if guard_variant not in (0, 6, 27):
        raise ValueError("Expected a hidden adjoint guard variant of 0, 6 or 27")
    b, t, slots, d = states.shape
    if not (cell.mix == "diag" and cell.recurrence == "sigmoid" and slots == SLSTM3_SLOTS and t > 0):
        raise ValueError("Expected nonempty diagonal sigmoid three-slot sLSTM")
    if wx.shape != (b, t, 4 * d) or dy.shape != (b, t, d) or r.shape != (4, d):
        raise ValueError("Expected projected gates [B,T,4D], hidden gradient [B,T,D], R [4,D]")
    if h0 is not None and h0.shape != (b, SLSTM3_SLOTS, d):
        raise ValueError("Expected initial state [B,3,D]")
    inputs = (states, wx, dy, r, cell.R, h0)
    if wx.dtype != torch.float32 or dy.dtype != torch.float32:
        raise ValueError("Three-slot reverse currently requires FP32 projections and dy")
    for x in inputs:
        if x is not None and (x.dtype != torch.float32 or not x.is_cuda or x.device != states.device):
            raise ValueError("Expected FP32 tensors on the same GPU")
    if batch_reduce:
        if not (b > 0 and fuse_r and fuse_bias):
            raise ValueError("Batch reduction requires a positive batch size and fast mode")
        if cell.R.shape != (4, d) or any(not x.is_contiguous() for x in inputs if x is not None):
            raise ValueError("Batch reduction requires contiguous inputs and weights [4,D]")
    dw = states.new_empty(wx.shape)
    gr = states.new_empty((b, 4, d))
    dh = states.new_empty((b, SLSTM3_SLOTS, d))
    gb = torch.empty_like(gr) if fuse_bias else None
    dr = states.new_empty((4, d)) if fuse_r else None
    db = states.new_empty((4 * d,)) if dr is not None and fuse_bias else None
    with torch.cuda.device(states.device):
        _jacobi3_kernel[_batch_grid(triton.cdiv(d, 8), b)](
            states.contiguous(), wx.contiguous(), r.contiguous(),
            None if h0 is None else h0.contiguous(), dy.contiguous(),
            dw, gr, dh, t, 1.0, d,
            GUARD_VARIANT=guard_variant, GradBias=gb, batch=b,
            num_warps=1, num_stages=1,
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
