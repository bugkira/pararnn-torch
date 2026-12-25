"""Projected sigmoid sLSTM with three Picard and three tile-exact Newton steps."""

from statistics import median

import torch

from pararnn.kernels.picard_stream3 import stream_picard3
from pararnn.kernels.slstm3_dy import reverse as _reverse
from pararnn.kernels.slstm3_tile import tile_newton_solve
from pararnn.kernels.slstm3_tile_dy import reverse as _tile_reverse
from pararnn.kernels.slstm_register import ResidualWorkspace as ResidualWorkspace
from pararnn.layout import SLSTM3_SLOTS


def _check_cell(cell, wx, h0):
    if cell.mix != "diag" or cell.recurrence != "sigmoid":
        raise ValueError("G4 requires a diagonal sigmoid cell")
    if wx.ndim != 3 or not all(wx.shape) or wx.shape[2] % 4:
        raise ValueError("Expected nonempty projected gates [B,T,4D]")
    if not wx.is_cuda or wx.dtype != torch.float32:
        raise ValueError("Expected FP32 CUDA projections")
    if h0 is not None and h0.shape != (wx.shape[0], SLSTM3_SLOTS, wx.shape[2] // 4):
        raise ValueError("Expected initial state [B,3,D]")
    for x in (cell.R, h0):
        if x is not None and (not x.is_cuda or x.dtype != torch.float32 or x.device != wx.device):
            raise ValueError("Expected FP32 tensors on the same GPU")


def _picard(cell, wx, h0, *, inline_clamp=False):
    _check_cell(cell, wx, h0)
    if inline_clamp and cell.max_recurrent_norm is not None:
        return stream_picard3(wx, cell.R, h0, n_picard=3, out=None, fused_passes=4,
                              clip=float(cell.max_recurrent_norm))
    r = cell.clipped_r()
    return stream_picard3(wx, r, h0, n_picard=3, out=None, fused_passes=4), r


_cache = {}
_LAYOUTS = ((2, 1), (2, 2), (2, 4), (4, 1), (4, 2), (8, 1))


def clear_cache():
    """Discard the measured configurations without changing Triton's compilation cache."""
    _cache.clear()


def candidates(wx):
    """Return independent parameter sets, with the reference first."""
    if wx.dtype == torch.float32:
        configs = [dict(method=m) for m in ("g4", "stages", "pipeline", "g2")]
        configs.extend(dict(method="block", groups=g, length=l) for g, l in _LAYOUTS)
    elif wx.dtype == torch.bfloat16:
        configs = [dict(method=m, num_warps=1) for m in ("mixed", "pack")]
        configs.extend(dict(method="vote", num_warps=w) for w in (1, 2, 4, 8))
    else:
        raise ValueError("Expected FP32 or BF16 projections")
    return [dict(c, double_buffer=db) for c in configs for db in (False, True)]


def _reject_config(config):
    if config is not None:
        raise ValueError("G4 three-slot solver does not accept config on this branch")


def _original(guess, wx, r, h0, eps, fast, residual_workspace):
    del fast
    return tile_newton_solve(
        guess, wx, r, h0, eps=eps, residual_workspace=residual_workspace,
    )


def _newton(cell, wx, guess, r, h0, fast, *, residual_workspace=None, config=None):
    _reject_config(config)
    return _original(guess, wx, r, h0, cell.eps, fast, residual_workspace)


@torch.no_grad()
def tune(cell, wx, guess, r, h0=None, *, residual_workspace):
    """Auto-tuning is deferred until the three-slot v1.4 kernels are ported."""
    raise ValueError("G4 three-slot solver does not accept config on this branch")


def _select(cell, wx, guess, r, h0, residual_workspace):
    raise ValueError("G4 three-slot solver does not accept config on this branch")


def _solve(config, guess, wx, r, h0, eps, workspace):
    _reject_config(config)
    return _original(guess, wx, r, h0, eps, True, workspace)


def _measure(run):
    run()
    run()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    events[0].record()
    for end in events[1:]:
        run()
        end.record()
    events[-1].synchronize()
    return median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


@torch.no_grad()
def forward(cell, wx, h0=None, *, fast=False, inline_clamp=False, residual_workspace=None, config=None,
            return_bound=False):
    """Return [B,T,3,D] states, a device residual to check, and clipped R for reverse.

    With inline_clamp=True the Picard kernel also produces the clipped weights.
    Newton updates only tile boundaries, then projects c̄ and h into [-1, 1]
    and ν into the reachable box. The full trajectory is materialized afterwards.
    ``return_bound=True`` also returns the tile-input boundaries ``[B,M,3,D]``.
    The public G4 path is the three-slot FP32 tile-exact solver. `config` is rejected on this branch.
    """
    _reject_config(config)
    guess, r = _picard(cell, wx, h0, inline_clamp=inline_clamp)
    if return_bound:
        states, residual, bound = tile_newton_solve(
            guess, wx, r, h0, eps=cell.eps, residual_workspace=residual_workspace, return_bound=True,
        )
        return states, residual, r, bound
    states, residual = _newton(cell, wx, guess, r, h0, fast, residual_workspace=residual_workspace)
    return states, residual, r


@torch.no_grad()
def reverse(cell, wx, dy, states, r, h0=None, *, fast=False, batch_reduce=False, bound=None):
    """Return dWX, masked dR, db and dh0 for a hidden-only loss with dy [B,T,D].

    In fast mode db uses compensated FP32 accumulation with a different sum order.
    Set batch_reduce=True in fast mode to reduce dR and db together for any positive batch size.
    By default PyTorch reduces across the batch, including B=8 where v1.2 used a single kernel.
    Pass tile-input boundaries as ``bound`` to recompute each 32-step tile in shared
    memory. The checkpoint kernel is used when ``states`` is omitted, and also when
    the hidden width is at least 512, or at least 256 on sequences of length 8192.
    Narrower cells stay on the full-state reverse, which is faster there.
    """
    hidden = wx.shape[2] // 4
    use_tile = bound is not None and (
        states is None or hidden >= 512 or (hidden >= 256 and wx.shape[1] >= 8192)
    )
    if use_tile:
        del states, fast, batch_reduce
        return _tile_reverse(cell, wx, dy, bound, r, h0)
    return _reverse(
        cell, wx, dy, states, r, h0, fuse_r=batch_reduce, fuse_bias=fast,
        guard_variant=27, batch_reduce=batch_reduce,
    )
