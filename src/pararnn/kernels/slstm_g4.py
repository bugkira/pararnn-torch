"""Projected sigmoid sLSTM with three Picard and three tile-exact Newton steps."""

from statistics import median

import torch

from pararnn.kernels.picard_stream3 import stream_picard3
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


def _check_mode(mode):
    if mode not in ("parallel", "seq_fast"):
        raise ValueError('mode must be "parallel" or "seq_fast"')


def _picard(cell, wx, h0, *, inline_clamp=False, mode="parallel"):
    _check_cell(cell, wx, h0)
    _check_mode(mode)
    if inline_clamp and cell.max_recurrent_norm is not None:
        return stream_picard3(wx, cell.R, h0, n_picard=3, out=None, fused_passes=4,
                              clip=float(cell.max_recurrent_norm), mode=mode)
    r = cell.clipped_r()
    return stream_picard3(wx, r, h0, n_picard=3, out=None, fused_passes=4, mode=mode), r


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


def _original(bound, wx, r, h0, eps, fast, residual_workspace, mode="parallel"):
    del fast
    return tile_newton_solve(
        bound, wx, r, h0, eps=eps, residual_workspace=residual_workspace, mode=mode,
    )


def _newton(cell, wx, bound, r, h0, fast, *, residual_workspace=None, config=None, mode="parallel"):
    _reject_config(config)
    return _original(bound, wx, r, h0, cell.eps, fast, residual_workspace, mode=mode)


@torch.no_grad()
def tune(cell, wx, guess, r, h0=None, *, residual_workspace):
    """Auto-tuning is deferred until the three-slot v1.4 kernels are ported."""
    raise ValueError("G4 three-slot solver does not accept config on this branch")


def _select(cell, wx, guess, r, h0, residual_workspace):
    raise ValueError("G4 three-slot solver does not accept config on this branch")


def _solve(config, guess, wx, r, h0, eps, workspace):
    _reject_config(config)
    return _original(guess, wx, r, h0, eps, True, workspace, mode="parallel")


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
def forward(cell, wx, h0=None, *, fast=False, inline_clamp=False, residual_workspace=None, config=None, mode="parallel"):
    """Return hidden [B,T,D], a device residual to check, clipped R, and tile boundaries.

    ``mode="parallel"`` is the default public solver. ``mode="seq_fast"`` keeps
    the labeled sequential kernels and must not be reported as an ``O(log T)`` scan.
    With inline_clamp=True the Picard kernel also produces the clipped weights.
    Picard writes only tile-input boundaries. Newton updates those boundaries,
    then projects c̄ and h into [-1, 1] and ν into the reachable box.
    Reverse recomputes each 32-step tile from the returned boundaries.
    The public G4 path is the three-slot FP32 tile-exact solver. `config` is rejected on this branch.
    """
    _reject_config(config)
    _check_mode(mode)
    bound, r = _picard(cell, wx, h0, inline_clamp=inline_clamp, mode=mode)
    hidden, residual, bound = _newton(
        cell, wx, bound, r, h0, fast, residual_workspace=residual_workspace, mode=mode,
    )
    return hidden, residual, r, bound


@torch.no_grad()
def reverse(cell, wx, dy, bound, r, h0=None, *, fast=False, batch_reduce=False, mode="parallel"):
    """Return dWX, masked dR, db and dh0 from tile-input boundaries.

    ``mode="parallel"`` scans tile adjoints. ``mode="seq_fast"`` walks tiles
    sequentially. ``fast`` and ``batch_reduce`` stay in the signature for
    existing callers; the checkpoint kernel reduces dR and db in FP32 after the launch.
    """
    del fast, batch_reduce
    _check_mode(mode)
    return _tile_reverse(cell, wx, dy, bound, r, h0, mode=mode)
