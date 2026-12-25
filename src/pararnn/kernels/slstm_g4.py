"""Projected sigmoid sLSTM with three Picard and three guarded Newton steps."""

from copy import deepcopy
from statistics import median

import torch

from pararnn.kernels.picard_stream import stream_picard
from pararnn.kernels.slstm_dy import reverse as _reverse
from pararnn.kernels.slstm_register import ResidualWorkspace as ResidualWorkspace, register_solve


def _picard(cell, wx, h0, *, inline_clamp=False):
    if cell.mix != "diag" or cell.recurrence != "sigmoid":
        raise ValueError("G4 requires a diagonal sigmoid cell")
    if wx.ndim != 3 or not all(wx.shape) or wx.shape[2] % 4:
        raise ValueError("Expected nonempty projected gates [B,T,4D]")
    if not wx.is_cuda or wx.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected FP32 or BF16 CUDA projections")
    for x in (cell.R, h0):
        if x is not None and (not x.is_cuda or x.dtype != torch.float32 or x.device != wx.device):
            raise ValueError("Expected FP32 tensors on the same GPU")
    if inline_clamp and cell.max_recurrent_norm is not None:
        return stream_picard(wx, cell.R, h0, n_picard=3, out=None, fused_passes=4,
                             clip=float(cell.max_recurrent_norm))
    r = cell.clipped_r()
    return stream_picard(wx, r, h0, n_picard=3, out=None, fused_passes=4), r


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


def _solve(config, guess, wx, r, h0, eps, workspace):
    if config == {"method": "g4", "double_buffer": False}:
        return _original(guess, wx, r, h0, eps, True, workspace)
    if wx.dtype == torch.bfloat16:
        from pararnn.kernels.slstm_v14_mixed import solve

        if config["double_buffer"]:
            width = 8 if config["method"] == "vote" else 16
            if wx.shape[-1] % (4 * width) or wx.data_ptr() % 16 or guess.data_ptr() % 16:
                raise ValueError("Mixed prefetch requires aligned inputs and whole channel tiles")
        layout = {"num_warps": config["num_warps"]}
    else:
        from pararnn.kernels.slstm_v14_fp32 import solve

        layout = {"groups": config.get("groups", 4), "length": config.get("length", 2)}
    return solve(guess, wx, r, h0, eps=eps, residual_workspace=workspace, method=config["method"],
                 double_buffer=config["double_buffer"], **layout)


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
def tune(cell, wx, guess, r, h0=None, *, residual_workspace):
    """Time Newton only. Return the selected config and timings or rejections for each trial.

    Warm up outside CUDA graph capture and outside benchmark regions. No tensors are cached.
    A candidate must reproduce both the reference states and its maximum residual exactly.
    """
    return deepcopy(_select(cell, wx, guess, r, h0, residual_workspace))


def _select(cell, wx, guess, r, h0, residual_workspace):
    from triton.runtime.errors import OutOfResources, PTXASError

    residual_workspace._for(wx)
    alignment = tuple((x.data_ptr() % 16, x.stride()) if x is not None else None
                      for x in (wx, guess, r, h0))
    key = (wx.device, wx.dtype, wx.shape, alignment)
    if key in _cache:
        return _cache[key]
    records = []
    with torch.cuda.device(wx.device):
        choices = candidates(wx)
        reference, peak = _solve(choices[0], guess, wx, r, h0, cell.eps, residual_workspace)
        if not torch.isfinite(peak).item():
            raise FloatingPointError("Cannot tune on a non-finite Newton residual")
        for config in choices:
            record = dict(config=config, ms=None, error=None)
            records.append(record)

            def run(c=config):
                return _solve(c, guess, wx, r, h0, cell.eps, residual_workspace)

            try:
                states, residual = run()
                same = torch.equal(residual, peak) and torch.equal(states, reference)
                del states, residual
                if not same:
                    record["error"] = "State or residual differs from reference"
                    continue
                record["ms"] = _measure(run)
            except (OutOfResources, PTXASError, ValueError) as exc:
                if config == choices[0]:
                    raise
                record["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
    best = min((rec for rec in records if rec["ms"] is not None), key=lambda rec: rec["ms"])
    _cache[key] = best["config"], records
    return _cache[key]


def _newton(cell, wx, guess, r, h0, fast, *, residual_workspace=None, config=None):
    if config is not None:
        if not fast or residual_workspace is None:
            raise ValueError("Configured Newton requires fast=True and a residual workspace")
        if config == "auto":
            config, _ = _select(cell, wx, guess, r, h0, residual_workspace)
        elif config not in candidates(wx):
            raise ValueError(f"Invalid Newton configuration for {wx.dtype}: {config}")
        return _solve(config, guess, wx, r, h0, cell.eps, residual_workspace)

    return _original(guess, wx, r, h0, cell.eps, fast, residual_workspace)


def _original(guess, wx, r, h0, eps, fast, residual_workspace):
    # Both variants guard the same range. 59 also skips structural zeros.
    return register_solve(
        guess, wx, r, h0, eps=eps, sigmoid=True, parallel=True, jacobi_blocks=4,
        jacobi_scaled=True, jacobi_guard=True, steps=3, fused_newton=True,
        return_residual=True, guard_variant=59 if fast else 27,
        residual_workspace=residual_workspace,
    )


@torch.no_grad()
def forward(cell, wx, h0=None, *, fast=False, inline_clamp=False, residual_workspace=None, config=None):
    """Return [B,T,4,D] states, a device residual to check, and clipped R for reverse.

    With inline_clamp=True the Picard kernel also produces the clipped weights.
    Pass ResidualWorkspace(wx) to finish the maximum in Newton on the workspace stream.
    Pass config="auto" with fast=True and a workspace to select a v1.4 kernel.
    Explicit configs from candidates(wx) also work. Mixed precision takes BF16 wx and dy
    and preserves FP32 states. Omitting config retains the original FP32 solver.
    """
    guess, r = _picard(cell, wx, h0, inline_clamp=inline_clamp)
    states, residual = _newton(cell, wx, guess, r, h0, fast, residual_workspace=residual_workspace, config=config)
    return states, residual, r


@torch.no_grad()
def reverse(cell, wx, dy, states, r, h0=None, *, fast=False, batch_reduce=False):
    """Return dWX, masked dR, db and dh0 for a hidden-only loss with dy [B,T,D].

    In fast mode db uses compensated FP32 accumulation with a different sum order.
    Set batch_reduce=True in fast mode to reduce dR and db together for any positive batch size.
    By default PyTorch reduces across the batch, including B=8 where v1.2 used a single kernel.
    """
    return _reverse(
        cell, wx, dy, states, r, h0, fuse_r=batch_reduce, fuse_bias=fast,
        guard_variant=27, batch_reduce=batch_reduce,
    )
