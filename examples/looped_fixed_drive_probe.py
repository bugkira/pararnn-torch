"""Fixed drive across loops: residual of a cheap tail vs R full Newton passes.

No task loss. The question is whether a loop can keep ``max |F|`` near the
first solve while spending less time than R sequential Newton passes.

Two drive rules, both on one shared ParaSLSTM block (``mix='diag'``):

* ``add``: ``norm(z + x0)`` every pass. The drive moves with the stream.
* ``mix``: ``w * e + (1 - w) * z`` with ``e = norm(x0)`` frozen. ``w = 1``
  feeds that same ``e`` every pass (Huginn). ``w = 0.99`` is the scalar
  injection from Closing the Loop, initialized near the embedding.

Pass 0 is always Newton, K=3, ``picard_iters=1``. Later passes are either
the same Newton call or ``n`` frozen-gate scans from the previous hidden
slot. K=3 is the library default (Danieli et al. App. A). Picard is pinned
at 1 so every Newton call does the same work; ``slstm_auto_picard(T)`` would
change the time ratio with T.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \\
        .venv/bin/python examples/looped_fixed_drive_probe.py
"""

from __future__ import annotations

import gc

import torch
from torch import Tensor, nn

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layers.para_slstm_block import SwiGLU
from pararnn.layout import SLSTM_HIDDEN
from pararnn.solvers.newton import NewtonConfig, _prepend, newton_apply
from pararnn.solvers.slstm_picard import (
    _fill_pre_wx_plus_recurrent,
    slstm_frozen_gate_scan_cell,
)

# K=3: Danieli et al. App. A. picard_iters=1 pins the Newton work; auto P(T)
# would make the sequential baseline itself depend on T.
CFG = NewtonConfig(
    max_iters=3,
    picard_iters=1,
    residual_atol=None,
    residual_fail=None,
    scan_backend="auto",
)


@torch.no_grad()
def _residual(cell: nn.Module, states: Tensor, x: Tensor, wx: Tensor) -> float:
    pred = cell.step(_prepend(states, None, None), x, wx=wx)
    return float((pred - states).abs().amax())


@torch.no_grad()
def _scans_from_h(cell: nn.Module, states: Tensor, wx: Tensor, n: int) -> Tensor:
    cur = states
    for _ in range(n):
        h = cur[..., SLSTM_HIDDEN, :]
        h_prev = wx.new_empty(h.shape)
        h_prev[:, 0].zero_()
        h_prev[:, 1:].copy_(h[:, :-1])
        work = torch.empty_like(wx)
        _fill_pre_wx_plus_recurrent(cell, wx, h_prev, work)
        cur = slstm_frozen_gate_scan_cell(cell, work)
    return cur


@torch.no_grad()
def _loop(
    cell: nn.Module,
    mlp: nn.Module,
    norm: nn.Module,
    x0: Tensor,
    *,
    mode: str,
    w: float,
    tail: str,
    loops: int,
) -> tuple[list[float], float]:
    """One looped block. Returns per-pass ``max |F|`` and mean |drive - e|."""
    e = norm(x0)
    z = x0 if mode == "add" else e
    states: Tensor | None = None
    residuals: list[float] = []
    drift = 0.0
    slot = int(cell.hidden_slot)
    for r in range(loops):
        drive = norm(z + x0) if mode == "add" else w * e + (1.0 - w) * z
        drift += float((drive - e).abs().mean())
        wx = cell.W_x(drive)
        if r == 0 or tail == "newton":
            states = newton_apply(cell, drive, CFG)
        else:
            n = int(tail)
            states = _scans_from_h(cell, states, wx, n)
        residuals.append(_residual(cell, states, drive, wx))
        y = states[:, :, slot, :]
        z = z + y
        z = z + mlp(norm(z))
    return residuals, drift / loops


def _ms(fn, n: int, warm: int) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(n):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / n


def _run_shape(d: int, time: int, loops: int, seed: int = 0) -> None:
    torch.manual_seed(seed)
    cell = ParaSLSTM(d, d, mix="diag").cuda().eval()
    mlp = SwiGLU(d, mlp_ratio=4.0).cuda().eval()
    norm = nn.RMSNorm(d).cuda().eval()
    x0 = torch.randn(1, time, d, device="cuda")
    jobs: list[tuple[str, float, str]] = []
    for mode, w in (("add", 0.0), ("mix", 1.0), ("mix", 0.99), ("mix", 0.5)):
        for tail in ("newton", "1", "2", "4", "8"):
            jobs.append((mode, w, tail))
    reps = 3 if d >= 4096 or time >= 32768 else 5
    warm = 1
    print(f"\n# d={d} T={time} R={loops} seed={seed}", flush=True)
    base: dict[tuple[str, float], float] = {}
    for mode, w, tail in jobs:
        def go(
            mode: str = mode,
            w: float = w,
            tail: str = tail,
            cell: nn.Module = cell,
            mlp: nn.Module = mlp,
            norm: nn.Module = norm,
            x0: Tensor = x0,
            loops: int = loops,
        ) -> None:
            _loop(cell, mlp, norm, x0, mode=mode, w=w, tail=tail, loops=loops)

        elapsed = _ms(go, reps, warm)
        residuals, drift = _loop(
            cell, mlp, norm, x0, mode=mode, w=w, tail=tail, loops=loops
        )
        if tail == "newton":
            base[(mode, w)] = elapsed
        speed = base[(mode, w)] / elapsed
        tail_res = max(residuals[1:])
        print(
            f"{mode:4} w={w:.2f} tail={tail:6} "
            f"res0={residuals[0]:.2e} res_tail={tail_res:.2e} "
            f"drift={drift:.3f} {elapsed:8.1f} ms  vs_newton={speed:.2f}x",
            flush=True,
        )
    del cell, mlp, norm, x0
    torch.cuda.empty_cache()
    gc.collect()


def main() -> None:
    for shape in ((256, 8192, 4), (256, 32768, 4), (4096, 8192, 4)):
        try:
            _run_shape(*shape)
        except RuntimeError as exc:
            print(f"FAIL {shape} {str(exc).split(chr(10))[0][:160]}", flush=True)
            torch.cuda.empty_cache()
            gc.collect()


if __name__ == "__main__":
    main()
