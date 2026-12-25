"""Tail of a loop with a frozen drive: reuse, a small vertical step, or a residual gate.

Pass 0 is Picard scans, not Newton. Eight scans reach the fp32 floor at
``T=8192``; twelve at ``T>=32768`` (measured on this cell, ``mix='diag'``,
random init). Later passes:

* ``full`` — the same scan count again (sequential baseline)
* ``reuse`` — keep the solved state, run only the MLP
* ``adapt`` — if ``max |F|`` of the carried state is above ``1e-4``, add two
  scans, then two more. If it is still above, try one Newton (K=3, Picard 1)
  and keep the state with the smaller residual
* ``newton`` — K=3, Picard 1 every pass (the previous probe's baseline)

``alpha`` scales the cell readout before it joins the stream: ``z += alpha * y``.
``w=1`` keeps the cell input equal to ``e = RMSNorm(x0)`` on every pass.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \\
        .venv/bin/python examples/looped_reuse_probe.py
"""

from __future__ import annotations

import gc

import torch
from torch import Tensor, nn

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layers.para_slstm_block import SwiGLU
from pararnn.solvers.newton import NewtonConfig, _prepend, newton_apply
from pararnn.solvers.slstm_picard import (
    _fill_pre_wx_plus_recurrent,
    slstm_frozen_gate_scan_cell,
    slstm_picard_init,
)

# K=3 is the library default (Danieli et al. App. A). Picard 1 matches the
# earlier loop probe so this Newton is the same call, not auto P(T).
_NEWTON = NewtonConfig(
    max_iters=3,
    picard_iters=1,
    residual_atol=None,
    residual_fail=None,
    scan_backend="auto",
)
_TAU = 1e-4


def _floor_scans(time: int) -> int:
    """Scan count that reached ~1e-4 on the init sweep at this T."""
    if time >= 131072:
        return 16
    if time >= 32768:
        return 12
    return 8


@torch.no_grad()
def _residual(cell: nn.Module, states: Tensor, x: Tensor, wx: Tensor) -> float:
    pred = cell.step(_prepend(states, None, None), x, wx=wx)
    return float((pred - states).detach().abs().amax())


@torch.no_grad()
def _scans_from_h(cell: nn.Module, states: Tensor, wx: Tensor, n: int) -> Tensor:
    cur = states
    for _ in range(n):
        h = cur[..., cell.hidden_slot, :]
        h_prev = wx.new_empty(h.shape)
        h_prev[:, 0].zero_()
        h_prev[:, 1:].copy_(h[:, :-1])
        work = torch.empty_like(wx)
        _fill_pre_wx_plus_recurrent(cell, wx, h_prev, work)
        cur = slstm_frozen_gate_scan_cell(cell, work)
    return cur


@torch.no_grad()
def _adapt(cell: nn.Module, states: Tensor, drive: Tensor, wx: Tensor) -> tuple[Tensor, str]:
    """Add scans while ``max |F| > 1e-4``. Newton is kept only when it is lower."""
    res = _residual(cell, states, drive, wx)
    if res <= _TAU:
        return states, "0"
    states = _scans_from_h(cell, states, wx, 2)
    res = _residual(cell, states, drive, wx)
    if res <= _TAU:
        return states, "2"
    states = _scans_from_h(cell, states, wx, 2)
    res = _residual(cell, states, drive, wx)
    if res <= _TAU:
        return states, "4"
    newton = newton_apply(cell, drive, _NEWTON)
    nres = _residual(cell, newton, drive, wx)
    if nres < res:
        return newton, "newton"
    return states, "4"


@torch.no_grad()
def _loop(
    cell: nn.Module,
    mlp: nn.Module,
    norm: nn.Module,
    x0: Tensor,
    *,
    mode: str,
    w: float,
    alpha: float,
    tail: str,
    loops: int,
    n0: int,
) -> tuple[list[float], list[str]]:
    e = norm(x0)
    z = x0 if mode == "add" else e
    states: Tensor | None = None
    residuals: list[float] = []
    used: list[str] = []
    slot = int(cell.hidden_slot)
    for r in range(loops):
        drive = norm(z + x0) if mode == "add" else (w * e + (1.0 - w) * z)
        wx = cell.W_x(drive)
        if r == 0 or tail == "full":
            states = slstm_picard_init(cell, wx, n_picard=n0)
            tag = f"p{n0}"
        elif tail == "newton":
            states = newton_apply(cell, drive, _NEWTON)
            tag = "newton"
        elif tail == "reuse":
            tag = "0"
        else:
            assert states is not None
            states, tag = _adapt(cell, states, drive, wx)
        assert states is not None
        residuals.append(_residual(cell, states, drive, wx))
        y = states[:, :, slot, :]
        z = z + alpha * y
        z = z + mlp(norm(z))
        used.append(tag)
    return residuals, used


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
    n0 = _floor_scans(time)
    jobs = (
        ("full", "mix", 1.0, 0.0),
        ("newton", "mix", 1.0, 0.0),
        ("reuse", "mix", 1.0, 0.0),
        ("adapt", "mix", 1.0, 0.0),
        ("adapt", "mix", 0.99, 0.0),
        ("adapt", "mix", 0.99, 0.01),
        ("adapt", "mix", 0.99, 0.1),
        ("adapt", "mix", 0.99, 1.0),
        ("reuse", "mix", 0.99, 0.01),
        ("adapt", "add", 0.0, 0.0),
        ("adapt", "add", 0.0, 1.0),
    )
    reps = 3 if d >= 1024 else 4
    print(f"\n# d={d} T={time} R={loops} n0={n0} seed={seed}", flush=True)
    base = 0.0
    for tail, mode, w, alpha in jobs:

        def go(
            tail: str = tail,
            mode: str = mode,
            w: float = w,
            alpha: float = alpha,
            cell: nn.Module = cell,
            mlp: nn.Module = mlp,
            norm: nn.Module = norm,
            x0: Tensor = x0,
            loops: int = loops,
            n0: int = n0,
        ) -> None:
            _loop(
                cell,
                mlp,
                norm,
                x0,
                mode=mode,
                w=w,
                alpha=alpha,
                tail=tail,
                loops=loops,
                n0=n0,
            )

        elapsed = _ms(go, reps, 1)
        residuals, used = _loop(
            cell,
            mlp,
            norm,
            x0,
            mode=mode,
            w=w,
            alpha=alpha,
            tail=tail,
            loops=loops,
            n0=n0,
        )
        if tail == "full":
            base = elapsed
        res_s = " ".join(f"{v:.2e}" for v in residuals)
        use_s = ",".join(used)
        print(
            f"{tail:6} {mode:3} w={w:.2f} a={alpha:.2f} "
            f"res[{res_s}] used[{use_s}] {elapsed:7.1f} ms  vs_full={base / elapsed:.2f}x",
            flush=True,
        )
    del cell, mlp, norm, x0
    torch.cuda.empty_cache()
    gc.collect()


def main() -> None:
    for shape in ((4096, 8192, 4), (4096, 8192, 3), (256, 8192, 4), (256, 32768, 4)):
        try:
            _run_shape(*shape)
        except RuntimeError as exc:
            print(f"FAIL {shape} {str(exc).split(chr(10))[0][:160]}", flush=True)
            torch.cuda.empty_cache()
            gc.collect()


if __name__ == "__main__":
    main()
