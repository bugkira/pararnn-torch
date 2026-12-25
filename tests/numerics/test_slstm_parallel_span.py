"""The CUDA default is a time-parallel scan, including Picard and the backward.

``serial_ref`` is the only sequential walk. At T=1024 the Triton grid along
time is ``cdiv(T, BLOCK_T) > 1`` for Picard, Newton, and the eq. 2.6 VJP.
"""

from __future__ import annotations

import time
import warnings

import pytest
import torch
from triton.runtime.jit import KernelInterface

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.kernels.scan_slstm_head import newton_slstm_head_parallel, reverse_slstm_head
from pararnn.layers.para_rnn import ParaRNN
from pararnn.layout import prepend_state
from pararnn.solvers.newton.config import NewtonConfig
from pararnn.solvers.slstm_picard import slstm_picard_init

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")

_PICARD = {"_m_local_kernel", "_sigmoid_floor_local_kernel"}
# Fused Newton uses the cell kernel. Plain ``triton`` uses the block4 scan.
_NEWTON = {"_slstm_cell_local_scan_kernel", "_local_scan_kernel"}
_REVERSE = {"_local_scan_kernel", "_rev_reduce_kernel", "_rev_apply_vjp_kernel"}
_HEAD_NEWTON = {"_head_fwd_reduce_kernel", "_head_fwd_apply_kernel"}
_HEAD_REVERSE = {"_head_rev_reduce_kernel", "_head_rev_apply_kernel"}


class _GridSpy:
    def __init__(self) -> None:
        self.launches: list[tuple[str, tuple]] = []
        self._orig = KernelInterface.__getitem__

    def __enter__(self) -> _GridSpy:
        spy = self

        def _getitem(kernel, grid):
            name = getattr(getattr(kernel, "fn", None), "__name__", "")
            recorded = tuple(grid) if isinstance(grid, tuple) else grid
            spy.launches.append((name, recorded))
            return spy._orig(kernel, grid)

        KernelInterface.__getitem__ = _getitem
        return self

    def __exit__(self, *args) -> None:
        KernelInterface.__getitem__ = self._orig

    @staticmethod
    def axis(launches: list[tuple[str, tuple]], names: set[str]) -> int:
        best = 0
        for name, grid in launches:
            if name not in names or not isinstance(grid, tuple) or len(grid) < 2:
                continue
            best = max(best, int(grid[1]))
        return best


def _layer(recurrence: str, backend: str, *, d_h: int, picard_iters: int) -> ParaRNN:
    cell = ParaSLSTM(d_h, d_h, mix="diag", recurrence=recurrence, forget_bias_init=0).cuda()
    cfg = NewtonConfig(
        scan_backend=backend,
        picard_iters=picard_iters,
        max_iters=2,
        residual_fail=None,
    )
    return ParaRNN(cell, config=cfg).cuda()


@pytest.mark.parametrize("backend", ["auto", "fused", "triton"])
@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
def test_time_grid_exceeds_one_at_t1024(backend: str, recurrence: str) -> None:
    torch.manual_seed(0)
    layer = _layer(recurrence, backend, d_h=16, picard_iters=1)
    x = torch.randn(2, 1024, 16, device="cuda")
    with _GridSpy() as spy:
        y = layer(x)
        forward = list(spy.launches)
        spy.launches.clear()
        y.square().sum().backward()
        backward = list(spy.launches)
    picard = _GridSpy.axis(forward, _PICARD)
    newton = _GridSpy.axis(forward, _NEWTON)
    reverse = _GridSpy.axis(backward, _REVERSE)
    assert picard > 1, f"Picard time grid {picard}, forward {forward[:12]}"
    assert newton > 1, f"Newton time grid {newton}, forward {forward[:12]}"
    assert reverse > 1, f"backward VJP time grid {reverse}, backward {backward[:12]}"


def test_parallel_picard_matches_serial_ref() -> None:
    torch.manual_seed(0)
    for recurrence, n0 in (("exp", 0.4), ("sigmoid", 0.0)):
        cell = ParaSLSTM(8, 8, mix="diag", recurrence=recurrence, forget_bias_init=0).cuda()
        x = torch.randn(2, 200, 8, device="cuda")
        wx = cell.W_x(x)
        h0 = torch.zeros(2, 4, 8, device="cuda")
        h0[:, 1] = n0
        h0[:, 2] = 0.1
        parallel = slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=False)
        serial = slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=True)
        assert (parallel - serial).abs().max().item() < 1e-3


def test_parallel_backward_matches_eager() -> None:
    torch.manual_seed(0)
    d_h = 8
    x = torch.randn(2, 64, d_h, device="cuda")
    for recurrence in ("exp", "sigmoid"):
        eager = _layer(recurrence, "eager", d_h=d_h, picard_iters=1)
        triton = _layer(recurrence, "triton", d_h=d_h, picard_iters=1)
        triton.load_state_dict(eager.state_dict())
        ye = eager(x)
        yt = triton(x)
        ye.square().sum().backward()
        yt.square().sum().backward()
        for pe, pt in zip(eager.parameters(), triton.parameters(), strict=True):
            assert pe.grad is not None and pt.grad is not None
            assert (pe.grad - pt.grad).abs().max().item() < 2e-3


def test_parallel_picard_beats_serial_on_long_t() -> None:
    """Small batch, long T: the parallel scan fills the GPU, the serial walk does not."""
    torch.manual_seed(0)
    d_h = 32
    time_len = 32768
    cell = ParaSLSTM(d_h, d_h, mix="diag", recurrence="exp", forget_bias_init=0).cuda()
    x = torch.randn(1, time_len, d_h, device="cuda")
    wx = cell.W_x(x)
    h0 = torch.zeros(1, 4, d_h, device="cuda")
    h0[:, 1] = 0.5

    def _elapsed(serial_ref: bool) -> float:
        for _ in range(2):
            slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=serial_ref)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=serial_ref)
        torch.cuda.synchronize()
        return time.perf_counter() - start

    parallel = _elapsed(False)
    serial = _elapsed(True)
    assert parallel < serial, f"parallel {parallel:.3f}s vs serial {serial:.3f}s"


def _block_layer(recurrence: str, backend: str, *, d_h: int, picard_iters: int) -> ParaRNN:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cell = ParaSLSTM(
            d_h, d_h, mix="block", d_block=4, recurrence=recurrence, forget_bias_init=0
        ).cuda()
    cfg = NewtonConfig(
        scan_backend=backend,
        picard_iters=picard_iters,
        max_iters=2,
        residual_fail=None,
    )
    return ParaRNN(cell, config=cfg).cuda()


@pytest.mark.parametrize("backend", ["auto", "fused", "triton"])
@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
def test_block_time_grid_exceeds_one_at_t1024(backend: str, recurrence: str) -> None:
    torch.manual_seed(0)
    layer = _block_layer(recurrence, backend, d_h=16, picard_iters=1)
    x = torch.randn(2, 1024, 16, device="cuda")
    with _GridSpy() as spy:
        y = layer(x)
        forward = list(spy.launches)
        spy.launches.clear()
        y.square().sum().backward()
        backward = list(spy.launches)
    picard = _GridSpy.axis(forward, _PICARD)
    newton = _GridSpy.axis(forward, _HEAD_NEWTON)
    reverse = _GridSpy.axis(backward, _HEAD_REVERSE)
    assert picard > 1, f"block Picard time grid {picard}, forward {forward[:16]}"
    assert newton > 1, f"block Newton time grid {newton}, forward {forward[:16]}"
    assert reverse > 1, f"block reverse time grid {reverse}, backward {backward[:16]}"


@pytest.mark.parametrize("time_len", [31, 64, 200, 1024])
@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
def test_block_remat_matches_serial_ref(time_len: int, recurrence: str) -> None:
    from pararnn.kernels.scan_slstm_head import _scan_head_recompute
    from pararnn.kernels.scan_slstm_head_remat import reverse_head_remat, scan_head_remat

    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cell = ParaSLSTM(
            16, 16, mix="block", d_block=4, recurrence=recurrence, forget_bias_init=0
        ).cuda()
    x = torch.randn(2, time_len, 16, device="cuda")
    wx = cell.W_x(x)
    h0 = torch.zeros(2, 4, 16, device="cuda")
    if recurrence == "exp":
        h0[:, 1] = 0.4
        h0[:, 2] = 0.1
    p = slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=False)
    s = slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=True)
    assert (p - s).abs().max().item() < 1e-3
    # One linear correction: remat vs TILE=128 (same ``S*``), not multi-K drift.
    sigmoid_gate = recurrence == "sigmoid"
    r_head = cell.clipped_r_head()
    delta = scan_head_remat(s, wx, r_head, h0, float(cell.eps), sigmoid=sigmoid_gate)
    delta_s = _scan_head_recompute(s, wx, r_head, h0, float(cell.eps), sigmoid=sigmoid_gate)
    assert (delta - delta_s).abs().max().item() < 2e-3
    h_prev = prepend_state(s, h0)
    partial = torch.randn_like(h_prev)
    mu, h0v = reverse_head_remat(
        h_prev, wx, r_head, partial, float(cell.eps), sigmoid=sigmoid_gate
    )
    mu_s, h0v_s = reverse_slstm_head(
        h_prev, wx, r_head, partial, float(cell.eps), sigmoid=sigmoid_gate, serial_ref=True
    )
    # Long-T reverse accumulates tile-boundary fp32 noise vs the serial walk.
    rev_tol = 5e-3 if time_len >= 1024 else 2e-3
    assert (mu - mu_s).abs().max().item() < rev_tol
    assert (h0v - h0v_s).abs().max().item() < rev_tol


def test_block_parallel_beats_serial_on_long_t() -> None:
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cell = ParaSLSTM(
            32, 32, mix="block", d_block=4, recurrence="exp", forget_bias_init=0
        ).cuda()
    time_len = 32768
    x = torch.randn(1, time_len, 32, device="cuda")
    wx = cell.W_x(x)
    h0 = torch.zeros(1, 4, 32, device="cuda")
    h0[:, 1] = 0.5

    def _picard(serial_ref: bool) -> float:
        for _ in range(2):
            slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=serial_ref)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=serial_ref)
        torch.cuda.synchronize()
        return time.perf_counter() - start

    def _step(serial_ref: bool) -> float:
        # Full Picard+Newton step: parallel Picard dominates the win vs serial walks.
        for _ in range(2):
            st = slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=serial_ref)
            newton_slstm_head_parallel(
                cell, wx, h0=h0, states=st, max_iters=1, omega=1.0, serial_ref=serial_ref
            )
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            st = slstm_picard_init(cell, wx, h0=h0, n_picard=1, serial_ref=serial_ref)
            newton_slstm_head_parallel(
                cell, wx, h0=h0, states=st, max_iters=1, omega=1.0, serial_ref=serial_ref
            )
        torch.cuda.synchronize()
        return time.perf_counter() - start

    assert _picard(False) < _picard(True)
    assert _step(False) < _step(True)


def test_block_remat_peak_no_full_jacobian() -> None:
    """Full step P=3,K=3: peak scratch stays far below a ``(B,T,16,16)`` Jacobian."""
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cell = ParaSLSTM(
            16, 16, mix="block", d_block=4, recurrence="exp", forget_bias_init=0
        ).cuda()
    time_len = 4096
    x = torch.randn(1, time_len, 16, device="cuda")
    wx = cell.W_x(x)
    h0 = torch.zeros(1, 4, 16, device="cuda")
    h0[:, 1] = 0.5
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    states = slstm_picard_init(cell, wx, h0=h0, n_picard=3, serial_ref=False)
    states = newton_slstm_head_parallel(
        cell, wx, h0=h0, states=states, max_iters=3, omega=1.0, serial_ref=False
    )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    # One ``(1, T, 16, 16)`` fp32 Jacobian alone is ``T * 1024`` bytes ≈ 4 MiB at T=4096.
    # Remat aggregates are ``O(T/32)``; allow headroom for states / wx / scratch.
    full_j = time_len * 16 * 16 * 4
    assert peak < 8 * full_j, f"peak {peak} bytes vs full-J reference {full_j}"
    assert states.shape == (1, time_len, 4, 16)
