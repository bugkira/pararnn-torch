"""Post-update residual parity for three Newton steps."""

import pytest
import torch
import triton
import triton.language as tl

from pararnn import ParaSLSTM
from pararnn.kernels import slstm_g4
from pararnn.kernels.newton_slstm import slstm_residual_amax
from pararnn.kernels.slstm_canon_seq import residual_amax
from pararnn.kernels.slstm_block_jacobi import _finish_residual
from pararnn.kernels.slstm_register import register_solve

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


def _check(guess, wx, r, h0, omega=1.0):
    args = dict(eps=1e-6, sigmoid=True, parallel=True, jacobi_blocks=4, jacobi_scaled=True,
                jacobi_guard=True, steps=3, fused_newton=True, omega=omega)
    expected = register_solve(guess, wx, r, h0, **args)
    ref = slstm_residual_amax(expected, wx, r, h0=h0, sigmoid=True)
    actual, peak = register_solve(guess, wx, r, h0, return_residual=True, **args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(peak, ref, rtol=0, atol=0, equal_nan=True)
    ws = slstm_g4.ResidualWorkspace(wx)
    fused = register_solve(guess, wx, r, h0, return_residual=True, residual_workspace=ws, **args)
    torch.testing.assert_close(fused, (actual, peak), rtol=0, atol=0, equal_nan=True)
    return peak


@pytest.mark.parametrize("t,d", [(1, 19), (7, 8), (8, 16), (9, 17), (32, 15), (67, 19),
                                (128, 128), (160, 129), (512, 64), (8192, 64)])
@pytest.mark.parametrize("init", [False, True])
def test_newton_residual(t, d, init):
    torch.manual_seed(42)
    wx = torch.randn(2, t, 4 * d, device="cuda")
    state = torch.randn(2, t, 4, d, device="cuda") * 0.2
    state[:, :, 1] = 1
    h0 = state[:, 0].contiguous() if init else None
    r = torch.rand(4, d, device="cuda") - 0.5
    assert torch.isfinite(_check(state, wx, r, h0, omega=0.7 if init else 1.0))


def test_newton_scaled_residual():
    s = torch.zeros(1, 512, 4, 8, device="cuda")
    wx = torch.zeros_like(s)
    wx[:, :, 1] = -120
    wx[:, :, 3] = 100
    wx[:, 1:257, 3] = -1.0986122886681098
    wx[:, 0, 2] = 1
    r = torch.zeros(4, 8, device="cuda")
    r[2] = 2
    assert torch.isfinite(_check(s, wx.flatten(2), r, None))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_input(value):
    torch.manual_seed(9)
    wx = torch.randn(1, 64, 32, device="cuda")
    s = torch.zeros(1, 64, 4, 8, device="cuda")
    wx[0, 8, 0] = value
    _check(s, wx, torch.ones(4, 8, device="cuda") * 0.25, None)


@pytest.mark.parametrize("time", [64, 65])
@pytest.mark.parametrize("region", ["all", "one_tile", "one_window", "tail"])
def test_nan_regions(region, time):
    s = torch.zeros(1, time, 4, 32, device="cuda")
    wx = torch.randn_like(s)
    if region == "all":
        wx.fill_(float("nan"))
    elif region == "one_tile":
        wx[:, 32:64, :, 16:] = float("nan")
    elif region == "one_window":
        wx[:, :8, :, :8] = float("nan")
    else:
        wx[:, -1] = float("nan")
    _check(s, wx.flatten(2), torch.ones(4, 32, device="cuda") * 0.25, None)


def test_strided_channels():
    torch.manual_seed(2026)
    wx = torch.randn(1, 33, 4 * 34, device="cuda")[:, :, ::2]
    s = torch.randn(1, 33, 4, 34, device="cuda")[:, :, :, ::2]
    s[:, :, 1] = 1
    h0 = s[:, 0]
    r = torch.rand(4, 34, device="cuda")[:, ::2] - 0.5
    assert torch.isfinite(_check(s, wx, r, h0))


@pytest.mark.parametrize("value", [0.7, 2.0**-65])
def test_rounded_gate_product(value):
    # In the original residual kernel R*h is rounded before adding the projection.
    state = torch.zeros(1, 32, 4, 16, device="cuda")
    state[:, :, 1] = 1
    h0 = torch.zeros_like(state[:, 0])
    h0[:, 3] = value
    r = torch.zeros(4, 16, device="cuda")
    r[0] = value
    wx = torch.zeros_like(state)
    wx[:, :, 1] = -120
    wx[:, 0, 0] = -(h0[:, 3] * r[0])
    assert _check(state, wx.flatten(2), r, h0, omega=0.0) == 0


@triton.jit
def _reduce_peaks(Peaks, Counters, PairMax, FinalMax, tiles):
    pair = tl.program_id(1) * (tl.num_programs(0) // 2) + tl.program_id(0) // 2
    _finish_residual(Peaks, Counters, PairMax, FinalMax, pair, tiles)


@pytest.mark.parametrize("left,right", [
    ([float("nan"), 3.0], [2.0, float("nan")]),
    ([float("nan"), float("inf")], [float("nan"), 2.0]),
    ([0.0, float("nan")], [0.0, float("inf")]),
    ([0.0, 2.0**-149], [0.0, float("nan")]),
])
def test_fmax_before_amax(left, right):
    peaks = torch.zeros(2, 65, 129, 2, device="cuda")
    peaks[-1, -1, -2:] = torch.tensor([left, right], device="cuda").T
    counters = torch.zeros(131, device="cuda", dtype=torch.int32)
    partial = torch.empty(130, device="cuda", dtype=torch.int32)
    actual = peaks.new_empty(())
    _reduce_peaks[(130, 2)](peaks, counters, partial, actual, 129, num_warps=1)
    expected = torch.fmax(peaks[..., 0], peaks[..., 1]).amax()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    assert not counters.any()


@pytest.mark.parametrize("batch,d", [(1, 8), (8, 19), (16, 144)])
@torch.no_grad()
def test_residual_workspace_reuse(batch, d):
    torch.manual_seed(42)
    cell = ParaSLSTM(1, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    inputs = [torch.randn(batch, t, 4 * d, device="cuda") for t in (31, 32, 33, 1, 128, 512)]
    expected = [slstm_g4.forward(cell, wx, fast=True) for wx in inputs]
    workspace = slstm_g4.ResidualWorkspace(inputs[0])
    # Queue every reuse before checking results, including the original scalar.
    actual = [slstm_g4.forward(cell, wx, fast=True, residual_workspace=workspace) for wx in inputs]
    for wx, output, ref in zip(inputs, actual, expected, strict=True):
        torch.testing.assert_close(output, ref, atol=0, rtol=0)
        state, peak, r = output
        separate = residual_amax(state, wx, r)
        torch.testing.assert_close(peak, separate, atol=1e-6, rtol=1e-4, equal_nan=True)
    assert not workspace._counters.any()


@torch.no_grad()
def test_residual_workspace_ownership():
    cell = ParaSLSTM(1, 8, mix="diag", recurrence="sigmoid").cuda()
    wx = torch.randn(2, 33, 32, device="cuda")
    ws = slstm_g4.ResidualWorkspace(wx)
    with pytest.raises(TypeError, match="ResidualWorkspace"):
        slstm_g4.forward(cell, wx, fast=True, residual_workspace=object())
    for wrong in (wx[:1], wx[:, :, :16].contiguous()):
        other_cell = ParaSLSTM(1, wrong.shape[-1] // 4, mix="diag", recurrence="sigmoid").cuda()
        with pytest.raises(ValueError, match="batch or width"):
            slstm_g4.forward(other_cell, wrong, fast=True, residual_workspace=ws)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with pytest.raises(ValueError, match="stream"):
            slstm_g4.forward(cell, wx, fast=True, residual_workspace=ws)
        other = slstm_g4.ResidualWorkspace(wx)
        second = slstm_g4.forward(cell, wx, fast=True, residual_workspace=other)
    first = slstm_g4.forward(cell, wx, fast=True, residual_workspace=ws)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
