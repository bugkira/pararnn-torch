"""Compare mixed solvers with FP32 on the same exactly represented inputs."""

import math

import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.kernels import slstm_g4
from pararnn.kernels.picard_stream import stream_picard
from pararnn.kernels.slstm_register import ResidualWorkspace, register_solve
from pararnn.kernels.slstm_v14_mixed import solve

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skip(reason="v1.4 mixed kernels stay four-slot until the next G4 port"),
]
MODES = [("mixed", 1), ("pack", 1), ("vote", 1), ("vote", 2), ("vote", 4), ("vote", 8)]


@pytest.mark.parametrize("buffered", [True, False])
@pytest.mark.parametrize("method,warps", MODES)
@torch.no_grad()
def test_step(method, warps, buffered):
    _check_step(3, 128, 128, 0, method, warps, buffered)


@pytest.mark.parametrize("b,t,d,pad", [(1, 1, 16, 0), (5, 73, 19, 0), (3, 64, 32, 1)])
@pytest.mark.parametrize("method,warps", [("mixed", 1), ("pack", 1), ("vote", 2)])
@torch.no_grad()
def test_tail(b, t, d, pad, method, warps):
    _check_step(b, t, d, pad, method, warps, True)


def _check_step(b, t, d, pad, method, warps, buffered):
    torch.manual_seed(3)
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    wx = torch.randn(b * t * 4 * d + pad, device="cuda").bfloat16()[pad:].view(b, t, 4 * d)
    dy = torch.randn(b, t, d, device="cuda").bfloat16()
    h0 = torch.randn(b, 4, d, device="cuda") * 0.05
    h0[:, 1] = 1
    workspace = ResidualWorkspace(wx)
    exact, peak, weight = slstm_g4.forward(cell, wx.float(), h0, inline_clamp=True, fast=True,
                                          residual_workspace=workspace)
    expected = slstm_g4.reverse(cell, wx.float(), dy.float(), exact, weight, h0, fast=True, batch_reduce=True)
    guess, r = stream_picard(wx, cell.R, h0, n_picard=3, out=None, fused_passes=4, clip=0.5)
    state, maximum = solve(guess, wx, r, h0, eps=cell.eps, residual_workspace=workspace,
                           method=method, num_warps=warps, double_buffer=buffered)
    grads = slstm_g4.reverse(cell, wx, dy, state, r, h0, fast=True, batch_reduce=True)
    baseline, baseline_peak = solve(guess, wx, r, h0, eps=cell.eps, residual_workspace=workspace,
                                    method="mixed", num_warps=1, double_buffer=False)
    baseline_grads = slstm_g4.reverse(cell, wx, dy, baseline, r, h0, fast=True, batch_reduce=True)
    for x, y in zip((state, maximum, *grads), (baseline, baseline_peak, *baseline_grads), strict=True):
        assert torch.equal(x, y)
    print("state", (state - exact).abs().max().item())
    torch.testing.assert_close(state, exact, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(maximum, peak, atol=0, rtol=0)
    for name, x, y in zip(("dWX", "dR", "db", "dh0"), expected, grads, strict=True):
        assert y.dtype == torch.float32
        assert torch.isfinite(y).all()
        print(name, (x - y).abs().max().item())
        torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("method,warps", MODES)
def test_recovery(method, warps):
    guess = torch.zeros(1, 512, 4, 128, device="cuda")
    gates = torch.zeros_like(guess, dtype=torch.bfloat16)
    gates[:, :, 1] = -120
    gates[:, :, 3] = 100
    gates[:, 1:257, 3] = -math.log(3)
    gates[:, 0, 2] = 1
    gates = gates.flatten(2)
    r = torch.zeros(4, 128, device="cuda")
    r[2] = 2
    workspace = ResidualWorkspace(gates)
    expected = register_solve(guess, gates.float(), r, None, eps=1e-6, sigmoid=True, parallel=True,
                              jacobi_blocks=4, jacobi_scaled=True, jacobi_guard=True, steps=3, fused_newton=True,
                              guard_variant=59, return_residual=True, residual_workspace=workspace)
    out = solve(guess, gates, r, None, eps=1e-6, residual_workspace=workspace,
                method=method, num_warps=warps, double_buffer=True)
    for x, y in zip(out, expected, strict=True):
        assert torch.isfinite(y).all()
        torch.testing.assert_close(x, y, atol=0, rtol=0)
