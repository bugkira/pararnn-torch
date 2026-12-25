"""Exercise the common Newton entry point against the original FP32 implementation."""

import math

import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.kernels import slstm_g4
from pararnn.kernels.slstm_register import register_solve
from pararnn.kernels.slstm_v14_fp32 import solve

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only"),
    pytest.mark.skip(reason="v1.4 auto kernels stay four-slot until the next G4 port"),
]

METHODS = [(m, 0, 1) for m in ("g4", "stages", "g2", "pipeline")]
METHODS += [("block", g, n) for g, n in ((2, 1), (2, 2), (2, 4), (4, 1), (4, 2), (8, 1))]


@pytest.mark.parametrize("b,t,d,shift", [(8, 1024, 128, 0), (3, 33, 19, 1), (1, 1, 16, 0)])
@pytest.mark.parametrize("buffer", [True, False])
@pytest.mark.parametrize("method,groups,length", METHODS)
@torch.no_grad()
def test_forward(method, groups, length, buffer, b, t, d, shift):
    torch.manual_seed(42)
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    wx = torch.randn(4*b*t*d + shift, device="cuda")[shift:].view(b, t, 4*d)
    h0 = torch.rand(b, 4, d, device="cuda") if b == 3 else None
    ws = slstm_g4.ResidualWorkspace(wx)
    guess, r = slstm_g4._picard(cell, wx, h0, inline_clamp=True)
    ref = slstm_g4._newton(cell, wx, guess, r, h0, True, residual_workspace=ws)
    for _ in range(2):
        got = solve(guess, wx, r, h0, eps=cell.eps, residual_workspace=ws,
                    method=method, groups=groups, length=length, double_buffer=buffer)
        torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize("method,groups,length", METHODS)
def test_scaled_recovery(method, groups, length):
    states = torch.zeros(1, 512, 4, 8, device="cuda")
    wx = torch.zeros_like(states)
    wx[:, :, 1] = -120
    wx[:, :, 3] = 100
    wx[:, 1:257, 3] = -math.log(3)
    wx[:, 0, 2] = 1
    r = torch.zeros(4, 8, device="cuda")
    r[2] = 2
    wx = wx.flatten(2)
    ws = slstm_g4.ResidualWorkspace(wx)
    ref = register_solve(states, wx, r, None, eps=1e-6, sigmoid=True, parallel=True, jacobi_blocks=4,
                         jacobi_scaled=True, jacobi_guard=True, steps=3, fused_newton=True,
                         guard_variant=59, return_residual=True, residual_workspace=ws)
    got = solve(states, wx, r, None, eps=1e-6, residual_workspace=ws,
                method=method, groups=groups, length=length, double_buffer=True)
    assert all(torch.isfinite(x).all() for x in got)
    torch.testing.assert_close(got, ref, atol=0, rtol=0)
