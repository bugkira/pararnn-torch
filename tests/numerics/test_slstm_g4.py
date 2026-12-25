import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.kernels import slstm_g4
from pararnn.kernels.newton_slstm import slstm_residual_amax
from pararnn.kernels.slstm_register import register_solve
from pararnn.solvers.slstm_picard import slstm_picard_init


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


@pytest.mark.parametrize("b,d,clip", [(8, 128, 0.5), (3, 19, None)])
@pytest.mark.parametrize("t", [1, 7, 8, 9, 31, 32, 33, 128, 512])
@torch.no_grad()
def test_projected_g4(b, d, clip, t):
    torch.manual_seed(42)
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=clip).cuda()
    cell.R[:, 0] = 0.51
    cell.R[:, 1] = -0.5
    wx = cell.W_x(torch.randn(b, t, d, device="cuda"))
    dy = torch.randn(b, t, 2 * d, device="cuda")[:, :, ::2]
    h0 = None
    if b != 8:
        h0 = (torch.randn(b, 4, 2 * d, device="cuda") * 0.05)[:, :, ::2]
        h0[:, 1] = 1
    args = dict(eps=cell.eps, sigmoid=True, parallel=True, jacobi_blocks=4,
                jacobi_scaled=True, jacobi_guard=True)
    r = cell.clipped_r()
    guess = slstm_picard_init(cell, wx, h0=h0, n_picard=3, fused_passes=4)
    ref = register_solve(guess, wx, r, h0, steps=3, fused_newton=True, **args)
    residual = slstm_residual_amax(ref, wx, r, h0=h0, eps=cell.eps, sigmoid=True)
    partial = torch.zeros_like(ref)
    partial[:, :, 3] = dy
    dw, dr, dh = register_solve(ref, wx, r, h0, partial=partial, **args)
    if clip is not None:
        dr *= cell.R.abs() <= clip
    for fast in (False, True):
        states, peak, clipped = slstm_g4.forward(cell, wx, h0, fast=fast)
        torch.testing.assert_close((states, peak, clipped), (ref, residual, r), rtol=0, atol=0)
        gates, weight, bias, initial = slstm_g4.reverse(cell, wx, dy, states, clipped, h0, fast=fast)
        torch.testing.assert_close((gates, weight, initial), (dw, dr, dh), rtol=0, atol=0)
        tol = 2e-5 if fast else 0.0
        torch.testing.assert_close(bias, dw.sum((0, 1)), rtol=tol, atol=tol)
        torch.testing.assert_close(bias.double(), dw.sum((0, 1), dtype=torch.float64), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("invalid", ["exp", "dtype", "channels", "empty", "state"])
def test_projected_g4_input(invalid):
    cell = ParaSLSTM(8, 8, mix="diag", recurrence="exp" if invalid == "exp" else "sigmoid").cuda()
    wx = torch.zeros(2, 8, 32, device="cuda")
    h0 = torch.zeros(2, 4, 8, device="cpu") if invalid == "state" else None
    if invalid == "dtype":
        wx = wx.half()
    if invalid == "channels":
        wx = wx[..., :-1]
    if invalid == "empty":
        wx = wx[:, :0]
    with pytest.raises(ValueError):
        slstm_g4.forward(cell, wx, h0)
