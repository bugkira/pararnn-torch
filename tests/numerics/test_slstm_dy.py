import math

import pytest
import torch
import triton

from pararnn import ParaSLSTM
from pararnn.kernels.slstm_block_jacobi import _jacobi_kernel
from pararnn.kernels.slstm_dy import reverse
from pararnn.kernels.slstm_register import register_solve
from pararnn.solvers.slstm_picard import slstm_picard_init


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


@pytest.mark.parametrize("t", [1, 7, 8, 9, 67, 128, 512, 1024, 8192])
@pytest.mark.parametrize("b,d,nonzero,clip", [(3, 19, True, 0.5), (8, 128, False, 0.5), (8, 19, True, None)])
@torch.no_grad()
def test_dy_adjoint(t, b, d, nonzero, clip):
    torch.manual_seed(42)
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=clip).cuda()
    if clip is not None:
        cell.R[:, 0] = 1.0
        cell.R[:, 1] = -clip
    wx = cell.W_x(torch.randn(b, t, d, device="cuda"))
    r = cell.clipped_r()
    h0 = torch.randn(b, 4, d, device="cuda") * 0.05 if nonzero else None
    if nonzero:
        h0[:, 1] = 1
    args = dict(eps=cell.eps, sigmoid=True, parallel=True, jacobi_blocks=4,
                jacobi_scaled=True, jacobi_guard=True)
    guess = slstm_picard_init(cell, wx, h0=h0, n_picard=3, fused_passes=4)
    states = register_solve(guess, wx, r, h0, steps=3, fused_newton=True, **args)
    dy = torch.randn(b, t, d * 2, device="cuda")[:, :, ::2]
    partial = torch.zeros_like(states)
    partial[:, :, 3] = dy
    dw, dr, dh = register_solve(states, wx, r, h0, partial=partial, **args)
    if clip is not None:
        dr *= cell.R.abs() <= clip
    for fuse_r in (False, True):
        got = reverse(cell, wx, dy, states, r, h0, fuse_r=fuse_r)
        torch.testing.assert_close(got, (dw, dr, dw.sum((0, 1)), dh), atol=0, rtol=0)
    gate, weight, bias, initial = reverse(cell, wx, dy, states, r, h0, fuse_r=True, fuse_bias=True)
    torch.testing.assert_close((gate, weight, initial), (dw, dr, dh), atol=0, rtol=0)
    torch.testing.assert_close(bias, dw.sum((0, 1)), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(bias.double(), dw.sum((0, 1), dtype=torch.float64), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("halvings", [0, 120, 256])
@pytest.mark.parametrize("guard", [0, 6, 27])
@torch.no_grad()
def test_dy_scaled_recovery(halvings, guard):
    t = 2 * halvings or 64
    cell = ParaSLSTM(1, 1, mix="diag", recurrence="sigmoid", max_recurrent_norm=None).cuda()
    cell.R.zero_()
    cell.R[2] = 2 if halvings else 4
    states = torch.zeros(1, t, 4, 1, device="cuda")
    wx = torch.zeros(1, t, 4, device="cuda")
    wx[:, :, 1] = -120
    wx[:, :, 3] = 100
    if halvings:
        wx[:, halvings:, 3] = -math.log(3)
    dy = torch.zeros(1, t, 1, device="cuda")
    dy[:, -1] = 1.0 if halvings else 2.0 ** -100
    for fuse_bias in (False, True):
        dw, dr, db, dh = reverse(cell, wx, dy, states, cell.R, fuse_r=True,
                                 fuse_bias=fuse_bias, guard_variant=guard)
        assert all(torch.isfinite(x).all() for x in (dw, dr, db, dh))
        assert dh[0, 3, 0].item() == (1.0 if halvings else 2.0 ** 28)


@pytest.mark.parametrize("t", [1, 67, 128, 512])
@pytest.mark.parametrize("guard", [0, 6, 27])
def test_hidden_linear_residual_and_vjp(t, guard):
    torch.manual_seed(0)
    b, d = 2, 19
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid").cuda()
    with torch.no_grad():
        wx = cell.W_x(torch.randn(b, t, d, device="cuda"))
        r = cell.clipped_r()
        h0 = torch.randn(b, 4, d, device="cuda") * 0.05
        h0[:, 1] = 1
        guess = slstm_picard_init(cell, wx, h0=h0, n_picard=3, fused_passes=4)
        states = register_solve(guess, wx, r, h0, steps=3, fused_newton=True, eps=cell.eps,
                                sigmoid=True, parallel=True, jacobi_blocks=4,
                                jacobi_scaled=True, jacobi_guard=True)
        dy = torch.randn(b, t, d, device="cuda")
        got = reverse(cell, wx, dy, states, r, h0, fuse_r=True, fuse_bias=True, guard_variant=guard)
        raw = torch.empty_like(states)
        gr, gb = torch.empty_like(h0), torch.empty_like(h0)
        dw, dh = torch.empty_like(wx), torch.empty_like(h0)
        _jacobi_kernel[(triton.cdiv(d, 8), b)](
            states, wx, r, h0, dy, dw, gr, dh, t, float(cell.eps), 1.0, d, True, 4,
            Raw=raw, SCALED=True, GUARD=True, HIDDEN_ONLY=True, GradBias=gb, GUARD_VARIANT=guard,
            num_warps=1, num_stages=1, ptx_options="--warn-on-spills --warning-as-error",
        )
        torch.testing.assert_close((dw, dh), (got[0], got[3]), atol=0, rtol=0)

    # Check the adjoint equation against FP64 autograd on the same trajectory.
    prev = torch.cat((h0[:, None], states[:, :-1]), 1).double().requires_grad_()
    gates = wx.double().requires_grad_()
    cell.double()
    pred = cell.step(prev, None, wx=gates)
    adj, gx, gr = torch.autograd.grad(pred, (prev, gates, cell.R), raw.double())
    residual = raw.double()
    residual[:, :, 3] -= dy.double()
    residual[:, :-1] -= adj[:, 1:]
    print("hidden residual", t, residual.abs().max().item(), (residual.norm() / dy.norm()).item())
    assert residual.abs().max() < 2e-5
    assert residual.norm() / dy.norm() < 2e-6
    for actual, expected in zip(got, (gx, gr, gx.sum((0, 1)), adj[:, 0]), strict=True):
        torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)
