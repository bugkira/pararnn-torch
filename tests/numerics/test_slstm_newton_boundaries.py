"""The rematerialized Newton step must read its original left boundaries."""

import pytest
import torch

from pararnn import NewtonConfig, ParaSLSTMBlock
from pararnn.kernels.newton_slstm import _newton_slstm_fused_impl
from pararnn.solvers.slstm_picard import slstm_picard_init


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("batch,time,recurrence", [(256, 160, "sigmoid"), (1, 33, "exp"), (16, 161, "exp")])
@torch.no_grad()
def test_recomputed_step_matches_stored_scan(batch, time, recurrence):
    torch.manual_seed(0)
    cfg = NewtonConfig(max_iters=3, picard_iters=3, picard_adapt=False, scan_backend="fused")
    block = ParaSLSTMBlock(128, recurrence=recurrence, config=cfg).cuda()
    cell = block.rnn.layers[0]
    x = torch.randn(batch, time, 128, device="cuda")
    wx = cell.W_x(block.norm_rnn(x))
    h0 = torch.randn(batch, 4, 128, device="cuda") * 0.1 if recurrence == "exp" else None
    states = slstm_picard_init(cell, wx, n_picard=3, h0=h0)

    def step(s, history=None):
        return _newton_slstm_fused_impl(
            wx, cell.clipped_r(), states=s.clone(), h0=h0, max_iters=1, omega=1.0,
            eps=cell.eps, sigmoid=recurrence == "sigmoid", residual_history=history,
        )

    for _ in range(3):
        expected = step(states, [])
        actual = step(states)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual, step(states), atol=0, rtol=0)
        states = actual
