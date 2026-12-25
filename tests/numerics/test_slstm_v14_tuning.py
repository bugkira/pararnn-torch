"""Regression tests for the public projected Newton selector."""

import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.kernels import slstm_g4 as g4


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only"),
    pytest.mark.skip(reason="v1.4 auto-tuning is deferred until the three-slot kernels are ported"),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_tune_and_replay(dtype, monkeypatch):
    torch.manual_seed(0)
    b, t, h = 3, 128, 128
    cell = ParaSLSTM(1, h, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    wx = torch.randn(b, t, 4 * h, dtype=dtype, device="cuda")
    dy = torch.randn(b, t, h, dtype=dtype, device="cuda")
    workspace = g4.ResidualWorkspace(wx)
    guess, r = g4._picard(cell, wx, None, inline_clamp=True)
    g4.clear_cache()
    chosen, trials = g4.tune(cell, wx, guess, r, residual_workspace=workspace)
    print(dtype, chosen, trials)
    assert [row["config"] for row in trials] == g4.candidates(wx)
    assert all((row["ms"] is None) != (row["error"] is None) for row in trials)
    assert min((row for row in trials if not row["error"]), key=lambda x: x["ms"])["config"] == chosen

    def apply(config):
        states, peak, weights = g4.forward(cell, wx, fast=True, inline_clamp=True,
                                           residual_workspace=workspace, config=config)
        grads = g4.reverse(cell, wx, dy, states, weights, fast=True, batch_reduce=True)
        return states, peak, *grads

    monkeypatch.setattr(g4, "_measure", lambda _: pytest.fail("Repeated tuning"))
    control = None if dtype == torch.float32 else trials[0]["config"]
    wx.mul_(0.9)
    expected = apply(control)
    torch.testing.assert_close(apply(chosen), expected, atol=0, rtol=0)
    chosen.clear()
    trials.clear()
    torch.testing.assert_close(apply("auto"), expected, atol=0, rtol=0)
    assert not workspace._counters.any()


@torch.no_grad()
def test_rejected_candidate_and_shape_key(monkeypatch):
    torch.manual_seed(3)
    cell = ParaSLSTM(1, 19, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    g4.clear_cache()
    solve = g4._solve
    candidates = g4.candidates

    def changed(config, *args):
        state, peak = solve(config, *args)
        if config["double_buffer"]:
            peak.add_(1)
        return state, peak

    monkeypatch.setattr(g4, "_solve", changed)
    monkeypatch.setattr(g4, "candidates", lambda wx: candidates(wx)[:2])
    for b, t in [(1, 1), (11, 33)]:
        wx = torch.randn(b, t, 4 * 19, device="cuda")
        ws = g4.ResidualWorkspace(wx)
        s, r = g4._picard(cell, wx, None, inline_clamp=True)
        config, records = g4.tune(cell, wx, s, r, residual_workspace=ws)
        assert config == candidates(wx)[0]
        assert "differs" in records[1]["error"]
    assert len(g4._cache) == 2
    g4.clear_cache()
