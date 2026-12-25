"""Projected G4 checks for two forward and two reverse kernels."""

import math

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from pararnn import ParaSLSTM
from pararnn.kernels import slstm_dy, slstm_g4
from pararnn.kernels.slstm_canon_seq import empty_state


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
BATCHES = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 37, 65535, 65536, 65537)


@pytest.mark.parametrize("b,t,d,clip", [
    (8, 1, 7, 0.0), (16, 9, 19, None), (8, 128, 128, 0.5), (16, 512, 19, 0.5),
])
@torch.no_grad()
def test_integrated_reuse(b, t, d, clip):
    torch.manual_seed(0)
    cell = ParaSLSTM(1, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=clip).cuda()
    cell.R[:, :6] = cell.R.new_tensor([-0.51, -0.5, -0.49, 0.49, 0.5, 0.51])
    wx = torch.randn(b, t, 4 * d, device="cuda")
    dy = torch.randn(b, t, d, device="cuda")
    h0 = empty_state(b, d, device="cuda")
    h0[:, 0] = 0.05 * torch.randn(b, d, device="cuda")
    h0[:, 1] = torch.randn(b, d, device="cuda")
    h0[:, 2] = 0.05 * torch.randn(b, d, device="cuda")
    fw = slstm_g4.ResidualWorkspace(wx)
    outputs = []
    for i in range(3):
        if i == 1:
            dy[:8].zero_()
        if i == 2:
            cell.R.neg_()
        ref, _, weights, bound_ref = slstm_g4.forward(cell, wx, h0, fast=True)
        reference = slstm_g4.reverse(cell, wx, dy, bound_ref, weights, h0, fast=True)
        s, peak, r, bound = slstm_g4.forward(cell, wx, h0, fast=True, inline_clamp=True, residual_workspace=fw)
        grads = slstm_g4.reverse(cell, wx, dy, bound, r, h0, fast=True, batch_reduce=True)
        outputs.append((s, peak, r.clone(), grads, ref, weights.clone(), reference))
    for s, peak, r, grads, ref, weights, reference in outputs:
        torch.testing.assert_close(r, weights, atol=0, rtol=0)
        torch.testing.assert_close(s, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(grads, reference, atol=2e-5, rtol=2e-5)
        assert float(peak) < 1e-4 or not torch.isfinite(peak)
    assert not fw._counters.any()


@pytest.mark.parametrize("b", BATCHES)
@torch.no_grad()
def test_batch_tail_and_dense(b):
    torch.manual_seed(42)
    t, d = (1 if b >= 65535 else 9), 19
    cell = ParaSLSTM(1, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    cell.R[:, 0] = 0.51
    wx = 0.1 * torch.randn(b, t, 4 * d, device="cuda")
    h0 = empty_state(b, d, device="cuda")
    h0[:, 0] = 0.05 * torch.randn(b, d, device="cuda")
    h0[:, 1] = torch.randn(b, d, device="cuda")
    h0[:, 2] = 0.25 + 0.05 * torch.randn(b, d, device="cuda")
    fw = slstm_g4.ResidualWorkspace(wx)
    s, peak, r, bound = slstm_g4.forward(cell, wx, h0, fast=True, inline_clamp=True, residual_workspace=fw)
    assert float(peak) < 1e-4
    assert not fw._counters.any()
    prev = torch.cat((h0[:, None, 2], s[:, :-1]), dim=1)
    dy = torch.randn(b, t, d, device="cuda") * 0.1
    for last_only in (False, True):
        if last_only:
            dy.zero_()
            dy[-1] = 1
        dw, dr, db, dh = slstm_g4.reverse(cell, wx, dy, bound, r, h0, fast=True, batch_reduce=True)
        expected = (dw.view(b, t, 4, d) * prev[:, :, None]).sum((0, 1))
        expected *= cell.R.abs() <= cell.max_recurrent_norm
        torch.testing.assert_close(dr, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(db, dw.sum((0, 1)), atol=2e-5, rtol=2e-5)
        assert torch.isfinite(dh).all()
        if last_only:
            assert dr.abs().max() > 0 and db.abs().max() > 0
            assert not dw[:-1].any()


@torch.no_grad()
def test_runtime_batch_reuses_binary():
    torch.manual_seed(42)
    weights = torch.rand(4, 37, device="cuda")
    dr, db = torch.empty_like(weights), torch.empty_like(weights)
    binary = None
    for b in (1, 3, 8, 16, 17, 32, 37):
        rows = torch.randn(b, 4, 37, device="cuda")
        kernel = slstm_dy._reduce_batch[(2,)](
            rows, rows, weights, dr, db, 0.5, 148, b, 128, num_warps=4,
        )
        if binary is None:
            binary = kernel.asm["cubin"]
        assert kernel.asm["cubin"] == binary
        if b in (8, 16):
            # Exact order of the two fixed-size sums before generalization.
            total = torch.zeros_like(db)
            for i in range(4):
                part = rows[i]
                for j in range(4, b, 4):
                    part = part + rows[i + j]
                total += part
            torch.testing.assert_close(db, total, atol=0, rtol=0)
            torch.testing.assert_close(dr, total * (weights <= 0.5), atol=0, rtol=0)


@pytest.mark.parametrize("b", [8, 9])
@torch.no_grad()
def test_batch_reduction_is_opt_in(b, monkeypatch):
    cell = ParaSLSTM(1, 19, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    wx = torch.zeros(b, 9, 76, device="cuda")
    dy = torch.ones(b, 9, 19, device="cuda")
    _, _, r, bound = slstm_g4.forward(cell, wx, fast=True)
    args = cell, wx, dy, bound, r
    ref = slstm_g4.reverse(*args, fast=True)
    full = slstm_g4.reverse(*args, fast=True, batch_reduce=True)
    torch.testing.assert_close(full, ref, atol=0, rtol=0)


@pytest.mark.parametrize("b", [1, 7, 8, 16, 37, 65536, 65537])
@torch.no_grad()
def test_tile_launches(b):
    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        pytest.skip("CUDA profiler unavailable")
    t, d = (1, 19) if b > 65535 else (128, 128)
    cell = ParaSLSTM(1, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    wx = torch.zeros(b, t, 4 * d, device="cuda")
    dy = torch.ones(b, t, d, device="cuda")
    fw = slstm_g4.ResidualWorkspace(wx)

    def step():
        s, peak, r, bound = slstm_g4.forward(cell, wx, fast=True, inline_clamp=True, residual_workspace=fw)
        assert math.isfinite(float(peak))
        slstm_g4.reverse(cell, wx, dy, bound, r, fast=True, batch_reduce=True)

    step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        step()
        torch.cuda.synchronize()
    names = [e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    copies = [n for n in names if "memcpy" in n.lower()]
    assert any("dtoh" in n.lower() for n in copies), names
    triton_names = [n for n in names if n.startswith("_")]
    forbidden = (
        "_picard_stream3_kernel",
        "_fused_seq_kernel",
        "_scan_apply_kernel",
        "_project_bound_kernel",
        "_boundary_residual_kernel",
        "_fused_materialize_residual_kernel",
        "_tile_reverse_smem_kernel",
        "_tile_reverse_kernel",
    )
    assert not any(name in triton_names for name in forbidden), triton_names
    assert "_picard_window_nu_par" in triton_names
    assert "_materialize_residual_par" in triton_names
    assert "_tile_reverse_agg_smem_par" in triton_names
    assert "_tile_reverse_vjp_smem_par" in triton_names


@pytest.mark.parametrize("b", [1, 8])
@torch.no_grad()
def test_seq_fast_launches_stay_labeled(b):
    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        pytest.skip("CUDA profiler unavailable")
    t, d = 128, 128
    cell = ParaSLSTM(1, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    wx = torch.zeros(b, t, 4 * d, device="cuda")
    dy = torch.ones(b, t, d, device="cuda")

    def step():
        s, peak, r, bound = slstm_g4.forward(
            cell, wx, fast=True, inline_clamp=True, mode="seq_fast",
        )
        slstm_g4.reverse(cell, wx, dy, bound, r, fast=True, batch_reduce=True, mode="seq_fast")

    step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        step()
        torch.cuda.synchronize()
    names = [e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    triton_names = [n for n in names if n.startswith("_")]
    assert "_picard_stream3_kernel" in triton_names
    assert "_tile_reverse_smem_kernel" in triton_names
    assert "_picard_window_nu_par" not in triton_names


@torch.no_grad()
def test_batch_reduce_rejects_invalid_inputs():
    cell = ParaSLSTM(1, 8, mix="diag", recurrence="sigmoid").cuda()
    bound = torch.empty(8, 1, 3, 8, device="cuda")
    wx = torch.empty(8, 7, 32, device="cuda")
    dy = torch.empty(8, 7, 8, device="cuda")
    r = cell.clipped_r()
    with pytest.raises(ValueError, match="tile boundaries"):
        slstm_g4.reverse(cell, wx, dy, bound[:, :0], r, fast=True, batch_reduce=True)
    with pytest.raises(ValueError, match="hidden gradient"):
        slstm_g4.reverse(cell, wx, dy[:, :, :4], bound, r, fast=True, batch_reduce=True)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@torch.no_grad()
def test_integrated_clip_nonfinite(value):
    cell = ParaSLSTM(1, 19, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5).cuda()
    cell.R[:, -1] = value
    wx = torch.zeros(8, 33, 4 * 19, device="cuda")
    s, peak, r, bound = slstm_g4.forward(cell, wx, fast=True, inline_clamp=True,
                                 residual_workspace=slstm_g4.ResidualWorkspace(wx))
    torch.testing.assert_close(r, cell.clipped_r(), equal_nan=True, atol=0, rtol=0)
    assert not torch.isfinite(peak) or float(peak) >= 0


@pytest.mark.parametrize("halvings", [0, 120, 256])
@torch.no_grad()
def test_integrated_scaled_recovery(halvings):
    t = 2 * halvings or 64
    cell = ParaSLSTM(1, 8, mix="diag", recurrence="sigmoid", max_recurrent_norm=4.0).cuda()
    cell.R.zero_()
    cell.R[2] = 2 if halvings else 4
    wx = torch.zeros(8, t, 4, 8, device="cuda")
    wx[:, :, 1] = -120
    wx[:, :, 3] = 100
    if halvings:
        wx[:, halvings:, 3] = -math.log(3)
    wx = wx.flatten(2)
    dy = torch.zeros(8, t, 8, device="cuda")
    dy[:, -1] = 1.0 if halvings else 2.0 ** -100
    s, peak, r, bound = slstm_g4.forward(cell, wx, fast=True, inline_clamp=True,
                                 residual_workspace=slstm_g4.ResidualWorkspace(wx))
    grads = slstm_g4.reverse(cell, wx, dy, bound, r, fast=True, batch_reduce=True)
    assert torch.isfinite(s).all() and torch.isfinite(peak)
    assert all(torch.isfinite(x).all() for x in grads)
    assert grads[3].shape == (8, 3, 8)
