import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.kernels import slstm_g4
from pararnn.kernels.picard_stream import stream_picard
from pararnn.kernels.slstm_canon_seq import empty_state


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


@pytest.mark.parametrize("b,t,d", [(1, 1, 7), (3, 17, 19), (8, 32, 128), (16, 33, 19)])
@pytest.mark.parametrize("clip", [0.5, 0.0, None])
@torch.no_grad()
def test_inline_clamp(b, t, d, clip):
    torch.manual_seed(0)
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=clip).cuda()
    cell.R[:, :6] = cell.R.new_tensor([-0.51, -0.5, -0.49, 0.49, 0.5, 0.51])
    original = cell.R.clone()
    wx = cell.W_x(torch.randn(b, t, d, device="cuda"))
    dy = torch.randn(b, t, d, device="cuda")
    h0 = None
    if d == 19:
        h0 = empty_state(b, d, device="cuda")
        h0[:, 0] = 0.05 * torch.randn(b, d, device="cuda")
        h0[:, 1] = torch.randn(b, d, device="cuda")
        h0[:, 2] = 0.05 * torch.randn(b, d, device="cuda")

    ref, peak_ref, r_ref, bound_ref = slstm_g4.forward(cell, wx, h0, fast=True)
    hidden, peak, r, bound = slstm_g4.forward(cell, wx, h0, fast=True, inline_clamp=True)
    torch.testing.assert_close(cell.R, original, atol=0, rtol=0)
    torch.testing.assert_close(r, r_ref, atol=0, rtol=0)
    assert (r.data_ptr() == cell.R.data_ptr()) == (clip is None)
    torch.testing.assert_close(hidden, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(bound, bound_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(peak, peak_ref, atol=1e-5, rtol=1e-4)
    assert float(peak) < 1e-4

    grads = slstm_g4.reverse(cell, wx, dy, bound, r, h0, fast=True)
    expected = slstm_g4.reverse(cell, wx, dy, bound_ref, r_ref, h0, fast=True)
    torch.testing.assert_close(grads, expected, atol=2e-5, rtol=2e-5)
    if clip is not None:
        assert torch.count_nonzero(grads[1][original.abs() > clip]) == 0


@torch.no_grad()
def test_inline_clamp_nonfinite_and_weight_update():
    cell = ParaSLSTM(19, 19, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.3).cuda()
    cell.R[:, :3] = cell.R.new_tensor([float("nan"), float("inf"), -float("inf")])
    wx = torch.zeros(8, 9, 4 * 19, device="cuda")
    expected = cell.clipped_r()
    _, _, first, _ = slstm_g4.forward(cell, wx, fast=True, inline_clamp=True)
    cell.R.fill_(-0.25)
    _, _, second, _ = slstm_g4.forward(cell, wx, fast=True, inline_clamp=True)
    torch.testing.assert_close(first, expected, equal_nan=True, atol=0, rtol=0)
    torch.testing.assert_close(second, cell.clipped_r(), atol=0, rtol=0)


def test_inline_clamp_invalid_inputs():
    wx = torch.zeros(1, 8, 32, device="cuda")
    r = torch.zeros(4, 8, device="cuda")
    with pytest.raises(ValueError, match="four-pass"):
        stream_picard(wx, r, None, 3, None, 1, clip=0.5)
    with pytest.raises(ValueError, match="nonempty"):
        stream_picard(wx[:0], r, None, 3, None, 4, clip=0.5)
    with pytest.raises(ValueError, match="matching weights"):
        stream_picard(wx, r.half(), None, 3, None, 4, clip=0.5)
