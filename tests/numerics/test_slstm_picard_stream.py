import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.solvers.slstm_picard import slstm_picard_init


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("time", [1, 7, 8, 9, 67, 128, 160, 512, 1024, 8192])
@pytest.mark.parametrize("passes", [0, 1, 3])
@pytest.mark.parametrize("init", [False, True])
def test_stream(time, passes, init):
    torch.manual_seed(42)
    d = 17
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid").cuda()
    wx = torch.randn(2, time, 4 * d, device="cuda")
    h0 = torch.randn(2, 4, d, device="cuda") if init else None
    if init:
        h0[:, 1].abs_().add_(1)
    expected = slstm_picard_init(cell, wx, h0=h0, n_picard=passes)
    out = torch.empty_like(expected)
    got = slstm_picard_init(cell, wx, h0=h0, n_picard=passes, out=out, fused_passes=1)
    assert got is out
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    if passes == 3:
        fused = slstm_picard_init(cell, wx, h0=h0, n_picard=passes, fused_passes=4)
        torch.testing.assert_close(fused, got, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(fused, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("window", [2, 4, 8, 16, 32])
def test_fused_passes_across_windows(window):
    from pararnn.kernels.picard_stream import stream_picard

    torch.manual_seed(0)
    wx = torch.randn(3, 129, 4 * 33, device="cuda")
    r = torch.rand(4, 33, device="cuda") - 0.5
    h0 = torch.randn(3, 4, 33, device="cuda")
    h0[:, 1].abs_().add_(1)
    control = stream_picard(wx, r, h0, 3, None, 1, window)
    result = stream_picard(wx, r, h0, 3, None, 4, window)
    torch.testing.assert_close(result, control, atol=1e-6, rtol=1e-6)
