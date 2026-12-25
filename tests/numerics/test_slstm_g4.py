import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.kernels import slstm_g4
from pararnn.kernels.slstm_canon_seq import empty_state, residual_amax, sequential


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


def _h0(batch, hidden):
    h0 = empty_state(batch, hidden, device="cuda")
    h0[:, 0] = 0.05 * torch.randn(batch, hidden, device="cuda")
    h0[:, 1] = torch.randn(batch, hidden, device="cuda")
    h0[:, 2] = 0.05 * torch.randn(batch, hidden, device="cuda")
    return h0


@pytest.mark.parametrize("b,d,clip", [(8, 128, 0.5), (3, 19, None)])
@pytest.mark.parametrize("t", [1, 7, 8, 9, 31, 32, 33, 128, 512])
@torch.no_grad()
def test_projected_g4(b, d, clip, t):
    torch.manual_seed(42)
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=clip).cuda()
    cell.R[:, 0] = 0.51
    cell.R[:, 1] = -0.5
    wx = cell.W_x(torch.randn(b, t, d, device="cuda"))
    h0 = None if b == 8 else _h0(b, d)
    r = cell.clipped_r()
    ref = sequential(wx, r, h0)
    for fast in (False, True):
        states, peak, clipped = slstm_g4.forward(cell, wx, h0, fast=fast)
        assert states.shape == (b, t, 3, d)
        torch.testing.assert_close(clipped, r, rtol=0, atol=0)
        torch.testing.assert_close(states[:, :, 2], ref[:, :, 2], atol=2e-5, rtol=2e-5)
        separate = residual_amax(states, wx, r, h0)
        torch.testing.assert_close(peak, separate, atol=1e-6, rtol=1e-4)
        assert float(peak) < 1e-4


@pytest.mark.parametrize("b,t,d,clip", [(2, 9, 8, None), (3, 17, 19, 0.5)])
def test_projected_g4_reverse(b, t, d, clip):
    torch.manual_seed(7)
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid", max_recurrent_norm=clip).cuda()
    wx = cell.W_x(torch.randn(b, t, d, device="cuda"))
    dy = torch.randn(b, t, d, device="cuda")
    h0 = _h0(b, d)
    r = cell.clipped_r()
    wx_leaf = wx.detach().requires_grad_(True)
    r_leaf = r.detach().requires_grad_(True)
    h_leaf = h0.detach().requires_grad_(True)
    traj = sequential(wx_leaf, r_leaf, h_leaf)
    loss = (traj[:, :, 2] * dy).sum()
    gwx, gR, gh0 = torch.autograd.grad(loss, (wx_leaf, r_leaf, h_leaf))
    if clip is not None:
        gR = gR * (cell.R.abs() <= clip)
    for fast in (False, True):
        states, _, clipped = slstm_g4.forward(cell, wx, h0, fast=fast)
        gates, weight, bias, initial = slstm_g4.reverse(cell, wx, dy, states, clipped, h0, fast=fast)
        torch.testing.assert_close(gates, gwx, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(weight, gR, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(bias, gates.sum((0, 1)), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(initial, gh0, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("invalid", ["exp", "dtype", "channels", "empty", "state", "config"])
def test_projected_g4_input(invalid):
    cell = ParaSLSTM(8, 8, mix="diag", recurrence="exp" if invalid == "exp" else "sigmoid").cuda()
    wx = torch.zeros(2, 8, 32, device="cuda")
    h0 = torch.zeros(2, 3, 8, device="cpu") if invalid == "state" else None
    if invalid == "dtype":
        wx = wx.half()
    if invalid == "channels":
        wx = wx[..., :-1]
    if invalid == "empty":
        wx = wx[:, :0]
    kwargs = {"config": "auto"} if invalid == "config" else {}
    with pytest.raises(ValueError):
        slstm_g4.forward(cell, wx, h0, **kwargs)


def test_step_jacobian_matches_autograd():
    torch.manual_seed(0)
    hidden = 4
    prev = empty_state(2, hidden, device="cpu")
    prev[:, 0] = 0.1 * torch.randn(2, hidden)
    prev[:, 1] = torch.randn(2, hidden)
    prev[:, 2] = 0.1 * torch.randn(2, hidden)
    wx = torch.randn(2, 4 * hidden)
    r = 0.2 * torch.randn(4, hidden)
    prev = prev.requires_grad_(True)
    from pararnn.kernels.slstm_canon_seq import step

    out = step(prev, wx, r)
    auto = []
    for i in range(3):
        auto.append(torch.autograd.grad(out[:, i].sum(), prev, retain_graph=True)[0])
    auto = torch.stack(auto, 1)
    c, nu, h = prev.detach().unbind(-2)
    zi, zf, zz, zo = wx.split(hidden, -1)
    zi = zi + r[0] * h
    zf = zf + r[1] * h
    zz = zz + r[2] * h
    zo = zo + r[3] * h
    log_f = -torch.nn.functional.softplus(-zf)
    a = log_f + nu
    g = torch.sigmoid(a - zi)
    one_m_g = torch.sigmoid(-(a - zi))
    w = g * one_m_g
    z = torch.tanh(zz)
    o = torch.sigmoid(zo)
    sf = torch.sigmoid(-zf)
    u = sf * r[1] - r[0]
    delta = c - z
    j = torch.zeros(2, 3, 3, hidden)
    j[:, 0, 0] = g
    j[:, 0, 1] = w * delta
    j[:, 0, 2] = w * delta * u + one_m_g * (1 - z * z) * r[2]
    j[:, 1, 1] = g
    j[:, 1, 2] = g * sf * r[1] + one_m_g * r[0]
    j[:, 2, 0] = o * g
    j[:, 2, 1] = o * w * delta
    j[:, 2, 2] = o * j[:, 0, 2] + (g * c + one_m_g * z) * o * (1 - o) * r[3]
    torch.testing.assert_close(auto, j, atol=1e-6, rtol=1e-5)
