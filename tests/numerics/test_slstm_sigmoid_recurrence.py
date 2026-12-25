"""FlashRNN-matched sLSTM algebra and Newton agreement."""

from __future__ import annotations

import torch

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layout import SLSTM_CELL, SLSTM_HIDDEN, SLSTM_NORMALIZER, SLSTM_STABILIZER
from pararnn.solvers.newton import NewtonConfig, newton_apply
from pararnn.solvers.sequential import sequential_apply


def _sigmoid_pointwise(state: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """NX-AI fused/vanilla step on Para slots ``(c, n, m, h)``."""
    c = state[..., SLSTM_CELL, :]
    n = state[..., SLSTM_NORMALIZER, :]
    m = state[..., SLSTM_STABILIZER, :]
    z_i, z_f, z_z, z_o = pre.chunk(4, dim=-1)
    log_f = torch.nn.functional.logsigmoid(z_f)
    left = log_f + m
    m_new = torch.where(n == 0, z_i, torch.maximum(left, z_i))
    i_t = torch.exp(z_i - m_new)
    f_t = torch.exp(left - m_new)
    n_new = (f_t * n + i_t).clamp_min(1.0)
    c_new = f_t * c + i_t * torch.tanh(z_z)
    h_new = torch.sigmoid(z_o) * (c_new / n_new)
    return torch.stack((c_new, n_new, m_new, h_new), dim=-2)


def test_sigmoid_step_matches_pointwise():
    torch.manual_seed(0)
    cell = ParaSLSTM(4, 4, mix="diag", recurrence="sigmoid", max_recurrent_norm=None)
    x = torch.randn(3, 4)
    state = torch.zeros(3, 4, 4)
    got = cell.step(state, x)
    pre = cell.W_x(x) + cell._recurrent(state[..., SLSTM_HIDDEN, :])
    want = _sigmoid_pointwise(state, pre)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=0.0)
    assert (got[..., SLSTM_NORMALIZER, :] >= 1.0 - 1e-6).all()


def test_sigmoid_first_step_forget_stays_above_one():
    """n=0 sets m=z_i, so f=exp(logsigmoid(z_f)+m-z_i) can exceed 1."""
    cell = ParaSLSTM(1, 1, mix="diag", recurrence="sigmoid", forget_bias_init=0.0)
    state = torch.zeros(1, 4, 1)
    pre = torch.tensor([[-4.0, 0.0, 0.0, 0.0]])
    got = cell._acts_from_pre(state, pre)
    log_f = torch.nn.functional.logsigmoid(pre[:, 1:2])
    want_f = torch.exp(log_f - pre[:, :1])
    torch.testing.assert_close(got.f, want_f)
    assert got.f.item() > 1.0
    torch.testing.assert_close(got.i, torch.ones_like(got.i))


def test_sigmoid_forget_bias_linspace_default():
    d_h = 8
    cell = ParaSLSTM(d_h, d_h, mix="diag", recurrence="sigmoid")
    sl = cell.W_x.bias[d_h : 2 * d_h].detach()
    want = torch.linspace(3.4, 6.0, d_h)
    torch.testing.assert_close(sl, want, atol=1e-6, rtol=0.0)
    exp = ParaSLSTM(d_h, d_h, mix="diag", recurrence="exp")
    assert torch.equal(exp.W_x.bias, torch.zeros_like(exp.W_x.bias))
    z = ParaSLSTM(d_h, d_h, mix="diag", recurrence="sigmoid", forget_bias_init=0.0)
    assert torch.equal(z.W_x.bias, torch.zeros_like(z.W_x.bias))


def test_sigmoid_second_step_uses_logsigmoid_forget():
    torch.manual_seed(1)
    cell = ParaSLSTM(4, 4, mix="diag", recurrence="sigmoid")
    exp = ParaSLSTM(4, 4, mix="diag", recurrence="exp")
    exp.load_state_dict(cell.state_dict())
    x0 = torch.randn(2, 4)
    x1 = torch.randn(2, 4)
    z = torch.zeros(2, 4, 4)
    s_fr = cell.step(cell.step(z, x0), x1)
    s_ex = exp.step(exp.step(z, x0), x1)
    assert not torch.allclose(s_fr, s_ex, atol=1e-4)


def test_sigmoid_jac_matches_autograd():
    torch.manual_seed(3)
    cell = ParaSLSTM(1, 1, mix="diag", recurrence="sigmoid", max_recurrent_norm=None)
    x = torch.randn(1, 1)
    h = torch.zeros(1, 4, 1)
    h[0, SLSTM_NORMALIZER, 0] = 1.2
    h[0, SLSTM_STABILIZER, 0] = -0.3
    h[0, SLSTM_CELL, 0] = 0.4
    h[0, SLSTM_HIDDEN, 0] = 0.1
    h = h.detach().requires_grad_(True)
    pred, jac = cell.step_with_jacobian(h, x)
    analytic = jac[0, :, :, 0]
    autograd_j = torch.zeros(4, 4)
    g = torch.zeros_like(pred)
    for i in range(4):
        g.zero_()
        g[..., i, :] = 1.0
        if h.grad is not None:
            h.grad.zero_()
        pred.backward(g, retain_graph=True)
        autograd_j[i] = h.grad[0, :, 0]
    torch.testing.assert_close(analytic, autograd_j, atol=2e-4, rtol=2e-4)


def test_sigmoid_default_newton_iters_follows_kstar_table():
    from pararnn.solvers.newton.config import LIBRARY_NEWTON_ITERS
    from pararnn.solvers.newton.k_star import sigmoid_auto_newton_iters, resolve_max_iters

    cell = ParaSLSTM(4, 4, mix="diag", recurrence="sigmoid")
    exp = ParaSLSTM(4, 4, mix="diag", recurrence="exp")
    x_short = torch.randn(1, 8, 4)
    x_mid = torch.randn(1, 256, 4)
    x_long = torch.randn(1, 512, 4)
    # Explicit K=3 is Danieli App. A — never silently lifted to the sigmoid K*(T) table.
    assert resolve_max_iters(cell, x_long, NewtonConfig(max_iters=3)).max_iters == 3
    assert resolve_max_iters(cell, x_short, NewtonConfig()).max_iters == LIBRARY_NEWTON_ITERS
    assert resolve_max_iters(cell, x_short, NewtonConfig(max_iters=None)).max_iters == 6
    assert resolve_max_iters(cell, x_mid, NewtonConfig(max_iters=None)).max_iters == 7
    assert resolve_max_iters(cell, x_long, NewtonConfig(max_iters=None)).max_iters == 8
    assert sigmoid_auto_newton_iters(131072) == 8
    pinned = resolve_max_iters(cell, x_short, NewtonConfig(max_iters=4))
    assert pinned.max_iters == 4
    assert resolve_max_iters(exp, x_short, NewtonConfig()).max_iters == LIBRARY_NEWTON_ITERS
    assert resolve_max_iters(exp, x_short, NewtonConfig(max_iters=None)).max_iters == LIBRARY_NEWTON_ITERS


def test_sigmoid_newton_agrees_sequential():
    torch.manual_seed(2)
    cell = ParaSLSTM(8, 8, mix="diag", recurrence="sigmoid").eval()
    x = torch.randn(2, 16, 8)
    seq = sequential_apply(cell, x)
    par = newton_apply(
        cell,
        x,
        NewtonConfig(max_iters=6, scan_backend="eager", picard_iters=4, jacobian="analytic"),
    )
    torch.testing.assert_close(par, seq, atol=1e-4, rtol=0.0)


def test_sigmoid_triton_seq_matches_eager_cuda():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(4)
    cell = ParaSLSTM(32, 32, mix="diag", recurrence="sigmoid").cuda().eval()
    x = torch.randn(2, 48, 32, device="cuda")
    from pararnn.kernels.slstm_sigmoid_seq import sigmoid_seq_apply

    wx = cell.W_x(x)
    h = x.new_zeros(2, 4, 32)
    outs = []
    for t in range(48):
        h = cell.step(h, x[:, t], wx=wx[:, t])
        outs.append(h)
    want = torch.stack(outs, dim=1)
    got = sigmoid_seq_apply(cell, x, None)
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)


def test_sigmoid_triton_seq_grad_cuda():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(5)
    cell = ParaSLSTM(8, 8, mix="diag", recurrence="sigmoid").cuda()
    x = torch.randn(2, 12, 8, device="cuda", requires_grad=True)
    y = sequential_apply(cell, x)
    y.float().pow(2).mean().backward()
    gx = x.grad.clone()
    gR = cell.R.grad.clone()
    x.grad = None
    cell.R.grad = None
    cell.W_x.weight.grad = None
    cell.W_x.bias.grad = None
    # Second backward through the same path should be finite and match a
    # Python T-loop Autograd tape on a clone.
    cell2 = ParaSLSTM(8, 8, mix="diag", recurrence="sigmoid").cuda()
    cell2.load_state_dict(cell.state_dict())
    x2 = x.detach().clone().requires_grad_(True)
    h = x2.new_zeros(2, 4, 8)
    outs = []
    wx = cell2.W_x(x2)
    for t in range(12):
        h = cell2.step(h, x2[:, t], wx=wx[:, t])
        outs.append(h)
    torch.stack(outs, dim=1).float().pow(2).mean().backward()
    torch.testing.assert_close(gx, x2.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(gR, cell2.R.grad, atol=3e-3, rtol=3e-3)


def test_sigmoid_sequential_finite():
    cell = ParaSLSTM(4, 4, mix="diag", recurrence="sigmoid")
    x = torch.randn(2, 6, 4)
    y = sequential_apply(cell, x)
    assert y.shape == (2, 6, 4, 4)
    assert torch.isfinite(y).all()
    assert (y[..., SLSTM_NORMALIZER, :] >= 1.0 - 1e-5).all()


def _manual_picard(cell: ParaSLSTM, wx: torch.Tensor, n_picard: int, *, chunk_len: int | None) -> torch.Tensor:
    """Picard with ``cell._acts_from_pre``. ``chunk_len`` is the windowed schedule."""
    batch, time, _ = wx.shape
    d_h = cell.d_h
    states = wx.new_empty(batch, time, 4, d_h)

    def one_pass(pre: torch.Tensor, h0: torch.Tensor | None, out: torch.Tensor) -> None:
        state = pre.new_zeros(pre.shape[0], 4, d_h) if h0 is None else h0
        for t in range(pre.shape[1]):
            state = cell._acts_from_pre(state, pre[:, t]).state_new
            out[:, t] = state

    def passes(pre_wx: torch.Tensor, h0: torch.Tensor | None, out: torch.Tensor) -> None:
        one_pass(pre_wx, h0, out)
        if n_picard == 0:
            return
        work = pre_wx.new_empty(pre_wx.shape)
        h_prev = pre_wx.new_empty(pre_wx.shape[0], pre_wx.shape[1], d_h)
        for _ in range(n_picard):
            if h0 is None:
                h_prev[:, 0].zero_()
            else:
                h_prev[:, 0].copy_(h0[:, SLSTM_HIDDEN])
            h_prev[:, 1:].copy_(out[:, :-1, SLSTM_HIDDEN, :])
            work.copy_(pre_wx)
            work.add_(cell._recurrent(h_prev))
            one_pass(work, h0, out)

    if chunk_len is None:
        passes(wx, None, states)
        return states
    carry = None
    for t0 in range(0, time, chunk_len):
        t1 = min(t0 + chunk_len, time)
        passes(wx[:, t0:t1], carry, states[:, t0:t1])
        carry = states[:, t1 - 1].contiguous()
    return states


def test_sigmoid_picard_cpu_matches_acts():
    torch.manual_seed(3)
    from pararnn.solvers.slstm_picard import slstm_picard_init

    cell = ParaSLSTM(8, 8, mix="diag", recurrence="sigmoid").eval()
    x = torch.randn(2, 17, 8)
    wx = cell.W_x(x)
    for n_picard, chunk in ((0, None), (3, None), (2, 5), (4, 17)):
        got = slstm_picard_init(cell, wx, n_picard=n_picard, chunk_len=chunk)
        want = _manual_picard(cell, wx, n_picard, chunk_len=chunk)
        torch.testing.assert_close(got, want, atol=1e-6, rtol=0.0)


def test_sigmoid_zero_hidden_matches_acts():
    torch.manual_seed(5)
    cell = ParaSLSTM(4, 4, mix="diag", recurrence="sigmoid").eval()
    state = torch.zeros(2, 4, 4)
    state[..., SLSTM_NORMALIZER, :] = 0
    pre = torch.randn(2, 16)
    got = cell._acts_from_pre(state, pre).state_new
    from pararnn.solvers.slstm_picard import _sigmoid_step_torch

    torch.testing.assert_close(_sigmoid_step_torch(state, pre), got, atol=0.0, rtol=0.0)


def test_sigmoid_picard_cuda_matches_cpu():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(6)
    from pararnn.solvers.slstm_picard import slstm_picard_init

    cpu = ParaSLSTM(32, 32, mix="diag", recurrence="sigmoid").eval()
    gpu = ParaSLSTM(32, 32, mix="diag", recurrence="sigmoid").cuda().eval()
    gpu.load_state_dict(cpu.state_dict())
    for time, chunk in ((40, None), (160, None), (160, 64), (47, 16)):
        x = torch.randn(2, time, 32)
        want = slstm_picard_init(cpu, cpu.W_x(x), n_picard=2, chunk_len=chunk)
        got = slstm_picard_init(gpu, gpu.W_x(x.cuda()), n_picard=2, chunk_len=chunk)
        torch.testing.assert_close(got.cpu(), want, atol=2e-4, rtol=2e-4)


def _newton_vs_seq(cell: ParaSLSTM, x: torch.Tensor, *, k: int, picard: int, chunk: int) -> str:
    from pararnn.solvers.newton import NewtonStats

    stats = NewtonStats()
    seq = sequential_apply(cell, x)
    par = newton_apply(
        cell,
        x,
        NewtonConfig(
            max_iters=k,
            picard_iters=picard,
            chunk_len=chunk,
            scan_backend="triton",
            residual_fail=None,
            jacobian="analytic",
        ),
        stats=stats,
    )
    err = (par - seq).abs().max().item()
    hist = tuple(round(v, 6) for v in stats.residual_history)
    assert err < 1e-4, f"max_abs={err:.3e} residual_history={hist} K={k} P={picard} C={chunk}"
    return f"max_abs={err:.3e} hist={hist}"


def test_sigmoid_newton_chunk64_cuda():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(7)
    cell = ParaSLSTM(128, 128, mix="diag", recurrence="sigmoid").cuda().eval()
    x = torch.randn(2, 512, 128, device="cuda")
    _newton_vs_seq(cell, x, k=12, picard=5, chunk=64)
    cell.train()
    opt = torch.optim.Adam(cell.parameters(), lr=1e-3)
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        sequential_apply(cell, x).square().mean().backward()
        opt.step()
    cell.eval()
    _newton_vs_seq(cell, x, k=12, picard=5, chunk=64)


def test_sigmoid_newton_babylm_shape_cuda():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(8)
    try:
        cell = ParaSLSTM(384, 384, mix="diag", recurrence="sigmoid").cuda().eval()
        x = torch.randn(16, 512, 384, device="cuda")
    except torch.cuda.OutOfMemoryError:
        return
    try:
        _newton_vs_seq(cell, x, k=12, picard=5, chunk=64)
    except torch.cuda.OutOfMemoryError:
        return
