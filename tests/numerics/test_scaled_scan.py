"""Numerical controls for the diagonal scaled sLSTM scan on CUDA."""

import pytest
import torch

from pararnn import NewtonConfig, NewtonStats, ParaSLSTM, newton_apply
from pararnn.solvers.scan import reverse_scan_block4, scan_block4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA controls")


def serial(jac, rhs, *, reverse=False):
    j, r = jac.double(), rhs.double()
    answer = torch.empty_like(r)
    t = r.shape[1]
    if reverse:
        answer[:, -1] = r[:, -1]
        for i in reversed(range(t - 1)):
            answer[:, i] = r[:, i] + (j[:, i + 1] * answer[:, i + 1].unsqueeze(2)).sum(1)
    else:
        answer[:, 0] = r[:, 0]
        for i in range(1, t):
            answer[:, i] = r[:, i] + (j[:, i] * answer[:, i - 1].unsqueeze(1)).sum(2)
    return answer


@pytest.mark.parametrize("time", [1, 2, 3, 31, 32, 33, 127, 128, 129, 160, 257])
@pytest.mark.parametrize("mode", ["scaled", "scaled_element", "scaled_element_triton"])
def test_parallel_matches_serial(time, mode):
    torch.manual_seed(time)
    j = 0.23 * torch.randn(2, time, 4, 4, 7, device="cuda")
    r = torch.randn(2, time, 4, 7, device="cuda")
    r[:, ::5] = 0
    for reverse, fn in [(False, scan_block4), (True, reverse_scan_block4)]:
        ref = serial(j, r, reverse=reverse)
        for dtype, tol in [(torch.float32, 2e-6), (torch.float64, 2e-14)]:
            if mode == "scaled_element_triton" and dtype != torch.float32:
                continue
            got = fn(j.to(dtype), r.to(dtype), backend=mode)
            torch.testing.assert_close(got.double(), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("gain,start", [(2, 0), (4, 80)])
@pytest.mark.parametrize("mode", ["scaled", "scaled_element", "scaled_element_triton"])
def test_overflow_in_product_only(gain, start, mode):
    j = (gain * torch.eye(4, device="cuda"))[None, None, :, :, None].expand(1, 160, 4, 4, 2)
    r = torch.zeros(1, 160, 4, 2, device="cuda")
    r[:, start, :, 0] = 2.0**-80
    r[:, start + 1, :, 0] = -(2.0**-81)
    r[:, -1, :, 1] = -(2.0**-90)
    for reverse, fn in [(False, scan_block4), (True, reverse_scan_block4)]:
        rhs = r.flip(1) if reverse else r
        ref = serial(j, rhs, reverse=reverse)
        raw = fn(j, rhs, backend="eager")
        got = fn(j, rhs, backend=mode)
        print(
            "gain",
            gain,
            "reverse",
            reverse,
            "eager bad",
            int((~raw.isfinite()).sum()),
            mode,
            "bad",
            int((~got.isfinite()).sum()),
            "max",
            float(got.abs().max()),
        )
        torch.testing.assert_close(got.double(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["scaled", "scaled_element", "scaled_element_triton"])
def test_true_overflow_is_visible(mode):
    j = (2 * torch.eye(4, device="cuda"))[None, None, :, :, None].expand(1, 160, 4, 4, 1)
    r = torch.zeros(1, 160, 4, 1, device="cuda")
    r[:, 0, 0] = 1.0
    result = scan_block4(j, r, backend=mode)
    assert result[:, :128].isfinite().all()
    assert result[:, 128:, 0].isinf().all()
    assert (result[:, :, 1:] == 0).all()


@pytest.mark.parametrize("gain,last", [(2, 159), (4, 79), (16, 39)])
def test_expanding_sigmoid_cell(gain, last):
    # On the zero trajectory the c,h block multiplies h by gain at each step.
    cell = ParaSLSTM(16, 16, mix="diag", recurrence="sigmoid", max_recurrent_norm=None).cuda()
    with torch.no_grad():
        cell.R.zero_()
        cell.R[2].fill_(2.0 * gain)
        cell.W_x.weight.zero_()
        cell.W_x.bias.zero_()
        cell.W_x.bias[16:32].fill_(-120.0)
    x = torch.zeros(1, 160, 16, device="cuda")
    for backend in (
        "eager",
        "fused",
        "scaled",
        "scaled_element",
        "scaled_element_triton",
        "scaled_register",
        "scaled_parallel",
    ):
        cfg = NewtonConfig(
            scan_backend=backend,
            max_iters=1,
            picard_iters=3,
            picard_adapt=False,
            residual_atol=None,
            residual_fail=None,
        )
        stats = NewtonStats()
        states = newton_apply(cell, x, cfg, stats=stats)
        loss = states[:, last, 3].sum() * 2.0**-80
        (grad,) = torch.autograd.grad(loss, cell.W_x.bias)
        print(
            "gain",
            gain,
            backend,
            stats,
            "bad states",
            int((~states.isfinite()).sum()),
            "bad bias grads",
            int((~grad.isfinite()).sum()),
            "dz",
            float(grad[32]),
        )
        if backend in (
            "scaled",
            "scaled_element",
            "scaled_element_triton",
            "scaled_register",
            "scaled_parallel",
        ):
            assert stats.scan_backend == backend and stats.max_residual == 0
            assert states.isfinite().all() and grad.isfinite().all()
            torch.testing.assert_close(
                grad[32:48],
                torch.full_like(grad[32:48], 2.0**-81 * (gain ** (last + 1) - 1) / (gain - 1)),
            )


@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
@pytest.mark.parametrize(
    "mode", ["scaled", "scaled_element", "scaled_element_triton", "scaled_register", "scaled_parallel"]
)
def test_newton_states_and_gradients(recurrence, mode):
    torch.manual_seed(7)
    cell = ParaSLSTM(16, 16, mix="diag", recurrence=recurrence).cuda()
    x = torch.randn(3, 65, 16, device="cuda", requires_grad=True)
    h0 = torch.randn(3, 4, 16, device="cuda") * 0.01
    h0[:, 1] += 1.0
    h0.requires_grad_()
    dy = torch.randn(3, 65, 4, 16, device="cuda")

    def solve(backend):
        cfg = NewtonConfig(
            scan_backend=backend,
            max_iters=3,
            picard_iters=3,
            picard_adapt=False,
            residual_atol=None,
        )
        stats = NewtonStats()
        states = newton_apply(cell, x, cfg, h0=h0, stats=stats)
        assert stats.scan_backend == backend and stats.iters == 3
        gradients = torch.autograd.grad(states, (x, h0, *cell.parameters()), dy)
        return (states, *gradients)

    torch.testing.assert_close(solve(mode), solve("eager"), rtol=2e-4, atol=1e-4)


@pytest.mark.parametrize("window,time", [(32, 513), (64, 513), (128, 513), (256, 513), (256, 193)])
def test_scaled_window_both_directions(monkeypatch, window, time):
    from pararnn.kernels import slstm_parallel

    launches = []
    kernel = slstm_parallel._tree_kernel.run

    def record(*args, **kwargs):
        launches.append((args[13], args[4] is not None))
        return kernel(*args, **kwargs)

    monkeypatch.setattr(slstm_parallel._tree_kernel, "run", record)
    torch.manual_seed(7)
    cell = ParaSLSTM(16, 16, mix="diag", recurrence="sigmoid").cuda()
    x = torch.randn(2, time, 16, device="cuda", requires_grad=True)
    extra = torch.zeros(2, time, 64, device="cuda", requires_grad=True)
    dy = torch.randn(2, time, 4, 16, device="cuda")

    def solve(backend):
        cfg = NewtonConfig(
            scan_backend=backend,
            scaled_window=window,
            max_iters=3,
            picard_iters=3,
            picard_adapt=False,
            residual_atol=None,
        )
        states = newton_apply(cell, x, cfg, extra=extra)
        dx, dr, dw, db, gates = torch.autograd.grad(
            states, (x, cell.R, cell.W_x.weight, cell.W_x.bias, extra), dy
        )
        # Opposite signs can cancel in db. Check every summand and the reduction separately.
        torch.testing.assert_close(db, gates.reshape(-1, 64).sum(0), rtol=0, atol=0)
        return (states, dx, dr, dw, gates), db

    got, bias = solve("scaled_parallel")
    ref, ref_bias = solve("eager")
    torch.testing.assert_close(got, ref, rtol=2e-4, atol=1e-4)
    assert (bias - ref_bias).norm() <= 2e-6 * ref_bias.norm()
    threads = window
    assert launches == [(threads, False)] * 3 + [(threads, True)]


@pytest.mark.parametrize("window", [0, 48, 512, 128.0])
def test_invalid_scaled_window(window):
    cfg = NewtonConfig(scan_backend="scaled_parallel", scaled_window=window)
    cell = ParaSLSTM(16, 16, mix="diag", recurrence="sigmoid").cuda()
    with pytest.raises(ValueError, match="scaled_window"):
        newton_apply(cell, torch.zeros(1, 16, 16, device="cuda"), cfg)


@pytest.mark.parametrize("mode", ["scaled_element", "scaled_element_triton"])
def test_per_entry_preserves_neutral_direction(mode):
    j = torch.diag(torch.tensor([2.0, 1.0, 1.0, 1.0], device="cuda"))[None, None, :, :, None].expand(
        1, 512, 4, 4, 1
    )
    r = torch.zeros(1, 512, 4, 1, device="cuda")
    r[:, 0, 1] = 1
    for reverse, fn in [(False, scan_block4), (True, reverse_scan_block4)]:
        rhs = r.flip(1) if reverse else r
        result = fn(j, rhs, backend=mode)
        torch.testing.assert_close(result.double(), serial(j, rhs, reverse=reverse), atol=0, rtol=0)


def test_triton_extreme_offsets_and_strides():
    # Zero Jacobians make the exact answer equal to the offset, including denormals.
    edge = torch.finfo(torch.float32)
    vals = [0.0, 2.0**-149, -(2.0**-128), edge.tiny, -edge.max, edge.max, 1.0]
    r = torch.tensor(vals, device="cuda").expand(2, 129, 4, -1)
    j = torch.zeros(1, 1, 4, 4, 1, device="cuda").expand(2, 129, 4, 4, 7)
    for fn in (scan_block4, reverse_scan_block4):
        got = fn(j, r, backend="scaled_element_triton")
        torch.testing.assert_close(got, r, rtol=0, atol=0)


def test_triton_long_mixed_exponents():
    # Carry an extremely small value through a contracting half before expanding.
    j = torch.eye(4, device="cuda")[None, None, :, :, None].repeat(1, 1025, 1, 1, 1)
    j[:, 1:513] *= 2.0**-100
    j[:, 513:] *= 2.0**100
    r = torch.zeros(1, 1025, 4, 1, device="cuda")
    r[:, 0] = 1.0
    for fn, jac, rhs in [
        (scan_block4, j, r),
        (reverse_scan_block4, torch.cat((j[:, :1], j[:, 1:].flip(1)), 1), r.flip(1)),
    ]:
        got = fn(jac, rhs, backend="scaled_element_triton")
        expected = fn(jac, rhs, backend="scaled_element")
        torch.testing.assert_close(got, expected, atol=0, rtol=0)
        assert (got[:, [0, -1]] == 1).all()


@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
def test_shared_prediction_and_jacobian(recurrence):
    from pararnn.kernels.newton_slstm import slstm_block4_jacobian

    torch.manual_seed(37)
    cell = ParaSLSTM(17, 17, mix="diag", recurrence=recurrence).cuda()
    x = torch.randn(2, 33, 17, device="cuda")
    prev = torch.randn(2, 4, 33, 17, device="cuda").transpose(1, 2)
    prev[:, :, 1].abs_().add_(1)
    prev[:, 0] = 0
    with torch.no_grad():
        wx = cell.W_x(x)
        ref, ref_j = cell.step_with_jacobian(prev, x, wx=wx)
        pred = torch.empty_like(prev, memory_format=torch.contiguous_format)
        jac = slstm_block4_jacobian(
            prev, wx, cell.clipped_r(), eps=cell.eps, sigmoid=recurrence == "sigmoid", pred_out=pred
        )
    torch.testing.assert_close(pred, ref, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(jac, ref_j, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("sigmoid", [False, True])
@pytest.mark.parametrize("time,steps", [(1, 2), (37, 3), (257, 2), (513, 3)])
@pytest.mark.parametrize("parallel", [False, True])
def test_register_pipeline_matches_separate_steps(sigmoid, time, steps, parallel):
    from pararnn.kernels.slstm_register import register_solve

    torch.manual_seed(31)
    shape = (2, time, 4, 17)
    states = torch.zeros(shape, device="cuda")
    wx = 0.2 * torch.randn(2, time, 68, device="cuda")
    r = 0.1 * torch.randn(4, 17, device="cuda")
    h0 = 0.01 * torch.randn(2, 4, 17, device="cuda")
    h0[:, 1] += 1
    kwargs = dict(eps=1e-6, sigmoid=sigmoid, omega=0.75, parallel=parallel)
    ref = states
    for _ in range(steps):
        ref = register_solve(ref, wx, r, h0, **kwargs)
    got = register_solve(states, wx, r, h0, steps=steps, **kwargs)
    torch.testing.assert_close(got, ref, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("parallel", [False, True])
def test_register_recovers_tiny_hidden_carry_both_directions(parallel):
    # On a zero trajectory J_hh = 2 * sigmoid(x_o). A visible zero at the
    # midpoint must not erase the scaled carry used for the remaining tokens.
    from pararnn.kernels.slstm_register import register_solve

    states = torch.zeros(1, 513, 4, 1, device="cuda")
    wx = torch.zeros(1, 513, 4, device="cuda")
    wx[:, :, 1] = -120
    wx[:, 0, 2] = 1
    wx[:, 1:257, 3] = -1.0986122886681098  # log(1/3)
    wx[:, 257:, 3] = 100
    r = torch.zeros(4, 1, device="cuda")
    r[2] = 2
    out = register_solve(states, wx, r, None, eps=1e-6, sigmoid=True, parallel=parallel)
    assert out[0, 256, 3, 0] == 0
    assert out[0, 0, 3, 0] > 0.3
    torch.testing.assert_close(out[:, -1, 3], out[:, 0, 3], rtol=5e-5, atol=0)
    wx[:, 0, 2] = 0
    wx[:, 1:, 3] = wx[:, 1:, 3].flip(1)
    partial = torch.zeros_like(states)
    partial[:, -1, 3] = 1
    _, _, gh = register_solve(states, wx, r, None, eps=1e-6, sigmoid=True, parallel=parallel, partial=partial)
    torch.testing.assert_close(gh[:, 3], torch.ones_like(gh[:, 3]), rtol=5e-5, atol=0)


@pytest.mark.parametrize("backend", ["scaled_register", "scaled_parallel"])
def test_register_early_stop_skips_update(backend):
    torch.manual_seed(5)
    cell = ParaSLSTM(16, 16, mix="diag", recurrence="sigmoid").cuda()
    x = torch.randn(2, 33, 16, device="cuda")
    cfg = NewtonConfig(
        scan_backend=backend,
        max_iters=3,
        picard_iters=1,
        picard_adapt=False,
        residual_atol=1e4,
        residual_fail=None,
    )
    from pararnn.solvers.slstm_picard import slstm_picard_init

    stats = NewtonStats()
    got = newton_apply(cell, x, cfg, stats=stats)
    ref = slstm_picard_init(cell, cell.W_x(x), n_picard=1)
    assert stats.iters == 1 and len(stats.residual_history) == 1
    torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize("time", [1, 31, 33, 65, 127, 128, 129, 159, 160, 161, 224, 255, 256, 257, 513])
def test_parallel_tree_matches_register_at_boundaries(time):
    from pararnn.kernels.slstm_register import register_solve

    torch.manual_seed(time)
    states = 0.1 * torch.randn(2, time, 4, 7, device="cuda")
    states[:, :, 1] += 1
    wx = 0.2 * torch.randn(2, time, 28, device="cuda")
    r = 0.1 * torch.randn(4, 7, device="cuda")
    h0 = states[:, 0]
    partial = torch.randn(2, 4, time, 7, device="cuda").transpose(1, 2)
    for grad in (None, partial):
        steps = 3 if grad is None else 1
        args = dict(eps=1e-6, sigmoid=True, partial=grad, steps=steps)
        ref = register_solve(states, wx, r, h0, **args)
        got = register_solve(states, wx, r, h0, parallel=True, **args)
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=2e-5)
