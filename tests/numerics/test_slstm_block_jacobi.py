"""Numerical checks of both sLSTM block Jacobi solves."""

import math

import pytest
import torch
import triton
import triton.language as tl

from pararnn import ParaSLSTM
from pararnn.kernels.slstm_block_jacobi import _group_outside, _jacobi_kernel, _outside
from pararnn.kernels.slstm_register import register_solve
from pararnn.solvers.slstm_picard import slstm_picard_init

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _diagnose(s, wx, r, h0, partial, blocks, sigmoid, scaled, guard=False, counts=None, variant=0):
    b, t, _, d = s.shape
    raw, out = torch.empty_like(s), torch.empty_like(s)
    gr = torch.empty_like(s[:, 0])
    gh = torch.empty_like(gr)
    grid = (triton.cdiv(d, 32 // blocks), b)
    code = _jacobi_kernel[grid](
        s,
        wx,
        r,
        h0,
        partial,
        out,
        gr,
        gh,
        t,
        1e-6,
        1.0,
        d,
        sigmoid,
        blocks,
        Raw=raw,
        SCALED=scaled,
        GUARD=guard,
        Counts=counts,
        GUARD_VARIANT=variant,
        num_warps=1,
        num_stages=1,
    )
    print("diagnostic registers/spills", code.n_regs, code.n_spills)
    return raw.double()


def _linearize(cell, s, h0, wx):
    prev = torch.cat([h0[:, None], s[:, :-1]], dim=1).requires_grad_()
    pred = cell.step(prev, None, wx=wx)
    rows = [
        torch.autograd.grad(row.sum(), prev, retain_graph=True)[0]
        for row in pred.unbind(2)
    ]
    return pred, torch.stack(rows, dim=2)


def _relative(residual, rhs):
    return (residual.norm() / rhs.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize(
    "blocks, time, recurrence",
    [
        (2, 1, "sigmoid"),
        (2, 65, "sigmoid"),
        (4, 67, "sigmoid"),
        (8, 33, "sigmoid"),
        (2, 65, "exp"),
    ],
)
@pytest.mark.parametrize("scaled", [True, False], ids=["scaled", "plain"])
def test_linear_residual_and_vjp(blocks, time, recurrence, scaled):
    _check_linear_residual_and_vjp(blocks, time, recurrence, scaled, False)


@pytest.mark.parametrize("time", [1, 67, 128, 513])
def test_guard_linear_residual_and_vjp(time):
    _check_linear_residual_and_vjp(4, time, "sigmoid", True, True)


def _check_linear_residual_and_vjp(blocks, time, recurrence, scaled, guard):
    torch.manual_seed(0)
    b, d = 2, 19
    cell = ParaSLSTM(d, d, mix="diag", recurrence=recurrence).cuda()
    wx = cell.W_x(torch.randn(b, time, d, device="cuda")).detach()
    r = cell.clipped_r().detach()
    h0 = torch.randn(b, 4, d, device="cuda") * 0.05
    h0[:, 1] = 1
    initial = slstm_picard_init(cell, wx, n_picard=3).detach()
    cell.double()
    reference = initial.double()
    wx64 = wx.double().requires_grad_()
    args = dict(
        sigmoid=recurrence == "sigmoid", eps=1e-6, parallel=True, jacobi_blocks=blocks,
        jacobi_scaled=scaled, jacobi_guard=guard,
    )
    s = initial
    for iteration in range(3):
        raw = _diagnose(s, wx, r, h0, None, blocks, args["sigmoid"], scaled, guard)
        pred, jac = _linearize(cell, s.double(), h0.double(), wx64)
        rhs = pred.detach() - s.double()
        residual = raw - rhs
        residual[:, 1:] -= (jac[:, 1:] * raw[:, :-1, None]).sum(3)
        print(
            "forward residual",
            iteration,
            residual.abs().max().item(),
            _relative(residual, rhs),
        )
        assert residual.abs().max() < 2e-5
        pred, jac = _linearize(cell, reference, h0.double(), wx64)
        correction = pred.detach() - reference
        for t in range(1, time):
            correction[:, t] += (jac[:, t] * correction[:, t - 1, None]).sum(2)
        reference += correction
        s = register_solve(s, wx, r, h0, **args)
    torch.testing.assert_close(s, register_solve(initial, wx, r, h0, steps=3, **args))
    print("state max_abs", (s - reference).abs().amax().item())
    torch.testing.assert_close(s.double(), reference, atol=2e-5, rtol=2e-5)

    # Hold the trajectory fixed to isolate the adjoint from forward roundoff.
    partial = torch.randn_like(s)
    pred, jac = _linearize(cell, s.double(), h0.double(), wx64)
    raw = _diagnose(s, wx, r, h0, partial, blocks, args["sigmoid"], scaled, guard)
    residual = raw - partial.double()
    residual[:, :-1] -= (jac[:, 1:] * raw[:, 1:, :, None]).sum(2)
    print("reverse residual", residual.abs().max().item(), _relative(residual, partial))
    assert residual.abs().max() < 2e-5
    assert _relative(residual, partial) < 2e-6

    mu = partial.double()
    for t in range(time - 1, 0, -1):
        mu[:, t - 1] += (jac[:, t] * mu[:, t, :, None]).sum(1)
    g, gr = torch.autograd.grad(pred, (wx64, cell.R), mu)
    gh = (jac[:, 0] * mu[:, 0, :, None]).sum(1)
    got = register_solve(s, wx, r, h0, partial=partial, **args)
    for name, actual, ref in zip(("gates", "R", "h0"), got, (g, gr, gh), strict=True):
        print(
            name,
            "max_abs",
            (actual - ref).abs().max().item(),
            "rel_l2",
            _relative(actual - ref, ref),
        )
        torch.testing.assert_close(actual.double(), ref, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("blocks", [2, 4, 8])
@pytest.mark.parametrize("halvings", [0, 120, 256])
@pytest.mark.parametrize("scaled", [True, False], ids=["scaled", "plain"])
def test_dynamic_range(reverse, blocks, halvings, scaled):
    _check_dynamic_range(reverse, blocks, halvings, scaled, False)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("halvings", [0, 120, 256])
@pytest.mark.parametrize("variant", [0, 3, 6, 7])
def test_guard_dynamic_range(reverse, halvings, variant):
    _check_dynamic_range(reverse, 4, halvings, True, True, variant)


@pytest.mark.parametrize("reverse,variant", [(False, 59), (False, 27), (True, 27)])
@pytest.mark.parametrize("halvings", [0, 120, 256])
def test_guard_candidate_dynamic_range(reverse, variant, halvings):
    _check_dynamic_range(reverse, 4, halvings, True, True, variant)


@pytest.mark.parametrize("variant", [0, 3, 6, 7, pytest.param(27, id="candidate")])
def test_guard_large_adjoint_recovers_fast_path(variant):
    s = torch.zeros(1, 120, 4, 8, device="cuda")
    wx = torch.zeros(1, 120, 4, 8, device="cuda")
    wx[:, :, 1] = -120
    wx[:, :, 3] = -math.log(3)
    r = torch.zeros(4, 8, device="cuda")
    r[2] = 2
    partial = torch.zeros_like(s)
    partial[:, -1, 3] = 2.0**115
    counts = torch.zeros(3, device="cuda", dtype=torch.int32)
    raw = _diagnose(s, wx.flatten(2), r, None, partial, 4, True, True, True, counts, variant)
    slow, replay, fast = counts.tolist()
    assert slow > 0 and fast > 0 and slow + replay + fast == 15
    # Raw stores the right boundary of each adjoint step.
    torch.testing.assert_close(raw[0, 0, 3], torch.full_like(raw[0, 0, 3], 2.0**-4), rtol=5e-5, atol=0)


def _check_dynamic_range(reverse, blocks, halvings, scaled, guard, variant=0):
    # A zero trajectory and saturated forget gate isolate J_hh = r_z * sigmoid(o).
    decay = halvings > 0
    count = 2 * halvings if decay else 64
    t = count if reverse else count + 1
    s = torch.zeros(1, t, 4, 1, device="cuda")
    wx = torch.zeros(1, t, 4, device="cuda")
    r = torch.zeros(4, 1, device="cuda")
    r[2] = 2 if decay else 4
    wx[:, :, 1] = -120
    wx[:, :, 3] = 100
    if decay:
        wx[:, 1 : halvings + 1, 3] = -math.log(3)
    start = 1.0 if decay else 2.0**-100
    partial = None
    if reverse:
        if decay:
            wx[:, :halvings, 3] = -math.log(3)
            wx[:, halvings:, 3] = 100
            wx = wx.flip(1)
        partial = torch.zeros_like(s)
        partial[:, -1, 3] = start
    else:
        wx[:, 0, 2] = start
        start = math.tanh(start)
    args = dict(eps=1e-6, sigmoid=True, partial=partial)
    got = register_solve(
        s, wx, r, None, parallel=True, jacobi_blocks=blocks,
        jacobi_scaled=scaled, jacobi_guard=guard, guard_variant=variant, **args,
    )
    ref = register_solve(s, wx, r, None, parallel=False, **args)
    counts = torch.zeros(3, device="cuda", dtype=torch.int32) if guard else None
    raw = _diagnose(s, wx, r, None, partial, blocks, True, scaled, guard, counts, variant)[0, :, 3, 0]
    if variant:
        control_counts = torch.zeros_like(counts)
        control = _diagnose(s, wx, r, None, partial, blocks, True, scaled, guard, control_counts)
        torch.testing.assert_close(counts, control_counts, rtol=0, atol=0)
        torch.testing.assert_close(raw, control[0, :, 3, 0], rtol=0, atol=0)
    if guard:
        slow, replay, fast = counts.tolist()
        print("guard slow/replay/fast", slow, replay, fast)
        assert slow + replay + fast == triton.cdiv(t, 8)
        assert slow and fast
        if decay:
            assert replay
        baseline = register_solve(s, wx, r, None, parallel=True, jacobi_blocks=4, jacobi_scaled=True, **args)
        torch.testing.assert_close(got, baseline, rtol=0, atol=0)
    if reverse:
        x = torch.cat([raw.flip(0), got[2][0, 3].double()])
        reference = ref[2][0, 3, 0].item()
    else:
        x = raw
        torch.testing.assert_close(x, got[0, :, 3, 0].double(), atol=0, rtol=0)
        reference = ref[0, -1, 3, 0].item()
    gain = torch.full((count,), 4.0, device="cuda", dtype=torch.float64)
    if decay:
        gain[:halvings], gain[halvings:] = 0.5, 2.0
    expected = start if decay else 2.0**28
    residual = max(abs(x[0].item() - start), (x[1:] - gain * x[:-1]).abs().max().item())
    print(
        "blocks",
        blocks,
        "halvings",
        halvings,
        "reverse",
        reverse,
        "actual",
        x[-1].item(),
        "expected",
        expected,
        "register",
        reference,
        "scalar_residual_max",
        residual,
    )
    assert reference == pytest.approx(expected, rel=5e-5, abs=0)
    if halvings == 256 and not scaled:
        # Document the loss of an intermediate below the FP32 range.
        assert x[-1].item() == 0.0
    else:
        assert x[-1].item() == pytest.approx(expected, rel=5e-5)
        assert residual < 1e-6


@pytest.mark.parametrize("time", [1, 7, 8, 9, 67, 128, 512, 1024])
@pytest.mark.parametrize("nonzero", [True, False])
@pytest.mark.parametrize("variant,reverse", [
    (0, 0), (3, 3), (6, 6), (7, 7), pytest.param(59, 27, id="candidate"),
])
def test_fused_g4_newton(time, nonzero, variant, reverse):
    torch.manual_seed(0)
    b, d = 2, 19
    cell = ParaSLSTM(d, d, mix="diag", recurrence="sigmoid").cuda()
    wx = cell.W_x(torch.randn(b, time, d, device="cuda")).detach()
    r = cell.clipped_r().detach()
    h0 = torch.randn(b, 4, d, device="cuda") * 0.05 if nonzero else None
    if nonzero:
        h0[:, 1] = 1
    s = slstm_picard_init(cell, wx, n_picard=3).detach()
    args = dict(eps=1e-6, sigmoid=True, parallel=True, jacobi_blocks=4,
                jacobi_scaled=True, jacobi_guard=True)
    ref = register_solve(s, wx, r, h0, steps=3, **args)
    got = register_solve(s, wx, r, h0, steps=3, fused_newton=True, guard_variant=variant, **args)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    grad = torch.randn_like(got)
    torch.testing.assert_close(
        register_solve(got, wx, r, h0, partial=grad, guard_variant=reverse, **args),
        register_solve(ref, wx, r, h0, partial=grad, **args),
        rtol=0, atol=0,
    )


@pytest.mark.parametrize("variant", [0, 3, 6, 7, pytest.param(59, id="candidate")])
def test_fused_g4_newton_scaled_recovery(variant):
    # First stage halves the signal 256 times, then doubles it 255 times.
    s = torch.zeros(1, 512, 4, 8, device="cuda")
    wx = torch.zeros_like(s)
    wx[:, :, 1] = -120
    wx[:, :, 3] = 100
    wx[:, 1:257, 3] = -math.log(3)
    wx[:, 0, 2] = 1
    r = torch.zeros(4, 8, device="cuda")
    r[2] = 2
    args = dict(eps=1e-6, sigmoid=True, parallel=True, jacobi_blocks=4,
                jacobi_scaled=True, jacobi_guard=True, steps=3)
    ref = register_solve(s, wx.flatten(2), r, None, **args)
    got = register_solve(s, wx.flatten(2), r, None, fused_newton=True, guard_variant=variant, **args)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


@triton.jit
def _range_flags(X, Flags, LO: tl.constexpr, HI: tl.constexpr):
    i = tl.arange(0, 32)
    x = tl.load(X + i)
    tl.store(Flags + i, _outside(x, LO, HI))
    tl.store(Flags + i + 32, _outside(x, LO, HI, True))
    zero = tl.full((32,), 0., tl.float32)
    tl.store(Flags + i + 64, _group_outside((zero, x, zero), LO, HI))


@pytest.mark.parametrize("lo,hi", [(-53, 28), (-80, 28), (-27, 8)])
def test_guard_range_edges(lo, hi):
    a, b = (127 + lo) << 23, (127 + hi) << 23
    bits = [0, 1, (1 << 23) - 1, 1 << 23, a - 1, a, a + 1, b - 1, b, b + 1,
            0x7f7fffff, 0x7f800000, 0x7fc00001, 0x7fffffff, 0x3f800000, 0x3f000000]
    x = torch.tensor(bits + [i - (1 << 31) for i in bits], device="cuda", dtype=torch.int32)
    expected = torch.tensor([i != 0 and not a <= i < b for i in bits] * 2, device="cuda")
    flags = torch.empty((3, 32), dtype=torch.bool, device="cuda")
    _range_flags[(1,)](x.view(torch.float32), flags, lo, hi, num_warps=1)
    torch.testing.assert_close(flags, expected.expand_as(flags))


@pytest.mark.parametrize("variant", [2, 3, 6, 7, pytest.param(27, id="candidate")])
def test_guard_boundary_transition(variant):
    # One hazardous lane must reject the whole warp, including the other seven channels.
    a, b = (127 - 53) << 23, (127 + 28) << 23
    bits = [0, 1, (1 << 23) - 1, 1 << 23, a - 1, a, a + 1, b - 1, b, b + 1]
    x = torch.tensor(bits, device="cuda", dtype=torch.int32).view(torch.float32)
    s = torch.zeros(len(bits), 32, 4, 8, device="cuda")
    wx = torch.zeros_like(s)
    wx[:, :, 1] = -120
    wx[:, :, 3] = 100
    r = torch.zeros(4, 8, device="cuda")
    r[2] = 1
    partial = torch.zeros_like(s)
    partial[:, -1, 3, 0] = x
    partial[:, -1, 3, 1:] = 1
    counts = torch.zeros(3, device="cuda", dtype=torch.int32)
    control_counts = torch.zeros_like(counts)
    args = (s, wx.flatten(2), r, None, partial, 4, True, True, True)
    ref = _diagnose(*args, control_counts)
    got = _diagnose(*args, counts, variant)
    torch.testing.assert_close(got, ref, atol=0, rtol=0)
    torch.testing.assert_close(counts, control_counts, atol=0, rtol=0)
    assert counts[0] > 0 and counts[2] > 0
