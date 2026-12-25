"""Head tiles pack every ``d_head`` block that fits in ``BLOCK_D``."""

from __future__ import annotations

import pytest
import torch

from pararnn.cells.para_slstm import ParaSLSTM, spectral_rescale
from pararnn.solvers.newton import NewtonConfig, newton_apply
from pararnn.solvers.sequential import sequential_apply

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="head group kernel is CUDA")


def _cfg(backend: str) -> NewtonConfig:
    return NewtonConfig(
        max_iters=3,
        omega=1.0,
        picard_iters=1,
        residual_atol=None,
        residual_fail=None,
        scan_backend=backend,
    )


@pytest.mark.parametrize("n_heads", [6, 8])
def test_grouped_head_matches_sequential(n_heads: int) -> None:
    torch.manual_seed(0)
    d_head = 4
    d_h = n_heads * d_head
    cell = ParaSLSTM(
        d_in=d_h, d_h=d_h, mix="head", n_heads=n_heads, max_recurrent_norm=0.5
    ).cuda()
    x = torch.randn(2, 8, d_h, device="cuda")
    with torch.no_grad():
        seq = sequential_apply(cell, x)
        got = newton_apply(cell, x, _cfg("fused"))
    assert torch.allclose(got, seq, atol=2e-4, rtol=2e-4)


def test_grouped_head_backward_matches_eager() -> None:
    torch.manual_seed(1)
    cell = ParaSLSTM(d_in=24, d_h=24, mix="head", n_heads=6, max_recurrent_norm=0.5).cuda()
    x = torch.randn(2, 6, 24, device="cuda")

    def _grads(backend: str) -> list[torch.Tensor]:
        cell.zero_grad(set_to_none=True)
        y = newton_apply(cell, x, _cfg(backend))
        y.square().sum().backward()
        return [p.grad.detach().clone() for p in cell.parameters() if p.grad is not None]

    eager = _grads("eager")
    fused = _grads("fused")
    assert len(eager) == len(fused)
    for a, b in zip(eager, fused, strict=True):
        assert torch.allclose(a, b, atol=2e-4, rtol=2e-4)


def test_head_reverse_matches_eager_scan() -> None:
    torch.manual_seed(2)
    cell = ParaSLSTM(d_in=24, d_h=24, mix="head", n_heads=6, max_recurrent_norm=0.5).cuda()
    x = torch.randn(2, 17, 24, device="cuda")
    from pararnn.kernels.scan_slstm_head import reverse_slstm_head
    from pararnn.layout import prepend_state
    from pararnn.solvers.newton.dispatch import _reverse_scan, _t0_state_vjp

    with torch.no_grad():
        states = newton_apply(cell, x, _cfg("fused"))
        h_prev = prepend_state(states, None)
        partial = torch.randn_like(states)
        wx = cell.W_x(x)
        _pred, jac = cell.step_with_jacobian(h_prev, x, wx=wx)
        mu_ref = _reverse_scan(jac, partial, backend="eager", structure="head")
        h0_ref = _t0_state_vjp(jac, mu_ref)
        mu, h0 = reverse_slstm_head(h_prev, wx, cell.clipped_r_head(), partial, float(cell.eps))
    assert torch.allclose(mu, mu_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(h0, h0_ref, atol=1e-4, rtol=1e-4)


def test_head_block_spectral_norm_cap() -> None:
    cell = ParaSLSTM(d_in=16, d_h=16, mix="head", n_heads=4, max_recurrent_norm=0.5).cuda()
    with torch.no_grad():
        cell.R_head.copy_(torch.full_like(cell.R_head, 0.5))
    clipped = cell.clipped_r_head()
    sigma = torch.linalg.matrix_norm(clipped, ord=2)
    assert torch.allclose(sigma, torch.full_like(sigma, 0.5), atol=1e-5)
    raw = cell.R_head.detach().clone().requires_grad_(True)
    loss = spectral_rescale(raw, 0.5).square().sum()
    loss.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
