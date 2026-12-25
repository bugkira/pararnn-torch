"""Packed cell VJP for ``recurrence='sigmoid'`` matches Autograd of ``step``.

The reverse scan already applied ``J^T``. This checks the local map: logsigmoid
factor ``sigmoid(-z_f)``, the ``n==0`` stabilizer branch, and ``clamp_min(1)``
with unit slope on the tie. ``h_prev`` stays detached.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layout import SLSTM_NORMALIZER, SLSTM_STABILIZER
from pararnn.solvers.vjp import cell_vjp, uses_packed_vjp


def _state(batch: int, time: int, d_h: int, device: torch.device) -> torch.Tensor:
    h = torch.randn(batch, time, 4, d_h, device=device)
    h[..., SLSTM_NORMALIZER, :] = h[..., SLSTM_NORMALIZER, :].abs() + 0.2
    # n == 0: stabilizer gradient goes to z_i, m_new = z_i.
    h[:, 0, SLSTM_NORMALIZER, :] = 0
    # n small enough that f*n+i can sit under the floor of 1.
    h[:, 1, SLSTM_NORMALIZER, :] = 0.05
    return h


def _tie_state(batch: int, time: int, d_h: int, device: torch.device) -> torch.Tensor:
    """``R = 0``, ``W_x = 0`` makes ``z_* = 0``, so ``m = -logsigmoid(0)`` ties ``left`` and ``z_i``."""
    h = torch.zeros(batch, time, 4, d_h, device=device)
    h[..., SLSTM_STABILIZER, :] = -F.logsigmoid(torch.zeros((), device=device))
    h[..., SLSTM_NORMALIZER, :] = 1
    h[:, 0, SLSTM_NORMALIZER, :] = 0
    return h


def _assert_matches(cell: ParaSLSTM, h: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, *, atol: float) -> None:
    assert uses_packed_vjp(cell)
    params = [p for p in cell.parameters() if p.requires_grad]
    x_in = x.detach().requires_grad_(True)
    pred = cell.step(h.detach(), x_in)
    want = torch.autograd.grad(pred, (x_in, *params), mu)
    got_x, got_params = cell_vjp(cell, h.detach(), x.detach(), mu, packed=True)
    torch.testing.assert_close(got_x, want[0], atol=atol, rtol=atol)
    live = [(n, g) for (n, p), g in zip(cell.named_parameters(), got_params, strict=True) if p.requires_grad]
    assert len(live) == len(want) - 1
    for (name, g_got), g_want in zip(live, want[1:], strict=True):
        assert g_got is not None, name
        torch.testing.assert_close(g_got, g_want, atol=atol, rtol=atol)


def _cell(
    mix: str,
    recurrence: str,
    device: torch.device,
    *,
    max_recurrent_norm: float | None = None,
) -> ParaSLSTM:
    kwargs = {"d_block": 4} if mix == "block" else {}
    cell = ParaSLSTM(
        8,
        8,
        mix=mix,
        recurrence=recurrence,
        max_recurrent_norm=max_recurrent_norm,
        forget_bias_init=0.0,
        **kwargs,
    )
    return cell.to(device)


@pytest.mark.parametrize("mix", ["diag", "block"])
@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
def test_packed_vjp_matches_autograd_cpu(mix: str, recurrence: str):
    torch.manual_seed(0)
    cell = _cell(mix, recurrence, torch.device("cpu"))
    h = _state(2, 5, 8, torch.device("cpu"))
    x = torch.randn(2, 5, 8)
    mu = torch.randn(2, 5, 4, 8)
    _assert_matches(cell, h, x, mu, atol=1e-5)


@pytest.mark.parametrize("mix", ["diag", "block"])
def test_sigmoid_clip_matches_autograd_cpu(mix: str):
    torch.manual_seed(2)
    cell = _cell(mix, "flashrnn", torch.device("cpu"), max_recurrent_norm=0.5)
    h = _state(2, 4, 8, torch.device("cpu"))
    x = torch.randn(2, 4, 8)
    mu = torch.randn(2, 4, 4, 8)
    _assert_matches(cell, h, x, mu, atol=1e-5)


def test_sigmoid_tie_and_floor_cpu():
    torch.manual_seed(1)
    device = torch.device("cpu")
    cell = _cell("diag", "flashrnn", device)
    with torch.no_grad():
        cell.R.zero_()
        cell.W_x.weight.zero_()
        cell.W_x.bias.zero_()
    h = _tie_state(2, 3, 8, device)
    x = torch.randn(2, 3, 8)
    mu = torch.randn(2, 3, 4, 8)
    _assert_matches(cell, h, x, mu, atol=1e-5)

    cell_b = _cell("block", "flashrnn", device)
    with torch.no_grad():
        cell_b.R_block.zero_()
        cell_b.W_x.weight.zero_()
        cell_b.W_x.bias.zero_()
    _assert_matches(cell_b, h, x, mu, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
def test_eq26_window_matches_eager_cuda(recurrence: str):
    """One-launch window (J remat + reverse + VJP) matches the eager reverse."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    cell = _cell("diag", recurrence, device)
    batch, time, d_h = 2, 32, 8
    states = torch.randn(batch, time, 4, d_h, device=device)
    states[..., SLSTM_NORMALIZER, :] = states[..., SLSTM_NORMALIZER, :].abs() + 0.3
    states[:, 0, SLSTM_NORMALIZER, :] = 0.05
    h0 = torch.randn(batch, 4, d_h, device=device)
    h0[:, SLSTM_NORMALIZER, :] = 0
    x = torch.randn(batch, time, d_h, device=device)
    partial = torch.randn_like(states)
    from pararnn.solvers.newton import _eq26_vjp

    eager = _eq26_vjp(cell, states, x, partial, backend="eager", h0=h0)
    fused = _eq26_vjp(cell, states, x, partial, backend="triton", h0=h0)
    torch.testing.assert_close(fused[0], eager[0], atol=1e-4, rtol=1e-4)
    for g_fused, g_eager in zip(fused[1], eager[1], strict=True):
        assert (g_fused is None) == (g_eager is None)
        if g_fused is not None:
            torch.testing.assert_close(g_fused, g_eager, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fused[2], eager[2], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fused[3], eager[3], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
def test_eq26_block4_matches_eager_cuda(recurrence: str):
    """Block ``d_head=4`` reverse reads ``S*`` and ``h0``; grads match eager."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    cell = _cell("block", recurrence, device)
    batch, time, d_h = 2, 64, 8
    states = torch.randn(batch, time, 4, d_h, device=device)
    states[..., SLSTM_NORMALIZER, :] = states[..., SLSTM_NORMALIZER, :].abs() + 0.3
    h0 = torch.randn(batch, 4, d_h, device=device)
    h0[:, SLSTM_NORMALIZER, :] = 0.2
    x = torch.randn(batch, time, d_h, device=device)
    partial = torch.randn_like(states)
    from pararnn.solvers.newton import _eq26_vjp

    eager = _eq26_vjp(cell, states, x, partial, backend="eager", h0=h0)
    seed = partial.clone()
    fused = _eq26_vjp(cell, states, x, seed, backend="triton", h0=h0)
    torch.testing.assert_close(fused[0], eager[0], atol=2e-3, rtol=2e-3)
    for g_fused, g_eager in zip(fused[1], eager[1], strict=True):
        assert (g_fused is None) == (g_eager is None)
        if g_fused is not None:
            torch.testing.assert_close(g_fused, g_eager, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(fused[2], eager[2], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(fused[3], eager[3], atol=2e-3, rtol=2e-3)
    assert fused[3].data_ptr() == seed.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mix", ["diag", "block"])
@pytest.mark.parametrize("recurrence", ["exp", "sigmoid"])
def test_packed_vjp_matches_autograd_cuda(mix: str, recurrence: str):
    torch.manual_seed(0)
    device = torch.device("cuda")
    cell = _cell(mix, recurrence, device)
    h = _state(2, 5, 8, device)
    x = torch.randn(2, 5, 8, device=device)
    mu = torch.randn(2, 5, 4, 8, device=device)
    _assert_matches(cell, h, x, mu, atol=2e-3)
