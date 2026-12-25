"""Diag flashrnn fused Newton vs the sequential Triton walk.

Uncapped gates. Cold start from the parallel guess, one seed, τ=1e-4:
T=64 needs K=10, T=128 needs K=14, T=512 needs K=16.
T=4096 and T=16384 start from Picard P=5, then take K=4 fused steps.
"""

from __future__ import annotations

import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.solvers.newton import NewtonConfig, NewtonStats, newton_apply
from pararnn.solvers.sequential import sequential_apply

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused flashrnn Newton needs CUDA"
)

_ATOL = 1e-4


def _fused(
    cell: ParaSLSTM,
    x: torch.Tensor,
    *,
    max_iters: int,
    picard_iters: int,
) -> tuple[torch.Tensor, int]:
    stats = NewtonStats()
    par = newton_apply(
        cell,
        x,
        NewtonConfig(
            max_iters=max_iters,
            scan_backend="fused",
            picard_iters=picard_iters,
            picard_adapt=False,
            residual_atol=None,
            residual_fail=None,
        ),
        stats=stats,
    )
    return par, int(stats.iters)


@pytest.mark.parametrize(
    ("time", "d_h", "max_iters", "picard_iters"),
    [
        (64, 32, 10, 0),
        (128, 32, 14, 0),
        (512, 64, 16, 0),
        (4096, 64, 4, 5),
        (16384, 32, 4, 5),
    ],
)
def test_sigmoid_fused_matches_sequential(
    time: int, d_h: int, max_iters: int, picard_iters: int
):
    torch.manual_seed(time + d_h)
    cell = ParaSLSTM(d_h, d_h, mix="diag", recurrence="sigmoid").cuda().float().eval()
    assert torch.count_nonzero(cell.clipped_r()) > 0
    x = torch.randn(2, time, d_h, device="cuda")
    with torch.no_grad():
        seq = sequential_apply(cell, x)
        par, k = _fused(cell, x, max_iters=max_iters, picard_iters=picard_iters)
    err = (par - seq).abs().max().item()
    assert k == max_iters, f"T={time} ran K={k}"
    assert err <= _ATOL


def test_sigmoid_fused_host_picard_matches_sequential():
    """Frozen-gate Picard writes the fused guess (in-kernel Picard is exp-only)."""
    torch.manual_seed(7)
    cell = ParaSLSTM(32, 32, mix="diag", recurrence="sigmoid").cuda().float().eval()
    x = torch.randn(2, 64, 32, device="cuda")
    stats = NewtonStats()
    with torch.no_grad():
        seq = sequential_apply(cell, x)
        par = newton_apply(
            cell,
            x,
            NewtonConfig(
                max_iters=4,
                scan_backend="fused",
                picard_iters=5,
                picard_adapt=False,
                residual_atol=None,
                residual_fail=None,
            ),
            stats=stats,
        )
    assert stats.picard_iters == 5
    assert (par - seq).abs().max().item() <= _ATOL


def test_sigmoid_monoid_world1_matches_fused():
    torch.manual_seed(1)
    cell = ParaSLSTM(32, 32, mix="diag", recurrence="sigmoid").cuda().float().eval()
    x = torch.randn(2, 256, 32, device="cuda")
    common = {
        "max_iters": 16,
        "picard_iters": 0,
        "picard_adapt": False,
        "residual_atol": None,
        "residual_fail": None,
    }
    with torch.no_grad():
        fused = newton_apply(cell, x, NewtonConfig(scan_backend="fused", **common))
        monoid = newton_apply(
            cell,
            x,
            NewtonConfig(scan_backend="fused_context_parallel_monoid", **common),
        )
        seq = sequential_apply(cell, x)
    assert (fused - seq).abs().max().item() <= _ATOL
    assert (monoid - seq).abs().max().item() <= _ATOL
