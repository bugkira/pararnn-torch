"""Head-sLSTM line search accepts a step only when max|F| does not rise."""

from __future__ import annotations

import torch

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.solvers.newton import NewtonConfig, newton_apply
from pararnn.solvers.sequential import sequential_apply


def test_head_backtrack_matches_sequential_on_cpu() -> None:
    torch.manual_seed(0)
    cell = ParaSLSTM(d_in=8, d_h=8, mix="head", n_heads=2, max_recurrent_norm=None).eval()
    x = torch.randn(2, 6, 8)
    seq = sequential_apply(cell, x)
    cfg = NewtonConfig(
        max_iters=4,
        omega=1.0,
        picard_iters=2,
        residual_atol=None,
        residual_fail=None,
        newton_backtrack=True,
        scan_backend="eager",
    )
    got = newton_apply(cell, x, cfg)
    assert torch.isfinite(got).all()
    # Line search must not land farther from the sequential unroll than a
    # single undamped fused/eager step at the same K (CPU uses the factor scan).
    plain = newton_apply(
        cell,
        x,
        NewtonConfig(
            max_iters=4,
            omega=1.0,
            picard_iters=2,
            residual_atol=None,
            residual_fail=None,
            newton_backtrack=False,
            scan_backend="eager",
        ),
    )
    err_bt = (got - seq).abs().max()
    err_plain = (plain - seq).abs().max()
    assert err_bt <= err_plain + 1e-5
