"""Regression: ``coords='log'`` + fused/auto for ``T in FUSED_WINDOW_LENS``.

``_slstm_fused_windows`` is native-only; log coords for ``T in {32,64,128}``
must use the log-aware ``_cell_launch`` path (same as ``T >= 256``) instead of
being fed into the native window walk (which blew up to ``4*exp(80)=2.2e35``).
"""

from __future__ import annotations

import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.solvers import (
    NewtonConfig,
    NewtonStats,
    newton_apply,
    sequential_apply,
)

BACKENDS = ["eager", "triton", "fused", "auto"]
TS = [32, 64, 128, 256]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("T", TS)
def test_log_coords_all_backends_match_eager(T):
    """All backends agree with the eager log solve on physical slots."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    cell = ParaSLSTM(d_in=16, d_h=16, mix="diag", max_recurrent_norm=0.5).to(device).float()
    gen = torch.Generator(device=device)
    gen.manual_seed(3)
    with torch.no_grad():
        cell.R.data.copy_(torch.rand(4, 16, device=device, generator=gen) * 0.2 - 0.1)
        x = torch.randn(1, T, 16, device=device)
        ref = newton_apply(
            cell, x, NewtonConfig(coords="log", scan_backend="eager"), stats=NewtonStats()
        )
        assert torch.isfinite(ref).all()

        for backend in BACKENDS:
            stats = NewtonStats()
            got = newton_apply(
                cell, x, NewtonConfig(coords="log", scan_backend=backend), stats=stats
            )
            assert torch.isfinite(got).all(), f"{backend} produced non-finite output"
            # atol=1e-3 absorbs fp32 scan drift (fused vs eager ~1e-4 at T=256);
            # the pre-fix bug produced ~2.2e35, so this is a strong guard.
            torch.testing.assert_close(
                got, ref, atol=1e-3, rtol=1e-3, msg=f"T={T} backend={backend}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("T", [32, 128])
def test_log_coords_matches_sequential_oracle(T):
    """Eager log solve matches the sequential oracle on (c, n, h)."""
    torch.manual_seed(11)
    device = torch.device("cuda")
    cell = ParaSLSTM(d_in=16, d_h=16, mix="diag", max_recurrent_norm=0.5).to(device).float()
    gen = torch.Generator(device=device)
    gen.manual_seed(5)
    with torch.no_grad():
        cell.R.data.copy_(torch.rand(4, 16, device=device, generator=gen) * 0.2 - 0.1)
        x = torch.randn(1, T, 16, device=device)
        oracle = sequential_apply(cell, x)
        got = newton_apply(
            cell, x, NewtonConfig(coords="log", scan_backend="fused"), stats=NewtonStats()
        )
        slots = [0, 1, 3]  # (c, n, h)
        diff = (got[..., slots, :] - oracle[..., slots, :]).abs().max().item()
        assert diff < 1e-3, f"T={T}: max|S-S_seq|={diff:.3e}"
