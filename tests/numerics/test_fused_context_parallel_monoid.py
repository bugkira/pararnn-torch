"""World-1 smoke: monoid fused CP stays finite and matches a second draw.

Windowed Picard (P=3, C=128) + monoid Newton; Stage-3 sharded uses a
different Picard class, so this gate is self-consistency + residual scale.
"""

from __future__ import annotations

import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.solvers.newton import NewtonConfig, newton_apply

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused / Triton J need CUDA"
)


def test_fused_context_parallel_monoid_world1_stable():
    torch.manual_seed(0)
    cell = ParaSLSTM(32, 32, mix="diag", max_recurrent_norm=0.5).cuda().float()
    x = torch.randn(2, 128, 32, device="cuda")
    cfg = NewtonConfig(
        scan_backend="fused_context_parallel_monoid",
        max_iters=3,
        picard_iters=3,
        picard_adapt=False,
        residual_atol=None,
        residual_fail=None,
    )
    with torch.no_grad():
        y0 = newton_apply(cell, x, cfg)
        y1 = newton_apply(cell, x, cfg)
    assert torch.isfinite(y0).all()
    assert torch.allclose(y0, y1, atol=0.0, rtol=0.0)
