"""Multi-GPU fused_context_parallel_monoid residual gate (concurrent monoid Picard).

Run::

    torchrun --nproc_per_node=2 -m pytest \\
        tests/numerics/test_fused_context_parallel_monoid_cp.py -q
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from pararnn import ParaSLSTM
from pararnn.solvers.newton import NewtonConfig, NewtonStats, newton_apply
from pararnn.solvers.newton.picard import _resolve_picard, slstm_auto_picard
from pararnn.solvers.seq_parallel import time_shard_bounds

_NEEDS_TORCHRUN = "RANK" not in os.environ
_NEEDS_CUDA = not torch.cuda.is_available()


@pytest.fixture(scope="module")
def _dist_pg():
    if _NEEDS_TORCHRUN:
        pytest.skip("needs torchrun: --nproc_per_node≥2")
    if _NEEDS_CUDA:
        pytest.skip("needs CUDA")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    yield


def _shard_time(x: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    start, end = time_shard_bounds(x.shape[1], rank, world)
    return x[:, start:end].contiguous()


@pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node≥2")
@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("T", [2048, 8192, 16384])
def test_monoid_cp_concurrent_picard_residual(T: int, _dist_pg):
    """Concurrent Stage-3 monoid Picard + Newton stays in basin (residual ≤ 1e-4)."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world >= 2, "run with at least 2 ranks"
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', rank))}")
    d_h = 64 if T <= 8192 else 128
    batch = 2
    torch.manual_seed(T)
    cell = ParaSLSTM(d_h, d_h, mix="diag", max_recurrent_norm=0.5).to(device).float()
    for p in cell.parameters():
        dist.broadcast(p.data, 0)
    g = torch.Generator(device="cpu").manual_seed(T)
    x_full = torch.randn(batch, T, d_h, generator=g, dtype=torch.float32)
    x = _shard_time(x_full.to(device), rank, world)
    cfg = NewtonConfig(
        scan_backend="fused_context_parallel_monoid",
        max_iters=3,
        picard_iters=None,
        picard_adapt=False,
        residual_atol=None,
        residual_fail=None,
    )
    resolved = _resolve_picard(cell, x, cfg)
    expect_p = slstm_auto_picard(T)
    assert int(resolved.picard_iters or 0) == expect_p
    stats = NewtonStats()
    with torch.no_grad():
        y = newton_apply(cell, x, resolved, stats=stats)
    assert torch.isfinite(y).all()
    res = float(stats.max_residual)
    assert res <= 1e-4, f"rank={rank} T={T} p={world} residual={res:.3e} > 1e-4"


@pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node≥2")
@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
def test_sigmoid_monoid_cp_residual(_dist_pg):
    """Diag flashrnn monoid CP: App. A guess, K=6, residual ≤ 1e-4 on the shard."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world >= 2, "run with at least 2 ranks"
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', rank))}")
    d_h, T, batch = 32, 512, 2
    torch.manual_seed(9)
    cell = ParaSLSTM(
        d_h, d_h, mix="diag", recurrence="sigmoid", max_recurrent_norm=0.5
    ).to(device).float()
    for p in cell.parameters():
        dist.broadcast(p.data, 0)
    g = torch.Generator(device="cpu").manual_seed(9)
    x_full = torch.randn(batch, T, d_h, generator=g, dtype=torch.float32)
    x = _shard_time(x_full.to(device), rank, world)
    cfg = NewtonConfig(
        scan_backend="fused_context_parallel_monoid",
        max_iters=6,
        picard_iters=0,
        picard_adapt=False,
        residual_atol=None,
        residual_fail=None,
    )
    stats = NewtonStats()
    with torch.no_grad():
        y = newton_apply(cell, x, cfg, stats=stats)
    assert torch.isfinite(y).all()
    res = float(stats.max_residual)
    assert res <= 1e-4, f"rank={rank} residual={res:.3e}"


@pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node≥2")
@pytest.mark.skipif(_NEEDS_CUDA, reason="needs CUDA")
def test_picard_sharded_resolve_global_envelope(_dist_pg):
    """world>1 resolve uses global-T log envelope (concurrent Stage-3)."""
    rank = dist.get_rank()
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', rank))}")
    d_h, T_local = 32, 512
    batch = 2
    world = dist.get_world_size()
    cell = ParaSLSTM(d_h, d_h, mix="diag").to(device).float()
    x = torch.randn(batch, T_local, d_h, device=device)
    cfg = NewtonConfig(
        scan_backend="fused_context_parallel_monoid",
        picard_iters=None,
    )
    resolved = _resolve_picard(cell, x, cfg)
    global_t = T_local * world
    assert int(resolved.picard_iters or 0) == slstm_auto_picard(global_t)
