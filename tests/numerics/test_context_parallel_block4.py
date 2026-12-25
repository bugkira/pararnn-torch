"""Context-parallel block4 (4x4) scan tests for ParaSLSTM(mix='diag').

Tests the new scan_block4_context_parallel implementation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn

# Add src to path
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from pararnn import NewtonConfig, ParaRNN
from pararnn.cells import ParaSLSTM
from pararnn.distributed import last_newton_residuals
from pararnn.solvers.scan import scan_block4
from pararnn.solvers.seq_parallel import scan_block4_context_parallel_full


def _check_block4_shapes(jac: torch.Tensor, residual: torch.Tensor) -> None:
    """Validate block4 tensor shapes."""
    assert jac.dim() == 5, f"jac must be 5D (B,T,4,4,D), got {jac.dim()}D"
    assert residual.dim() == 4, f"residual must be 4D (B,T,4,D), got {residual.dim()}D"
    assert jac.shape[2:4] == (4, 4), f"jac inner dims must be (4,4), got {jac.shape[2:4]}"
    assert residual.shape[2] == 4, f"residual dim 2 must be 4, got {residual.shape[2]}"
    assert jac.shape[-1] == residual.shape[-1], f"jac and residual D must match"


def _build_block4_system(
    batch: int, time: int, d_h: int, device: torch.device, dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build synthetic (jac, residual) for block4 scan.
    
    jac: (B, T, 4, 4, D) - 4x4 Jacobian blocks
    residual: (B, T, 4, D) - 4-element residuals
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    
    # Jacobian: scale < 1 for stability, add identity component
    jac = torch.randn(batch, time, 4, 4, d_h, generator=g, dtype=dtype, device="cpu") * 0.3
    # Add small identity to diagonal for stability
    for i in range(4):
        jac[:, :, i, i, :] += 0.5
    jac = jac.to(device)
    
    # Residual: random forcing
    residual = torch.randn(batch, time, 4, d_h, generator=g, dtype=dtype, device="cpu").to(device)
    
    return jac, residual


class TestBlock4ContextParallelSingleRank:
    """Tests for world=1 (no distributed)."""
    
    @pytest.mark.parametrize("T", [64, 128, 256])
    @pytest.mark.parametrize("batch", [2, 4])
    @pytest.mark.parametrize("d_h", [16, 32])
    def test_world1_matches_eager(self, T: int, batch: int, d_h: int):
        """CP path with world=1 should match eager scan_block4."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32
        
        jac, residual = _build_block4_system(batch, T, d_h, device, dtype, seed=T)
        
        # Eager reference
        ref = scan_block4(jac, residual, backend="eager")
        
        # CP path (world=1 should degenerate to eager)
        cp = scan_block4_context_parallel_full(jac, residual, group=None, backend="auto")
        
        max_abs_diff = (cp - ref).abs().amax().item()
        assert max_abs_diff < 1e-4, f"world=1 CP != eager: max_abs_diff={max_abs_diff:.6e}"
        
        print(f"T={T}, batch={batch}, d_h={d_h}: max_abs_diff={max_abs_diff:.6e} ✓")


_NEEDS_TORCHRUN = "RANK" not in os.environ


@pytest.fixture(scope="module")
def _gloo_pg():
    """Single process group for all two-rank tests.

    A module-scoped fixture avoids per-test init/destroy, which makes gloo
    flaky (``Connection refused`` / ``Gloo connectFullMesh failed``).
    """
    if _NEEDS_TORCHRUN:
        pytest.skip("needs torchrun: --nproc_per_node=2")
    dist.init_process_group(
        "gloo", rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"])
    )
    yield
    dist.destroy_process_group()


def _shard_grad_error(
    cp_fn, ref_fn, jac: torch.Tensor, partial: torch.Tensor
) -> tuple[float, float]:
    """Relative per-shard gradient error of ``cp_fn`` vs ``ref_fn``.

    The CP reverse scan shards TIME, so rank ``r`` only legitimately produces
    the gradient of its own slice ``[:, start:end]``. Comparing full-shaped
    gradients against a full reference is meaningless.
    """
    from pararnn.solvers.seq_parallel import time_shard_bounds

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    T = int(jac.shape[1])

    jac_cp = jac.detach().clone().requires_grad_(True)
    part_cp = partial.detach().clone().requires_grad_(True)
    cp_fn(jac_cp, part_cp, backend="eager").sum().backward()

    jac_ref = jac.detach().clone().requires_grad_(True)
    part_ref = partial.detach().clone().requires_grad_(True)
    ref_fn(jac_ref, part_ref, backend="eager").sum().backward()

    start, end = time_shard_bounds(T, rank, world)
    rj = jac_ref.grad[:, start:end]
    rp = part_ref.grad[:, start:end]
    rel_j = (
        (jac_cp.grad[:, start:end] - rj).abs().amax() / rj.abs().amax().clamp_min(1e-12)
    ).item()
    rel_p = (
        (part_cp.grad[:, start:end] - rp).abs().amax() / rp.abs().amax().clamp_min(1e-12)
    ).item()
    return rel_j, rel_p


def _reduce_worst(rel_j: float, rel_p: float) -> float:
    """Every rank owns a different shard; reduce so rank 0 can assert."""
    t = torch.tensor([rel_j, rel_p], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.max().item())


def _build_diag_system(batch: int, time: int, d_h: int, device, dtype, seed: int):
    """Synthetic (jac, partial) for the elementwise diag reverse scan."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    jac = torch.randn(batch, time, d_h, generator=g, dtype=dtype, device="cpu") * 0.3
    partial = torch.randn(batch, time, d_h, generator=g, dtype=dtype, device="cpu")
    return jac.to(device), partial.to(device)


class TestBlock4ContextParallelTwoRanks:
    """Two-rank CPU gloo tests. Run with:

    ``torchrun --nproc_per_node=2 -m pytest tests/numerics/test_context_parallel_block4.py -k TwoRanks``
    """

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (103, 32), (64, 16)])
    def test_forward_matches_eager(self, _gloo_pg, T: int, d_h: int):
        """CP forward == eager scan_block4, compared on rank 0."""
        rank = dist.get_rank()
        jac, residual = _build_block4_system(2, T, d_h, torch.device("cpu"), torch.float32, seed=T)
        cp = scan_block4_context_parallel_full(jac, residual, backend="auto")
        if rank == 0:
            ref = scan_block4(jac, residual, backend="eager")
            max_abs_diff = (cp - ref).abs().amax().item()
            assert max_abs_diff < 1e-4, f"world=2 CP != eager: max_abs_diff={max_abs_diff:.6e}"

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (103, 32), (64, 16)])
    def test_backward_matches_eager_block4(self, _gloo_pg, T: int, d_h: int):
        """Cross-tile carry must be differentiable: per-shard grad == eager."""
        from pararnn.solvers.scan import reverse_scan_block4
        from pararnn.solvers.seq_parallel import reverse_scan_block4_context_parallel_full

        jac, partial = _build_block4_system(2, T, d_h, torch.device("cpu"), torch.float32, seed=T)
        rel = _reduce_worst(
            *_shard_grad_error(
                reverse_scan_block4_context_parallel_full, reverse_scan_block4, jac, partial
            )
        )
        assert rel < 1e-4, f"block4 CP grad != eager: worst_rel={rel:.6e}"

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (103, 32), (64, 16)])
    def test_backward_matches_eager_diag(self, _gloo_pg, T: int, d_h: int):
        """The diag CP path shares the carry design; it must pass too."""
        from pararnn.solvers.scan import reverse_scan_diag
        from pararnn.solvers.seq_parallel import reverse_scan_diag_context_parallel_full

        jac, partial = _build_diag_system(2, T, d_h, torch.device("cpu"), torch.float32, seed=T)
        rel = _reduce_worst(
            *_shard_grad_error(
                reverse_scan_diag_context_parallel_full, reverse_scan_diag, jac, partial
            )
        )
        assert rel < 1e-4, f"diag CP grad != eager: worst_rel={rel:.6e}"

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    def test_model_forward_context_parallel_rank_symmetric(self, _gloo_pg):
        """CP model forward must be rank-symmetric when weights/input are identical.

        CRITICAL: Context parallelism is a COLLECTIVE scan: every rank must execute
        the SAME ordered sequence of collectives. The eager Newton host loop
        early-exits via residual_atol (a RANK-LOCAL host sync). If ranks finish
        Newton at different iteration counts, they perform different numbers of
        CP collectives (each _all_gather_monoid = 2 all_gathers) -> NCCL
        collective-count mismatch -> 600s watchdog HANG.

        This test asserts that with rank-identical weights (seeded BEFORE model
        construction) and rank-identical input, all ranks report the SAME
        residual and iteration count. A differing iteration count here is exactly
        what deadlocks a real multi-GPU CP run.
        """
        rank = dist.get_rank()
        world = dist.get_world_size()

        # CRITICAL: Seed BEFORE constructing the model so all ranks get identical weights
        torch.manual_seed(0)

        # Build model EXACTLY as in bench_cp_scan.py:build_model (slstm-diag case)
        cell = ParaSLSTM(32, 32, mix="diag", max_recurrent_norm=0.5)
        config = NewtonConfig(
            max_iters=3,
            scan_backend="context_parallel",
            residual_atol=1e-5,
            residual_fail=None,
        )
        model = ParaRNN(cell, config=config)
        model = model.to(device=torch.device("cpu"), dtype=torch.float32)
        model.train()

        # Build rank-identical input with a fixed generator
        gen = torch.Generator().manual_seed(17)
        x = torch.randn(2, 64, 32, generator=gen, dtype=torch.float32)

        # Run forward
        with torch.no_grad():
            _ = model(x)

        # Collect per-rank residual and iteration count
        residuals = last_newton_residuals(model)
        max_residual = float(max(residuals)) if residuals else float("nan")

        # Extract iters from last_stats
        iters = 0
        for m in model.modules():
            if isinstance(m, ParaRNN):
                for st in getattr(m, "last_stats", []):
                    iters = max(iters, st.iters)

        # Gather values across ranks
        t = torch.tensor([max_residual, float(iters)], dtype=torch.float64)
        t_min = t.clone()
        t_max = t.clone()
        dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)

        # Assert rank symmetry: all ranks must have identical residual and iters
        spread = (t_max - t_min).max().item()
        assert spread == 0, (
            f"CP model forward is NOT rank-symmetric: "
            f"residual spread={(t_max[0] - t_min[0]).item():.6e}, "
            f"iters spread={(t_max[1] - t_min[1]).item():.0f}. "
            f"Rank {rank} reports residual={max_residual:.6e}, iters={iters}. "
            f"This asymmetry causes NCCL collective-count mismatch -> DEADLOCK."
        )

        # Assert Newton actually ran (iters > 0)
        assert iters > 0, "Newton did not run (iters=0); test would silently pass"

        if rank == 0:
            print(
                f"Rank symmetry verified: residual={max_residual:.6e}, iters={iters}, "
                f"spread={spread:.6e} ✓"
            )


@pytest.mark.parametrize("T", [64, 128])
@pytest.mark.parametrize("batch", [2])
@pytest.mark.parametrize("d_h", [16, 32])
def test_block4_cp_world1(T: int, batch: int, d_h: int):
    """Simple world=1 test that can be run with pytest."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    
    jac, residual = _build_block4_system(batch, T, d_h, device, dtype, seed=T)
    
    ref = scan_block4(jac, residual, backend="eager")
    cp = scan_block4_context_parallel_full(jac, residual, group=None, backend="auto")
    
    max_abs_diff = (cp - ref).abs().amax().item()
    assert max_abs_diff < 1e-4, f"world=1 CP != eager: max_abs_diff={max_abs_diff:.6e}"


if __name__ == "__main__":
    # Run world=1 tests
    print("Running world=1 tests...")
    for T in [64, 128, 256]:
        for batch in [2, 4]:
            for d_h in [16, 32]:
                test_block4_cp_world1(T, batch, d_h)
    print("All world=1 tests passed!")
