"""Context-parallel sharded (non-full) scan tests.

Tests the low-level `*_context_parallel` functions that expect already-sharded
input (B, T/world, ...), as opposed to the `*_context_parallel_full` wrappers
that handle sharding internally.

Run with: torchrun --nproc_per_node=2 -m pytest tests/numerics/test_context_parallel_sharded.py -q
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

from pararnn.solvers.scan import scan_block4, scan_diag, reverse_scan_block4, reverse_scan_diag
from pararnn.solvers.seq_parallel import (
    scan_block4_context_parallel,
    scan_block4_context_parallel_full,
    scan_diag_context_parallel,
    scan_diag_context_parallel_full,
    scan_maxplus_context_parallel,
    reverse_scan_block4_context_parallel,
    reverse_scan_block4_context_parallel_full,
    reverse_scan_diag_context_parallel,
    reverse_scan_diag_context_parallel_full,
    time_shard_bounds,
    all_gather_time_tiles,
)


def _build_block4_system(
    batch: int, time: int, d_h: int, device: torch.device, dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build synthetic (jac, residual) for block4 scan."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    
    jac = torch.randn(batch, time, 4, 4, d_h, generator=g, dtype=dtype, device="cpu") * 0.3
    for i in range(4):
        jac[:, :, i, i, :] += 0.5
    jac = jac.to(device)
    
    residual = torch.randn(batch, time, 4, d_h, generator=g, dtype=dtype, device="cpu").to(device)
    
    return jac, residual


def _build_diag_system(
    batch: int, time: int, d_h: int, device: torch.device, dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build synthetic (jac, residual) for diagonal scan."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    
    jac = torch.randn(batch, time, d_h, generator=g, dtype=dtype, device="cpu") * 0.3
    jac = jac.to(device)
    
    residual = torch.randn(batch, time, d_h, generator=g, dtype=dtype, device="cpu").to(device)
    
    return jac, residual


def _shard_tensor(t: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """Shard a tensor along the time dimension."""
    start, end = time_shard_bounds(t.shape[1], rank, world)
    return t[:, start:end].contiguous()


def _all_gather_time_shard(t: torch.Tensor, time: int, rank: int, world: int, group: dist.ProcessGroup) -> torch.Tensor:
    """Gather time-sharded tensors back to full shape on all ranks."""
    return all_gather_time_tiles(t, time, rank, world, group)


_NEEDS_TORCHRUN = "RANK" not in os.environ


@pytest.fixture(scope="module")
def _gloo_pg():
    """Single process group for all two-rank tests."""
    if _NEEDS_TORCHRUN:
        pytest.skip("needs torchrun: --nproc_per_node=2")
    dist.init_process_group(
        "gloo", rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"])
    )
    yield
    dist.destroy_process_group()


class TestScanDiagContextParallelSharded:
    """Tests for scan_diag_context_parallel (non-full, sharded input)."""
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_scan_diag_sharded_matches_eager(self, _gloo_pg, T: int, d_h: int):
        """scan_diag_context_parallel on per-rank tiles vs eager on full sequence."""
        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        # Build full system
        jac_full, residual_full = _build_diag_system(batch, T, d_h, device, dtype, seed=T)
        
        # Shard it
        jac_shard = _shard_tensor(jac_full, rank, world)
        residual_shard = _shard_tensor(residual_full, rank, world)
        
        # Run sharded scan
        result_shard = scan_diag_context_parallel(jac_shard, residual_shard, backend="eager")
        
        # Gather result
        result_full = _all_gather_time_shard(result_shard, T, rank, world, _gloo_pg)
        
        # Compare to eager on full sequence (only rank 0 asserts)
        if rank == 0:
            ref = scan_diag(jac_full, residual_full, backend="eager")
            max_abs_diff = (result_full - ref).abs().amax().item()
            assert max_abs_diff < 1e-5, f"sharded CP != eager: max_abs_diff={max_abs_diff:.6e}"
            print(f"T={T}, d_h={d_h}: max_abs_diff={max_abs_diff:.6e} ✓")


class TestReverseScanDiagContextParallelSharded:
    """Tests for reverse_scan_diag_context_parallel (non-full, sharded input)."""
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_reverse_scan_diag_sharded_grads(self, _gloo_pg, T: int, d_h: int):
        """reverse_scan_diag_context_parallel gradients vs eager."""
        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        jac_full, partial_full = _build_diag_system(batch, T, d_h, device, dtype, seed=T)
        
        # Shard
        jac_shard = _shard_tensor(jac_full, rank, world)
        partial_shard = _shard_tensor(partial_full, rank, world)
        
        # Compute gradients on shard
        jac_shard.requires_grad_(True)
        partial_shard.requires_grad_(True)
        result_shard = reverse_scan_diag_context_parallel(jac_shard, partial_shard, backend="eager")
        result_shard.sum().backward()
        
        # Gather gradients
        jac_grad_shard = jac_shard.grad.detach().clone()
        partial_grad_shard = partial_shard.grad.detach().clone()
        
        # Gather to full shape (only for comparison on rank 0)
        jac_grad_full = _all_gather_time_shard(jac_grad_shard, T, rank, world, _gloo_pg)
        partial_grad_full = _all_gather_time_shard(partial_grad_shard, T, rank, world, _gloo_pg)
        
        # Compare to eager gradients (only rank 0 asserts)
        if rank == 0:
            jac_ref = jac_full.detach().clone().requires_grad_(True)
            partial_ref = partial_full.detach().clone().requires_grad_(True)
            result_ref = reverse_scan_diag(jac_ref, partial_ref, backend="eager")
            result_ref.sum().backward()
            
            # Compare only the shard region
            start, end = time_shard_bounds(T, rank, world)
            
            jac_rel = (jac_grad_full[:, start:end] - jac_ref.grad[:, start:end]).abs().amax() / \
                      jac_ref.grad[:, start:end].abs().amax().clamp_min(1e-12)
            partial_rel = (partial_grad_full[:, start:end] - partial_ref.grad[:, start:end]).abs().amax() / \
                          partial_ref.grad[:, start:end].abs().amax().clamp_min(1e-12)
            
            assert jac_rel < 1e-4, f"jac grad rel error={jac_rel:.6e}"
            assert partial_rel < 1e-4, f"partial grad rel error={partial_rel:.6e}"
            print(f"T={T}, d_h={d_h}: jac_rel={jac_rel:.6e}, partial_rel={partial_rel:.6e} ✓")


class TestScanBlock4ContextParallelSharded:
    """Tests for scan_block4_context_parallel (non-full, sharded input)."""
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_scan_block4_sharded_matches_eager(self, _gloo_pg, T: int, d_h: int):
        """scan_block4_context_parallel on per-rank tiles vs eager on full sequence."""
        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        jac_full, residual_full = _build_block4_system(batch, T, d_h, device, dtype, seed=T)
        
        # Shard
        jac_shard = _shard_tensor(jac_full, rank, world)
        residual_shard = _shard_tensor(residual_full, rank, world)
        
        # Run sharded scan
        result_shard = scan_block4_context_parallel(jac_shard, residual_shard, backend="eager")
        
        # Gather result
        result_full = _all_gather_time_shard(result_shard, T, rank, world, _gloo_pg)
        
        # Compare to eager (only rank 0 asserts)
        if rank == 0:
            ref = scan_block4(jac_full, residual_full, backend="eager")
            max_abs_diff = (result_full - ref).abs().amax().item()
            assert max_abs_diff < 1e-5, f"sharded CP != eager: max_abs_diff={max_abs_diff:.6e}"
            print(f"T={T}, d_h={d_h}: max_abs_diff={max_abs_diff:.6e} ✓")


class TestReverseScanBlock4ContextParallelSharded:
    """Tests for reverse_scan_block4_context_parallel (non-full, sharded input)."""
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_reverse_scan_block4_sharded_grads(self, _gloo_pg, T: int, d_h: int):
        """reverse_scan_block4_context_parallel gradients vs eager."""
        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        jac_full, partial_full = _build_block4_system(batch, T, d_h, device, dtype, seed=T)
        
        # Shard
        jac_shard = _shard_tensor(jac_full, rank, world)
        partial_shard = _shard_tensor(partial_full, rank, world)
        
        # Compute gradients
        jac_shard.requires_grad_(True)
        partial_shard.requires_grad_(True)
        result_shard = reverse_scan_block4_context_parallel(jac_shard, partial_shard, backend="eager")
        result_shard.sum().backward()
        
        # Gather gradients
        jac_grad_shard = jac_shard.grad.detach().clone()
        partial_grad_shard = partial_shard.grad.detach().clone()
        
        jac_grad_full = _all_gather_time_shard(jac_grad_shard, T, rank, world, _gloo_pg)
        partial_grad_full = _all_gather_time_shard(partial_grad_shard, T, rank, world, _gloo_pg)
        
        # Compare (only rank 0 asserts)
        if rank == 0:
            jac_ref = jac_full.detach().clone().requires_grad_(True)
            partial_ref = partial_full.detach().clone().requires_grad_(True)
            result_ref = reverse_scan_block4(jac_ref, partial_ref, backend="eager")
            result_ref.sum().backward()
            
            start, end = time_shard_bounds(T, rank, world)
            
            jac_rel = (jac_grad_full[:, start:end] - jac_ref.grad[:, start:end]).abs().amax() / \
                      jac_ref.grad[:, start:end].abs().amax().clamp_min(1e-12)
            partial_rel = (partial_grad_full[:, start:end] - partial_ref.grad[:, start:end]).abs().amax() / \
                          partial_ref.grad[:, start:end].abs().amax().clamp_min(1e-12)
            
            assert jac_rel < 1e-4, f"jac grad rel error={jac_rel:.6e}"
            assert partial_rel < 1e-4, f"partial grad rel error={partial_rel:.6e}"
            print(f"T={T}, d_h={d_h}: jac_rel={jac_rel:.6e}, partial_rel={partial_rel:.6e} ✓")


class TestBackCompatRouting:
    """Tests that backend='context_parallel' routes to full wrappers (back-compat)."""
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_scan_diag_context_parallel_routes_to_full(self, _gloo_pg, T: int, d_h: int):
        """scan_diag with backend='context_parallel' should use the full wrapper."""
        rank = dist.get_rank()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        # Build full system (all ranks have full input)
        jac_full, residual_full = _build_diag_system(batch, T, d_h, device, dtype, seed=T)
        
        # Call with backend='context_parallel' - should route to full wrapper
        result = scan_diag(jac_full, residual_full, backend="context_parallel")
        
        # Compare to world=1 eager (only rank 0 asserts)
        if rank == 0:
            ref = scan_diag(jac_full, residual_full, backend="eager")
            max_abs_diff = (result - ref).abs().amax().item()
            assert max_abs_diff < 1e-5, f"context_parallel routing != eager: max_abs_diff={max_abs_diff:.6e}"
            print(f"T={T}, d_h={d_h}: max_abs_diff={max_abs_diff:.6e} ✓")
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_scan_block4_context_parallel_routes_to_full(self, _gloo_pg, T: int, d_h: int):
        """scan_block4 with backend='context_parallel' should use the full wrapper."""
        rank = dist.get_rank()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        jac_full, residual_full = _build_block4_system(batch, T, d_h, device, dtype, seed=T)
        
        result = scan_block4(jac_full, residual_full, backend="context_parallel")
        
        if rank == 0:
            ref = scan_block4(jac_full, residual_full, backend="eager")
            max_abs_diff = (result - ref).abs().amax().item()
            assert max_abs_diff < 1e-5, f"context_parallel routing != eager: max_abs_diff={max_abs_diff:.6e}"
            print(f"T={T}, d_h={d_h}: max_abs_diff={max_abs_diff:.6e} ✓")
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_reverse_scan_diag_context_parallel_routes_to_full(self, _gloo_pg, T: int, d_h: int):
        """reverse_scan_diag with backend='context_parallel' should use the full wrapper."""
        rank = dist.get_rank()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        jac_full, partial_full = _build_diag_system(batch, T, d_h, device, dtype, seed=T)
        
        result = reverse_scan_diag(jac_full, partial_full, backend="context_parallel")
        
        if rank == 0:
            ref = reverse_scan_diag(jac_full, partial_full, backend="eager")
            max_abs_diff = (result - ref).abs().amax().item()
            assert max_abs_diff < 1e-5, f"context_parallel routing != eager: max_abs_diff={max_abs_diff:.6e}"
            print(f"T={T}, d_h={d_h}: max_abs_diff={max_abs_diff:.6e} ✓")
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_reverse_scan_block4_context_parallel_routes_to_full(self, _gloo_pg, T: int, d_h: int):
        """reverse_scan_block4 with backend='context_parallel' should use the full wrapper."""
        rank = dist.get_rank()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        jac_full, partial_full = _build_block4_system(batch, T, d_h, device, dtype, seed=T)
        
        result = reverse_scan_block4(jac_full, partial_full, backend="context_parallel")
        
        if rank == 0:
            ref = reverse_scan_block4(jac_full, partial_full, backend="eager")
            max_abs_diff = (result - ref).abs().amax().item()
            assert max_abs_diff < 1e-5, f"context_parallel routing != eager: max_abs_diff={max_abs_diff:.6e}"
            print(f"T={T}, d_h={d_h}: max_abs_diff={max_abs_diff:.6e} ✓")


# ============================================================================
# Stage-3 max-plus / sharded Picard
# ============================================================================

class TestMaxPlusContextParallel:
    """Max-plus stabilizer scan + sharded frozen-gate / Picard init."""

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 8), (64, 16)])
    def test_maxplus_matches_eager(self, _gloo_pg, T: int, d_h: int):
        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        g = torch.Generator().manual_seed(T)
        z_f = torch.randn(batch, T, d_h, generator=g) * 0.3
        z_i = torch.randn(batch, T, d_h, generator=g) * 0.3
        p = z_f.cumsum(1)
        m_ref = p + torch.maximum((z_i - p).cummax(1).values, torch.zeros(batch, 1, d_h))
        zf_loc = _shard_tensor(z_f, rank, world)
        zi_loc = _shard_tensor(z_i, rank, world)
        m_loc, _ = scan_maxplus_context_parallel(zf_loc, zi_loc, m0=None)
        m_full = _all_gather_time_shard(m_loc, T, rank, world, _gloo_pg)
        if rank == 0:
            diff = (m_full - m_ref).abs().amax().item()
            assert diff < 1e-5, f"maxplus CP != eager: {diff:.6e}"

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h,n_picard", [(17, 8, 0), (17, 8, 2), (64, 16, 2)])
    def test_picard_sharded_matches_eager(self, _gloo_pg, T: int, d_h: int, n_picard: int):
        from pararnn.cells.para_slstm import ParaSLSTM
        from pararnn.solvers.slstm_picard import (
            slstm_picard_init,
            slstm_picard_init_sharded,
        )

        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        torch.manual_seed(T + n_picard)
        cell = ParaSLSTM(d_h, d_h, mix="diag")
        for p in cell.parameters():
            dist.broadcast(p.data, 0, group=_gloo_pg)
        g = torch.Generator().manual_seed(1000 + T)
        wx = torch.randn(batch, T, 4 * d_h, generator=g)
        wx_loc = _shard_tensor(wx, rank, world)
        got_loc = slstm_picard_init_sharded(
            cell, wx_loc, h0=None, n_picard=n_picard, group=_gloo_pg
        )
        got = _all_gather_time_shard(got_loc, T, rank, world, _gloo_pg)
        if rank == 0:
            ref = slstm_picard_init(cell, wx, h0=None, n_picard=n_picard)
            diff = (got - ref).abs().amax().item()
            assert diff < 1e-4, f"picard P={n_picard} sharded != eager: {diff:.6e}"


# ============================================================================
# Newton CP-sharded tests
# ============================================================================

def _build_slstm_input(batch: int, time: int, d_h: int, device: torch.device, dtype: torch.dtype, seed: int) -> Tensor:
    """Build synthetic input for ParaSLSTM Newton tests."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Input shape: (B, T, d_in) where d_in = d_h for ParaSLSTM
    x = torch.randn(batch, time, d_h, generator=g, dtype=dtype, device="cpu").to(device)
    return x


class TestNewtonContextParallelSharded:
    """Tests for _newton_forward with context_parallel_sharded backend."""
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_newton_sharded_matches_eager(self, _gloo_pg, T: int, d_h: int):
        """_newton_forward with CP-sharded matches eager world=1."""
        from pararnn.cells.para_slstm import ParaSLSTM
        from pararnn.solvers.newton import _newton_forward
        from pararnn.solvers.newton.config import NewtonConfig
        
        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        # Set seed before cell construction (as specified)
        torch.manual_seed(T)
        
        # Build full input
        x_full = _build_slstm_input(batch, T, d_h, device, dtype, seed=T)
        
        # Shard input along time
        x_shard = _shard_tensor(x_full, rank, world)
        
        # Create cell
        cell = ParaSLSTM(d_h, d_h, mix="diag")
        
        # Run CP-sharded Newton
        config_shard = NewtonConfig(
            max_iters=3,
            scan_backend="context_parallel_sharded",
            residual_atol=1e-5,
            residual_fail=None,
        )
        states_shard = _newton_forward(cell, x_shard, config_shard, h0=None, stats=None)
        
        # Gather result
        states_full = _all_gather_time_shard(states_shard, T, rank, world, _gloo_pg)
        
        # Compare to eager world=1 (only rank 0 asserts)
        if rank == 0:
            config_eager = NewtonConfig(
                max_iters=3,
                scan_backend="eager",
                residual_atol=1e-5,
                residual_fail=None,
            )
            states_eager = _newton_forward(cell, x_full, config_eager, h0=None, stats=None)
            
            max_abs_diff = (states_full - states_eager).abs().amax().item()
            assert max_abs_diff < 1e-4, f"CP-sharded != eager: max_abs_diff={max_abs_diff:.6e}"
            print(f"T={T}, d_h={d_h}: max_abs_diff={max_abs_diff:.6e} ✓")
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_newton_sharded_residual_symmetric(self, _gloo_pg, T: int, d_h: int):
        """CP-sharded Newton has rank-symmetric residual (spread==0)."""
        from pararnn.cells.para_slstm import ParaSLSTM
        from pararnn.solvers.newton import _newton_forward
        from pararnn.solvers.newton.config import NewtonConfig, NewtonStats
        
        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        torch.manual_seed(T)
        
        x_full = _build_slstm_input(batch, T, d_h, device, dtype, seed=T)
        x_shard = _shard_tensor(x_full, rank, world)
        
        cell = ParaSLSTM(d_h, d_h, mix="diag")
        
        config = NewtonConfig(
            max_iters=3,
            scan_backend="context_parallel_sharded",
            residual_atol=1e-5,
            residual_fail=None,
        )
        stats = NewtonStats()
        _newton_forward(cell, x_shard, config, h0=None, stats=stats)
        
        # Gather max_residual from all ranks
        residuals = [torch.tensor(0.0, device=device) for _ in range(world)]
        dist.all_gather_object(residuals, stats.max_residual, group=_gloo_pg)
        
        if rank == 0:
            residual_values = [float(r) for r in residuals]
            spread = max(residual_values) - min(residual_values)
            assert spread < 1e-10, f"Residual not rank-symmetric: spread={spread:.6e}, values={residual_values}"
            print(f"T={T}, d_h={d_h}: residual spread={spread:.6e} ✓")
    
    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_h", [(17, 16), (64, 16)])
    def test_newton_sharded_picard_iters_zero(self, _gloo_pg, T: int, d_h: int):
        """Explicit ``picard_iters=0`` stays zero under CP-sharded (no auto P)."""
        from pararnn.cells.para_slstm import ParaSLSTM
        from pararnn.solvers.newton import _newton_forward
        from pararnn.solvers.newton.config import NewtonConfig, NewtonStats
        
        rank = dist.get_rank()
        world = dist.get_world_size()
        batch = 2
        device = torch.device("cpu")
        dtype = torch.float32
        
        torch.manual_seed(T)
        
        x_full = _build_slstm_input(batch, T, d_h, device, dtype, seed=T)
        x_shard = _shard_tensor(x_full, rank, world)
        
        cell = ParaSLSTM(d_h, d_h, mix="diag")
        
        config = NewtonConfig(
            max_iters=3,
            scan_backend="context_parallel_sharded",
            residual_atol=1e-5,
            residual_fail=None,
            picard_iters=0,
        )
        stats = NewtonStats()
        _newton_forward(cell, x_shard, config, h0=None, stats=stats)
        
        assert stats.picard_iters == 0, f"Expected picard_iters=0, got {stats.picard_iters}"
        if rank == 0:
            print(f"T={T}, d_h={d_h}: picard_iters={stats.picard_iters} ✓")
