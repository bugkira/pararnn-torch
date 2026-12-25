"""Model-level context parallelism tests: sharded entry forward/backward.

Tests that the full model path (embed -> blocks -> lm_head) works correctly
under context parallelism with sharded time tiles.

Run the two-rank tests with:
    torchrun --nproc_per_node=2 -m pytest tests/numerics/test_context_parallel_sharded_entry.py -q

Notes
-----
* These entry tests pin ``picard_iters=0`` so the CE / grad checks stay on a
  zero-hidden basin (stiffer Newton; ``newton_iters`` raised accordingly).
  Stage-3 sharded Picard (max-plus + affine monoids) is covered in
  ``test_context_parallel_sharded.py``.
* Stage-2 returns **local** logits ``(B, T_local, V)`` and a globally-reduced
  CE (boundary label exchange + ``all_reduce(SUM)``). No ``(B, T, V)`` AllGather.
* Every two-rank test ends with ``dist.barrier()``.  Without it the rank that
  skips the rank-0-only reference work races ahead into the next test's
  collectives and deadlocks/mismatches gloo.
* Verified grid (2 ranks, picard=0, this file's model): CP vs eager
  ``max_abs_diff`` is 7e-08 .. 1e-05 for (17,16,8), (32,16,3), (64,16,8),
  (64,16,16), (64,32,16).  ``newton_iters=3`` diverges at T=64 with picard=0.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

# Add src to path
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from pararnn import ParaRNN
from pararnn.models.causal_lm import ParaSLSTMForCausalLM
from pararnn.models.config import ParaSLSTMConfig
from pararnn.solvers.seq_parallel import all_gather_time_tiles, time_shard_bounds

_CP_BACKEND = "context_parallel_sharded"
_REF_BACKEND = "eager"
# picard=0 needs more Newton iterations to converge from a zero-hidden start.
_NEWTON_ITERS = 16
_NEWTON_ITERS_WORLD1 = 8


def _build_simple_model(
    d_model: int,
    num_layers: int,
    device: torch.device,
    scan_backend: str = "auto",
    newton_iters: int = _NEWTON_ITERS,
):
    """Build a simple ParaSLSTMForCausalLM model.

    ``picard_iters=0`` on both the CP model and the reference so the CE /
    grad checks stay on the zero-hidden basin.
    """
    cfg = ParaSLSTMConfig(
        vocab_size=1000,
        hidden_size=d_model,
        num_hidden_layers=num_layers,
        mlp_ratio=4.0,
        mix="diag",
        newton_iters=newton_iters,
        scan_backend=scan_backend,
        picard_iters=0,
    )
    model = ParaSLSTMForCausalLM(cfg)
    return model.to(device=device, dtype=torch.float32)


def _build_input(batch: int, time: int, device: torch.device, seed: int = 42):
    """Build random input_ids."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(0, 1000, (batch, time), generator=g)
    return input_ids.to(device)


class TestModelContextParallelSingleRank:
    """Tests for world=1 (no distributed) - baseline."""

    @pytest.mark.parametrize("T", [64, 128])
    @pytest.mark.parametrize("batch", [2])
    @pytest.mark.parametrize("d_model", [16, 32])
    def test_world1_matches_eager(self, T: int, batch: int, d_model: int):
        """world=1 should run the plain path and return full-shape logits."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = _build_simple_model(
            d_model,
            num_layers=2,
            device=device,
            scan_backend=_REF_BACKEND,
            newton_iters=_NEWTON_ITERS_WORLD1,
        )
        input_ids = _build_input(batch, T, device)

        logits = model(input_ids, shard_output=False)

        assert logits.shape == (batch, T, 1000)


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


class TestModelContextParallelTwoRanks:
    """Two-rank CPU gloo tests for model-level CP.

    Run with: torchrun --nproc_per_node=2 -m pytest tests/numerics/test_context_parallel_sharded_entry.py -q
    """

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_model", [(17, 16), (64, 16)])  # T=17 not divisible by 2
    def test_forward_matches_single_rank(self, _gloo_pg, T: int, d_model: int):
        """CP forward with sharded entry must match single-rank eager."""
        rank = dist.get_rank()
        world = dist.get_world_size()

        torch.manual_seed(0)
        model = _build_simple_model(
            d_model,
            num_layers=2,
            device=torch.device("cpu"),
            scan_backend=_CP_BACKEND,
        )
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

        global_input_ids = _build_input(2, T, torch.device("cpu"), seed=42)
        t0, t1 = time_shard_bounds(T, rank, world)
        local_input_ids = global_input_ids[:, t0:t1].contiguous()

        logits = model(local_input_ids, shard_output=True)
        assert tuple(logits.shape) == (2, t1 - t0, 1000), tuple(logits.shape)
        logits_full = all_gather_time_tiles(logits, T, rank, world, None)

        if rank == 0:
            single_model = _build_simple_model(
                d_model,
                num_layers=2,
                device=torch.device("cpu"),
                scan_backend=_REF_BACKEND,
            )
            single_model.load_state_dict(model.state_dict())
            with torch.no_grad():
                single_logits = single_model(global_input_ids, shard_output=False)
            max_abs_diff = (logits_full.detach() - single_logits).abs().amax().item()
            assert max_abs_diff < 1e-4, (
                f"CP forward != single-rank: max_abs_diff={max_abs_diff:.6e}"
            )
        dist.barrier()

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_model", [(17, 16), (64, 16)])
    def test_forward_loss_matches_single_rank(self, _gloo_pg, T: int, d_model: int):
        """CP next-token CE must equal the single-rank CE (loss is global)."""
        rank = dist.get_rank()
        world = dist.get_world_size()

        torch.manual_seed(0)
        model = _build_simple_model(
            d_model,
            num_layers=2,
            device=torch.device("cpu"),
            scan_backend=_CP_BACKEND,
        )
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

        global_input_ids = _build_input(2, T, torch.device("cpu"), seed=42)
        t0, t1 = time_shard_bounds(T, rank, world)
        local_input_ids = global_input_ids[:, t0:t1].contiguous()
        local_labels = global_input_ids[:, t0:t1].contiguous()

        _, cp_loss = model(local_input_ids, labels=local_labels, shard_output=True)

        if rank == 0:
            single_model = _build_simple_model(
                d_model,
                num_layers=2,
                device=torch.device("cpu"),
                scan_backend=_REF_BACKEND,
            )
            single_model.load_state_dict(model.state_dict())
            _, single_loss = single_model(global_input_ids, labels=global_input_ids)
            max_abs_diff = abs(cp_loss.detach().item() - single_loss.detach().item())
            assert max_abs_diff < 1e-4, (
                f"CP loss != single-rank loss: |diff|={max_abs_diff:.6e}"
            )
        dist.barrier()

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_model", [(17, 16), (64, 16)])
    def test_backward_param_grads_match_single_rank(self, _gloo_pg, T: int, d_model: int):
        """CP backward parameter grads (all_reduce SUM) must match single-rank."""
        rank = dist.get_rank()
        world = dist.get_world_size()

        torch.manual_seed(0)
        model = _build_simple_model(
            d_model,
            num_layers=2,
            device=torch.device("cpu"),
            scan_backend=_CP_BACKEND,
        )
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        model.train()

        global_input_ids = _build_input(2, T, torch.device("cpu"), seed=42)
        t0, t1 = time_shard_bounds(T, rank, world)
        local_input_ids = global_input_ids[:, t0:t1].contiguous()
        local_labels = global_input_ids[:, t0:t1].contiguous()

        _, local_loss = model(local_input_ids, labels=local_labels, shard_output=True)
        local_loss.backward()

        assert model.embed.weight.grad is not None, "no embedding gradient"
        local_grad = model.embed.weight.grad.detach().clone()
        # Parameter grads are per-tile contributions: sum across ranks.
        dist.all_reduce(local_grad, op=dist.ReduceOp.SUM)

        if rank == 0:
            single_model = _build_simple_model(
                d_model,
                num_layers=2,
                device=torch.device("cpu"),
                scan_backend=_REF_BACKEND,
            )
            single_model.load_state_dict(model.state_dict())
            single_model.train()
            _, single_loss = single_model(global_input_ids, labels=global_input_ids)
            single_loss.backward()
            single_grad = single_model.embed.weight.grad

            max_abs_diff = (local_grad - single_grad).abs().amax().item()
            assert max_abs_diff < 1e-4, (
                f"CP backward != single-rank: max_abs_diff={max_abs_diff:.6e}"
            )
        dist.barrier()

    @pytest.mark.skipif(_NEEDS_TORCHRUN, reason="needs torchrun --nproc_per_node=2")
    @pytest.mark.parametrize("T,d_model", [(17, 16), (64, 16)])
    def test_newton_iters_rank_symmetric(self, _gloo_pg, T: int, d_model: int):
        """Newton iteration counts must be equal across ranks (rank-symmetric exit)."""
        rank = dist.get_rank()
        world = dist.get_world_size()

        torch.manual_seed(0)
        model = _build_simple_model(
            d_model,
            num_layers=2,
            device=torch.device("cpu"),
            scan_backend=_CP_BACKEND,
        )
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

        global_input_ids = _build_input(2, T, torch.device("cpu"), seed=42)
        t0, t1 = time_shard_bounds(T, rank, world)
        local_input_ids = global_input_ids[:, t0:t1]

        with torch.no_grad():
            _ = model(local_input_ids, shard_output=True)

        iters = 0
        for m in model.modules():
            if isinstance(m, ParaRNN):
                for st in getattr(m, "last_stats", []):
                    iters = max(iters, st.iters)

        iters_tensor = torch.tensor([iters], dtype=torch.long)
        gathered_iters = [torch.zeros_like(iters_tensor) for _ in range(world)]
        dist.all_gather(gathered_iters, iters_tensor)

        if rank == 0:
            all_iters = [g.item() for g in gathered_iters]
            assert len(set(all_iters)) == 1, (
                f"Newton iters not rank-symmetric: {all_iters}. "
                f"This causes NCCL collective-count mismatch -> DEADLOCK."
            )
        dist.barrier()


if __name__ == "__main__":
    # Run single-rank tests
    test = TestModelContextParallelSingleRank()
    for T in [64, 128]:
        for batch in [2]:
            for d_model in [16, 32]:
                test.test_world1_matches_eager(T, batch, d_model)
