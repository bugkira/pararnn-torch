"""Unit tests for device-aware ParaSLSTM launch recipes."""

from __future__ import annotations

import torch

from pararnn.kernels.device_recipe import (
    DeviceProfile,
    SlstmLaunchRecipe,
    clear_recipe_cache,
    resolve_slstm_launch,
    set_slstm_launch_override,
    solve_slstm_launch_analytic,
)


def setup_function() -> None:
    clear_recipe_cache()
    set_slstm_launch_override(None)


def teardown_function() -> None:
    clear_recipe_cache()
    set_slstm_launch_override(None)


def test_resolve_cpu_fallback_shape_clamps() -> None:
    long = resolve_slstm_launch(torch.device("cpu"), 128)
    assert long.num_warps == 4
    assert long.num_stages == 2
    assert long.block_d == 4
    assert long.chunk_pad == 128
    assert long.pack_tiles == 128

    short = resolve_slstm_launch(torch.device("cpu"), 64)
    assert short.num_stages == 1
    assert short.block_d == 8
    assert short.pack_tiles == 128


def test_override_then_window_clamp() -> None:
    set_slstm_launch_override(
        SlstmLaunchRecipe(
            num_warps=8, num_stages=3, block_d=4, chunk_pad=128, pack_tiles=64
        )
    )
    long = resolve_slstm_launch(torch.device("cpu"), 128)
    assert long.num_warps == 8
    assert long.num_stages == 3
    assert long.pack_tiles == 64

    short = resolve_slstm_launch(torch.device("cpu"), 32)
    assert short.num_warps == 8
    assert short.num_stages == 1
    assert short.block_d == 8
    assert short.pack_tiles == 64


def test_cache_clears_on_override() -> None:
    a = resolve_slstm_launch(torch.device("cpu"), 128)
    set_slstm_launch_override(
        SlstmLaunchRecipe(
            num_warps=2, num_stages=1, block_d=4, chunk_pad=128, pack_tiles=256
        )
    )
    b = resolve_slstm_launch(torch.device("cpu"), 128)
    assert a.num_warps != b.num_warps
    assert b.pack_tiles == 256


def test_analytic_matches_lab_pins_on_synth_profiles() -> None:
    """Low-capacity formulas should reproduce the three timed pins."""
    cases = [
        (
            DeviceProfile(
                index=-1,
                name="2080Ti",
                major=7,
                minor=5,
                multi_processor_count=68,
                total_memory=11 * (1 << 30),
                shared_memory_per_multiprocessor=64 * 1024,
            ),
            SlstmLaunchRecipe(4, 2, 4, 128, 128),
        ),
        (
            DeviceProfile(
                index=-1,
                name="3060",
                major=8,
                minor=6,
                multi_processor_count=28,
                total_memory=12 * (1 << 30),
                shared_memory_per_multiprocessor=100 * 1024,
            ),
            SlstmLaunchRecipe(4, 2, 4, 128, 128),
        ),
        (
            DeviceProfile(
                index=-1,
                name="A100",
                major=8,
                minor=0,
                multi_processor_count=108,
                total_memory=80 * (1 << 30),
                shared_memory_per_multiprocessor=164 * 1024,
            ),
            SlstmLaunchRecipe(4, 1, 4, 128, 256),
        ),
    ]
    for prof, expect in cases:
        got = solve_slstm_launch_analytic(prof, 128, batch=2, d_h=256)
        assert got == expect, (prof.name, got, expect)


def test_analytic_h100_is_server_pack() -> None:
    h100 = DeviceProfile(
        index=-1,
        name="H100",
        major=9,
        minor=0,
        multi_processor_count=132,
        total_memory=80 * (1 << 30),
        shared_memory_per_multiprocessor=228 * 1024,
    )
    r = solve_slstm_launch_analytic(h100, 128, batch=2, d_h=256)
    assert r.block_d == 4
    assert r.num_warps == 4
    assert r.num_stages == 1
    assert r.pack_tiles == 256
    assert r.chunk_pad >= 128


def test_cuda_profile_and_recipe() -> None:
    if not torch.cuda.is_available():
        return
    clear_recipe_cache()
    prof = DeviceProfile.from_device(torch.device("cuda", 0))
    assert prof.multi_processor_count > 0
    assert prof.total_memory > 0
    assert prof.sm_bucket in ("consumer", "server")

    recipe = resolve_slstm_launch(torch.device("cuda", 0), 128)
    assert recipe.num_warps in (2, 4, 8)
    assert recipe.num_stages >= 1
    assert recipe.block_d in (4, 8)
    assert recipe.pack_tiles in (64, 128, 256)

    analytic = solve_slstm_launch_analytic(prof, 128)
    assert analytic.block_d in (4, 8)

    # Second call hits cache (same object identity).
    again = resolve_slstm_launch(torch.device("cuda", 0), 128)
    assert again is recipe
