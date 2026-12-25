"""Smoke tests for long-T windowed monoid Picard branch selection."""

from __future__ import annotations

import os

import pytest
import torch

from pararnn import ParaSLSTM
from pararnn.solvers.slstm_picard import (
    _fill_pre_windowed_rh,
    slstm_picard_init,
    slstm_picard_init_sharded_windowed,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_windowed_rh_matches_full_shift_single_window():
    """With C≥T, windowed Rh equals a full exclusive shift from ``left``."""
    torch.manual_seed(0)
    d_h, B, T = 8, 2, 64
    device = torch.device("cuda")
    cell = ParaSLSTM(d_h, d_h, mix="diag", max_recurrent_norm=0.5).to(device).float()
    wx = torch.randn(B, T, 4 * d_h, device=device)
    states = slstm_picard_init(cell, wx, h0=None, n_picard=1, chunk_len=T)
    left = wx.new_zeros(B, 4, d_h)
    work_w = torch.empty_like(wx)
    work_f = torch.empty_like(wx)
    _fill_pre_windowed_rh(cell, wx, states, left, work_w, chunk_len=T)
    from pararnn.solvers.slstm_picard import _fill_h_prev, _fill_pre_wx_plus_recurrent

    h_prev = wx.new_empty(B, T, d_h)
    _fill_h_prev(h_prev, states, left, None)
    _fill_pre_wx_plus_recurrent(cell, wx, h_prev, work_f)
    assert torch.allclose(work_w, work_f, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_sharded_windowed_world1_uses_windowed_picard():
    """world=1 path stays local windowed Picard (no distributed)."""
    torch.manual_seed(1)
    d_h, B, T = 16, 1, 256
    device = torch.device("cuda")
    cell = ParaSLSTM(d_h, d_h, mix="diag", max_recurrent_norm=0.5).to(device).float()
    wx = torch.randn(B, T, 4 * d_h, device=device)
    got = slstm_picard_init_sharded_windowed(
        cell, wx, h0=None, n_picard=3, chunk_len=128, group=None
    )
    ref = slstm_picard_init(cell, wx, h0=None, n_picard=3, chunk_len=128)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_long_t_branch_selects_windowed_monoid(monkeypatch):
    """global_t>4096 + world>1 selects ``_picard_sharded_windowed_monoid``."""
    import pararnn.solvers.slstm_picard as mod

    calls: list[str] = []

    def _fake_monoid(*_a, **_k):
        calls.append("monoid")
        return torch.zeros(1, 1, 4, 1)

    def _fake_chain(*_a, **_k):
        calls.append("chain")
        return torch.zeros(1, 1, 4, 1)

    monkeypatch.setattr(mod, "_picard_sharded_windowed_monoid", _fake_monoid)
    monkeypatch.setattr(mod, "_picard_sharded_boundary_chain", _fake_chain)
    monkeypatch.setattr(mod.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        mod.torch.distributed, "get_world_size", lambda group=None: 2
    )
    monkeypatch.setattr(mod.torch.distributed, "get_rank", lambda group=None: 0)

    def _ag(out_list, tensor, group=None):
        # Two ranks × local_t=4097 → global_t=8194 > 4096.
        for buf in out_list:
            buf.copy_(torch.tensor([4097], dtype=tensor.dtype, device=tensor.device))

    monkeypatch.setattr(mod.torch.distributed, "all_gather", _ag)
    os.environ.pop("PARARNN_PICARD_BOUNDARY_CHAIN", None)

    cell = ParaSLSTM(1, 1, mix="diag")
    wx = torch.zeros(1, 4097, 4)
    mod.slstm_picard_init_sharded_windowed(cell, wx, n_picard=3, chunk_len=128)
    assert calls == ["monoid"], calls


def test_long_t_boundary_chain_env(monkeypatch):
    """``PARARNN_PICARD_BOUNDARY_CHAIN=1`` selects the legacy chain."""
    import pararnn.solvers.slstm_picard as mod

    calls: list[str] = []

    def _fake_monoid(*_a, **_k):
        calls.append("monoid")
        return torch.zeros(1, 1, 4, 1)

    def _fake_chain(*_a, **_k):
        calls.append("chain")
        return torch.zeros(1, 1, 4, 1)

    monkeypatch.setattr(mod, "_picard_sharded_windowed_monoid", _fake_monoid)
    monkeypatch.setattr(mod, "_picard_sharded_boundary_chain", _fake_chain)
    monkeypatch.setattr(mod.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        mod.torch.distributed, "get_world_size", lambda group=None: 2
    )
    monkeypatch.setattr(mod.torch.distributed, "get_rank", lambda group=None: 0)

    def _ag(out_list, tensor, group=None):
        for buf in out_list:
            buf.copy_(torch.tensor([4097], dtype=tensor.dtype, device=tensor.device))

    monkeypatch.setattr(mod.torch.distributed, "all_gather", _ag)
    monkeypatch.setenv("PARARNN_PICARD_BOUNDARY_CHAIN", "1")

    cell = ParaSLSTM(1, 1, mix="diag")
    wx = torch.zeros(1, 4097, 4)
    mod.slstm_picard_init_sharded_windowed(cell, wx, n_picard=3, chunk_len=128)
    assert calls == ["chain"], calls
