"""Parallel Newton for the FlashRNN block recipe.

This is a side entry point. ``newton_apply`` does not call it.

The cell is ``mix='block'``, ``recurrence='sigmoid'``, with an extra gate
bias ``b`` of shape ``(4, n_blocks, d_block)`` and ``_recurrent`` that
contracts the last axis of ``R_block`` (``gate, block, out, in``). The
sequential BabyLM cell ``FlashSeqSLSTM`` is that recipe. The guess is
``R h = 0`` with ``b`` included, then ``K`` eager scans of the per-block
``(4 d_block)`` monoid.
"""

from __future__ import annotations

import logging
import time

from torch import Tensor, nn

from pararnn.layout import SLSTM_HIDDEN, prepend_state
from pararnn.solvers.newton.dispatch import _scan
from pararnn.solvers.slstm_picard import _scan_step_fn

log = logging.getLogger(__name__)


def sigmoid_block_newton(
    cell: nn.Module,
    x: Tensor,
    *,
    max_iters: int,
    h0: Tensor | None = None,
    omega: float = 1.0,
    picard_iters: int = 0,
) -> Tensor:
    """Newton states ``(batch, time, 4, d_h)`` for the FlashRNN block recipe.

    ``max_iters`` is the caller's ``K``. This function does not read
    ``NewtonConfig`` and does not change the library default of 3.
    ``picard_iters`` is a frozen-gate warm start on this same cell: each
    pass is ``pre = W_x x + R h + b``.
    """
    _check_cell(cell)
    if max_iters < 0:
        raise ValueError(f"max_iters must be >= 0, got {max_iters}")
    if picard_iters < 0:
        raise ValueError(f"picard_iters must be >= 0, got {picard_iters}")
    started = time.perf_counter()
    wx = cell.W_x(x)
    bias = cell.b.reshape(-1)
    states = _rh0_guess(cell, wx + bias, h0=h0)
    for _ in range(picard_iters):
        h_prev = prepend_state(states, h0)
        pre = wx + cell._recurrent(h_prev[..., SLSTM_HIDDEN, :]) + bias
        states = _scan_step_fn(
            lambda state, pre_t: cell._acts_from_pre(state, pre_t).state_new,
            pre,
            h0=h0,
            cu_seqlens=None,
            out=states,
        )
    history: list[float] = []
    for k in range(max_iters):
        h_prev = prepend_state(states, h0)
        pred, jac = _step_and_jac(cell, h_prev, wx, bias)
        residual = pred - states
        res = float(residual.detach().abs().amax())
        history.append(res)
        if res != res:
            log.error(
                "sigmoid_block_newton_nan",
                extra=_ctx(cell, x, k + 1, res, history, started),
            )
            break
        delta = _scan(jac, residual, backend="eager", structure="block")
        states = states + omega * delta
    last = history[-1] if history else float("nan")
    log.info(
        "sigmoid_block_newton",
        extra=_ctx(cell, x, max_iters, last, history, started, picard_iters),
    )
    return states


def _check_cell(cell: nn.Module) -> None:
    if getattr(cell, "mix", None) != "block" or getattr(cell, "recurrence", None) != "sigmoid":
        raise TypeError(
            "sigmoid_block_newton is mix='block' and recurrence='sigmoid' "
            f"(got mix={getattr(cell, 'mix', None)!r}, "
            f"recurrence={getattr(cell, 'recurrence', None)!r})"
        )
    if getattr(cell, "b", None) is None or getattr(cell, "R_block", None) is None:
        raise TypeError("sigmoid_block_newton needs cell.b and cell.R_block")
    if cell.b.shape != (4, cell.n_blocks, cell.d_block):
        raise ValueError(
            f"cell.b shape {tuple(cell.b.shape)} != (4, {cell.n_blocks}, {cell.d_block})"
        )


def _rh0_guess(cell: nn.Module, pre: Tensor, *, h0: Tensor | None) -> Tensor:
    """Running ``(c, n, m)`` with ``R h = 0``. ``pre`` already contains ``b``."""
    return _scan_step_fn(
        lambda state, pre_t: cell._acts_from_pre(state, pre_t).state_new,
        pre,
        h0=h0,
        cu_seqlens=None,
        out=None,
    )


def _step_and_jac(
    cell: nn.Module, state_prev: Tensor, wx: Tensor, bias: Tensor
) -> tuple[Tensor, Tensor]:
    """One parallel step. ``R_block`` is ``(gate, block, out, in)``."""
    h = state_prev[..., SLSTM_HIDDEN, :]
    pre = wx + cell._recurrent(h) + bias
    acts = cell._acts_from_pre(state_prev, pre)
    # Packed leaf wants (4, n_blocks, d_out, d_in). This recipe stores that order.
    jac = cell._jac_packed(acts, cell.R_block, n_heads=cell.n_blocks, d_head=cell.d_block)
    return acts.state_new, jac


def _ctx(
    cell: nn.Module,
    x: Tensor,
    iters: int,
    residual: float,
    history: list[float],
    started: float,
    picard_iters: int = 0,
) -> dict:
    return {
        "iters": iters,
        "picard_iters": picard_iters,
        "max_residual": residual,
        "residual_history": history,
        "seq_len": int(x.shape[1]),
        "batch": int(x.shape[0]),
        "d_h": int(cell.d_h),
        "n_blocks": int(cell.n_blocks),
        "d_block": int(cell.d_block),
        "dt_ms": (time.perf_counter() - started) * 1e3,
    }
