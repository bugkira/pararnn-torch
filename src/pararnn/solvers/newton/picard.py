"""sLSTM Picard initial guess and adaptive P-rung retry (para-slstm.md)."""

from __future__ import annotations

import logging
import math
from dataclasses import replace

import torch
from torch import Tensor, nn

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.solvers.newton.config import NewtonConfig, NewtonStats
from pararnn.solvers.slstm_picard import slstm_picard_init, slstm_zero_hidden_init

log = logging.getLogger("pararnn.solvers.newton")

# Extra Picard passes above ``slstm_auto_picard(T)`` when ``picard_adapt``
# climbs after the envelope still misses ``picard_retry_atol``.
_PICARD_ADAPT_HEADROOM = 2

# Windowed / chunked solve: paper §4.2 / App. D — static P=3 for C≤128.
_WINDOWED_PICARD = 3


def slstm_auto_picard(
    seq_len: int,
    *,
    chunk_len: int | None = None,
    fused_time_loop: bool = False,
) -> int:
    """Library Picard ``P`` for ParaSLSTM by sequence length.

    Unchunked (global scan): measured SPMD envelope
    ``P(T) = max(1, ceil(0.75 log2 T - 2))`` at ``d_h=256``, K=3
    (phase grid through ``T=131072``; covers every finite ``max P*``).
    Windowed (``chunk_len`` or ``fused_time_loop``): static ``P=3``.

    Explicit ``picard_iters=0`` selects zero-hidden init only. When the
    envelope still misses ``residual_fail`` / ``picard_retry_atol``,
    ``slstm_picard_next`` raises ``P`` by one up to envelope + headroom.

    Parameters
    ----------
    seq_len : int
        Sequence length ``T`` (``x.shape[1]``).
    chunk_len : int or None
        ``NewtonConfig.chunk_len``; any windowed solve uses ``P=3``.
    fused_time_loop : bool
        ``NewtonConfig.fused_time_loop``; same static ``P=3``.

    Returns
    -------
    int
        Picard iteration count ``P >= 1``.
    """
    if chunk_len is not None or fused_time_loop:
        return _WINDOWED_PICARD
    t = max(1, int(seq_len))
    # T<8 → formula ≤0; floor at 1 (Dyck / smoke lengths).
    return max(1, int(math.ceil(0.75 * math.log2(t) - 2.0)))


def slstm_picard_next(
    picard_iters: int,
    seq_len: int | None = None,
    *,
    chunk_len: int | None = None,
    fused_time_loop: bool = False,
) -> int | None:
    """Next Picard depth after ``picard_iters`` for ``picard_adapt``.

    Climbs to ``slstm_auto_picard(...)`` when below the envelope, then
    ``+1`` up to envelope + ``_PICARD_ADAPT_HEADROOM``. Without ``seq_len``,
    climbs ``+1`` up to a fixed safety cap (envelope at ``T=2**17`` + headroom).

    Parameters
    ----------
    picard_iters : int
        Current Picard iteration count.
    seq_len : int or None
        Sequence length for the envelope target.
    chunk_len, fused_time_loop
        Forwarded to ``slstm_auto_picard`` when resolving the target.

    Returns
    -------
    int or None
        Next depth, or ``None`` when already at the adapt cap.
    """
    p = int(picard_iters)
    if seq_len is not None:
        target = slstm_auto_picard(
            seq_len, chunk_len=chunk_len, fused_time_loop=fused_time_loop
        )
    else:
        # Cap matches envelope(131072)=11 + headroom when T is unknown.
        target = slstm_auto_picard(1 << 17)
    cap = target + _PICARD_ADAPT_HEADROOM
    if p < target:
        return target
    if p < cap:
        return p + 1
    return None


def _resolve_picard(cell: nn.Module, x: Tensor, config: NewtonConfig) -> NewtonConfig:
    if config.picard_iters is None:
        if isinstance(cell, ParaSLSTM):
            chosen = slstm_auto_picard(
                x.shape[1],
                chunk_len=config.chunk_len,
                fused_time_loop=bool(config.fused_time_loop),
            )
            if not torch.compiler.is_compiling():
                log.debug(
                    "slstm_picard_auto",
                    extra={
                        "chosen": chosen,
                        "seq_len": x.shape[1],
                        "d_h": cell.d_h,
                        "chunk_len": config.chunk_len,
                        "fused_time_loop": bool(config.fused_time_loop),
                    },
                )
            return replace(config, picard_iters=chosen)
        return replace(config, picard_iters=0)
    if config.picard_iters and not isinstance(cell, ParaSLSTM):
        from pararnn.cells.para_m2rnn import ParaM2RNN

        if isinstance(cell, ParaM2RNN):
            # picard_iters>=1: frozen-W warm-start (one W=0 scan). Extra
            # values are treated the same (single warm-start).
            return config
        raise TypeError(
            f"NewtonConfig(picard_iters=) is ParaSLSTM / ParaM2RNN only (got {type(cell).__name__})"
        )
    return config


def _picard_retry_needed(res: float, config: NewtonConfig) -> bool:
    if not math.isfinite(res):
        return True
    cap = config.picard_retry_atol
    if cap is not None and res > cap:
        return True
    fail = config.residual_fail
    return fail is not None and res > fail


def _newton_forward_picard_adapt(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None,
    stats: NewtonStats | None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
) -> Tensor:
    """Re-run Alg. 1 at the next P rung when the guess was outside the basin."""
    from pararnn.solvers.newton import _fill_stats, _newton_solve

    cfg = config
    while True:
        st = stats if stats is not None else NewtonStats()
        quiet = replace(cfg, residual_fail=None)
        states = _newton_solve(
            cell, x, quiet, h0=h0, stats=st, cu_seqlens=cu_seqlens, block_table=block_table
        )
        res = st.max_residual
        nxt = slstm_picard_next(
            int(cfg.picard_iters or 0),
            int(x.shape[1]),
            chunk_len=cfg.chunk_len,
            fused_time_loop=bool(cfg.fused_time_loop),
        )
        if _picard_retry_needed(res, config) and nxt is not None:
            if not torch.compiler.is_compiling():
                log.info(
                    "picard_adapt",
                    extra={
                        "from_p": int(cfg.picard_iters or 0),
                        "to_p": nxt,
                        "max_residual": res,
                        "seq_len": int(x.shape[1]),
                        "batch": int(x.shape[0]),
                        "d_h": cell.d_h,
                        "scan_backend": cfg.scan_backend,
                    },
                )
            cfg = replace(cfg, picard_iters=nxt)
            continue
        cap = config.residual_fail
        if cap is not None and (not math.isfinite(res) or res > cap):
            _fill_stats(
                cell,
                x,
                states,
                h0,
                config,
                iters=st.iters,
                stats=st,
                residual_history=st.residual_history,
                known_residual=res,
                cu_seqlens=cu_seqlens,
                block_table=block_table,
            )
        return states


def _slstm_newton_guess(
    cell: ParaSLSTM,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None,
    wx: Tensor | None,
    cu_seqlens: Tensor | None = None,
) -> Tensor:
    """Zero-hidden, or extra frozen-gate Picard scans. Still O(log T)."""
    pre = wx if wx is not None else cell.W_x(x)
    if config.picard_iters:
        win = None
        if config.fused_time_loop:
            from pararnn.solvers.newton.config import FUSED_WINDOW_DEFAULT

            win = (
                int(config.fused_window_len)
                if config.fused_window_len is not None
                else FUSED_WINDOW_DEFAULT
            )
        elif config.chunk_len is not None:
            # Outer chunking already windows x; inner guess stays full-chunk.
            win = None
        if not torch.compiler.is_compiling():
            log.debug(
                "slstm_picard_init",
                extra={
                    "n_picard": config.picard_iters,
                    "seq_len": x.shape[1],
                    "batch": x.shape[0],
                    "d_h": cell.d_h,
                    "chunk_len": win,
                },
            )
        return slstm_picard_init(
            cell,
            pre,
            h0=h0,
            n_picard=config.picard_iters,
            cu_seqlens=cu_seqlens,
            chunk_len=win,
        )
    return slstm_zero_hidden_init(pre, eps=cell.eps, h0=h0, cu_seqlens=cu_seqlens)
