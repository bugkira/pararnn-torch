"""Newton iterations wrapping a parallel scan (Danieli et al. 2025 Alg. 1).

K=3 (App. A) for ParaGRU/ParaLSTM. Init is eq. A.1 except ParaSLSTM, which
starts from the zero-hidden unroll. Backward is eq. 2.6 (one reverse scan).

``scan_backend='fused'`` is a handwritten Triton kernel for ParaGRU,
ParaLSTM, and ParaSLSTM ``mix='diag'``, and factorized Newton for
``ParaGRU(mix='head')`` / ``ParaSLSTM(mix='head')``. ``'auto'`` picks fused
on CUDA for those cells. ``ParaM2RNN`` uses a factorized Kronecker scan
(``newton_m2rnn_factorized``) on every backend alias; no dense ``(KV)²``.
``ParaRWKV7`` is linear in ``S``: ``newton_apply`` redirects to the
associative ``(G,U)`` monoid scan (or sequential when ``scan_backend='eager'``).
Packed ``cu_seqlens``: fused diag ParaGRU stays in-kernel; head ParaGRU
raises on explicit ``fused`` and remaps ``auto`` → ``eager``; LSTM/sLSTM
fused falls back to Triton scan with ``J=0`` at segment heads.
"""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Iterator
from dataclasses import replace

import torch
from torch import Tensor, nn

from pararnn.cells.para_gru import ParaGRU
from pararnn.cells.para_lstm import ParaLSTM
from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layout import prepend_state, prepend_state_ragged, validate_cu_seqlens
from pararnn.solvers.jacobian import step_and_jacobian
from pararnn.solvers.newton import config, dispatch, picard
from pararnn.solvers.newton.config import (
    _RESIDUAL_WARN,
    NewtonConfig,
    NewtonDivergenceError,
    NewtonStats,
    _validate_config,
)
from pararnn.solvers.newton.config import (
    compile_safe_config as compile_safe_config,
)
from pararnn.solvers.newton.dispatch import (
    _resolve_backend,
    _reverse_scan,
    _scan,
    _state_vjp_at_times,
    _t0_state_vjp,
)
from pararnn.solvers.newton.picard import _newton_forward_picard_adapt, _slstm_newton_guess
from pararnn.solvers.slstm_log import (
    SLSTMLogCoords,
    slstm_clamp_log_coords,
    slstm_decode_log,
    slstm_encode_log,
)
from pararnn.solvers.vjp import cell_vjp_wx, uses_packed_vjp

_RESIDUAL_HIGH_N = 0


def _residual_high_count() -> int:
    global _RESIDUAL_HIGH_N
    _RESIDUAL_HIGH_N += 1
    return _RESIDUAL_HIGH_N




LIBRARY_NEWTON_ITERS = config.LIBRARY_NEWTON_ITERS
_DEFAULT_RESIDUAL_ATOL = config._DEFAULT_RESIDUAL_ATOL
_DEFAULT_RESIDUAL_FAIL = config._DEFAULT_RESIDUAL_FAIL
slstm_auto_picard = picard.slstm_auto_picard
slstm_picard_next = picard.slstm_picard_next
_PICARD_ADAPT_HEADROOM = picard._PICARD_ADAPT_HEADROOM
_resolve_picard = picard._resolve_picard
_picard_retry_needed = picard._picard_retry_needed
_can_triton_scan = dispatch._can_triton_scan
_can_fuse = dispatch._can_fuse
_pick_auto = dispatch._pick_auto
_fused_error = dispatch._fused_error
_scan_named = dispatch._scan_named
_reverse_scan_named = dispatch._reverse_scan_named
_scan_infer = dispatch._scan_infer
_reverse_scan_infer = dispatch._reverse_scan_infer
_dense_slot_pack = dispatch._dense_slot_pack
_head_slot_pack = dispatch._head_slot_pack
_head_slot_unpack = dispatch._head_slot_unpack

log = logging.getLogger(__name__)

# Pack for the duration of ``_NewtonFixedPoint.apply`` only (forward thread).
# Backward reads ``ctx`` alone — never this pack (autograd may run on another
# worker thread). Overlapping concurrent ``newton_apply`` calls are unsupported;
# no ``threading.Lock`` here (Dynamo cannot trace that context manager).
_fwd_pack: dict[str, object] = {}


class _NewtonFixedPoint(torch.autograd.Function):
    """Eq. 2.6 backward. Module-level so Dynamo does not hit ``__build_class__``.

    Non-tensor state for backward lives on ``ctx`` (legal and thread-safe).
    ``_fwd_pack`` is only read inside ``forward``, then discarded.
    """

    @staticmethod
    def forward(
        ctx, x_in: Tensor, h0_in: Tensor, extra_in: Tensor, *param_tensors: Tensor
    ) -> Tensor:
        del param_tensors
        cell = _fwd_pack["cell"]
        config = _fwd_pack["config"]
        cu_seqlens = _fwd_pack["cu_seqlens"]
        stats = _fwd_pack["stats"]
        has_h0 = bool(_fwd_pack["has_h0"])
        has_extra = bool(_fwd_pack["has_extra"])
        block_table = _fwd_pack["block_table"]
        assert isinstance(cell, nn.Module)
        assert isinstance(config, NewtonConfig)
        h0_fwd = h0_in if has_h0 else None
        extra_fwd = extra_in if has_extra else None
        with torch.no_grad():
            states = _newton_forward(
                cell,
                x_in,
                config,
                h0=h0_fwd,
                extra=extra_fwd,
                stats=stats,  # type: ignore[arg-type]
                cu_seqlens=cu_seqlens,  # type: ignore[arg-type]
                block_table=block_table,  # type: ignore[arg-type]
            )
        # Everything backward needs — on ctx (autograd worker threads safe).
        ctx.cell = cell
        ctx.has_h0 = has_h0
        ctx.has_extra = has_extra
        ctx.recompute = bool(config.recompute)
        # Rematerialize with the same resolved config (incl. fused). Eq. 2.6
        # reverse scan maps fused → triton (no fused reverse kernel).
        ctx.fwd_config = config
        ctx.scan_backend = "triton" if config.scan_backend == "fused" else config.scan_backend
        ctx.jacobian = config.jacobian
        ctx.jac_structure = config.jac_structure
        ctx.has_cu_seqlens = cu_seqlens is not None
        saved_cs = (
            cu_seqlens if isinstance(cu_seqlens, Tensor) else x_in.new_zeros(0, dtype=torch.long)
        )
        if ctx.recompute:
            # Level 2: drop H* from the Function and rematerialize the full trajectory.
            ctx.save_for_backward(x_in, h0_in, extra_in, saved_cs)
        else:
            ctx.save_for_backward(states, x_in, h0_in, extra_in, saved_cs)
        return states

    @staticmethod
    def backward(ctx, grad_states: Tensor):
        if ctx.recompute:
            x_in, h0_in, extra_in, saved_cs = ctx.saved_tensors
            h0_fwd = h0_in if ctx.has_h0 else None
            extra_fwd = extra_in if ctx.has_extra else None
            cs_bwd = saved_cs if ctx.has_cu_seqlens else None
            with torch.no_grad():
                states = _newton_forward(
                    ctx.cell,
                    x_in,
                    ctx.fwd_config,
                    h0=h0_fwd,
                    extra=extra_fwd,
                    stats=None,
                    cu_seqlens=cs_bwd,
                )
        else:
            states, x_in, h0_in, extra_in, saved_cs = ctx.saved_tensors
            h0_fwd = h0_in if ctx.has_h0 else None
            extra_fwd = extra_in if ctx.has_extra else None
            cs_bwd = saved_cs if ctx.has_cu_seqlens else None
        with _newton_precision_region(x_in.device):
            grad_x, param_grads, grad_h0, g_wx = _eq26_vjp(
                ctx.cell,
                states,
                x_in,
                grad_states,
                backend=ctx.scan_backend,
                scaled_window=ctx.fwd_config.scaled_window,
                jacobian=ctx.jacobian,
                jac_structure=ctx.jac_structure,
                h0=h0_fwd,
                extra=extra_fwd,
                cu_seqlens=cs_bwd,
            )
        if not x_in.requires_grad:
            grad_x = None
        if not ctx.has_h0 or not h0_in.requires_grad:
            grad_h0 = None
        if not ctx.has_extra or not extra_in.requires_grad:
            grad_extra = None
        else:
            grad_extra = g_wx
        return (grad_x, grad_h0, grad_extra, *param_grads)


@contextlib.contextmanager
def _newton_precision_region(device: torch.device) -> Iterator[None]:
    """Keep Newton / eq. 2.6 in the tensor dtype under outer ``autocast``.

    AMP would half ``W_x(x)`` while states stay in the module dtype and break
    the VJP dtype check. Disable autocast for the solve; callers that want
    fp16/bf16 Newton put the module and ``x`` in that dtype explicitly.
    """
    if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        with torch.autocast(device_type="cuda", enabled=False):
            yield
        return
    if device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        with torch.autocast(device_type="cpu", enabled=False):
            yield
        return
    yield


def newton_apply(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig | None = None,
    *,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    stats: NewtonStats | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
) -> Tensor:
    """Solve ``F(H)=0`` with Newton + associative scan (Danieli et al. Alg. 1).

    Inner solve is a scan on the local Jacobian monoid. With gradients,
    backward is one reverse scan (eq. 2.6). For train/eval switching use
    :class:`~pararnn.layers.ParaRNN`; call this for custom cells or benches.

    Parameters
    ----------
    cell : nn.Module
        Cell with ``step`` (prefer ``step_with_jacobian``). Fused: ParaGRU,
        ParaLSTM, ParaSLSTM ``mix='diag'|'head'``. Factorized Kronecker:
        ``ParaM2RNN`` (recipe ``max_iters=4``).
    x : Tensor of shape (batch, time, d_in)
        With ``cu_seqlens``, shape ``(1, N, d_in)``.
    config : NewtonConfig, optional
        Defaults to ``NewtonConfig()`` (``K=3``; use ``K=4`` for ``ParaM2RNN``).
    h0 : Tensor, optional
        Paper ``h_0`` (default zeros). Packed: ``(S, ...)``. With
        ``block_table``: pool ``(C, ...)``.
    extra : Tensor, optional
        Additive bias on the input affine, same shape as ``W_x(x)`` /
        ``project_wx(x)``. Forward uses ``pre = W_x(x) + extra``; Autograd
        returns ``∇_{extra} L = ∇_{wx} L``.
    stats : NewtonStats, optional
        Filled in-place with residual / backend info.
    cu_seqlens : Tensor of shape (S + 1,), optional
        Packed-batch offsets; segment heads use ``J=0``.
    block_table : Tensor of shape (batch,) or (S,), optional
        Slot ids into a paged ``h0`` pool (fused inference; no ``chunk_len``).

    Returns
    -------
    H : Tensor of shape (batch, time, *state)
        Solved trajectory (GRU ``d_h``; LSTM ``(2, d_h)``; sLSTM ``(4, d_h)``;
        M²RNN ``(K, V)``).

    Raises
    ------
    NewtonDivergenceError
        ``max |F|`` above ``config.residual_fail``.
    ValueError
        Bad ``block_table`` / backend / chunk combo.

    See Also
    --------
    sequential_apply, ParaRNN, NewtonConfig

    Notes
    -----
    Packed fused diag ParaGRU stays in-kernel; head + ``cu_seqlens`` needs
    ``eager`` (``fused`` raises; ``auto`` remaps). LSTM/sLSTM fused +
    ``cu_seqlens`` falls back to Triton scan. One Newton covers the whole
    context. ``recompute=True`` rematerializes ``H*`` in backward (Level 2).
    """
    config = config or NewtonConfig()
    _validate_config(config)
    requested_k = config.max_iters
    # RWKV-7 Goose is linear in S: no nonlinear fixed point. Redirect before
    # the IFT Autograd.Function so grads are ordinary BPTT through the scan.
    if getattr(cell, "jac_structure", None) == "rwkv7":
        if extra is not None:
            raise TypeError("ParaRWKV7 newton_apply does not accept extra=")
        return _newton_rwkv7(
            cell, x, config, h0=h0, stats=stats, cu_seqlens=cu_seqlens, block_table=block_table
        )
    # max_iters=None → measured K*(T) envelope (or newton_iters_by_t pin table).
    from pararnn.solvers.newton.k_star import resolve_max_iters

    config = resolve_max_iters(cell, x, config)
    assert config.max_iters is not None  # resolved: int pin or auto K*(T)
    if stats is not None:
        stats.requested_max_iters = requested_k
        stats.resolved_max_iters = config.max_iters
    if (
        config.newton_backtrack
        and isinstance(cell, ParaSLSTM)
        and getattr(cell, "mix", None) == "head"
    ):
        return _newton_slstm_head_backtrack(
            cell,
            x,
            config,
            h0=h0,
            extra=extra,
            stats=stats,
            cu_seqlens=cu_seqlens,
            block_table=block_table,
        )
    config = _resolve_backend(cell, x, config, cu_seqlens=cu_seqlens)
    if block_table is not None:
        if config.scan_backend != "fused":
            raise ValueError("block_table newton needs scan_backend='fused' (or auto on CUDA)")
    cs = None
    if cu_seqlens is not None:
        if config.scan_backend == "fused" and not isinstance(cell, ParaGRU):
            if block_table is not None:
                raise ValueError("block_table packed fused is ParaGRU only")
            config = replace(config, scan_backend="triton")
        cs = _prepare_ragged(x, h0, config, cu_seqlens, block_table=block_table)
    params = tuple(cell.parameters())
    has_h0 = h0 is not None
    has_extra = extra is not None
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or (has_h0 and h0.requires_grad)
        or (has_extra and extra.requires_grad)
        or any(p.requires_grad for p in params)
    )
    if block_table is not None and needs_grad:
        raise RuntimeError("block_table newton is inference-only")
    if needs_grad and config.scan_backend == "fused_context_parallel_monoid":
        raise RuntimeError(
            "fused_context_parallel_monoid is forward-only for now "
            "(monoid CP boundary); run under torch.no_grad()"
        )
    with _newton_precision_region(x.device):
        if not needs_grad:
            return _newton_forward(
                cell,
                x,
                config,
                h0=h0,
                extra=extra,
                stats=stats,
                cu_seqlens=cs,
                block_table=block_table,
            )

        h0_leaf = h0 if has_h0 else x.new_zeros(())
        extra_leaf = extra if has_extra else x.new_empty(0)
        _fwd_pack.clear()
        _fwd_pack.update(
            cell=cell,
            config=config,
            cu_seqlens=cs,
            stats=stats,
            has_h0=has_h0,
            has_extra=has_extra,
            block_table=block_table,
            extra=extra if has_extra else None,
        )
        try:
            return _NewtonFixedPoint.apply(x, h0_leaf, extra_leaf, *params)
        finally:
            _fwd_pack.clear()


def _prepare_ragged(
    x: Tensor,
    h0: Tensor | None,
    config: NewtonConfig,
    cu_seqlens: Tensor,
    *,
    block_table: Tensor | None = None,
) -> Tensor:
    if x.shape[0] != 1:
        raise ValueError(f"cu_seqlens packs x with batch=1, got batch={x.shape[0]}")
    cs = validate_cu_seqlens(cu_seqlens, x.shape[1])
    n_seq = int(cs.numel()) - 1
    if h0 is not None and block_table is None and h0.shape[0] != n_seq:
        raise ValueError(f"h0 batch {h0.shape[0]} != n_seq {n_seq}")
    if not torch.compiler.is_compiling() and log.isEnabledFor(logging.DEBUG):
        log.debug(
            "newton_ragged",
            extra={
                "n_seq": n_seq,
                "packed_len": int(x.shape[1]),
                "scan_backend": config.scan_backend,
                "requested_backend": config.scan_backend,
            },
        )
    return cs


def _newton_forward(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    stats: NewtonStats | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
) -> Tensor:
    if config.picard_adapt and isinstance(cell, ParaSLSTM) and not torch.compiler.is_compiling():
        return _newton_forward_picard_adapt(
            cell,
            x,
            config,
            h0=h0,
            extra=extra,
            stats=stats,
            cu_seqlens=cu_seqlens,
            block_table=block_table,
        )
    return _newton_solve(
        cell,
        x,
        config,
        h0=h0,
        extra=extra,
        stats=stats,
        cu_seqlens=cu_seqlens,
        block_table=block_table,
    )


def _newton_solve(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    stats: NewtonStats | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
) -> Tensor:
    if config.scan_backend == "fused_context_parallel_monoid":
        return _newton_fused_context_parallel_monoid(
            cell, x, config, h0=h0, extra=extra, stats=stats, cu_seqlens=cu_seqlens
        )
    if getattr(cell, "jac_structure", None) == "m2rnn":
        if extra is not None:
            raise TypeError("ParaM2RNN factorized Newton does not accept extra=")
        return _newton_m2rnn(
            cell, x, config, h0=h0, stats=stats, cu_seqlens=cu_seqlens, block_table=block_table
        )
    compiling = torch.compiler.is_compiling()
    if config.scan_backend in ("scaled_register", "scaled_parallel"):
        from pararnn.kernels.newton_slstm import slstm_residual_amax
        from pararnn.kernels.slstm_register import register_solve

        wx = _merge_extra(_input_affine(cell, x), extra)
        states = _slstm_newton_guess(cell, x, config, h0=h0, wx=wx)
        r = cell.clipped_r()
        sigmoid = cell.recurrence == "sigmoid"
        history = []
        known = None
        early = not compiling and config.residual_atol is not None
        iters = 0
        while iters < config.max_iters:
            if early:
                res = float(slstm_residual_amax(states, wx, r, h0=h0, eps=cell.eps, sigmoid=sigmoid))
                history.append(res)
                if res < config.residual_atol:
                    known = res
                    iters += 1
                    break
            steps = 1 if early else min(3, config.max_iters - iters)
            states = register_solve(
                states, wx, r, h0, eps=cell.eps, sigmoid=sigmoid, omega=config.omega, steps=steps,
                parallel=config.scan_backend == "scaled_parallel",
                scaled_window=config.scaled_window,
            )
            iters += steps
        if not compiling and (stats is not None or config.residual_fail is not None):
            if known is None:
                known = slstm_residual_amax(states, wx, r, h0=h0, eps=cell.eps, sigmoid=sigmoid)
            _fill_stats(
                cell, x, states, h0, config, iters=iters, stats=stats,
                residual_history=history, known_residual=known, wx=wx,
            )
        return states
    if config.scan_backend == "fused":
        use_early = bool(config.fused_early_exit) and not compiling
        if use_early:
            states, iters_done, history, last_res, wx_ee = _newton_fused_early_exit(
                cell,
                x,
                config,
                h0=h0,
                extra=extra,
                cu_seqlens=cu_seqlens,
                block_table=block_table,
            )
            if last_res is None and (stats is not None or config.residual_fail is not None):
                last_res = _fused_known_residual(
                    cell,
                    x,
                    states,
                    wx_ee,
                    h0=h0,
                    cu_seqlens=cu_seqlens,
                    block_table=block_table,
                )
            _fill_stats(
                cell,
                x,
                states,
                h0,
                config,
                iters=iters_done,
                stats=stats,
                residual_history=history,
                known_residual=last_res,
                cu_seqlens=cu_seqlens,
                block_table=block_table,
                wx=wx_ee,
            )
            return states
        residual_buf: list[float | Tensor] = []
        need_fill = not compiling and (stats is not None or config.residual_fail is not None)
        from pararnn.cells.para_cfc import ParaCfC

        want_res = need_fill and (
            isinstance(cell, ParaCfC)
            or (isinstance(cell, ParaSLSTM) and getattr(cell, "mix", None) == "diag")
        )
        states, wx_fused = _newton_fused(
            cell,
            x,
            config,
            h0=h0,
            extra=extra,
            cu_seqlens=cu_seqlens,
            block_table=block_table,
            residual_max_out=residual_buf if want_res else None,
        )
        if need_fill:
            known = residual_buf[0] if residual_buf else _fused_known_residual(
                cell,
                x,
                states,
                wx_fused,
                h0=h0,
                cu_seqlens=cu_seqlens,
                block_table=block_table,
            )
            _fill_stats(
                cell,
                x,
                states,
                h0,
                config,
                iters=config.max_iters,
                stats=stats,
                known_residual=known,
                cu_seqlens=cu_seqlens,
                block_table=block_table,
                wx=wx_fused,
            )
        return states

    states, iters_done, history, last_res, residual_is_current = _newton_forward_pure(
        cell,
        x,
        config,
        h0=h0,
        extra=extra,
        cu_seqlens=cu_seqlens,
        early_stop=bool(config.residual_atol is not None and not compiling),
    )
    if not compiling:
        _fill_stats(
            cell,
            x,
            states,
            h0,
            config,
            iters=iters_done,
            stats=stats,
            residual_history=history,
            known_residual=last_res if residual_is_current else None,
            cu_seqlens=cu_seqlens,
        )
    return states


def _newton_forward_pure(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    early_stop: bool = False,
) -> tuple[Tensor, int, list[float], float, bool]:
    """Tensor Newton loop. No logging, no ``NewtonStats``, no fused path.

    ``early_stop=False`` (compile / ``residual_atol=None``): fixed ``max_iters``.
    ``early_stop=True``: host ``float(amax)`` + break — eager debug only.
    """
    if config.scan_backend == "context_parallel_sharded" and cu_seqlens is not None:
        raise ValueError(
            "scan_backend='context_parallel_sharded' cannot combine with cu_seqlens"
        )

    wx = _merge_extra(_wx_if_analytic(cell, x, config.jacobian), extra)
    if isinstance(cell, ParaSLSTM):
        states = _slstm_newton_guess(cell, x, config, h0=h0, wx=wx, cu_seqlens=cu_seqlens)
    else:
        h_prev0 = _init_h_prev(cell, x, h0, cu_seqlens=cu_seqlens)
        states, _ = step_and_jacobian(
            cell,
            h_prev0,
            x,
            wx=wx,
            jacobian=config.jacobian,
            jac_structure=config.jac_structure,
        )

    native = cell
    h0_loop = h0
    if config.coords == "log":
        eps = native.eps
        states = slstm_encode_log(states, eps=eps)
        if h0 is None:
            n_h0 = int(cu_seqlens.numel()) - 1 if cu_seqlens is not None else x.shape[0]
            h0_loop = slstm_encode_log(
                x.new_zeros(n_h0, native.state_slots, native.d_h),
                eps=eps,
            )
        else:
            h0_loop = slstm_encode_log(h0, eps=eps)
        cell = SLSTMLogCoords(native)

    structure = config.jac_structure or getattr(cell, "jac_structure", None)
    iters_done = 0
    last_res = float("nan")
    history: list[float] = []
    residual_is_current = False
    atol = config.residual_atol if early_stop else None
    sharded = config.scan_backend == "context_parallel_sharded"
    cp_group = None
    cp_rank = 0
    if sharded:
        import torch.distributed as dist

        from pararnn.solvers.seq_parallel import _exchange_left_boundary, _prepend_sharded

        if dist.is_initialized():
            cp_rank = dist.get_rank()
    for it in range(config.max_iters):
        if sharded:
            left = _exchange_left_boundary(states, h0_loop, cp_group, cp_rank)
            h_prev = _prepend_sharded(states, h0_loop, left, cp_rank)
        else:
            h_prev = _prepend(states, h0_loop, cu_seqlens)
        if (
            config.scan_backend == "scaled_element_triton"
            and isinstance(cell, ParaSLSTM)
            and config.jacobian in ("auto", "analytic")
            and wx is not None
        ):
            from pararnn.kernels.newton_slstm import slstm_block4_jacobian

            pred = torch.empty_like(h_prev, memory_format=torch.contiguous_format)
            jac = slstm_block4_jacobian(
                h_prev, wx, cell.clipped_r(), eps=cell.eps, sigmoid=cell.recurrence == "sigmoid",
                pred_out=pred,
            )
        else:
            pred, jac = step_and_jacobian(
                cell,
                h_prev,
                x,
                wx=wx,
                jacobian=config.jacobian,
                jac_structure=config.jac_structure,
            )
        residual = pred - states
        iters_done = it + 1
        if atol is not None:
            last_res = float(residual.detach().abs().amax())
            if sharded:
                last_res = _all_reduce_max_residual(last_res, residual.device)
            history.append(last_res)
            residual_is_current = True
            if last_res < atol:
                break
        delta = _scan(
            jac, residual, backend=config.scan_backend, structure=structure, cu_seqlens=cu_seqlens
        )
        if states.dtype in (torch.float16, torch.bfloat16):
            states = (states.float() + config.omega * delta.float()).to(states.dtype)
        else:
            states = states + config.omega * delta
        if config.coords == "log":
            states = slstm_clamp_log_coords(states)
        residual_is_current = False
    if config.coords == "log":
        states = slstm_decode_log(states, eps=native.eps)
        residual_is_current = False
    if not early_stop:
        iters_done = config.max_iters
    return states, iters_done, history, last_res, residual_is_current


def _all_reduce_max_residual(res: float, device: torch.device) -> float:
    """Rank-symmetric ``max |F|`` so early-exit collectives stay matched."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return res
    t = torch.tensor([res], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())



def _fill_stats(
    cell: nn.Module,
    x: Tensor,
    states: Tensor,
    h0: Tensor | None,
    config: NewtonConfig,
    *,
    iters: int,
    stats: NewtonStats | None,
    residual_history: list[float] | tuple[float, ...] = (),
    known_residual: float | Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
    wx: Tensor | None = None,
) -> None:
    if torch.compiler.is_compiling():
        return
    if stats is None and config.residual_fail is None:
        return
    h0_use = h0
    if block_table is not None and h0 is not None:
        h0_use = h0.index_select(0, block_table.to(device=h0.device, dtype=torch.long))
    if known_residual is None:
        # Default residual_fail re-evals F(H*) once. Fused ParaCfC / diag
        # ParaSLSTM prefer Triton ``*_residual_amax`` via ``known_residual``.
        # Other cells reuse the fused GEMM when the caller passes ``wx``.
        if config.scan_backend == "context_parallel_sharded":
            import torch.distributed as dist

            from pararnn.solvers.seq_parallel import _exchange_left_boundary, _prepend_sharded

            rank = dist.get_rank() if dist.is_initialized() else 0
            left = _exchange_left_boundary(states, h0_use, None, rank)
            h_prev = _prepend_sharded(states, h0_use, left, rank)
        else:
            h_prev = _prepend(states, h0_use, cu_seqlens)
        if wx is not None:
            pred = cell.step(h_prev, x, wx=wx)
        else:
            pred = cell.step(h_prev, x)
        res = float((pred - states).detach().abs().amax())
        if config.scan_backend == "context_parallel_sharded":
            res = _all_reduce_max_residual(res, states.device)
    elif isinstance(known_residual, Tensor):
        # 0-d (or reduce) CUDA amax — single D2H at the fail/log boundary.
        res = float(known_residual.detach().float().amax().item())
        if config.scan_backend == "context_parallel_sharded":
            res = _all_reduce_max_residual(res, states.device)
    else:
        res = float(known_residual)
        if config.scan_backend == "context_parallel_sharded":
            res = _all_reduce_max_residual(res, states.device)
    hist = tuple(residual_history)
    if stats is not None:
        stats.max_residual = res
        stats.iters = iters
        stats.scan_backend = config.scan_backend
        stats.picard_iters = int(config.picard_iters or 0)
        stats.residual_history = hist
    cap = config.residual_fail
    extra = {
        "max_residual": res,
        "residual_fail": cap,
        "iters": iters,
        "seq_len": int(x.shape[1]),
        "batch": int(x.shape[0]),
        "cell": type(cell).__name__,
        "picard_iters": int(config.picard_iters or 0),
        "scan_backend": config.scan_backend,
        "residual_history": hist[-8:],
    }
    diverged = not math.isfinite(res) or (cap is not None and res > cap)
    if diverged and cap is not None:
        log.error("newton_diverged", extra=extra)
        raise NewtonDivergenceError(
            f"Newton residual {res:.3e} after {iters} iters exceeds residual_fail="
            f"{cap:g} (seq_len={x.shape[1]}, picard={int(config.picard_iters or 0)}, "
            f"history={hist[-8:]!r}). For ParaSLSTM raise picard_iters."
        )
    # Quiet Picard retries set residual_fail=None; warn on the final attempt.
    if (
        cap is not None
        and res > _RESIDUAL_WARN
        and log.isEnabledFor(logging.WARNING)
    ):
        n = extra["warn_count"] = _residual_high_count()
        if n <= 5 or n % 100 == 0:
            log.warning(
                "newton_residual_high max_residual=%.3e picard=%s seq_len=%s "
                "newton_iters=%s n=%s",
                res,
                extra["picard_iters"],
                extra["seq_len"],
                extra["iters"],
                n,
                extra=extra,
            )



def _newton_fused_context_parallel_monoid(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    stats: NewtonStats | None = None,
    cu_seqlens: Tensor | None = None,
) -> Tensor:
    """Two-pass fused CP: concurrent local Newton + monoid AllGather.

    Per Newton iter (all ranks from t=0):
      1. Exchange left state boundary (nonlinear ``h_{t-1}``).
      2. Triton cell+J+local scan → tile monoid ``(P_end, δ_end)``.
      3. AllGather monoids; exclusive prefix → rank carry.
      4. Apply ``δ = P_within @ carry + u`` and ω-update.

    Peak ∝ ``T/world``; wall ≈ fused cost on ``T/world``. Forward-only.
    Diag ParaSLSTM only. Warm-start is boundary-chained windowed Picard on
    long ``T`` (``P=2`` × ``world`` rounds with left-boundary exchange) or
    2-stage monoid on short ``T``; Newton stays at requested ``max_iters``
    (``K=3``).
    """
    import torch.distributed as dist

    from pararnn.kernels.newton_slstm import (
        slstm_fused_cp_downsweep,
        slstm_fused_cp_upsweep,
    )
    from pararnn.solvers.seq_parallel import (
        _all_gather_monoid,
        _apply_block4_carry_exclusive,
        _exchange_left_boundary,
    )

    if cu_seqlens is not None:
        raise ValueError("fused_context_parallel_monoid cannot combine with cu_seqlens")
    if not isinstance(cell, ParaSLSTM) or getattr(cell, "mix", None) != "diag":
        raise TypeError(
            "fused_context_parallel_monoid is ParaSLSTM(mix='diag') only "
            f"(got {type(cell).__name__} mix={getattr(cell, 'mix', None)!r})"
        )
    if not x.is_cuda:
        raise TypeError("fused_context_parallel_monoid needs CUDA")

    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    wx = _merge_extra(_input_affine(cell, x), extra)
    if wx is None:
        raise TypeError("fused_context_parallel_monoid needs cell.W_x")
    r_w = cell.clipped_r()
    eps = float(cell.eps)
    omega = float(config.omega)
    max_iters = int(config.max_iters or 0)
    scan_tile = str(config.scan_tile)
    batch = int(x.shape[0])
    slots = int(getattr(cell, "state_slots", 4))
    d_h = int(cell.d_h)

    states = _slstm_newton_guess(cell, x, config, h0=h0, wx=wx)
    for _it in range(max_iters):
        left = _exchange_left_boundary(states, h0, None, rank)
        pack = slstm_fused_cp_upsweep(
            states,
            wx,
            r_w,
            left,
            eps=eps,
            scan_tile=scan_tile,
            sigmoid=getattr(cell, "recurrence", "exp") == "sigmoid",
        )
        if world == 1:
            carry = None
        else:
            p_list, d_list = _all_gather_monoid(
                pack.p_end, pack.d_end, world, None, needs_grad=False
            )
            carry = _apply_block4_carry_exclusive(
                p_list,
                d_list,
                rank,
                world,
                batch,
                d_h,
                states.device,
                states.dtype,
                needs_grad=False,
            )
        states = slstm_fused_cp_downsweep(states, pack, carry, omega=omega)

    if not torch.compiler.is_compiling() and (
        stats is not None or config.residual_fail is not None
    ):
        left = _exchange_left_boundary(states, h0, None, rank)
        # Residual via one cell.step on the boundary-prepended tile (stats only).
        from pararnn.solvers.seq_parallel import _prepend_sharded

        h_prev = _prepend_sharded(states, h0, left, rank)
        pred = cell.step(h_prev, x, wx=wx)
        known = (pred - states).detach().abs().amax()
        if world > 1 and dist.is_initialized():
            kt = known.detach().float().reshape(())
            dist.all_reduce(kt, op=dist.ReduceOp.MAX)
            known = kt
        _fill_stats(
            cell,
            x,
            states,
            h0,
            config,
            iters=max_iters,
            stats=stats,
            known_residual=known,
            wx=wx,
        )
    return states


def _newton_fused(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
    residual_max_out: list[float | Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Alg. 1 with cell+J+scan in Triton. ``W_x(x)`` is still one PyTorch GEMM.

    Fused kernels are ``pararnn::newton_*_fused`` custom ops (``register_fake``)
    so Dynamo does not trace into Triton. Eq. 2.6 stays on ``_NewtonFixedPoint``.

    ``residual_max_out``: ParaCfC / diag ParaSLSTM — append final ``max |F(H*)|``
    (0-d tensor for SLSTM) so the fail rail / ``NewtonStats`` skip a host
    ``cell.step``.

    Returns
    -------
    states, wx
        Solved trajectory and the input affine reused by ``_fill_stats``.
    """
    wx = _merge_extra(_input_affine(cell, x), extra)
    if wx is None:
        raise TypeError(f"fused Newton needs cell.W_x; got {type(cell).__name__}")
    if not torch.compiler.is_compiling():
        log.debug(
            "newton_fused",
            extra={
                "cell": type(cell).__name__,
                "seq_len": x.shape[1],
                "batch": x.shape[0],
                "d_h": cell.d_h,
                "max_iters": config.max_iters,
                "device": str(x.device),
                "h0": h0 is not None,
                "picard_iters": int(config.picard_iters or 0),
                "scan_tile": config.scan_tile,
                "block_table": block_table is not None,
                "fused_early_exit": config.fused_early_exit,
                "residual_max_out": residual_max_out is not None,
            },
        )
    from pararnn.kernels.fused_newton import fused_newton

    states = fused_newton(
        cell,
        wx,
        max_iters=config.max_iters,
        omega=config.omega,
        h0=h0,
        log_coords=config.coords == "log",
        picard_iters=int(config.picard_iters or 0),
        scan_tile=config.scan_tile,
        cu_seqlens=cu_seqlens,
        block_table=block_table,
        dt=_cfc_dt(cell, x),
        residual_max_out=residual_max_out,
    )
    return states, wx


def _newton_fused_early_exit(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
) -> tuple[Tensor, int, list[float], float | None, Tensor]:
    """Experimental fused path: GPU ``max|r_loc|`` after each cell kernel.

    Stops before the scan/ω update when the Newton residual is already below
    ``residual_atol``. One D2H sync per checked iter (Python ``break``);
    no second ``cell.step``. Variable ``iters`` — train/DDP/compile should
    keep ``fused_early_exit=False``.
    """
    wx = _merge_extra(_input_affine(cell, x), extra)
    if wx is None:
        raise TypeError(f"fused Newton needs cell.W_x; got {type(cell).__name__}")
    atol = config.residual_atol
    if atol is None:
        raise ValueError("fused_early_exit requires residual_atol")
    history: list[float] = []
    iters_done_out: list[int] = []
    from pararnn.kernels.fused_newton import fused_newton

    log.info(
        "newton_fused_early_exit",
        extra={
            "cell": type(cell).__name__,
            "seq_len": int(x.shape[1]),
            "batch": int(x.shape[0]),
            "max_iters": config.max_iters,
            "residual_atol": float(atol),
        },
    )
    states = fused_newton(
        cell,
        wx,
        max_iters=config.max_iters,
        omega=config.omega,
        h0=h0,
        log_coords=config.coords == "log",
        picard_iters=int(config.picard_iters or 0),
        scan_tile=config.scan_tile,
        cu_seqlens=cu_seqlens,
        block_table=block_table,
        early_exit_atol=float(atol),
        residual_history=history,
        iters_done_out=iters_done_out,
        dt=_cfc_dt(cell, x),
    )
    iters_done = int(iters_done_out[0]) if iters_done_out else int(config.max_iters)
    # Only trust history residual when we stopped early (it is max|F| of H*).
    last_res = history[-1] if history and iters_done < int(config.max_iters) else None
    return states, iters_done, history, last_res, wx


def _fused_known_residual(
    cell: nn.Module,
    x: Tensor,
    states: Tensor,
    wx: Tensor | None,
    *,
    h0: Tensor | None,
    cu_seqlens: Tensor | None,
    block_table: Tensor | None,
) -> float | Tensor | None:
    """Cheap fused ``max |F(H*)|`` for ParaCfC / diag ParaSLSTM fail rails.

    Skips the post-solve ``cell.step`` in ``_fill_stats`` when the fail rail
    or ``NewtonStats`` needs a number. Other cells return ``None`` (eager
    residual path keeps reusing ``wx`` when provided). CfC / SLSTM amax
    helpers return a 0-d CUDA tensor; ``_fill_stats`` syncs once via ``.item()``.
    """
    from pararnn.cells.para_cfc import ParaCfC

    if wx is None:
        return None
    if isinstance(cell, ParaCfC):
        from pararnn.kernels.newton_cfc import cfc_residual_amax

        if getattr(cell, "gate_mix", "input") != "input":
            return None
        dt = _cfc_dt(cell, x)
        if dt is None:
            return None
        return cfc_residual_amax(
            states,
            wx,
            cell.clipped_u(),
            dt,
            h0=h0,
            no_gate=getattr(cell, "update", "convex") == "no_gate",
            cu_seqlens=cu_seqlens,
            block_table=block_table,
        )
    if (
        isinstance(cell, ParaSLSTM)
        and getattr(cell, "mix", None) == "diag"
        and getattr(cell, "recurrence", "exp") in ("exp", "sigmoid")
    ):
        from pararnn.kernels.newton_slstm import slstm_residual_amax

        return slstm_residual_amax(
            states,
            wx,
            cell.clipped_r(),
            h0=h0,
            eps=float(cell.eps),
            block_table=block_table,
            sigmoid=getattr(cell, "recurrence", "exp") == "sigmoid",
        )
    return None


def _cfc_fused_known_residual(
    cell: nn.Module,
    x: Tensor,
    states: Tensor,
    wx: Tensor | None,
    *,
    h0: Tensor | None,
    cu_seqlens: Tensor | None,
    block_table: Tensor | None,
) -> float | None:
    """Alias for ``_fused_known_residual`` (older CfC call sites)."""
    return _fused_known_residual(
        cell,
        x,
        states,
        wx,
        h0=h0,
        cu_seqlens=cu_seqlens,
        block_table=block_table,
    )


def _eq26_vjp(
    cell: nn.Module,
    states: Tensor,
    x: Tensor,
    partial: Tensor,
    *,
    backend: str = "eager",
    scaled_window: int = NewtonConfig.scaled_window,
    jacobian: str = "auto",
    jac_structure: str | None = None,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    wx: Tensor | None = None,
) -> tuple[Tensor | None, tuple[Tensor | None, ...], Tensor | None, Tensor | None]:
    """``∇_x L``, per-parameter grads, ``∇_{h0} L``, and ``∇_{wx} L`` (eq. 2.6).

    ``∇_{h0} L = J_0^T μ_0``. Reverse scan over ``H`` starts at t=0; ``J_0``
    is the h0 adjoint. Ragged: one adjoint per sequence start. ``∇_{wx} L``
    matches ``∂L/∂extra`` when the forward used ``pre = W_x(x) + extra``.
    """
    sharded = backend == "context_parallel_sharded"
    _diag_rec = getattr(cell, "recurrence", "exp")
    if (
        not sharded
        and isinstance(cell, ParaSLSTM)
        and cell.mix == "diag"
        and backend in ("triton", "fused", "scaled_register", "scaled_parallel")
        and jacobian in ("auto", "analytic")
        and x.is_cuda
        and cu_seqlens is None
        and _diag_rec in ("exp", "sigmoid")
    ):
        from pararnn.kernels.vjp_slstm_remat import slstm_eq26_remat_vjp
        from pararnn.solvers.vjp import _align_grads, _clip_mask, _linear_vjp

        with torch.no_grad():
            if wx is None:
                wx = _merge_extra(_input_affine(cell, x), extra)
            if wx is None:
                raise TypeError("ParaSLSTM fused reverse needs cell.W_x")
            if backend in ("scaled_register", "scaled_parallel"):
                from pararnn.kernels.slstm_register import register_solve

                g_wx, g_r, h0_vjp = register_solve(
                    states, wx, cell.clipped_r(), h0, eps=cell.eps,
                    sigmoid=_diag_rec == "sigmoid", partial=partial, parallel=backend == "scaled_parallel",
                    scaled_window=scaled_window,
                )
            else:
                g_wx, g_r, h0_vjp = slstm_eq26_remat_vjp(
                    states,
                    wx,
                    cell.clipped_r(),
                    partial,
                    float(cell.eps),
                    sigmoid=_diag_rec == "sigmoid",
                    h0=h0,
                    prepended=False,
                    inplace_dz=True,
                )
        g_r = g_r * _clip_mask(cell.R, cell.max_recurrent_norm)
        grad_x, grad_w, grad_b = _linear_vjp(cell.W_x, x, g_wx)
        grad_x, param_grads = _align_grads(
            cell,
            grad_x,
            {
                "R": g_r,
                "W_x.weight": grad_w,
                "W_x.bias": grad_b,
            },
        )
        grad_h0 = None if h0 is None else h0_vjp
        return grad_x, param_grads, grad_h0, g_wx
    _block_rec = getattr(cell, "recurrence", "exp")
    if (
        not sharded
        and isinstance(cell, ParaSLSTM)
        and cell.mix == "block"
        and getattr(cell, "d_head", None) == 4
        and backend in ("triton", "fused")
        and jacobian in ("auto", "analytic")
        and x.is_cuda
        and cu_seqlens is None
        and _block_rec in ("exp", "sigmoid")
    ):
        from pararnn.kernels.scan_slstm_head import reverse_slstm_head
        from pararnn.kernels.vjp_slstm import slstm_head_recurrence_vjp
        from pararnn.solvers.vjp import _align_grads, _linear_vjp, _spectral_rescale_vjp

        with torch.no_grad():
            if wx is None:
                wx = _merge_extra(_input_affine(cell, x), extra)
            if wx is None:
                raise TypeError("ParaSLSTM head parallel VJP needs cell.W_x")
            b = getattr(cell, "b", None)
            wx_rev = wx if b is None else wx + b.reshape(-1)
            seed = partial if partial.is_contiguous() else partial.contiguous()
            mu, h0_vjp = reverse_slstm_head(
                states,
                wx_rev,
                cell.clipped_r_head(),
                seed,
                float(cell.eps),
                sigmoid=_block_rec == "sigmoid",
                out_in=getattr(cell, "r_layout", "in_out") == "out_in",
                h0=h0,
                prepended=False,
                inplace_mu=seed.dtype == torch.float32,
            )
            g_wx, g_r = slstm_head_recurrence_vjp(
                states,
                wx_rev,
                cell.clipped_r_head(),
                mu,
                n_heads=cell.n_heads,
                d_head=cell.d_head,
                eps=float(cell.eps),
                sigmoid=_block_rec == "sigmoid",
                h0=h0,
                prepended=False,
                inplace_dz=mu.is_contiguous() and mu.dtype == wx_rev.dtype,
            )
        g_r = _spectral_rescale_vjp(cell.R_head, cell.max_recurrent_norm, g_r)
        grad_x, grad_w, grad_b = _linear_vjp(cell.W_x, x, g_wx)
        grad_x, param_grads = _align_grads(
            cell,
            grad_x,
            {
                "R_block": g_r,
                "W_x.weight": grad_w,
                "W_x.bias": grad_b,
            },
        )
        grad_h0 = None if h0 is None else h0_vjp
        return grad_x, param_grads, grad_h0, g_wx
    if sharded and cu_seqlens is not None:
        raise ValueError(
            "scan_backend='context_parallel_sharded' cannot combine with cu_seqlens"
        )
    if sharded:
        import torch.distributed as dist

        from pararnn.solvers.seq_parallel import _exchange_left_boundary, _prepend_sharded

        rank = dist.get_rank() if dist.is_initialized() else 0
        left = _exchange_left_boundary(states, h0, None, rank)
        h_prev = _prepend_sharded(states, h0, left, rank)
    else:
        h_prev = _prepend(states, h0, cu_seqlens)
    if getattr(cell, "jac_structure", None) == "m2rnn" and cu_seqlens is None:
        from pararnn.kernels.newton_m2rnn import m2rnn_t0_vjp, reverse_factor_scan_m2rnn

        wx = _merge_extra(_input_affine(cell, x), extra)
        if wx is None:
            raise TypeError("ParaM2RNN factorized VJP needs cell.W_x")
        with torch.no_grad():
            mu = reverse_factor_scan_m2rnn(cell, h_prev, partial, wx=wx)
            h0_vjp = m2rnn_t0_vjp(cell, h_prev, mu, wx=wx)
        packed = uses_packed_vjp(cell)
        grad_x, param_grads, g_wx = cell_vjp_wx(
            cell, h_prev, x, mu, packed=packed, wx=wx
        )
        grad_h0 = None if h0 is None else h0_vjp
        return grad_x, param_grads, grad_h0, g_wx

    # Factorized reverse for ParaGRU / ParaSLSTM head on CUDA (matches fused forward).
    if (
        isinstance(cell, ParaGRU)
        and cell.mix == "head"
        and backend in ("triton", "fused")
        and cu_seqlens is None
        and jacobian in ("auto", "analytic")
    ):
        wx = _merge_extra(_input_affine(cell, x), extra)
        if wx is None:
            raise TypeError("ParaGRU head factorized VJP needs cell.W_x")
        from pararnn.kernels.newton_gru_head import (
            gru_head_t0_vjp,
            reverse_factor_scan_gru_head,
        )

        with torch.no_grad():
            mu = reverse_factor_scan_gru_head(cell, h_prev, partial, wx=wx)
            h0_vjp = gru_head_t0_vjp(cell, h_prev, mu, wx=wx)
        packed = uses_packed_vjp(cell)
        grad_x, param_grads, g_wx = cell_vjp_wx(
            cell, h_prev, x, mu, packed=packed, wx=wx
        )
        grad_h0 = None if h0 is None else h0_vjp
        return grad_x, param_grads, grad_h0, g_wx

    if (
        isinstance(cell, ParaSLSTM)
        and cell.mix == "block"
        and getattr(cell, "recurrence", "exp") in ("exp", "sigmoid")
        and backend in ("triton", "fused")
        and cu_seqlens is None
        and jacobian in ("auto", "analytic")
    ):
        wx = _merge_extra(_input_affine(cell, x), extra)
        if wx is None:
            raise TypeError("ParaSLSTM head parallel VJP needs cell.W_x")
        if x.is_cuda and getattr(cell, "d_head", None) == 4:
            from pararnn.kernels.scan_slstm_head import reverse_slstm_head

            b = getattr(cell, "b", None)
            wx_rev = wx if b is None else wx + b.reshape(-1)
            with torch.no_grad():
                mu, h0_vjp = reverse_slstm_head(
                    h_prev,
                    wx_rev,
                    cell.clipped_r_head(),
                    partial,
                    float(cell.eps),
                    sigmoid=getattr(cell, "recurrence", "exp") == "sigmoid",
                    out_in=getattr(cell, "r_layout", "in_out") == "out_in",
                )
        else:
            with torch.no_grad():
                _pred, jac = cell.step_with_jacobian(h_prev, x, wx=wx)
                mu = _reverse_scan(
                    jac, partial, backend="eager", structure="head", cu_seqlens=cu_seqlens
                )
                h0_vjp = _t0_state_vjp(jac, mu)
        packed = uses_packed_vjp(cell)
        grad_x, param_grads, g_wx = cell_vjp_wx(
            cell, h_prev, x, mu, packed=packed, wx=wx
        )
        grad_h0 = None if h0 is None else h0_vjp
        return grad_x, param_grads, grad_h0, g_wx

    # ParaCfC gate_mix=input: Triton J rematerialize (skips eager step_with_jacobian).
    from pararnn.cells.para_cfc import ParaCfC

    if (
        isinstance(cell, ParaCfC)
        and getattr(cell, "gate_mix", "input") == "input"
        and getattr(cell, "update", "convex") in ("convex", "no_gate")
        and backend in ("triton", "fused")
        and jacobian in ("auto", "analytic")
        and x.is_cuda
    ):
        from pararnn.cells.para_cfc import split_cfc_input
        from pararnn.kernels.vjp_cfc import cfc_diag_jacobian

        wx = _merge_extra(_input_affine(cell, x), extra)
        if wx is None:
            raise TypeError("ParaCfC fused reverse needs project_wx / W_xb")
        _feat, dt = split_cfc_input(x)
        no_gate = getattr(cell, "update", "convex") == "no_gate"
        with torch.no_grad():
            jac = cfc_diag_jacobian(
                h_prev,
                wx,
                dt.squeeze(-1),
                cell.clipped_u(),
                no_gate=no_gate,
            )
            mu = _reverse_scan(
                jac, partial, backend=backend, structure="diag", cu_seqlens=cu_seqlens
            )
        packed = uses_packed_vjp(cell)
        grad_x, param_grads, g_wx = cell_vjp_wx(
            cell, h_prev, x, mu, packed=packed, wx=wx
        )
        if cu_seqlens is None:
            h0_vjp = _t0_state_vjp(jac, mu)
        else:
            starts = validate_cu_seqlens(cu_seqlens, states.shape[1])[:-1]
            h0_vjp = _state_vjp_at_times(jac, mu, starts.to(device=jac.device))[0]
        grad_h0 = None if h0 is None else h0_vjp
        return grad_x, param_grads, grad_h0, g_wx

    wx = _merge_extra(_wx_if_analytic(cell, x, jacobian), extra)
    structure = jac_structure or getattr(cell, "jac_structure", None)
    with torch.no_grad():
        if (
            backend == "scaled_element_triton"
            and isinstance(cell, ParaSLSTM)
            and jacobian in ("auto", "analytic")
            and wx is not None
        ):
            from pararnn.kernels.newton_slstm import slstm_block4_jacobian

            jac = slstm_block4_jacobian(
                h_prev, wx, cell.clipped_r(), eps=cell.eps, sigmoid=cell.recurrence == "sigmoid",
            )
        else:
            _, jac = step_and_jacobian(
                cell,
                h_prev,
                x,
                wx=wx,
                jacobian=jacobian,
                jac_structure=jac_structure,
            )
        mu = _reverse_scan(
            jac, partial, backend=backend, structure=structure, cu_seqlens=cu_seqlens
        )
    packed = uses_packed_vjp(cell)
    grad_x, param_grads, g_wx = cell_vjp_wx(
        cell, h_prev, x, mu, packed=packed, wx=wx
    )
    if cu_seqlens is None:
        h0_vjp = _t0_state_vjp(jac, mu)
        if sharded:
            import torch.distributed as dist

            # Only global t=0 (rank 0) contributes to ∇_{h0}; other ranks zero.
            if dist.is_initialized() and dist.get_rank() != 0 and h0_vjp is not None:
                h0_vjp = torch.zeros_like(h0_vjp)
    else:
        starts = validate_cu_seqlens(cu_seqlens, states.shape[1])[:-1]
        h0_vjp = _state_vjp_at_times(jac, mu, starts.to(device=jac.device))[0]
    grad_h0 = None if h0 is None else h0_vjp
    return grad_x, param_grads, grad_h0, g_wx



def _init_h_prev(
    cell: nn.Module,
    x: Tensor,
    h0: Tensor | None,
    cu_seqlens: Tensor | None = None,
) -> Tensor:
    """App. A: ``H^0_t = f(h_{t-1}, x_t)`` in parallel; only starts see ``h0``."""
    h_prev0 = _zero_state_like_input(cell, x)
    if cu_seqlens is None:
        if h0 is not None:
            h_prev0[:, 0] = h0
        return h_prev0
    starts = validate_cu_seqlens(cu_seqlens, x.shape[1])[:-1]
    if h0 is not None:
        h_prev0[0, starts] = h0
    return h_prev0


def _prepend(states: Tensor, h0: Tensor | None, cu_seqlens: Tensor | None) -> Tensor:
    if cu_seqlens is None:
        return prepend_state(states, h0)
    return prepend_state_ragged(states, h0, cu_seqlens)


def _merge_extra(wx: Tensor | None, extra: Tensor | None) -> Tensor | None:
    """``pre = W_x(x) + extra``; ``extra is None`` keeps ``wx`` unchanged."""
    if extra is None:
        return wx
    if wx is None:
        return extra
    return wx + extra


def _wx_if_analytic(cell: nn.Module, x: Tensor, jacobian: str) -> Tensor | None:
    """Reuse ``W_x(x)`` only on the analytic-J path (eq. 3.1)."""
    mode = jacobian
    if mode == "auto":
        mode = "analytic" if hasattr(cell, "step_with_jacobian") else "autograd"
    if mode != "analytic":
        return None
    return _input_affine(cell, x)


def _input_affine(cell: nn.Module, x: Tensor) -> Tensor | None:
    """Input affine for Newton; ``project_wx`` when present (CfC: 3-wide pack)."""
    project = getattr(cell, "project_wx", None)
    if callable(project):
        return project(x)
    lin = getattr(cell, "W_x", None)
    if lin is None:
        return None
    return lin(x)


def _cfc_dt(cell: nn.Module, x: Tensor) -> Tensor | None:
    """Per-step Δt ``(B, T)`` for fused ParaCfC; ``None`` for other cells."""
    from pararnn.cells.para_cfc import ParaCfC, split_cfc_input

    if not isinstance(cell, ParaCfC):
        return None
    _feat, dt = split_cfc_input(x)
    return dt.squeeze(-1).contiguous()


def _zero_state_like_input(cell: nn.Module, x: Tensor) -> Tensor:
    """Zeros with a time axis, matching ``step``'s previous-state layout."""
    batch, time, _ = x.shape
    tail = getattr(cell, "state_shape", None)
    if tail is not None:
        return x.new_zeros(batch, time, *tuple(tail))
    d_h = cell.d_h
    slots = getattr(cell, "state_slots", None)
    if slots is None:
        slots = 2 if isinstance(cell, ParaLSTM) else 1
    if slots == 1:
        return x.new_zeros(batch, time, d_h)
    return x.new_zeros(batch, time, slots, d_h)


def _newton_slstm_head_backtrack(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    extra: Tensor | None = None,
    stats: NewtonStats | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
) -> Tensor:
    """Head-sLSTM Newton with per-step ω line search on the fused one-step scan."""
    if cu_seqlens is not None or block_table is not None:
        raise ValueError(
            "ParaSLSTM head line-search Newton is rectangular-batch only "
            "(no cu_seqlens / block_table)"
        )
    if config.coords == "log":
        raise TypeError("newton_backtrack on ParaSLSTM head is native coords only")
    from pararnn.kernels.newton_slstm_head import newton_slstm_head_line_search
    from pararnn.solvers.slstm_picard import slstm_picard_init, slstm_zero_hidden_init

    wx = _merge_extra(_input_affine(cell, x), extra)
    if wx is None:
        raise TypeError("ParaSLSTM head line-search needs cell.W_x")
    picard = int(config.picard_iters or 0)
    if picard:
        guess = slstm_picard_init(cell, wx, h0=h0, n_picard=picard)
    else:
        guess = slstm_zero_hidden_init(wx, eps=cell.eps, h0=h0)
    states = newton_slstm_head_line_search(
        cell,
        wx,
        max_iters=int(config.max_iters),
        omega=float(config.omega),
        h0=h0,
        states=guess,
    )
    if not torch.compiler.is_compiling():
        log.info(
            "newton_slstm_head_backtrack",
            extra={
                "seq_len": int(x.shape[1]),
                "batch": int(x.shape[0]),
                "d_h": int(cell.d_h),
                "max_iters": int(config.max_iters),
                "omega": float(config.omega),
                "picard_iters": picard,
            },
        )
        _fill_stats(
            cell,
            x,
            states,
            h0,
            replace(config, scan_backend="fused"),
            iters=int(config.max_iters),
            stats=stats,
            wx=wx,
        )
    return states


def _newton_m2rnn(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    stats: NewtonStats | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
) -> Tensor:
    """Factorized Kronecker Newton for ``ParaM2RNN`` (no dense ``(KV)²``)."""
    from pararnn.cells.para_m2rnn import ParaM2RNN
    from pararnn.kernels.newton_m2rnn import newton_m2rnn_factorized

    if not isinstance(cell, ParaM2RNN):
        raise TypeError(f"_newton_m2rnn needs ParaM2RNN, got {type(cell).__name__}")
    if cu_seqlens is not None or block_table is not None:
        raise ValueError(
            "ParaM2RNN factorized Newton is rectangular-batch only "
            "(no cu_seqlens / block_table yet)"
        )
    if config.coords == "log":
        raise TypeError("NewtonConfig(coords='log') is ParaSLSTM only")
    # picard_iters>=1 → frozen-W (W=0) warm-start; see m2rnn_frozen_w_scan.
    frozen_w = int(config.picard_iters or 0) > 0

    compiling = torch.compiler.is_compiling()
    history: list[float] = []
    force_eager = config.scan_backend == "eager"
    backend_tag = "fused" if config.scan_backend == "fused" else "factor_m2rnn"
    # Default residual_atol early-stops past K*; fixed over-provisioned K loses
    # to sequential on large KV (wall ≈ K_used × scan).
    states = newton_m2rnn_factorized(
        cell,
        x,
        max_iters=config.max_iters,
        omega=config.omega,
        h0=h0,
        residual_history=None if (compiling or not force_eager) else history,
        force_eager=force_eager,
        residual_atol=None if compiling else config.residual_atol,
        frozen_w_init=frozen_w,
        backtrack=bool(getattr(config, "newton_backtrack", False)),
    )
    if not compiling:
        cfg = replace(config, scan_backend=backend_tag)
        last = history[-1] if history else None
        _fill_stats(
            cell,
            x,
            states,
            h0,
            cfg,
            iters=config.max_iters,
            stats=stats,
            residual_history=history,
            known_residual=last,
        )
    return states


def _newton_rwkv7(
    cell: nn.Module,
    x: Tensor,
    config: NewtonConfig,
    *,
    h0: Tensor | None = None,
    stats: NewtonStats | None = None,
    cu_seqlens: Tensor | None = None,
    block_table: Tensor | None = None,
) -> Tensor:
    """Linear RWKV-7 monoid: associative scan (default) or sequential oracle.

    The map is affine in ``S``. ``scan_backend='eager'`` uses
    ``sequential_apply``; other aliases use ``rwkv7_associative_scan``.
    """
    from pararnn.cells.para_rwkv7 import ParaRWKV7
    from pararnn.kernels.rwkv7_scan import (
        rwkv7_associative_scan,
        rwkv7_build_g,
        rwkv7_outer_vk,
    )
    from pararnn.solvers.sequential import sequential_apply

    if not isinstance(cell, ParaRWKV7):
        raise TypeError(f"_newton_rwkv7 needs ParaRWKV7, got {type(cell).__name__}")
    if cu_seqlens is not None or block_table is not None:
        raise ValueError(
            "ParaRWKV7 scan is rectangular-batch only (no cu_seqlens / block_table yet)"
        )
    if config.coords == "log":
        raise TypeError("NewtonConfig(coords='log') is ParaSLSTM only")

    use_seq = config.scan_backend == "eager"
    if use_seq:
        states = sequential_apply(cell, x, h0)
        backend_tag = "rwkv7_sequential"
    else:
        w, a, kappa, v, k, _r = cell.project(x)
        g = rwkv7_build_g(w, a, kappa)
        u = rwkv7_outer_vk(v, k)
        states = rwkv7_associative_scan(g, u, s0=h0)
        backend_tag = "rwkv7_scan"

    if not torch.compiler.is_compiling():
        if log.isEnabledFor(logging.INFO):
            log.info(
                "rwkv7_linear_redirect",
                extra={
                    "backend": backend_tag,
                    "seq_len": int(x.shape[1]),
                    "batch": int(x.shape[0]),
                    "n_heads": cell.n_heads,
                    "d_head": cell.d_head,
                },
            )
        cfg = replace(config, scan_backend=backend_tag)
        _fill_stats(
            cell,
            x,
            states,
            h0,
            cfg,
            iters=0,
            stats=stats,
            residual_history=[],
            known_residual=0.0,
        )
    return states
