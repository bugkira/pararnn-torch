"""FP32 G4 Jacobi, guarded Newton and hidden adjoint for canonical 3-slot sLSTM."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from pararnn.kernels.picard_stream import _batch_grid, _batch_row
from pararnn.kernels.scaled_scan import _split
from pararnn.kernels.slstm3_pred import fwd_step3, gate_vjp3, pred_j3
from pararnn.kernels.slstm_block_jacobi import _residual_product
from pararnn.kernels.slstm_register import ResidualWorkspace
from pararnn.layout import SLSTM3_NEG_INF, SLSTM3_SLOTS

_NEG_INF = tl.constexpr(SLSTM3_NEG_INF)


@triton.jit
def _load3(ptr, off, mask, D: tl.constexpr):
    return (
        tl.load(ptr + off, mask, 0.0).to(tl.float32),
        tl.load(ptr + off + D, mask, _NEG_INF).to(tl.float32),
        tl.load(ptr + off + 2 * D, mask, 0.0).to(tl.float32),
    )


@triton.jit
def _store3(ptr, off, mask, D: tl.constexpr, values):
    for k in tl.static_range(3):
        tl.store(ptr + off + k * D, values[k], mask)


@triton.jit
def _action(pred, rhs, x, REVERSE: tl.constexpr):
    out = ()
    for i in tl.static_range(3):
        acc = rhs[i]
        for k in tl.static_range(3):
            if REVERSE:
                acc += pred[3 + 3 * k + i] * x[k]
            else:
                acc += pred[3 + 3 * i + k] * x[k]
        out += (acc,)
    return out


@triton.jit
def _pair_solve(pred, rhs, carry, lane, BLOCKS: tl.constexpr, CHANNELS: tl.constexpr, REVERSE: tl.constexpr):
    left = ()
    for k in tl.static_range(3):
        left += (tl.where(lane < CHANNELS, carry[k], 0.0),)
    for sweep in tl.static_range(BLOCKS):
        mid = _action(pred[0], rhs[0], left, REVERSE)
        end = _action(pred[1], rhs[1], mid, REVERSE)
        if sweep + 1 < BLOCKS:
            left = ()
            for k in tl.static_range(3):
                prev = tl.gather(end[k], tl.maximum(lane - CHANNELS, 0), 0)
                left += (tl.where(lane < CHANNELS, carry[k], prev),)
    return left, mid, end


@triton.jit
def _align_operand(a, shift):
    hi = tl.maximum(-126, tl.minimum(96, shift))
    lo = tl.maximum(-126, tl.minimum(0, shift + 126))
    first = ((hi + 127) << 23).to(tl.float32, bitcast=True)
    second = ((lo + 127) << 23).to(tl.float32, bitcast=True)
    return (a * first) * second


@triton.jit
def _scaled_row(coeff, carry, offset):
    v, e = _split(offset)
    common = tl.where(v == 0, -1000000000, e)
    terms = ()
    for k in tl.static_range(len(coeff)):
        a, p = _split(coeff[k])
        b, q = carry[k]
        common = tl.where((a == 0) | (b == 0), common, tl.maximum(common, p + q))
        terms += ((a, b, p + q),)
    common = tl.where(common == -1000000000, 0, common - 96)
    total = _align_operand(v, e - common)
    for k in tl.static_range(len(coeff)):
        a, b, power = terms[k]
        total = tl.fma(_align_operand(a, power - common), b, total)
    value, shift = _split(total)
    return value, tl.where(value == 0, 0, common + shift)


@triton.jit
def _scaled_action(pred, rhs, x, REVERSE: tl.constexpr):
    if REVERSE:
        return (
            _scaled_row((pred[3], pred[6], pred[9]), x, rhs[0]),
            _scaled_row((pred[4], pred[7], pred[10]), x, rhs[1]),
            _scaled_row((pred[5], pred[8], pred[11]), x, rhs[2]),
        )
    return (
        _scaled_row((pred[3], pred[4], pred[5]), x, rhs[0]),
        _scaled_row((pred[6], pred[7], pred[8]), x, rhs[1]),
        _scaled_row((pred[9], pred[10], pred[11]), x, rhs[2]),
    )


@triton.jit
def _scaled_solve(pred, rhs, carry, lane, BLOCKS: tl.constexpr, CHANNELS: tl.constexpr, REVERSE: tl.constexpr):
    left = ()
    for k in tl.static_range(3):
        left += ((tl.where(lane < CHANNELS, carry[k][0], 0.0), carry[k][1]),)
    index = tl.maximum(lane - CHANNELS, 0)
    for _ in tl.range(1, BLOCKS, num_stages=1, loop_unroll_factor=1):
        mid = _scaled_action(pred[0], rhs[0], left, REVERSE)
        end = _scaled_action(pred[1], rhs[1], mid, REVERSE)
        left = ()
        for k in tl.static_range(3):
            pair = ()
            for j in tl.static_range(2):
                prev = tl.gather(end[k][j], index, 0)
                pair += (tl.where(lane < CHANNELS, carry[k][j], prev),)
            left += (pair,)
    mid = _scaled_action(pred[0], rhs[0], left, REVERSE)
    end = _scaled_action(pred[1], rhs[1], mid, REVERSE)
    boundary = ()
    for k in tl.static_range(3):
        last = 32 - CHANNELS + lane % CHANNELS
        boundary += ((tl.gather(end[k][0], last, 0), tl.gather(end[k][1], last, 0)),)
    sol = ()
    for i in tl.static_range(3):
        vector = ()
        for k in tl.static_range(3):
            v, e = (left, mid, end)[i][k]
            vector += (libdevice.ldexp(v, e),)
        sol += (vector,)
    return sol, boundary


@triton.jit
def _outside(x, LO: tl.constexpr, HI: tl.constexpr, UNSIGNED: tl.constexpr = False):
    bits = x.to(tl.int32, bitcast=True) & 0x7fffffff
    if UNSIGNED:
        return (bits != 0) & ((bits - ((127 + LO) << 23)).to(tl.uint32) >= ((HI - LO) << 23))
    return ((bits != 0) & (bits < ((127 + LO) << 23))) | (bits >= ((127 + HI) << 23))


@triton.jit
def _group_outside(values, LO: tl.constexpr, HI: tl.constexpr):
    low = tl.full((32,), 0xffffffff, tl.uint32)
    high = tl.full((32,), 0, tl.int32)
    for k in tl.static_range(len(values)):
        bits = values[k].to(tl.int32, bitcast=True) & 0x7fffffff
        low = tl.minimum(low, (bits - 1).to(tl.uint32))
        high = tl.maximum(high, bits)
    return (low < (((127 + LO) << 23) - 1)) | (high >= ((127 + HI) << 23))


@triton.jit
def _guarded_solve(pred, rhs, carry, lane, REVERSE: tl.constexpr, Counts, VARIANT: tl.constexpr = 0,
                   Trace=None):
    SPECULATE: tl.constexpr = (VARIANT & 1) != 0
    COMPACT: tl.constexpr = (VARIANT & 2) != 0
    UNSIGNED: tl.constexpr = (VARIANT & 4) != 0
    GROUP: tl.constexpr = (VARIANT & 16) != 0
    reject = tl.full((32,), False, tl.int1)
    for k in tl.static_range(3):
        v, e = carry[k]
        if COMPACT:
            reject = reject | (e != 0)
            if not SPECULATE or Counts is not None:
                reject = reject | _outside(v, -53, 28, UNSIGNED)
        else:
            reject = reject | (e < -52) | (e > 28) | ~(tl.abs(v) < 1.0)
    for i in tl.static_range(2):
        if GROUP:
            reject = reject | _group_outside(rhs[i], -80, 28)
        else:
            for k in tl.static_range(3):
                reject = reject | _outside(rhs[i][k], -80, 28, UNSIGNED)
        coeff = ()
        for j in tl.static_range(9):
            if GROUP:
                coeff += (pred[i][3 + j],)
            else:
                reject = reject | _outside(pred[i][3 + j], -27, 8, UNSIGNED)
        if GROUP:
            reject = reject | _group_outside(coeff, -27, 8)

    if SPECULATE and Counts is None:
        attempt = True
    else:
        attempt = tl.max(reject.to(tl.int32), 0) == 0
    if SPECULATE or attempt:
        raw = ()
        for k in tl.static_range(3):
            mantissa, power = carry[k]
            if COMPACT:
                raw += (mantissa,)
            else:
                if SPECULATE:
                    power = tl.where(reject, 0, power)
                raw += (mantissa * ((power + 127) << 23).to(tl.float32, bitcast=True),)
        candidate = _pair_solve(pred, rhs, raw, lane, 4, 8, REVERSE)
        replay = reject if SPECULATE else tl.full((32,), False, tl.int1)
        for i in tl.static_range(2):
            if GROUP:
                replay = replay | _group_outside(candidate[i], -53, 28)
            else:
                for k in tl.static_range(3):
                    replay = replay | _outside(candidate[i][k], -53, 28, UNSIGNED)
        fast = tl.max(replay.to(tl.int32), 0) == 0
    else:
        candidate = (rhs[0], rhs[0], rhs[0])
        fast = attempt

    if Counts is not None:
        tl.atomic_add(Counts + attempt.to(tl.int32) + fast.to(tl.int32), 1)
    if Trace is not None:
        tl.store(Trace, fast.to(tl.int32))
    if fast:
        boundary = ()
        for k in tl.static_range(3):
            x = tl.gather(candidate[2][k], 24 + lane % 8, 0)
            if COMPACT:
                boundary += ((x, tl.full((32,), 0, tl.int32)),)
            else:
                boundary += (_split(x),)
        return candidate, boundary
    else:
        if COMPACT:
            normalized = ()
            for k in tl.static_range(3):
                v, e = _split(carry[k][0])
                normalized += ((v, e + carry[k][1]),)
            sol, scaled = _scaled_solve(pred, rhs, normalized, lane, 4, 8, REVERSE)
            boundary = ()
            for k in tl.static_range(3):
                v, e = scaled[k]
                safe = (e >= -52) & (e <= 28) & (tl.abs(v) < 1.0)
                power = tl.where(safe, e, 0)
                raw_value = v * ((power + 127) << 23).to(tl.float32, bitcast=True)
                boundary += ((raw_value, tl.where(safe, 0, e)),)
            return sol, boundary
        else:
            return _scaled_solve(pred, rhs, carry, lane, 4, 8, REVERSE)


@triton.jit
def _finish_residual3(Peaks, Counters, PairMax, FinalMax, pair, tiles, batch=None):
    # A lone NaN in either half of the pair must dominate the residual maximum.
    tl.debug_barrier()
    ticket = tl.atomic_add(Counters + pair, 1, sem="acq_rel", scope="gpu")
    tl.debug_barrier()
    if ticket == 1:
        col = tl.arange(0, 128)
        peak = tl.full((128,), 0, tl.int32)
        for start in tl.range(0, tiles, 128, num_stages=1):
            index = start + col
            pos = (pair * tiles + index) * 2
            x = tl.load(Peaks + pos, index < tiles, 0.0, cache_modifier=".cg")
            y = tl.load(Peaks + pos + 1, index < tiles, 0.0, cache_modifier=".cg")
            a = x.to(tl.int32, bitcast=True) & 0x7fffffff
            b = y.to(tl.int32, bitcast=True) & 0x7fffffff
            nan = (a > 0x7f800000) | (b > 0x7f800000)
            chosen = tl.maximum(a, b)
            peak = tl.maximum(peak, tl.where(nan, 0x7fc00000, chosen))
        tl.store(PairMax + pair, tl.max(peak, 0))
        tl.store(Counters + pair, 0)

        rows = tl.num_programs(1) if batch is None else batch
        pairs = rows.to(tl.int64) * (tl.num_programs(0) // 2)
        tl.debug_barrier()
        last = tl.atomic_add(Counters + pairs, 1, sem="acq_rel", scope="gpu")
        tl.debug_barrier()
        if last == pairs - 1:
            maximum = tl.full((128,), 0, tl.int32)
            for base in tl.range(0, pairs, 128, num_stages=1):
                offset = base + col
                value = tl.load(PairMax + offset, offset < pairs, 0, cache_modifier=".cg")
                maximum = tl.maximum(maximum, value)
            tl.store(FinalMax, tl.max(maximum, 0).to(tl.float32, bitcast=True))
            tl.store(Counters + pairs, 0)


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _jacobi3_kernel(
    S, WX, R, H0, Partial, Out, GradR, GradH0, T, omega, D: tl.constexpr,
    GUARD_VARIANT: tl.constexpr = 0, GradBias=None, batch=None,
):
    CHANNELS: tl.constexpr = 8
    lane = tl.arange(0, 32)
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    group = lane // CHANNELS
    channel = lane % CHANNELS
    d = tl.program_id(0) * CHANNELS + channel
    start = b * (3 * D) + d
    base = b * T * (3 * D) + d
    r = (
        tl.load(R + d, d < D, 0.0),
        tl.load(R + D + d, d < D, 0.0),
        tl.load(R + 2 * D + d, d < D, 0.0),
        tl.load(R + 3 * D + d, d < D, 0.0),
    )
    zero = tl.full((32,), 0.0, tl.float32)
    neg = tl.full((32,), _NEG_INF, tl.float32)
    init = (zero, neg, zero) if H0 is None else _load3(H0, start, d < D, D)
    dy_base = b * T * D + d
    carry = (
        zero,
        zero,
        tl.load(Partial + dy_base + (T - 1) * D, d < D, 0.0).to(tl.float32),
    )
    gr = (zero, zero, zero, zero)
    if GradBias is not None:
        gb = (zero, zero, zero, zero)
        correction = (zero, zero, zero, zero)
    if GUARD_VARIANT & 2:
        power = tl.full((32,), 0, tl.int32)
        carry = (carry[0], power), (carry[1], power), (carry[2], power)
    else:
        carry = _split(carry[0]), _split(carry[1]), _split(carry[2])
    for tile in tl.range(0, T, 8, num_stages=1):
        pred, rhs, data = (), (), ()
        for i in tl.static_range(2):
            pos = tile + 2 * group + i
            t = T - 1 - pos
            valid = (pos < T) & (d < D)
            off = base + t * (3 * D)
            wx = (
                tl.load(WX + (b * T + t) * (4 * D) + d, valid, 0.0),
                tl.load(WX + (b * T + t) * (4 * D) + D + d, valid, 0.0),
                tl.load(WX + (b * T + t) * (4 * D) + 2 * D + d, valid, 0.0),
                tl.load(WX + (b * T + t) * (4 * D) + 3 * D + d, valid, 0.0),
            )
            prior = _load3(S, off - 3 * D, valid & (t > 0), D)
            prev = ()
            for k in tl.static_range(3):
                prev += (tl.where(t > 0, prior[k], init[k]),)
            c, nu, h = prev
            xi, xf, xz, xo = wx
            p = pred_j3(c, nu, h, xi, xf, xz, xo, r[0], r[1], r[2], r[3])
            pred += (p,)
            dy = tl.load(Partial + dy_base + (t - 1) * D, valid & (t > 0), 0.0).to(tl.float32)
            rhs += ((zero, zero, dy),)
            data += ((off, valid, prev, wx, t),)

        sol, carry = _guarded_solve(pred, rhs, carry, lane, True, None, GUARD_VARIANT, None)
        for i in tl.static_range(2):
            off, valid = data[i][0], data[i][1]
            prev, wx, t = data[i][2], data[i][3], data[i][4]
            wx_off = (b * T + t) * (4 * D) + d
            tl.store(GradH0 + start, sol[i + 1][0], valid & (t == 0))
            tl.store(GradH0 + start + D, sol[i + 1][1], valid & (t == 0))
            tl.store(GradH0 + start + 2 * D, sol[i + 1][2], valid & (t == 0))
            gates = gate_vjp3(prev, wx, r, sol[i])
            for k in tl.static_range(4):
                tl.store(Out + wx_off + k * D, gates[k], valid)
            acc = ()
            for k in tl.static_range(4):
                acc += (gr[k] + tl.where(valid, gates[k] * prev[2], 0.0),)
            gr = acc
            if GradBias is not None:
                db, loss = (), ()
                for k in tl.static_range(4):
                    value = tl.where(valid, gates[k], 0.0) - correction[k]
                    total = gb[k] + value
                    db += (total,)
                    loss += ((total - gb[k]) - value,)
                gb, correction = db, loss
    cols = tl.program_id(0) * CHANNELS + tl.arange(0, CHANNELS)
    reduced = ()
    for k in tl.static_range(4):
        reduced += (tl.sum(tl.reshape(gr[k], (4, CHANNELS)), 0),)
    for k in tl.static_range(4):
        tl.store(GradR + b * (4 * D) + k * D + cols, reduced[k], cols < D)
    if GradBias is not None:
        for k in tl.static_range(4):
            bias = tl.sum(tl.reshape(gb[k], (4, CHANNELS)), 0)
            tl.store(GradBias + b * (4 * D) + k * D + cols, bias, cols < D)


@triton.jit(do_not_specialize=["T", "batch"], do_not_specialize_on_alignment=["T", "batch"])
def _newton_g4_3_kernel(
    S, WX, R, H0, Out, T, omega, D: tl.constexpr, Residual=None, FULL: tl.constexpr = False,
    GUARD_VARIANT: tl.constexpr = 0, ResidualCounters=None, PairMax=None, FinalMax=None, batch=None,
):
    lane = tl.arange(0, 32)
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d = tl.program_id(0) * 8 + lane % 8
    base = b * T * (3 * D) + d
    wx_base = b * T * (4 * D) + d
    channels = tl.full((32,), True, tl.int1) if FULL else d < D
    ri = tl.load(R + d, channels, 0.0)
    rf = tl.load(R + D + d, channels, 0.0)
    rz = tl.load(R + 2 * D + d, channels, 0.0)
    ro = tl.load(R + 3 * D + d, channels, 0.0)
    zero = tl.full((32,), 0.0, tl.float32)
    neg = tl.full((32,), _NEG_INF, tl.float32)
    z = _split(zero)
    init = (zero, neg, zero) if H0 is None else _load3(H0, b * (3 * D) + d, channels, D)
    if Residual is not None:
        previous = init
        nan = tl.full((32,), float("nan"), tl.float32)
        peak = zero
        hit_nan = tl.full((32,), False, tl.int1)
        if ResidualCounters is not None:
            pair = b * (tl.num_programs(0) // 2) + tl.program_id(0) // 2
            tiles = tl.cdiv(T, 32)
    borders, carries = (), ()
    for k in tl.static_range(3):
        borders += (init,)
        carries += ((z, z, z),)
    for tile in tl.range(0, T, 8, num_stages=1):
        pos = tile + 2 * (lane // 8)
        masks = (channels, channels) if FULL else ((pos < T) & channels, (pos + 1 < T) & channels)
        x, state = (), ()
        for i in tl.static_range(2):
            off = base + (pos + i) * (3 * D)
            wx_off = wx_base + (pos + i) * (4 * D)
            valid = masks[i]
            x += ((
                tl.load(WX + wx_off, valid, 0.0),
                tl.load(WX + wx_off + D, valid, 0.0),
                tl.load(WX + wx_off + 2 * D, valid, 0.0),
                tl.load(WX + wx_off + 3 * D, valid, 0.0),
            ),)
            state += (_load3(S, off, valid, D),)

        for stage in tl.range(3, num_stages=1, loop_unroll_factor=1):
            left, border = (), ()
            for j in tl.static_range(3):
                neighbor = tl.gather(state[1][j], (lane + 24) % 32, 0)
                left += (tl.where(lane < 8, borders[0][j], neighbor),)
                border += (neighbor,)
            borders = (borders[1], borders[2], border)
            pred, rhs = (), ()
            for i in tl.static_range(2):
                prev = left if i == 0 else state[0]
                valid = masks[i]
                c = tl.where(valid, prev[0], 0.0)
                nu = tl.where(valid, prev[1], 0.0)
                h = tl.where(valid, prev[2], 0.0)
                xi, xf, xz, xo = x[i]
                p = pred_j3(c, nu, h, xi, xf, xz, xo, ri, rf, rz, ro)
                pred += (p,)
                delta = ()
                for j in tl.static_range(3):
                    delta += (p[j] - state[i][j],)
                rhs += (delta,)
            sol, boundary = _guarded_solve(pred, rhs, carries[0], lane, False, None, GUARD_VARIANT, None)
            carries = (carries[1], carries[2], boundary)
            updated = ()
            for i in tl.static_range(2):
                v = ()
                for j in tl.static_range(3):
                    val = state[i][j] + omega * sol[i + 1][j]
                    v += (tl.where(masks[i], val, 0.0),)
                updated += (v,)
            state = updated
        for i in tl.static_range(2):
            _store3(Out, base + (pos + i) * (3 * D), masks[i], D, state[i])

        if Residual is not None:
            left, last = (), ()
            for j in tl.static_range(3):
                neighbor = tl.gather(state[1][j], (lane + 24) % 32, 0)
                left += (tl.where(lane < 8, previous[j], neighbor),)
                last += (neighbor,)
            previous = last
            for i in tl.static_range(2):
                prev = left if i == 0 else state[0]
                c, nu, h = prev
                xi, xf, xz, xo = x[i]
                p = fwd_step3(
                    c, nu, 1.0, xi, xf, xz, xo,
                    _residual_product(ri, h), _residual_product(rf, h),
                    _residual_product(rz, h), _residual_product(ro, h),
                )
                valid = masks[i]
                error = tl.abs(p[0] - state[i][0])
                for j in tl.static_range(1, 3):
                    error = tl.maximum(error, tl.abs(p[j] - state[i][j]))
                state_nan = (state[i][0] != state[i][0]) | (state[i][1] != state[i][1]) | (state[i][2] != state[i][2])
                hit_nan = hit_nan | (valid & ((error != error) | state_nan | (p[0] != p[0])))
                peak = tl.maximum(peak, tl.where(valid & (error == error), error, 0.0))
            flush = tile % 32 == 24
            if not FULL:
                flush = flush | (tile + 8 >= T)
            if flush:
                if ResidualCounters is not None:
                    offset = (pair * tiles + tile // 32) * 2 + tl.program_id(0) % 2
                else:
                    offset = (b * tl.cdiv(T, 32) + tile // 32) * (2 * tl.cdiv(D, 16)) + tl.program_id(0)
                if not FULL:
                    if tile % 32 != 24:
                        peak = tl.maximum(peak, zero)
                stored = tl.max(peak, 0)
                stored = tl.where(tl.max(hit_nan.to(tl.int32), 0) != 0, float("nan"), stored)
                tl.store(Residual + offset, stored)
                peak = zero
                hit_nan = tl.full((32,), False, tl.int1)
    if ResidualCounters is not None:
        _finish_residual3(Residual, ResidualCounters, PairMax, FinalMax, pair, tiles, batch)


def g4_newton_solve(states, wx, r, h0, *, eps, omega=1.0, residual_workspace=None, guard_variant=59):
    """Three guarded Newton steps on a `[B,T,3,D]` trajectory. Returns states and residual."""
    b, t, slots, d = states.shape
    if slots != SLSTM3_SLOTS or not t or wx.shape != (b, t, 4 * d) or r.shape != (4, d):
        raise ValueError("Expected nonempty three-slot diagonal sLSTM inputs")
    if h0 is not None and h0.shape != (b, SLSTM3_SLOTS, d):
        raise ValueError("Expected h0 of shape (B,3,H)")
    for x in (states, wx, r, h0):
        if x is not None and (not x.is_cuda or x.device != states.device or x.dtype != torch.float32):
            raise ValueError("Three-slot Newton requires FP32 tensors on one CUDA device")
    if residual_workspace is not None and not isinstance(residual_workspace, ResidualWorkspace):
        raise TypeError("Expected a ResidualWorkspace")
    out = states.new_empty(states.shape)
    with torch.cuda.device(states.device):
        peaks = counters = partial_max = maximum = None
        grid_d = triton.cdiv(d, 8)
        tiles, pairs = triton.cdiv(t, 32), triton.cdiv(d, 16)
        grid_d = 2 * pairs
        if residual_workspace is None:
            peaks = wx.new_empty((b, tiles, pairs, 2))
        else:
            counters = residual_workspace._for(wx)
            peaks = wx.new_empty((b, pairs, tiles, 2))
            partial_max = wx.new_empty((b, pairs), dtype=torch.int32)
            maximum = wx.new_empty(())
        _newton_g4_3_kernel[_batch_grid(grid_d, b)](
            states.contiguous(), wx.contiguous(), r.contiguous(),
            None if h0 is None else h0.contiguous(), out, t, float(omega), d, peaks,
            GUARD_VARIANT=guard_variant,
            ResidualCounters=counters, PairMax=partial_max, FinalMax=maximum, batch=b,
            FULL=t % 32 == 0 and d % 16 == 0, num_warps=1, num_stages=1,
            ptx_options="--warn-on-spills --warning-as-error",
        )
    if maximum is not None:
        return out, maximum
    return out, peaks.amax()
