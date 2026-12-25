"""FP32 block Jacobi for the diagonal sLSTM Newton and adjoint systems."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from pararnn.kernels._fused_common import _tanh
from pararnn.kernels.newton_slstm import _slstm_fwd_step_sigmoid, _slstm_pred_j, _slstm_pred_j_sigmoid
from pararnn.kernels.picard_stream import _batch_row
from pararnn.kernels.scaled_scan import _split
from pararnn.kernels.slstm_register import _load4, _store4


@triton.jit
def _action(pred, rhs, x, REVERSE: tl.constexpr, SPARSE: tl.constexpr):
    out = ()
    for i in tl.static_range(4):
        acc = rhs[i]
        for k in tl.static_range(4):
            if REVERSE:
                if not SPARSE or (k != 0 or i != 1) and (k != 1 or i != 0) and (k != 2 or i >= 2):
                    acc += pred[4 + 4 * k + i] * x[k]
            else:
                if not SPARSE or (i != 0 or k != 1) and (i != 1 or k != 0) and (i != 2 or k >= 2):
                    acc += pred[4 + 4 * i + k] * x[k]
        out += (acc,)
    return out


@triton.jit
def _pair_solve(
    pred,
    rhs,
    carry,
    lane,
    BLOCKS: tl.constexpr,
    CHANNELS: tl.constexpr,
    REVERSE: tl.constexpr,
    SPARSE: tl.constexpr = False,
):
    # A sweep propagates the correct incoming boundary by one more block.
    left = ()
    for k in tl.static_range(4):
        left += (tl.where(lane < CHANNELS, carry[k], 0.0),)
    for sweep in tl.static_range(BLOCKS):
        mid = _action(pred[0], rhs[0], left, REVERSE, SPARSE)
        end = _action(pred[1], rhs[1], mid, REVERSE, SPARSE)
        if sweep + 1 < BLOCKS:
            left = ()
            for k in tl.static_range(4):
                prev = tl.gather(end[k], tl.maximum(lane - CHANNELS, 0), 0)
                left += (tl.where(lane < CHANNELS, carry[k], prev),)
    return left, mid, end


@triton.jit
def _align_operand(a, shift):
    # Shift up by at most 96 or down by two normal power-of-two factors.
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
    # Keep room for four additions and preserve small operands before cancellation.
    common = tl.where(common == -1000000000, 0, common - 96)
    total = _align_operand(v, e - common)
    for k in tl.static_range(len(coeff)):
        a, b, power = terms[k]
        total = tl.fma(_align_operand(a, power - common), b, total)
    value, shift = _split(total)
    return value, tl.where(value == 0, 0, common + shift)


@triton.jit
def _scaled_action(pred, rhs, x, REVERSE: tl.constexpr):
    a, b, c, d = x
    if REVERSE:
        return (
            _scaled_row((pred[4], pred[16]), (a, d), rhs[0]),
            _scaled_row((pred[9], pred[17]), (b, d), rhs[1]),
            _scaled_row((pred[6], pred[10], pred[14], pred[18]), x, rhs[2]),
            _scaled_row((pred[7], pred[11], pred[15], pred[19]), x, rhs[3]),
        )
    else:
        return (
            _scaled_row((pred[4], pred[6], pred[7]), (a, c, d), rhs[0]),
            _scaled_row((pred[9], pred[10], pred[11]), (b, c, d), rhs[1]),
            _scaled_row((pred[14], pred[15]), (c, d), rhs[2]),
            _scaled_row((pred[16], pred[17], pred[18], pred[19]), x, rhs[3]),
        )


@triton.jit
def _scaled_solve(pred, rhs, carry, lane, BLOCKS: tl.constexpr, CHANNELS: tl.constexpr, REVERSE: tl.constexpr):
    # Only the first pair has a known left boundary before the sweeps.
    left = ()
    for k in tl.static_range(4):
        left += ((tl.where(lane < CHANNELS, carry[k][0], 0.0), carry[k][1]),)
    index = tl.maximum(lane - CHANNELS, 0)
    for _ in tl.range(1, BLOCKS, num_stages=1, loop_unroll_factor=1):
        mid = _scaled_action(pred[0], rhs[0], left, REVERSE)
        end = _scaled_action(pred[1], rhs[1], mid, REVERSE)
        left = ()
        for k in tl.static_range(4):
            pair = ()
            for j in tl.static_range(2):
                prev = tl.gather(end[k][j], index, 0)
                pair += (tl.where(lane < CHANNELS, carry[k][j], prev),)
            left += (pair,)
    mid = _scaled_action(pred[0], rhs[0], left, REVERSE)
    end = _scaled_action(pred[1], rhs[1], mid, REVERSE)
    boundary = ()
    for k in tl.static_range(4):
        last = 32 - CHANNELS + lane % CHANNELS
        boundary += ((tl.gather(end[k][0], last, 0), tl.gather(end[k][1], last, 0)),)
    # Round only at the interface with FP32 states and gate gradients.
    sol = ()
    for i in tl.static_range(3):
        vector = ()
        for k in tl.static_range(4):
            v, e = (left, mid, end)[i][k]
            vector += (libdevice.ldexp(v, e),)
        sol += (vector,)
    return sol, boundary


@triton.jit
def _outside(x, LO: tl.constexpr, HI: tl.constexpr, UNSIGNED: tl.constexpr = False):
    # Integer comparisons also catch subnormals when FP32 flushes them to zero.
    bits = x.to(tl.int32, bitcast=True) & 0x7fffffff
    if UNSIGNED:
        return (bits != 0) & ((bits - ((127 + LO) << 23)).to(tl.uint32) >= ((HI - LO) << 23))
    return ((bits != 0) & (bits < ((127 + LO) << 23))) | (bits >= ((127 + HI) << 23))


@triton.jit
def _group_outside(values, LO: tl.constexpr, HI: tl.constexpr):
    # Unsigned zero minus one cannot be the minimum if a nonzero operand exists.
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
    DEDUP: tl.constexpr = (VARIANT & 8) != 0
    GROUP: tl.constexpr = (VARIANT & 16) != 0
    SPARSE: tl.constexpr = (VARIANT & 32) != 0
    # Eight steps grow by at most 1025 each, starting below 2**28.
    reject = tl.full((32,), False, tl.int1)
    for k in tl.static_range(4):
        v, e = carry[k]
        if COMPACT:
            reject = reject | (e != 0)
            # The first pair exposes the incoming boundary in candidate[0].
            if not DEDUP or not SPECULATE or Counts is not None:
                reject = reject | _outside(v, -53, 28, UNSIGNED)
        else:
            reject = reject | (e < -52) | (e > 28) | ~(tl.abs(v) < 1.0)
    for i in tl.static_range(2):
        if GROUP:
            reject = reject | _group_outside(rhs[i], -80, 28)
        else:
            for k in tl.static_range(4):
                reject = reject | _outside(rhs[i][k], -80, 28, UNSIGNED)
        coeff = ()
        for j in tl.static_range(16):
            # j_nn is zero or j_cc. j_mm is always zero, one half or one.
            if j != 1 and j != 4 and j != 8 and j != 9 and (not DEDUP or (j != 5 and j != 10)):
                if GROUP:
                    coeff += (pred[i][4 + j],)
                else:
                    reject = reject | _outside(pred[i][4 + j], -27, 8, UNSIGNED)
        if GROUP:
            reject = reject | _group_outside(coeff, -27, 8)

    if SPECULATE and Counts is None:
        attempt = True
    else:
        attempt = tl.max(reject.to(tl.int32), 0) == 0
    if SPECULATE or attempt:
        raw = ()
        for k in tl.static_range(4):
            mantissa, power = carry[k]
            if COMPACT:
                raw += (mantissa,)
            else:
                if SPECULATE:
                    power = tl.where(reject, 0, power)
                raw += (mantissa * ((power + 127) << 23).to(tl.float32, bitcast=True),)
        candidate = _pair_solve(pred, rhs, raw, lane, 4, 8, REVERSE, SPARSE)
        # The last sweep exposes every input to a token, including pair boundaries.
        # Valid products are multiples of 2**(-27-23-53-23) = 2**-126.
        replay = reject if SPECULATE else tl.full((32,), False, tl.int1)
        for i in tl.static_range(2):
            if GROUP:
                replay = replay | _group_outside(candidate[i], -53, 28)
            else:
                for k in tl.static_range(4):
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
        for k in tl.static_range(4):
            x = tl.gather(candidate[2][k], 24 + lane % 8, 0)
            if COMPACT:
                boundary += ((x, tl.full((32,), 0, tl.int32)),)
            else:
                boundary += (_split(x),)
        return candidate, boundary
    else:
        if COMPACT:
            # The nonzero powers left by the slow path already have normalized mantissas.
            normalized = ()
            for k in tl.static_range(4):
                v, e = _split(carry[k][0])
                normalized += ((v, e + carry[k][1]),)
            sol, scaled = _scaled_solve(pred, rhs, normalized, lane, 4, 8, REVERSE)
            boundary = ()
            for k in tl.static_range(4):
                v, e = scaled[k]
                safe = (e >= -52) & (e <= 28) & (tl.abs(v) < 1.0)
                power = tl.where(safe, e, 0)
                raw_value = v * ((power + 127) << 23).to(tl.float32, bitcast=True)
                boundary += ((raw_value, tl.where(safe, 0, e)),)
            return sol, boundary
        else:
            return _scaled_solve(pred, rhs, carry, lane, 4, 8, REVERSE)


@triton.jit
def _gate_vjp(pred, prev, wx, r, mu, eps, SIGMOID: tl.constexpr):
    c, n, _, h = prev
    ri, rf, rz, ro = r
    xi, xf, xz, xo = wx
    mc, mn_adj, mm, mh = mu
    cn, nn, mn, f, alpha = pred[0], pred[1], pred[2], pred[4], pred[14]
    z = _tanh(rz * h + xz)
    o = tl.sigmoid(ro * h + xo)
    ig = tl.exp(ri * h + xi - mn)
    denom = nn if SIGMOID else nn + eps
    dc = mc + mh * (o / denom)
    dn = mn_adj - mh * (o * cn / (denom * denom))
    if SIGMOID:
        dn = tl.where(f * n + ig >= 1.0, dn, 0.0)
    di = (dc * z + dn) * ig
    df = (dc * c + dn * n) * f
    dm = mm - di - df
    di += dm * (1.0 - alpha)
    df += dm * alpha
    if SIGMOID:
        df *= tl.sigmoid(-(rf * h + xf))
    dz = dc * ig * (1.0 - z * z)
    do = mh * (cn / denom) * o * (1.0 - o)
    return di, df, dz, do


@triton.jit(do_not_specialize=["batch"], do_not_specialize_on_alignment=["batch"])
def _jacobi_kernel(
    S,
    WX,
    R,
    H0,
    Partial,
    Out,
    GradR,
    GradH0,
    T,
    eps,
    omega,
    D: tl.constexpr,
    SIGMOID: tl.constexpr,
    BLOCKS: tl.constexpr,
    Raw=None,
    SCALED: tl.constexpr = False,
    GUARD: tl.constexpr = False,
    Counts=None,
    HIDDEN_ONLY: tl.constexpr = False,
    GradBias=None,
    GUARD_VARIANT: tl.constexpr = 0,
    Trace=None,
    batch=None,
):
    if GUARD:
        tl.static_assert(SCALED and BLOCKS == 4)
    CHANNELS: tl.constexpr = 32 // BLOCKS
    lane = tl.arange(0, 32)
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    group = lane // CHANNELS
    channel = lane % CHANNELS
    d = tl.program_id(0) * CHANNELS + channel
    start = b * (4 * D) + d
    base = b * T * (4 * D) + d
    r = _load4(R, d, d < D, D)
    ri, rf, rz, ro = r
    zero = tl.full((32,), 0.0, tl.float32)
    empty = zero, zero, zero, zero
    init = empty if H0 is None else _load4(H0, start, d < D, D)
    if Partial is None:
        carry = empty
    else:
        if HIDDEN_ONLY:
            dy_base = b * T * D + d
            carry = zero, zero, zero, tl.load(Partial + dy_base + (T - 1) * D, d < D, 0.0).to(tl.float32)
        else:
            carry = _load4(Partial, base + (T - 1) * (4 * D), d < D, D)
        gr = empty
        if GradBias is not None:
            gb = empty
            correction = empty
    if GUARD_VARIANT & 2:
        power = tl.full((32,), 0, tl.int32)
        carry = (carry[0], power), (carry[1], power), (carry[2], power), (carry[3], power)
    elif SCALED:
        carry = _split(carry[0]), _split(carry[1]), _split(carry[2]), _split(carry[3])
    for tile in tl.range(0, T, 2 * BLOCKS, num_stages=1):
        pred, rhs, data = (), (), ()
        for i in tl.static_range(2):
            pos = tile + 2 * group + i
            t = pos if Partial is None else T - 1 - pos
            valid = (pos < T) & (d < D)
            off = base + t * (4 * D)
            wx = _load4(WX, off, valid, D)
            xi, xf, xz, xo = wx
            prior = _load4(S, off - 4 * D, valid & (t > 0), D)
            prev = ()
            for k in tl.static_range(4):
                prev += (tl.where(t > 0, prior[k], init[k]),)
            c, n, m, h = prev
            p = (
                _slstm_pred_j_sigmoid(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
                if SIGMOID
                else _slstm_pred_j(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
            )
            pred += (p,)
            if Partial is None:
                cur = _load4(S, off, valid, D)
                v = ()
                for k in tl.static_range(4):
                    v += (p[k] - cur[k],)
                rhs += (v,)
                data += ((off, valid, cur),)
            else:
                if HIDDEN_ONLY:
                    dy = tl.load(Partial + dy_base + (t - 1) * D, valid & (t > 0), 0.0).to(tl.float32)
                    rhs += ((zero, zero, zero, dy),)
                else:
                    rhs += (_load4(Partial, off - 4 * D, valid & (t > 0), D),)
                data += ((off, valid, prev, wx, t),)

        if GUARD:
            trace = None
            if Trace is not None:
                group_id = b * tl.num_programs(0) + tl.program_id(0)
                trace = Trace + group_id * tl.cdiv(T, 8) + tile // 8
            sol, carry = _guarded_solve(
                pred, rhs, carry, lane, Partial is not None, Counts, GUARD_VARIANT, trace
            )
        elif SCALED:
            sol, carry = _scaled_solve(pred, rhs, carry, lane, BLOCKS, CHANNELS, Partial is not None)
        else:
            sol = _pair_solve(pred, rhs, carry, lane, BLOCKS, CHANNELS, Partial is not None)
            carry = ()
            for k in tl.static_range(4):
                carry += (tl.gather(sol[2][k], 32 - CHANNELS + channel, 0),)

        for i in tl.static_range(2):
            off, valid = data[i][0], data[i][1]
            if Partial is None:
                updated = ()
                for k in tl.static_range(4):
                    updated += (data[i][2][k] + omega * sol[i + 1][k],)
                _store4(Out, off, valid, D, updated)
                if Raw is not None:
                    _store4(Raw, off, valid, D, sol[i + 1])
            else:
                prev, wx, t = data[i][2], data[i][3], data[i][4]
                if Raw is not None:
                    _store4(Raw, off, valid, D, sol[i])
                _store4(GradH0, start, valid & (t == 0), D, sol[i + 1])
                gates = _gate_vjp(pred[i], prev, wx, r, sol[i], eps, SIGMOID)
                _store4(Out, off, valid, D, gates)
                acc = ()
                for k in tl.static_range(4):
                    acc += (gr[k] + tl.where(valid, gates[k] * prev[3], 0.0),)
                gr = acc
                if GradBias is not None:
                    # Compensate the long FP32 sums before the short warp and batch reductions.
                    db, loss = (), ()
                    for k in tl.static_range(4):
                        value = tl.where(valid, gates[k], 0.0) - correction[k]
                        total = gb[k] + value
                        db += (total,)
                        loss += ((total - gb[k]) - value,)
                    gb, correction = db, loss
    if Partial is not None:
        cols = tl.program_id(0) * CHANNELS + tl.arange(0, CHANNELS)
        reduced = ()
        for k in tl.static_range(4):
            reduced += (tl.sum(tl.reshape(gr[k], (BLOCKS, CHANNELS)), 0),)
        _store4(GradR, b * (4 * D) + cols, cols < D, D, reduced)
        if GradBias is not None:
            bias = ()
            for k in tl.static_range(4):
                bias += (tl.sum(tl.reshape(gb[k], (BLOCKS, CHANNELS)), 0),)
            _store4(GradBias, b * (4 * D) + cols, cols < D, D, bias)


@triton.jit
def _finish_residual(Peaks, Counters, PairMax, FinalMax, pair, tiles, batch=None):
    # The second 8-channel block finishes the 16-channel group without waiting.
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
            # Nonnegative FP32 values have ordered bit patterns. fmax ignores a
            # lone NaN, while two NaNs must dominate the subsequent amax.
            a = x.to(tl.int32, bitcast=True) & 0x7fffffff
            b = y.to(tl.int32, bitcast=True) & 0x7fffffff
            chosen = tl.maximum(tl.where(a > 0x7f800000, -1, a), tl.where(b > 0x7f800000, -1, b))
            peak = tl.maximum(peak, tl.where(chosen < 0, 0x7fc00000, chosen))
        tl.store(PairMax + pair, tl.max(peak, 0))
        tl.store(Counters + pair, 0)

        # Padded rows return before publishing and must not count towards completion.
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


@triton.jit
def _residual_product(r, h):
    # libdevice.mul_rn emits mul.rn.ftz.f32, which drops subnormal values.
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[r, h],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit(do_not_specialize=["T", "batch"], do_not_specialize_on_alignment=["T", "batch"])
def _newton_g4_kernel(
    S, WX, R, H0, Out, T, eps, omega, D: tl.constexpr, Residual=None, FULL: tl.constexpr = False,
    GUARD_VARIANT: tl.constexpr = 0, Trace=None,
    ResidualCounters=None, PairMax=None, FinalMax=None, batch=None,
):
    lane = tl.arange(0, 32)
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d = tl.program_id(0) * 8 + lane % 8
    base = b * T * (4 * D) + d
    channels = tl.full((32,), True, tl.int1) if FULL else d < D
    ri, rf, rz, ro = _load4(R, d, channels, D)
    zero = tl.full((32,), 0.0, tl.float32)
    z = _split(zero)
    init = (zero, zero, zero, zero) if H0 is None else _load4(H0, b * (4 * D) + d, channels, D)
    if Residual is not None:
        previous = init
        nan = tl.full((32,), float("nan"), tl.float32)
        peak = nan
        if ResidualCounters is not None:
            pair = b * (tl.num_programs(0) // 2) + tl.program_id(0) // 2
            tiles = tl.cdiv(T, 32)
    borders, carries = (), ()
    for k in tl.static_range(3):
        borders += (init,)
        carries += ((z, z, z, z),)
    for tile in tl.range(0, T, 8, num_stages=1):
        pos = tile + 2 * (lane // 8)
        masks = (channels, channels) if FULL else ((pos < T) & channels, (pos + 1 < T) & channels)
        x, state = (), ()
        for i in tl.static_range(2):
            off = base + (pos + i) * (4 * D)
            valid = masks[i]
            x += (_load4(WX, off, valid, D),)
            state += (_load4(S, off, valid, D),)

        # Each Newton stage needs its own previous input and scaled correction.
        for stage in tl.range(3, num_stages=1, loop_unroll_factor=1):
            left, border = (), ()
            for j in tl.static_range(4):
                neighbor = tl.gather(state[1][j], (lane + 24) % 32, 0)
                left += (tl.where(lane < 8, borders[0][j], neighbor),)
                border += (neighbor,)
            borders = (borders[1], borders[2], border)
            pred, rhs = (), ()
            for i in tl.static_range(2):
                prev = left if i == 0 else state[0]
                valid = masks[i]
                c = tl.where(valid, prev[0], 0.0)
                n = tl.where(valid, prev[1], 0.0)
                m = tl.where(valid, prev[2], 0.0)
                h = tl.where(valid, prev[3], 0.0)
                xi, xf, xz, xo = x[i]
                p = _slstm_pred_j_sigmoid(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
                pred += (p,)
                delta = ()
                for j in tl.static_range(4):
                    delta += (p[j] - state[i][j],)
                rhs += (delta,)
            trace = None
            if Trace is not None:
                group_id = b * tl.num_programs(0) + tl.program_id(0)
                trace = Trace + (group_id * tl.cdiv(T, 8) + tile // 8) * 3 + stage
            sol, boundary = _guarded_solve(
                pred, rhs, carries[0], lane, False, None, GUARD_VARIANT, trace
            )
            carries = (carries[1], carries[2], boundary)
            updated = ()
            for i in tl.static_range(2):
                v = ()
                for j in tl.static_range(4):
                    val = state[i][j] + omega * sol[i + 1][j]
                    v += (tl.where(masks[i], val, 0.0),)
                updated += (v,)
            state = updated
        for i in tl.static_range(2):
            _store4(Out, base + (pos + i) * (4 * D), masks[i], D, state[i])

        if Residual is not None:
            # The fourth boundary is for the final trajectory, after all Newton corrections.
            left, last = (), ()
            for j in tl.static_range(4):
                neighbor = tl.gather(state[1][j], (lane + 24) % 32, 0)
                left += (tl.where(lane < 8, previous[j], neighbor),)
                last += (neighbor,)
            previous = last
            for i in tl.static_range(2):
                prev = left if i == 0 else state[0]
                c, n, m, h = prev
                xi, xf, xz, xo = x[i]
                # The reference residual exchanges rounded R*h across warps before adding WX.
                p = _slstm_fwd_step_sigmoid(
                    c, n, m, 1.0, xi, xf, xz, xo,
                    _residual_product(ri, h), _residual_product(rf, h),
                    _residual_product(rz, h), _residual_product(ro, h), eps, 1.0,
                )
                valid = masks[i]
                error = tl.abs(p[0] - state[i][0])
                for j in tl.static_range(1, 4):
                    error = tl.maximum(error, tl.abs(p[j] - state[i][j]))
                peak = tl.maximum(peak, tl.where(valid, error, 0.0))
            # Match the original 32 x 16 max and NaN behavior using pairs of 32 x 8 tiles.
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
                tl.store(Residual + offset, tl.max(peak, 0))
                peak = nan
    if ResidualCounters is not None:
        _finish_residual(Residual, ResidualCounters, PairMax, FinalMax, pair, tiles, batch)
