"""Single-warp FP32 Newton solver for diagonal sigmoid sLSTM."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from pararnn.kernels.newton_slstm import _slstm_fwd_step_sigmoid, _slstm_pred_j_sigmoid
from pararnn.kernels.picard_stream import _batch_grid, _batch_row
from pararnn.kernels.scaled_scan import _split
from pararnn.kernels.slstm_block_jacobi import (
    _action, _group_outside, _outside, _residual_product, _scaled_action,
)
from pararnn.kernels.slstm_register import _load4, _store4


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
        end = left
        states = (left,)
        for step in tl.static_range(len(rhs)):
            end = _action(pred[step], rhs[step], end, REVERSE, SPARSE)
            states += (end,)
        if sweep + 1 < BLOCKS:
            left = ()
            for k in tl.static_range(4):
                prev = tl.gather(end[k], tl.maximum(lane - CHANNELS, 0), 0)
                left += (tl.where(lane < CHANNELS, carry[k], prev),)
    return states


@triton.jit
def _scaled_solve(pred, rhs, carry, lane, BLOCKS: tl.constexpr, CHANNELS: tl.constexpr, REVERSE: tl.constexpr):
    # Only the first pair has a known left boundary before the sweeps.
    left = ()
    for k in tl.static_range(4):
        left += ((tl.where(lane < CHANNELS, carry[k][0], 0.0), carry[k][1]),)
    index = tl.maximum(lane - CHANNELS, 0)
    for _ in tl.range(1, BLOCKS, num_stages=1, loop_unroll_factor=1):
        end = left
        for step in tl.static_range(len(rhs)):
            end = _scaled_action(pred[step], rhs[step], end, REVERSE)
        left = ()
        for k in tl.static_range(4):
            pair = ()
            for j in tl.static_range(2):
                prev = tl.gather(end[k][j], index, 0)
                pair += (tl.where(lane < CHANNELS, carry[k][j], prev),)
            left += (pair,)
    end = left
    states = (left,)
    for step in tl.static_range(len(rhs)):
        end = _scaled_action(pred[step], rhs[step], end, REVERSE)
        states += (end,)
    boundary = ()
    for k in tl.static_range(4):
        last = 32 - CHANNELS + lane % CHANNELS
        boundary += ((tl.gather(end[k][0], last, 0), tl.gather(end[k][1], last, 0)),)
    # Round only at the interface with FP32 states and gate gradients.
    sol = ()
    for i in tl.static_range(len(states)):
        vector = ()
        for k in tl.static_range(4):
            v, e = states[i][k]
            vector += (libdevice.ldexp(v, e),)
        sol += (vector,)
    return sol, boundary


@triton.jit
def _guarded_solve(pred, rhs, carry, lane, REVERSE: tl.constexpr, Counts, VARIANT: tl.constexpr = 0,
                   Trace=None, GROUPS: tl.constexpr = 4):
    SPECULATE: tl.constexpr = (VARIANT & 1) != 0
    COMPACT: tl.constexpr = (VARIANT & 2) != 0
    UNSIGNED: tl.constexpr = (VARIANT & 4) != 0
    DEDUP: tl.constexpr = (VARIANT & 8) != 0
    GROUP: tl.constexpr = (VARIANT & 16) != 0
    SPARSE: tl.constexpr = (VARIANT & 32) != 0
    STRIDE: tl.constexpr = 32 // GROUPS
    WINDOW: tl.constexpr = GROUPS * len(rhs)
    # Bound growth by 2**28 * (1 + 4*2**HI)**WINDOW below 2**127.
    HI: tl.constexpr = 8 if WINDOW <= 8 else (4 if WINDOW == 16 else 0)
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
    for i in tl.static_range(len(rhs)):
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
                    reject = reject | _outside(pred[i][4 + j], -27, HI, UNSIGNED)
        if GROUP:
            reject = reject | _group_outside(coeff, -27, HI)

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
        candidate = _pair_solve(pred, rhs, raw, lane, GROUPS, STRIDE, REVERSE, SPARSE)
        # The last sweep exposes every input to a token, including pair boundaries.
        # Valid products are multiples of 2**(-27-23-53-23) = 2**-126.
        replay = reject if SPECULATE else tl.full((32,), False, tl.int1)
        for i in tl.static_range(len(rhs)):
            if GROUP:
                replay = replay | _group_outside(candidate[i], -53, 28)
            else:
                for k in tl.static_range(4):
                    replay = replay | _outside(candidate[i][k], -53, 28, UNSIGNED)
        fast = tl.max(replay.to(tl.int32), 0) == 0
    else:
        candidate = (rhs[0],) + rhs
        fast = attempt

    if Counts is not None:
        tl.atomic_add(Counts + attempt.to(tl.int32) + fast.to(tl.int32), 1)
    if Trace is not None:
        tl.store(Trace, fast.to(tl.int32))
    if fast:
        boundary = ()
        for k in tl.static_range(4):
            x = tl.gather(candidate[len(rhs)][k], 32 - STRIDE + lane % STRIDE, 0)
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
            sol, scaled = _scaled_solve(pred, rhs, normalized, lane, GROUPS, STRIDE, REVERSE)
            boundary = ()
            for k in tl.static_range(4):
                v, e = scaled[k]
                safe = (e >= -52) & (e <= 28) & (tl.abs(v) < 1.0)
                power = tl.where(safe, e, 0)
                raw_value = v * ((power + 127) << 23).to(tl.float32, bitcast=True)
                boundary += ((raw_value, tl.where(safe, 0, e)),)
            return sol, boundary
        else:
            return _scaled_solve(pred, rhs, carry, lane, GROUPS, STRIDE, REVERSE)


@triton.jit
def _finish_residual(Peaks, Counters, PairMax, FinalMax, pair, tiles, batch=None, PARTS: tl.constexpr = 2, SINGLE: tl.constexpr = False):
    # The last arriving warp finishes its 16-channel group.
    tl.debug_barrier()
    if SINGLE:
        ticket = 1
    else:
        ticket = tl.atomic_add(Counters + pair, 1, sem="acq_rel", scope="gpu")
        tl.debug_barrier()
    if ticket == PARTS - 1:
        col = tl.arange(0, 128)
        if PARTS == 2:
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
        else:
            WIDTH: tl.constexpr = 128 // PARTS
            peak = tl.full((WIDTH,), 0, tl.int32)
            for start in tl.range(0, tiles, WIDTH, num_stages=1):
                index = start + col // PARTS
                pos = (pair * tiles + start) * PARTS + col
                x = tl.load(Peaks + pos, index < tiles, 0.0, cache_modifier=".cg")
                # Ignore isolated NaNs within a tile. All-NaN tiles dominate amax.
                a = x.to(tl.int32, bitcast=True) & 0x7fffffff
                valid = tl.where(a > 0x7f800000, -1, a)
                chosen = tl.max(tl.reshape(valid, (WIDTH, PARTS)), 1)
                peak = tl.maximum(peak, tl.where(chosen < 0, 0x7fc00000, chosen))
        tl.store(PairMax + pair, tl.max(peak, 0))
        tl.store(Counters + pair, 0)

        # Padded rows return before publishing and must not count towards completion.
        rows = tl.num_programs(1) if batch is None else batch
        groups = tl.num_programs(0) if SINGLE else tl.num_programs(0) // PARTS
        pairs = rows.to(tl.int64) * groups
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
def _shared_base(lane, SIZE: tl.constexpr):
    # One warp per block. Each lane reads only its own aligned 16-byte records.
    # A named static symbol keeps this storage separate from Triton's dynamic scratch.
    return tl.inline_asm_elementwise(
        f"""{{
            .shared .align 16 .b8 g4_slots[{SIZE}];
            mov.u32 $0, g4_slots;
            mad.lo.u32 $0, $1, 16, $0;
        }}""",
        constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _save4(address, values):
    tl.inline_asm_elementwise(
        "st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.b32 $0, 0;",
        constraints="=r,r,r,r,r,r",
        args=[address, values[0].to(tl.int32, bitcast=True), values[1].to(tl.int32, bitcast=True),
              values[2].to(tl.int32, bitcast=True), values[3].to(tl.int32, bitcast=True)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _restore4(address, INTEGER: tl.constexpr = False):
    if INTEGER:
        return tl.inline_asm_elementwise(
            "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", constraints="=r,=r,=r,=r,r",
            args=[address], dtype=(tl.int32, tl.int32, tl.int32, tl.int32), is_pure=False, pack=1,
        )
    else:
        return tl.inline_asm_elementwise(
            "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", constraints="=f,=f,=f,=f,r",
            args=[address], dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1,
        )


@triton.jit
def _buffer_base(lane):
    # Two windows. Each holds two arrays of 256 FP32 elements.
    return tl.inline_asm_elementwise(
        """{
            .shared .align 16 .b8 g4_inputs[4096];
            mov.u32 $0, g4_inputs;
        }""", constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _enqueue_window(slot, WX, S, b, T, tile, lane, D: tl.constexpr, VECTOR: tl.constexpr, CHANNELS: tl.constexpr):
    VECTORS: tl.constexpr = CHANNELS // 4
    # Shared layout [array, parity, gate, pair, channel] makes every read bank contiguous.
    col = tl.program_id(0) * CHANNELS
    pos = tile + 2 * (lane // CHANNELS)
    if VECTOR:
        index = (b * T + pos) * (4 * D) + col + ((lane % CHANNELS) // VECTORS) * D + (lane % VECTORS) * 4
        address = slot + (lane // CHANNELS) * CHANNELS * 4 + ((lane % CHANNELS) // VECTORS) * 128 + (lane % VECTORS) * 16
        for i in tl.static_range(2):
            offset = index + i * (4 * D)
            size = tl.where((pos + i < T) & (col < D), 16, 0)
            offset = tl.where(size != 0, offset, 0)
            tl.inline_asm_elementwise(
                """cp.async.cg.shared.global [$1], [$2], 16, $4;
                   cp.async.cg.shared.global [$1+1024], [$3], 16, $4;
                   mov.u32 $0, 0;""",
                constraints="=r,r,l,l,r", args=[address + i * 512, WX + offset, S + offset, size],
                dtype=tl.int32, is_pure=False, pack=1,
            )
    else:
        d = col + lane % CHANNELS
        for i in tl.static_range(2):
            size = tl.where((pos + i < T) & (d < D), 4, 0)
            for k in tl.static_range(4):
                offset = tl.where(size != 0, (b * T + pos + i) * (4 * D) + k * D + d, 0)
                address = slot + lane * 4 + i * 512 + k * 128
                tl.inline_asm_elementwise(
                    """cp.async.ca.shared.global [$1], [$2], 4, $4;
                       cp.async.ca.shared.global [$1+1024], [$3], 4, $4;
                       mov.u32 $0, 0;""",
                    constraints="=r,r,l,l,r", args=[address, WX + offset, S + offset, size],
                    dtype=tl.int32, is_pure=False, pack=1,
                )
    tl.inline_asm_elementwise(
        "cp.async.commit_group; mov.u32 $0, 0;", constraints="=r,r", args=[lane],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _buffer_load4(address):
    return tl.inline_asm_elementwise(
        """ld.shared.b32 $0, [$4];
           ld.shared.b32 $1, [$4+128];
           ld.shared.b32 $2, [$4+256];
           ld.shared.b32 $3, [$4+384];""",
        constraints="=f,=f,=f,=f,r", args=[address],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1,
    )


@triton.jit
def _pipeline_action(p, rhs, carry, active, Trace):
    coeff = p[4], p[6], p[7], p[10], p[11], p[15], p[16], p[17], p[18], p[19]
    reject = _group_outside(coeff, -27, 8) | _group_outside(rhs, -80, 28)
    # The incoming correction is the only vector used in a product at this tick.
    raw = ()
    for j in tl.static_range(4):
        raw += (carry[j][0],)
        reject = reject | (carry[j][1] != 0)
    reject = reject | _group_outside(raw, -53, 28)
    candidate = _action(p, rhs, raw, False, True)
    fast = tl.max((reject & active).to(tl.int32), 0) == 0
    if Trace is not None:
        tl.store(Trace, fast.to(tl.int32))
    if fast:
        boundary = ()
        for j in tl.static_range(4):
            boundary += ((candidate[j], tl.full((32,), 0, tl.int32)),)
        return candidate, boundary
    else:
        # Replay from the original representation. Never split the provisional answer.
        scaled = ()
        for j in tl.static_range(4):
            v, e = _split(carry[j][0])
            scaled += ((v, e + carry[j][1]),)
        replay = _scaled_action(p, rhs, scaled, False)
        delta, boundary = (), ()
        for j in tl.static_range(4):
            v, e = replay[j]
            rounded = libdevice.ldexp(v, e)
            safe = (e >= -52) & (e <= 28) & (tl.abs(v) < 1.0)
            delta += (rounded,)
            boundary += ((tl.where(safe, rounded, v), tl.where(safe, 0, e)),)
        return delta, boundary


@triton.jit
def _tick_buffers(lane):
    # Two windows. Each holds two 4 x 4 x 8 FP32 arrays.
    return tl.inline_asm_elementwise(
        """{
            .shared .align 16 .b8 g4_inputs[2048];
            mov.u32 $0, g4_inputs;
        }""", constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _enqueue_ticks(slot, WX, S, b, T, tile, lane, D: tl.constexpr, VECTOR: tl.constexpr):
    # Shared layout [array, gate, tick, channel] makes every read bank contiguous.
    col = tl.program_id(0) * 8
    pos = tile + lane // 8
    if VECTOR:
        index = (b * T + pos) * (4 * D) + col + ((lane % 8) // 2) * D + (lane % 2) * 4
        address = slot + (lane // 8) * 32 + ((lane % 8) // 2) * 128 + (lane % 2) * 16
        size = tl.where((pos < T) & (col < D), 16, 0)
        offset = tl.where(size != 0, index, 0)
        tl.inline_asm_elementwise(
            """cp.async.cg.shared.global [$1], [$2], 16, $4;
               cp.async.cg.shared.global [$1+512], [$3], 16, $4;
               mov.u32 $0, 0;""",
            constraints="=r,r,l,l,r", args=[address, WX + offset, S + offset, size],
            dtype=tl.int32, is_pure=False, pack=1,
        )
    else:
        d = col + lane % 8
        size = tl.where((pos < T) & (d < D), 4, 0)
        for k in tl.static_range(4):
            offset = tl.where(size != 0, (b * T + pos) * (4 * D) + k * D + d, 0)
            address = slot + lane * 4 + k * 128
            tl.inline_asm_elementwise(
                """cp.async.ca.shared.global [$1], [$2], 4, $4;
                   cp.async.ca.shared.global [$1+512], [$3], 4, $4;
                   mov.u32 $0, 0;""",
                constraints="=r,r,l,l,r", args=[address, WX + offset, S + offset, size],
                dtype=tl.int32, is_pure=False, pack=1,
            )
    tl.inline_asm_elementwise(
        "cp.async.commit_group; mov.u32 $0, 0;", constraints="=r,r", args=[lane],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _tick_load4(address):
    return tl.inline_asm_elementwise(
        """ld.shared.b32 $0, [$4];
           ld.shared.b32 $1, [$4+128];
           ld.shared.b32 $2, [$4+256];
           ld.shared.b32 $3, [$4+384];""",
        constraints="=f,=f,=f,=f,r", args=[address],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1,
    )


@triton.jit
def _pipeline(S, WX, R, H0, Out, T, eps, omega, D: tl.constexpr, Residual,
              FULL: tl.constexpr, Trace, First, ResidualCounters, PairMax, FinalMax, b, batch,
              BUFFER: tl.constexpr, VECTOR: tl.constexpr):
    # Warp groups: Newton 1(t), 2(t-1), 3(t-2) and the residual(t-3).
    pair = b * (tl.num_programs(0) // 2) + tl.program_id(0) // 2
    tiles = tl.cdiv(T, 32)
    lane = tl.arange(0, 32)
    stage = lane // 8
    src = (lane + 24) % 32
    d = tl.program_id(0) * 8 + lane % 8
    base = b * T * (4 * D) + d
    channels = tl.full((32,), True, tl.int1) if FULL else d < D
    r = _load4(R, d, channels, D)
    zero = tl.full((32,), 0.0, tl.float32)
    empty = zero, zero, zero, zero
    initial = empty if H0 is None else _load4(H0, b * (4 * D) + d, channels, D)
    last = initial
    z = zero, tl.full((32,), 0, tl.int32)
    carry = z, z, z, z
    nan = tl.full((32,), float("nan"), tl.float32)
    peak = nan
    updated, inputs = empty, empty
    source = (stage == 0) & channels
    if BUFFER:
        buffers = _tick_buffers(lane)
        _enqueue_ticks(buffers, WX, S, b, T, 0, lane, D, VECTOR)
    else:
        next_s = _load4(S, base, source, D)
        next_x = _load4(WX, base, source, D)

    for tick in tl.range(0, T + 3, num_stages=1):
        pos = tick - stage
        active = (pos >= 0) & (pos < T) & channels
        if BUFFER:
            if tick < T:
                shift = (tick // 4 % 2) * 1024
                if tick % 4 == 0:
                    # Wait for our writes and for every lane to finish its previous reads.
                    tl.inline_asm_elementwise(
                        "cp.async.wait_group 0; bar.warp.sync 0xffffffff; mov.u32 $0, 0;",
                        constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
                    )
                    if tick + 4 < T:
                        slot = buffers + 1024 - shift
                        _enqueue_ticks(slot, WX, S, b, T, tick + 4, lane, D, VECTOR)
                current = buffers + shift + (tick % 4) * 32 + lane % 8 * 4
                gates = _tick_load4(current)
                start = _tick_load4(current + 512)
            else:
                start, gates = empty, empty
        else:
            start, gates = next_s, next_x
            load = source & (tick + 1 < T)
            next_s = _load4(S, base + (tick + 1) * (4 * D), load, D)
            next_x = _load4(WX, base + (tick + 1) * (4 * D), load, D)
        s, x = (), ()
        for j in tl.static_range(4):
            s += (tl.where(stage == 0, start[j], tl.gather(updated[j], src, 0)),)
            x += (tl.where(stage == 0, gates[j], tl.gather(inputs[j], src, 0)),)
        c, n, m, h = last
        # Only the residual needs R*h rounded before adding the projection.
        g = ()
        for j in tl.static_range(4):
            g += (tl.where(stage == 3, x[j] + _residual_product(r[j], h), x[j]),)
        p = _slstm_pred_j_sigmoid(c, n, m, tl.where(stage == 3, 0.0, h), g[0], g[1], g[2], g[3],
                                  r[0], r[1], r[2], r[3], eps)
        rhs = p[0] - s[0], p[1] - s[1], p[2] - s[2], p[3] - s[3]
        error = tl.abs(rhs[0])
        for j in tl.static_range(1, 4):
            error = tl.maximum(error, tl.abs(rhs[j]))
        peak = tl.maximum(peak, tl.where((pos >= 0) & channels, error, nan))
        check = tick - 3
        _store4(Out, base + check * (4 * D), (stage == 3) & (check >= 0) & channels, D, s)

        trace = None
        if Trace is not None:
            trace = Trace + (b * tl.num_programs(0) + tl.program_id(0)) * (T + 3) + tick
        delta, boundary = _pipeline_action(p, rhs, carry, active & (stage < 3), trace)
        # During startup inactive stages must keep h0 and a zero correction.
        last, carry, updated, inputs = (), (), (), x
        for j in tl.static_range(4):
            last += (tl.where(pos < 0, initial[j], s[j]),)
            v, e = boundary[j]
            carry += ((tl.where(pos < 0, 0.0, v), tl.where(pos < 0, 0, e)),)
            updated += (s[j] + omega * delta[j],)
        if First is not None:
            _store4(First, base + tick * (4 * D), source & (tick < T), D, updated)

        # Match the reference 32x16 max, including zero padding on partial tiles.
        if (check >= 0) & (((check + 1) % 32 == 0) | (check + 1 == T)):
            offset = (pair * tiles + check // 32) * 2 + tl.program_id(0) % 2
            value = peak
            if not FULL:
                padded = (check // 32 * 32 + 32 > T) | (d >= D)
                value = tl.where(padded, tl.maximum(peak, zero), peak)
            tl.store(Residual + offset, tl.max(tl.where(stage == 3, value, nan), 0))
            peak = nan
    _finish_residual(Residual, ResidualCounters, PairMax, FinalMax, pair, tiles, batch)


@triton.jit
def _pipeline_slots(lane, LENGTH: tl.constexpr):
    # Two slots of [token in group, WX or S, 8 group/channel pairs, 4 components].
    SIZE: tl.constexpr = 512 * LENGTH
    return tl.inline_asm_elementwise(
        f".shared .align 16 .b8 block_slots[{SIZE}]; mov.u32 $0, block_slots;",
        constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _prefetch_pipeline(slot, S, WX, base, d, lane, stage, first, T, D: tl.constexpr, LENGTH: tl.constexpr):
    # Cooperatively load a component per lane. For each row, the first stage consumes all four.
    for i in tl.static_range(LENGTH):
        valid = (d < D) & (first + i < T)
        off = tl.where(valid, base + (first + i) * (4 * D) + stage * D, 0)
        tl.inline_asm_elementwise(
            """cp.async.ca.shared.global [$1], [$2], 4, $4;
               cp.async.ca.shared.global [$1+128], [$3], 4, $4;
               mov.u32 $0, 0;""",
            constraints="=r,r,l,l,r", args=[slot + 256 * i, WX + off, S + off, tl.where(valid, 4, 0)],
            dtype=tl.int32, is_pure=False, pack=1,
        )
    tl.inline_asm_elementwise(
        "cp.async.commit_group; mov.u32 $0, 0;", constraints="=r,r", args=[lane],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _read_pipeline_row(row):
    return tl.inline_asm_elementwise(
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", constraints="=f,=f,=f,=f,r", args=[row],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1,
    )


@triton.jit
def _pipeline_g4(S, WX, R, H0, Out, T, eps, omega, D: tl.constexpr, Residual, First,
                 Counters, PairMax, FinalMax, b, batch, GROUPS: tl.constexpr, LENGTH: tl.constexpr,
                 DOUBLE_BUFFER: tl.constexpr):
    # Lane order [Jacobi group, Newton stage (or residual), channel].
    CHANNELS: tl.constexpr = 8 // GROUPS
    STRIDE: tl.constexpr = 4 * CHANNELS
    WINDOW: tl.constexpr = GROUPS * LENGTH
    PARTS: tl.constexpr = 2 * GROUPS
    lane = tl.arange(0, 32)
    stage = lane // CHANNELS % 4
    pid = tl.program_id(0)
    d = pid * CHANNELS + lane % CHANNELS
    pair = b * (tl.num_programs(0) // PARTS) + pid // PARTS
    tiles = tl.cdiv(T, 32)
    base = b * T * (4 * D) + d
    r = _load4(R, d, d < D, D)
    zero = tl.full((32,), 0.0, tl.float32)
    z = zero, tl.full((32,), 0, tl.int32)
    carry = z, z, z, z
    empty = zero, zero, zero, zero
    border = empty if H0 is None else _load4(H0, b * (4 * D) + d, d < D, D)
    nan = tl.full((32,), float("nan"), tl.float32)
    peak = nan
    updated, inputs = (), ()
    for i in tl.static_range(LENGTH):
        updated += (empty,)
        inputs += (empty,)

    if DOUBLE_BUFFER:
        SLOT: tl.constexpr = 256 * LENGTH
        group_start = lane // STRIDE * LENGTH
        row = _pipeline_slots(lane, LENGTH) + (lane // STRIDE * CHANNELS + lane % CHANNELS) * 16
        dst = row + stage * 4
        _prefetch_pipeline(dst, S, WX, base, d, lane, stage, group_start, T, D, LENGTH)

    for tick in tl.range(0, tl.cdiv(T, WINDOW) + 3, num_stages=1):
        if DOUBLE_BUFFER:
            # The warp barrier protects both the current slot and reuse of the previous slot.
            tl.inline_asm_elementwise(
                "cp.async.wait_group 0; bar.warp.sync 0xffffffff; mov.u32 $0, 0;",
                constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
            )
            parity = (tick % 2) * SLOT
            if tick + 1 < tl.cdiv(T, WINDOW) + 3:
                _prefetch_pipeline(dst + SLOT - parity, S, WX, base, d, lane, stage,
                                   (tick + 1) * WINDOW + group_start, T, D, LENGTH)
        tile = (tick - stage) * WINDOW
        pos = tile + lane // STRIDE * LENGTH
        state, x = (), ()
        for i in tl.static_range(LENGTH):
            # Only stage zero reads inputs. All other stages consume the previous tick.
            src = (lane + 32 - CHANNELS) % 32
            if DOUBLE_BUFFER:
                # During drain all stage-zero positions are inactive.
                gates = _read_pipeline_row(row + parity + 256 * i)
                initial = _read_pipeline_row(row + parity + 256 * i + 128)
            else:
                read = (stage == 0) & (d < D) & (pos + i < T)
                off = base + (pos + i) * (4 * D)
                initial = _load4(S, off, read, D)
                gates = _load4(WX, off, read, D)
            a, u = (), ()
            for k in tl.static_range(4):
                a += (tl.where(stage == 0, initial[k], tl.gather(updated[i][k], src, 0)),)
                u += (tl.where(stage == 0, gates[k], tl.gather(inputs[i][k], src, 0)),)
            state += (a,)
            x += (u,)
        inputs = x
        left, last = (), ()
        for k in tl.static_range(4):
            neighbor = tl.gather(state[LENGTH - 1][k], (lane + 32 - STRIDE) % 32, 0)
            left += (tl.where(lane < STRIDE, border[k], neighbor),)
            last += (tl.where(tile >= 0, neighbor, border[k]),)
        border = last

        pred, rhs = (), ()
        for i in tl.static_range(LENGTH):
            c, n, m, h = left if i == 0 else state[i - 1]
            valid = (tile >= 0) & (pos + i < T) & (d < D)
            active = valid & (stage < 3)
            g = ()
            for k in tl.static_range(4):
                g += (tl.where(stage == 3, x[i][k] + _residual_product(r[k], h), x[i][k]),)
            p = _slstm_pred_j_sigmoid(c, n, m, tl.where(stage == 3, 0.0, h), g[0], g[1], g[2], g[3],
                                      r[0], r[1], r[2], r[3], eps)
            err = tl.abs(p[0] - state[i][0])
            delta = ()
            for k in tl.static_range(4):
                diff = p[k] - state[i][k]
                err = tl.maximum(err, tl.abs(diff))
                delta += (tl.where(active, diff, 0.0),)
            peak = tl.maximum(peak, tl.where(valid, err, nan))
            _store4(Out, base + (pos + i) * (4 * D), valid & (stage == 3), D, state[i])
            # The residual and inactive stages must not force a scaled replay.
            coeff = empty
            for k in tl.static_range(16):
                coeff += (tl.where(active, p[4 + k], 0.0),)
            pred += (coeff,)
            rhs += (delta,)
        sol, carry = _guarded_solve(pred, rhs, carry, lane, False, None, 59, None, GROUPS)
        updated = ()
        for i in tl.static_range(LENGTH):
            a = ()
            for k in tl.static_range(4):
                a += (state[i][k] + omega * sol[i + 1][k],)
            updated += (a,)
            if First is not None:
                _store4(First, base + (pos + i) * (4 * D), (stage == 0) & (pos + i < T) & (d < D), D, a)
        check = (tick - 3) * WINDOW
        if (check >= 0) & (((check + WINDOW) % 32 == 0) | (check + WINDOW >= T)):
            offset = (pair * tiles + check // 32) * PARTS + pid % PARTS
            padded = (check // 32 * 32 + 32 > T) | (d >= D)
            value = tl.where(padded, tl.maximum(peak, zero), peak)
            tl.store(Residual + offset, tl.max(tl.where(stage == 3, value, nan), 0))
            peak = nan
    _finish_residual(Residual, Counters, PairMax, FinalMax, pair, tiles, batch, PARTS)


@triton.jit(do_not_specialize=["T", "batch"], do_not_specialize_on_alignment=["T", "batch"])
def _newton_g4_kernel(
    S, WX, R, H0, Out, T, eps, omega, D: tl.constexpr, Residual=None, FULL: tl.constexpr = False,
    GUARD_VARIANT: tl.constexpr = 59, PIPELINE: tl.constexpr = False,
    ResidualCounters=None, PairMax=None, FinalMax=None, batch=None, BLOCKS: tl.constexpr = 4,
    STAGES_IN_SMEM: tl.constexpr = False, GROUPS: tl.constexpr = 0, LENGTH: tl.constexpr = 1,
    BUFFER: tl.constexpr = False, VECTOR: tl.constexpr = False,
):
    CHANNELS: tl.constexpr = 32 // BLOCKS
    STEP: tl.constexpr = 2 * BLOCKS
    lane = tl.arange(0, 32)
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    if GROUPS:
        _pipeline_g4(S, WX, R, H0, Out, T, eps, omega, D, Residual, None,
                     ResidualCounters, PairMax, FinalMax, b, batch, GROUPS, LENGTH, BUFFER)
        return
    if PIPELINE:
        _pipeline(S, WX, R, H0, Out, T, eps, omega, D, Residual, FULL, None, None,
                  ResidualCounters, PairMax, FinalMax, b, batch, BUFFER, VECTOR)
        return
    d = tl.program_id(0) * CHANNELS + lane % CHANNELS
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
            pair = (b * tl.num_programs(0) + tl.program_id(0)) // (BLOCKS // 2)
            tiles = tl.cdiv(T, 32)
    # A record holds four 32-bit values per lane. Stage records persist across windows.
    RECORD: tl.constexpr = 32 * 16
    if STAGES_IN_SMEM:
        slots = _shared_base(lane, 9 * RECORD)
        for k in tl.static_range(3):
            _save4(slots + k * 3 * RECORD, init)
            for j in tl.static_range(2):
                _save4(slots + (k * 3 + 1 + j) * RECORD, (z[j], z[j], z[j], z[j]))
    else:
        borders, carries = (), ()
        for k in tl.static_range(3):
            borders += (init,)
            carries += ((z, z, z, z),)
    if BUFFER:
        buffers = _buffer_base(lane)
        _enqueue_window(buffers, WX, S, b, T, 0, lane, D, VECTOR, CHANNELS)
    for tile in tl.range(0, T, STEP, num_stages=1):
        pos = tile + 2 * (lane // CHANNELS)
        masks = (channels, channels) if FULL else ((pos < T) & channels, (pos + 1 < T) & channels)
        if BUFFER:
            shift = (tile % (2 * STEP)) * (2048 // STEP)
            # Wait for our writes and for every lane to finish its previous reads.
            tl.inline_asm_elementwise(
                "cp.async.wait_group 0; bar.warp.sync 0xffffffff; mov.u32 $0, 0;",
                constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
            )
            if tile + STEP < T:
                _enqueue_window(buffers + 2048 - shift, WX, S, b, T, tile + STEP, lane, D, VECTOR, CHANNELS)
            current = buffers + shift + lane * 4
            x = (_buffer_load4(current), _buffer_load4(current + 512))
            state = (_buffer_load4(current + 1024), _buffer_load4(current + 1536))
        else:
            x, state = (), ()
            for i in tl.static_range(2):
                off = base + (pos + i) * (4 * D)
                valid = masks[i]
                x += (_load4(WX, off, valid, D),)
                state += (_load4(S, off, valid, D),)

        # Each Newton stage needs its own previous input and scaled correction.
        for stage in tl.range(3, num_stages=1, loop_unroll_factor=1):
            if STAGES_IN_SMEM:
                slot = slots + stage * (3 * RECORD)
                prior = _restore4(slot)
            else:
                prior = borders[0]
            left, border = (), ()
            for j in tl.static_range(4):
                neighbor = tl.gather(state[1][j], (lane + 32 - CHANNELS) % 32, 0)
                left += (tl.where(lane < CHANNELS, prior[j], neighbor),)
                border += (neighbor,)
            if STAGES_IN_SMEM:
                _save4(slot, border)
            else:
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
            if STAGES_IN_SMEM:
                mantissa = _restore4(slot + RECORD)
                exponent = _restore4(slot + 2 * RECORD, True)
                incoming = ()
                for j in tl.static_range(4):
                    incoming += ((mantissa[j], exponent[j]),)
            else:
                incoming = carries[0]
            sol, boundary = _guarded_solve(
                pred, rhs, incoming, lane, False, None, GUARD_VARIANT, None, BLOCKS
            )
            if STAGES_IN_SMEM:
                for j in tl.static_range(2):
                    _save4(slot + (1 + j) * RECORD, (boundary[0][j], boundary[1][j],
                                                      boundary[2][j], boundary[3][j]))
            else:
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
                neighbor = tl.gather(state[1][j], (lane + 32 - CHANNELS) % 32, 0)
                left += (tl.where(lane < CHANNELS, previous[j], neighbor),)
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
            flush = tile % 32 == 32 - STEP
            if not FULL:
                flush = flush | (tile + STEP >= T)
            if flush:
                if ResidualCounters is not None:
                    offset = (pair * tiles + tile // 32) * 2 + tl.program_id(0) % 2
                else:
                    offset = (b * tl.cdiv(T, 32) + tile // 32) * (2 * tl.cdiv(D, 16)) + tl.program_id(0)
                if not FULL:
                    if tile % 32 != 32 - STEP:
                        peak = tl.maximum(peak, zero)
                if BLOCKS == 2:
                    # Keep the same two 8-channel peaks and NaN handling as G4.
                    start = (pair * tiles + tile // 32) * 2
                    for half in tl.static_range(2):
                        part = tl.where(lane % 16 // 8 == half, peak, nan)
                        tl.store(Residual + start + half, tl.max(part, 0))
                else:
                    tl.store(Residual + offset, tl.max(peak, 0))
                peak = nan
    if ResidualCounters is not None:
        _finish_residual(Residual, ResidualCounters, PairMax, FinalMax, pair, tiles, batch, 2, BLOCKS == 2)


def solve(guess, wx, r, h0, *, eps, residual_workspace, method, groups, length, double_buffer):
    """Return states and a device residual. The caller owns the workspace and CUDA stream."""
    b, t, slots, d = guess.shape
    if slots != 4 or not t or wx.shape != (b, t, 4 * d) or r.shape != (4, d):
        raise ValueError("Expected nonempty diagonal sLSTM inputs")
    if h0 is not None and h0.shape != (b, 4, d):
        raise ValueError("Expected h0 of shape (B,4,H)")
    for x in (guess, wx, r, h0):
        if x is not None and (not x.is_cuda or x.device != wx.device or x.dtype != torch.float32):
            raise ValueError("Expected FP32 tensors on one CUDA device")
    if method not in ("g4", "stages", "pipeline", "g2", "block"):
        raise ValueError("Unknown FP32 Newton method")
    if method == "block":
        if (groups, length) not in ((2, 1), (2, 2), (2, 4), (4, 1), (4, 2), (8, 1)):
            raise ValueError("Unsupported block pipeline layout")
    else:
        groups, length = 0, 1
    blocks = 2 if method == "g2" else 4
    parts = 2 * groups if groups else 2
    with torch.cuda.device(wx.device):
        counters = residual_workspace._for(wx)
        guess, wx = guess.contiguous(), wx.contiguous()
        tiles, pairs = triton.cdiv(t, 32), triton.cdiv(d, 16)
        grid_d = pairs if method == "g2" else parts * pairs
        peaks = wx.new_empty((b, pairs, tiles, parts))
        partial_max = wx.new_empty((b, pairs), dtype=torch.int32)
        maximum = wx.new_empty(())
        out = guess.new_empty(guess.shape)
        options = "--warn-on-spills --warning-as-error"
        if groups and double_buffer and d % 16 and length < 4:
            # Avoid spilling on partial tiles. Length 4 needs the default schedule.
            options += " -O1"
        vector = double_buffer and d % (32 // blocks) == 0 and (guess.data_ptr() | wx.data_ptr()) % 16 == 0
        _newton_g4_kernel[_batch_grid(grid_d, b)](
            guess, wx, r.contiguous(), None if h0 is None else h0.contiguous(),
            out, t, float(eps), 1.0, d, peaks, FULL=t % 32 == 0 and d % 16 == 0,
            ResidualCounters=counters, PairMax=partial_max, FinalMax=maximum, batch=b,
            STAGES_IN_SMEM=method == "stages", BLOCKS=blocks, PIPELINE=method == "pipeline",
            GROUPS=groups, LENGTH=length, BUFFER=double_buffer, VECTOR=vector,
            num_warps=1, num_stages=1, ptx_options=options,
        )
    return out, maximum
