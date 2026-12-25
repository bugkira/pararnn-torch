"""Mixed BF16 G4 Newton steps with FP32 accumulation and optional shared buffers."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from pararnn.kernels.newton_slstm import _slstm_fwd_step_sigmoid, _slstm_pred_j_sigmoid
from pararnn.kernels.picard_stream import _batch_grid, _batch_row
from pararnn.kernels.scaled_scan import _split
from pararnn.kernels.slstm_block_jacobi import (
    _action, _finish_residual, _outside, _residual_product, _scaled_action,
)
from pararnn.kernels.slstm_register import ResidualWorkspace, _load4, _store4


@triton.jit
def _shuffle(value, index):
    if value.numel == 32:
        return tl.gather(value, index, 0)
    else:
        bits = tl.inline_asm_elementwise(
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            constraints="=r,r,r", args=[value.to(tl.int32, bitcast=True), index],
            dtype=tl.int32, is_pure=True, pack=1,
        )
        return bits.to(value.dtype, bitcast=True)


@triton.jit
def _warp_fast(replay):
    if replay.numel == 32:
        return tl.max(replay.to(tl.int32), 0) == 0
    else:
        # A private slot bridges the vector ballot and Triton's scalar branch.
        # The vote and fence include only this warp. No CTA synchronization here.
        slot = tl.inline_asm_elementwise(
            """{
                .shared .align 4 .b32 g4_vote[8];
                .reg .u32 w;
                mov.u32 w, %tid.x;
                shr.u32 w, w, 5;
                mov.u32 $0, g4_vote;
                mad.lo.u32 $0, w, 4, $0;
            }""", constraints="=r,r", args=[tl.program_id(0)],
            dtype=tl.int32, is_pure=False, pack=1,
        )
        tl.inline_asm_elementwise(
            """{
                .reg .pred flag, leader;
                .reg .u32 lane, mask;
                mov.u32 lane, %laneid;
                setp.eq.u32 leader, lane, 0;
                setp.ne.u32 flag, $1, 0;
                vote.sync.ballot.b32 mask, flag, 0xffffffff;
                @leader st.volatile.shared.b32 [$2], mask;
                bar.warp.sync 0xffffffff;
                mov.b32 $0, 0;
            }""", constraints="=r,r,r", args=[replay.to(tl.int32), slot],
            dtype=tl.int32, is_pure=False, pack=1,
        )
        mask = tl.inline_asm_elementwise(
            "ld.volatile.shared.b32 $0, [$1]; bar.warp.sync 0xffffffff;", constraints="=r,r", args=[slot],
            dtype=tl.int32, is_pure=False, pack=1,
        )
        return mask == 0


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
                prev = _shuffle(end[k], tl.maximum(lane - CHANNELS, 0))
                left += (tl.where(lane < CHANNELS, carry[k], prev),)
    return left, mid, end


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
                prev = _shuffle(end[k][j], index)
                pair += (tl.where(lane < CHANNELS, carry[k][j], prev),)
            left += (pair,)
    mid = _scaled_action(pred[0], rhs[0], left, REVERSE)
    end = _scaled_action(pred[1], rhs[1], mid, REVERSE)
    boundary = ()
    for k in tl.static_range(4):
        last = 32 - CHANNELS + lane % CHANNELS
        boundary += ((_shuffle(end[k][0], last), _shuffle(end[k][1], last)),)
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
def _group_outside(values, LO: tl.constexpr, HI: tl.constexpr):
    # Unsigned zero minus one cannot be the minimum if a nonzero operand exists.
    low = tl.full(values[0].shape, 0xffffffff, tl.uint32)
    high = tl.full(values[0].shape, 0, tl.int32)
    for k in tl.static_range(len(values)):
        bits = values[k].to(tl.int32, bitcast=True) & 0x7fffffff
        low = tl.minimum(low, (bits - 1).to(tl.uint32))
        high = tl.maximum(high, bits)
    return (low < (((127 + LO) << 23) - 1)) | (high >= ((127 + HI) << 23))


@triton.jit
def _pack_boundary(boundary, lane):
    # Four lanes per channel have identical boundaries. Give each one
    # ownership of one full INT32 power, preserving the original range.
    first = tl.where(lane < 8, boundary[0][1], boundary[1][1])
    last = tl.where(lane < 24, boundary[2][1], boundary[3][1])
    power = tl.where(lane < 16, first, last)
    return boundary[0][0], boundary[1][0], boundary[2][0], boundary[3][0], power


@triton.jit
def _unpack_boundary(packed, lane):
    boundary = ()
    for k in tl.static_range(4):
        boundary += ((packed[k], _shuffle(packed[4], lane % 8 + 8 * k)),)
    return boundary


@triton.jit
def _guarded_solve(pred, rhs, carry, lane, REVERSE: tl.constexpr, Counts, VARIANT: tl.constexpr = 0,
                   Trace=None, PACK: tl.constexpr = False):
    SPECULATE: tl.constexpr = (VARIANT & 1) != 0
    COMPACT: tl.constexpr = (VARIANT & 2) != 0
    UNSIGNED: tl.constexpr = (VARIANT & 4) != 0
    DEDUP: tl.constexpr = (VARIANT & 8) != 0
    GROUP: tl.constexpr = (VARIANT & 16) != 0
    SPARSE: tl.constexpr = (VARIANT & 32) != 0
    # Eight steps grow by at most 1025 each, starting below 2**28.
    reject = tl.full(lane.shape, False, tl.int1)
    if PACK:
        tl.static_assert(COMPACT)
        # The guard votes across the warp, so checking each local power
        # covers all four components. Only a replay needs to gather them.
        reject = carry[4] != 0
    for k in tl.static_range(4):
        if PACK:
            v = carry[k]
        else:
            v, e = carry[k]
        if COMPACT:
            if not PACK:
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
            if PACK:
                raw += (carry[k],)
            elif COMPACT:
                raw += (carry[k][0],)
            else:
                mantissa, power = carry[k]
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
        fast = _warp_fast(replay)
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
            x = _shuffle(candidate[2][k], 24 + lane % 8)
            if COMPACT:
                boundary += ((x, tl.full(lane.shape, 0, tl.int32)),)
            else:
                boundary += (_split(x),)
        return candidate, _pack_boundary(boundary, lane) if PACK else boundary
    else:
        if COMPACT:
            # The nonzero powers left by the slow path already have normalized mantissas.
            restored = _unpack_boundary(carry, lane) if PACK else carry
            normalized = ()
            for k in tl.static_range(4):
                v, e = _split(restored[k][0])
                normalized += ((v, e + restored[k][1]),)
            sol, scaled = _scaled_solve(pred, rhs, normalized, lane, 4, 8, REVERSE)
            boundary = ()
            for k in tl.static_range(4):
                v, e = scaled[k]
                safe = (e >= -52) & (e <= 28) & (tl.abs(v) < 1.0)
                power = tl.where(safe, e, 0)
                raw_value = v * ((power + 127) << 23).to(tl.float32, bitcast=True)
                boundary += ((raw_value, tl.where(safe, 0, e)),)
            return sol, _pack_boundary(boundary, lane) if PACK else boundary
        else:
            return _scaled_solve(pred, rhs, carry, lane, 4, 8, REVERSE)


@triton.jit
def _load_packed_wx(wx, off, masks, D: tl.constexpr):
    values = ()
    for i in tl.static_range(4):
        base = wx + off + i * D
        lo = tl.load(base, masks[0], 0.0).to(tl.uint16, bitcast=True).to(tl.uint32)
        hi = tl.load(base + 4 * D, masks[1], 0.0).to(tl.uint16, bitcast=True).to(tl.uint32)
        values += (lo | (hi << 16),)
    return values


@triton.jit
def _unpack_wx(values, TOKEN: tl.constexpr):
    gates = ()
    for i in tl.static_range(4):
        # Expand the BF16 bit patterns inside the consuming iteration.
        gate = tl.inline_asm_elementwise(
            "shl.b32 $0, $1, 16;" if TOKEN == 0 else "and.b32 $0, $1, 0xffff0000;",
            constraints="=r,r", args=[values[i]], dtype=tl.uint32, is_pure=False, pack=1,
        )
        gates += (gate.to(tl.float32, bitcast=True),)
    return gates


@triton.jit
def _shared_base(tid, SIZE: tl.constexpr):
    # Slots contain aligned 16-byte records, private to a thread or a channel.
    # A named static symbol keeps this storage separate from Triton's dynamic scratch.
    return tl.inline_asm_elementwise(
        f"""{{
            .shared .align 16 .b8 g4_slots[{SIZE}];
            .reg .u32 base;
            mov.u32 base, g4_slots;
            mad.lo.u32 $0, $1, 16, base;
        }}""",
        constraints="=r,r", args=[tid], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _save4(address, values, COMPACT: tl.constexpr = False):
    # W8 would exceed the static shared limit. Keep one record per channel.
    # The first eight lanes own the border and all lanes read the same carry.
    store: tl.constexpr = """{
        .reg .u32 lane;
        .reg .pred owner;
        mov.u32 lane, %laneid;
        setp.lt.u32 owner, lane, 8;
        bar.warp.sync 0xffffffff;
        @owner st.shared.v4.b32 [$1], {$2, $3, $4, $5};
        bar.warp.sync 0xffffffff;
        mov.b32 $0, 0;
    }""" if COMPACT else "st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.b32 $0, 0;"
    tl.inline_asm_elementwise(
        store,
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
def _window_base(warp, WARPS: tl.constexpr):
    # Each warp owns two 512-byte BF16 projections and two 1024-byte FP32 states.
    return tl.inline_asm_elementwise(
        f"""{{
            .shared .align 16 .b8 g4_windows[{3072 * WARPS}];
            .reg .u32 base;
            mov.u32 base, g4_windows;
            mad.lo.u32 $0, $1, 3072, base;
        }}""", constraints="=r,r", args=[warp], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _queue_window(WX, S, dst, first, lane, channels, tile, T, D: tl.constexpr, FULL: tl.constexpr):
    # Input rows are [time, gate]. Reorder them to [time % 2, gate, time // 2].
    token = tile + lane // 4
    row = (lane & 4) * 4 + (lane % 4) * 4 + lane // 8
    src = first + (token * 4 + lane % 4) * D
    size = tl.full(lane.shape, 16, tl.int32)
    if not FULL:
        valid = (token < T) & channels
        size = tl.where(valid, 16, 0)
        src = tl.where(valid, src, 0)
    tl.inline_asm_elementwise(
        """cp.async.cg.shared.global [$1], [$3], 16, $5;
           cp.async.cg.shared.global [$2], [$4], 16, $5;
           cp.async.cg.shared.global [$2+16], [$4+16], 16, $5;
           cp.async.commit_group;
           mov.b32 $0, 0;""",
        constraints="=r,r,r,l,l,r",
        args=[dst + row * 16, dst + 512 + row * 32, WX + src, S + src, size],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _read_window(src, lane):
    # The wait retires this lane's copies and the fence makes all 32 rows visible.
    tl.inline_asm_elementwise(
        "cp.async.wait_group 0; bar.warp.sync 0xffffffff; mov.b32 $0, $1;",
        constraints="=r,r", args=[src], dtype=tl.int32, is_pure=False, pack=1,
    )
    x, state = (), ()
    for i in tl.static_range(2):
        gates, values = (), ()
        for j in tl.static_range(4):
            offset = (i * 4 + j) * 32 + lane
            gate, value = tl.inline_asm_elementwise(
                "ld.shared.u16 $0, [$2]; shl.b32 $0, $0, 16; ld.shared.f32 $1, [$3];",
                constraints="=r,=f,r,r", args=[src + offset * 2, src + 512 + offset * 4],
                dtype=(tl.int32, tl.float32), is_pure=False, pack=1,
            )
            gates += (gate.to(tl.float32, bitcast=True),)
            values += (value,)
        x += (gates,)
        state += (values,)
    return x, state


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
def _mixed_buffers(lane):
    # Two windows, each with 8 x 4 x 8 gates in BF16 and states in FP32.
    return tl.inline_asm_elementwise(
        """{
            .shared .align 16 .b8 g4_mixed[3072];
            mov.u32 $0, g4_mixed;
        }""", constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _enqueue_mixed(slot, WX, S, b, T, tile, lane, D: tl.constexpr, FULL: tl.constexpr):
    # Each lane copies eight contiguous channels of one gate at one time step.
    token = lane // 4
    gate = lane % 4
    offset = ((b * T + tile) * 4 + lane) * D + tl.program_id(0) * 8
    # Parity, gate, pair, channel. Consecutive readers use consecutive addresses.
    row = (token % 2) * 16 + gate * 4 + token // 2
    size = tl.full((32,), 16, tl.int32)
    if not FULL:
        size = tl.where(tile + token < T, 16, 0)
        offset = tl.where(size == 0, 0, offset)
    tl.inline_asm_elementwise(
        """cp.async.cg.shared.global [$1], [$3], 16, $5;
           cp.async.cg.shared.global [$2], [$4], 16, $5;
           cp.async.cg.shared.global [$2+16], [$4+16], 16, $5;
           cp.async.commit_group;
           mov.u32 $0, 0;""",
        constraints="=r,r,r,l,l,r", args=[slot + row * 16, slot + 512 + row * 32, WX + offset, S + offset, size],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _mixed_window(slot, lane):
    state, gates = (), ()
    for i in tl.static_range(2):
        state += (_buffer_load4(slot + 512 + i * 512 + lane * 4),)
        row = ()
        for k in tl.static_range(4):
            bits = tl.inline_asm_elementwise(
                "ld.shared.u16 $0, [$1];", constraints="=r,r",
                args=[slot + i * 256 + k * 64 + lane * 2], dtype=tl.uint32, is_pure=False, pack=1,
            )
            row += ((bits << 16).to(tl.float32, bitcast=True),)
        gates += (row,)
    return gates, state


@triton.jit
def _mixed_wx(slot, lane):
    packed = ()
    for k in tl.static_range(4):
        word = tl.inline_asm_elementwise(
            """{
                .reg .b16 low, high;
                ld.shared.b16 low, [$1];
                ld.shared.b16 high, [$1+256];
                mov.b32 $0, {low, high};
            }""",
            constraints="=r,r", args=[slot + k * 64 + lane * 2],
            dtype=tl.uint32, is_pure=False, pack=1,
        )
        packed += (word,)
    return packed


@triton.jit(do_not_specialize=["T", "batch"], do_not_specialize_on_alignment=["T", "batch"])
def _newton_g4_kernel(
    S, WX, R, H0, Out, T, eps, omega, D: tl.constexpr, Residual=None, FULL: tl.constexpr = False,
    GUARD_VARIANT: tl.constexpr = 0, Trace=None,
    ResidualCounters=None, PairMax=None, FinalMax=None, batch=None, NUM_WARPS: tl.constexpr = 1,
    STAGES_IN_SMEM: tl.constexpr = False,
    PACK_WX: tl.constexpr = False,
    DOUBLE_BUFFER: tl.constexpr = False,
):
    tid = tl.arange(0, 32 * NUM_WARPS)
    lane = tid % 32
    warp = tid // 32
    b = _batch_row()
    if batch is not None:
        if b >= batch:
            return
    d = (tl.program_id(0) * NUM_WARPS + warp) * 8 + lane % 8
    base = b * T * (4 * D) + d
    channels = tl.full(lane.shape, True, tl.int1) if FULL else d < D
    ri, rf, rz, ro = _load4(R, d, channels, D)
    zero = tl.full(lane.shape, 0.0, tl.float32)
    z = _split(zero)
    init = (zero, zero, zero, zero) if H0 is None else _load4(H0, b * (4 * D) + d, channels, D)
    if Residual is not None:
        previous = init
        nan = tl.full(lane.shape, float("nan"), tl.float32)
        peak = nan
        if ResidualCounters is not None:
            pair = b * (tl.num_programs(0) // 2) + tl.program_id(0) // 2
            max_bits = tl.full((), 0, tl.int32)
            tiles = tl.cdiv(T, 32)
    COMPACT: tl.constexpr = DOUBLE_BUFFER and NUM_WARPS == 8
    RECORD: tl.constexpr = NUM_WARPS * (8 if COMPACT else 32) * 16
    if STAGES_IN_SMEM:
        owner = warp * 8 + lane % 8 if COMPACT else tid
        slots = _shared_base(owner, 9 * RECORD)
        for k in tl.static_range(3):
            _save4(slots + k * 3 * RECORD, init, COMPACT)
            for j in tl.static_range(2):
                _save4(slots + (k * 3 + 1 + j) * RECORD, (z[j], z[j], z[j], z[j]), COMPACT)
    else:
        borders, carries = (), ()
        for k in tl.static_range(3):
            borders += (init,)
            if PACK_WX:
                carries += (_pack_boundary((z, z, z, z), lane),)
            else:
                carries += ((z, z, z, z),)
    if DOUBLE_BUFFER and not STAGES_IN_SMEM:
        buffers = _mixed_buffers(lane)
        _enqueue_mixed(buffers, WX, S, b, T, 0, lane, D, FULL)
    elif DOUBLE_BUFFER:
        window = _window_base(warp, NUM_WARPS)
        first = base - lane % 8
        _queue_window(WX, S, window, first, lane, channels, 0, T, D, FULL)
    for tile in tl.range(0, T, 8, num_stages=1):
        pos = tile + 2 * (lane // 8)
        masks = (channels, channels) if FULL else ((pos < T) & channels, (pos + 1 < T) & channels)
        if DOUBLE_BUFFER and not STAGES_IN_SMEM:
            # Complete the previous copy and fence reads of the slot about to be reused.
            tl.inline_asm_elementwise(
                "cp.async.wait_group 0; bar.warp.sync 0xffffffff; mov.u32 $0, 0;",
                constraints="=r,r", args=[lane], dtype=tl.int32, is_pure=False, pack=1,
            )
            phase = (tile % 16) * 192
            if tile + 8 < T:
                _enqueue_mixed(buffers + 1536 - phase, WX, S, b, T, tile + 8, lane, D, FULL)
            if PACK_WX:
                gate_slot = buffers + phase
                state = (_buffer_load4(gate_slot + 512 + lane * 4), _buffer_load4(gate_slot + 1024 + lane * 4))
                x = ()
            else:
                x, state = _mixed_window(buffers + phase, lane)
        elif DOUBLE_BUFFER:
            slot_offset = (tile // 8 % 2) * 1536
            x, state = _read_window(window + slot_offset, lane)
            if tile + 8 < T:
                _queue_window(WX, S, window + (1536 - slot_offset), first, lane, channels, tile + 8, T, D, FULL)
        else:
            x, state = (), ()
            if PACK_WX:
                x = _load_packed_wx(WX, base + pos * (4 * D), masks, D)
            for i in tl.static_range(2):
                off = base + (pos + i) * (4 * D)
                valid = masks[i]
                if not PACK_WX:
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
                neighbor = _shuffle(state[1][j], (lane + 24) % 32)
                left += (tl.where(lane < 8, prior[j], neighbor),)
                border += (neighbor,)
            if STAGES_IN_SMEM:
                _save4(slot, border, COMPACT)
            else:
                borders = (borders[1], borders[2], border)
            current = _mixed_wx(gate_slot, lane) if DOUBLE_BUFFER and PACK_WX else x
            pred, rhs = (), ()
            for i in tl.static_range(2):
                prev = left if i == 0 else state[0]
                valid = masks[i]
                c = tl.where(valid, prev[0], 0.0)
                n = tl.where(valid, prev[1], 0.0)
                m = tl.where(valid, prev[2], 0.0)
                h = tl.where(valid, prev[3], 0.0)
                xi, xf, xz, xo = _unpack_wx(current, i) if PACK_WX else current[i]
                p = _slstm_pred_j_sigmoid(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
                pred += (p,)
                delta = ()
                for j in tl.static_range(4):
                    delta += (p[j] - state[i][j],)
                rhs += (delta,)
            trace = None
            if Trace is not None:
                tl.static_assert(NUM_WARPS == 1)
                group_id = b * tl.num_programs(0) + tl.program_id(0)
                trace = Trace + (group_id * tl.cdiv(T, 8) + tile // 8) * 3 + stage
            if STAGES_IN_SMEM:
                mantissa = _restore4(slot + RECORD)
                exponent = _restore4(slot + 2 * RECORD, True)
                incoming = ()
                for j in tl.static_range(4):
                    incoming += ((mantissa[j], exponent[j]),)
            else:
                incoming = carries[0]
            sol, boundary = _guarded_solve(
                pred, rhs, incoming, lane, False, None, GUARD_VARIANT, trace, PACK_WX
            )
            if STAGES_IN_SMEM:
                for j in tl.static_range(2):
                    _save4(slot + (1 + j) * RECORD, (boundary[0][j], boundary[1][j],
                                                      boundary[2][j], boundary[3][j]), COMPACT)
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
                neighbor = _shuffle(state[1][j], (lane + 24) % 32)
                left += (tl.where(lane < 8, previous[j], neighbor),)
                last += (neighbor,)
            previous = last
            current = _mixed_wx(gate_slot, lane) if DOUBLE_BUFFER and PACK_WX else x
            for i in tl.static_range(2):
                prev = left if i == 0 else state[0]
                c, n, m, h = prev
                xi, xf, xz, xo = _unpack_wx(current, i) if PACK_WX else current[i]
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
                if not FULL:
                    if tile % 32 != 24:
                        peak = tl.maximum(peak, zero)
                if NUM_WARPS == 1:
                    if ResidualCounters is not None:
                        offset = (pair * tiles + tile // 32) * 2 + tl.program_id(0) % 2
                    else:
                        offset = (b * tl.cdiv(T, 32) + tile // 32) * (2 * tl.cdiv(D, 16)) + tl.program_id(0)
                    tl.store(Residual + offset, tl.max(peak, 0))
                elif ResidualCounters is not None:
                    # A CTA now owns both halves of each 16-channel tile.
                    peaks = tl.max(tl.reshape(peak, (NUM_WARPS // 2, 64)), 1)
                    bits = peaks.to(tl.int32, bitcast=True) & 0x7fffffff
                    bits = tl.where(bits > 0x7f800000, 0x7fc00000, bits)
                    max_bits = tl.maximum(max_bits, tl.max(bits, 0))
                else:
                    group = tl.program_id(0) * NUM_WARPS + tl.arange(0, NUM_WARPS)
                    width = 2 * tl.cdiv(D, 16)
                    offset = (b * tl.cdiv(T, 32) + tile // 32) * width + group
                    tl.store(Residual + offset, tl.max(tl.reshape(peak, (NUM_WARPS, 32)), 1), group < width)
                peak = nan
    if ResidualCounters is not None:
        if NUM_WARPS == 1:
            _finish_residual(Residual, ResidualCounters, PairMax, FinalMax, pair, tiles, batch)
        else:
            groups = batch.to(tl.int64) * tl.num_programs(0)
            tl.store(PairMax + b * tl.num_programs(0) + tl.program_id(0), max_bits)
            tl.debug_barrier()
            last = tl.atomic_add(ResidualCounters + groups, 1, sem="acq_rel", scope="gpu")
            tl.debug_barrier()
            if last == groups - 1:
                col = tl.arange(0, 32 * NUM_WARPS)
                maximum = tl.full(col.shape, 0, tl.int32)
                for start in tl.range(0, groups, 32 * NUM_WARPS, num_stages=1):
                    offset = start + col
                    value = tl.load(PairMax + offset, offset < groups, 0, cache_modifier=".cg")
                    maximum = tl.maximum(maximum, value)
                tl.store(FinalMax, tl.max(maximum, 0).to(tl.float32, bitcast=True))
                tl.store(ResidualCounters + groups, 0)


def solve(guess, wx, r, h0, *, eps, residual_workspace, method, num_warps, double_buffer):
    """Compute three Newton corrections and the FP32 residual for BF16 gates."""
    if method not in ("mixed", "pack", "vote"):
        raise ValueError("Unknown mixed solver")
    if type(num_warps) is not int or num_warps not in (1, 2, 4, 8) or (method == "mixed" and num_warps != 1):
        raise ValueError("Expected one warp for mixed or 1/2/4/8 for pack and vote")
    if wx.ndim != 3 or not all(wx.shape) or wx.shape[2] % 4 or wx.dtype != torch.bfloat16 or not wx.is_cuda:
        raise ValueError("Expected nonempty BF16 CUDA projections [B,T,4D]")
    b, t, gates = wx.shape
    d = gates // 4
    if guess.shape != (b, t, 4, d) or r.shape != (4, d) or (h0 is not None and h0.shape != (b, 4, d)):
        raise ValueError("Invalid state or weight shape")
    if any(x is not None and (x.dtype != torch.float32 or x.device != wx.device) for x in (guess, r, h0)):
        raise ValueError("Expected FP32 states and weights on the projection device")
    if residual_workspace is not None and not isinstance(residual_workspace, ResidualWorkspace):
        raise ValueError("Expected ResidualWorkspace")
    with torch.cuda.device(wx.device):
        wx, guess = wx.contiguous(), guess.contiguous()
        out = guess.new_empty(guess.shape)
        tiles, pairs = triton.cdiv(t, 32), triton.cdiv(d, 16)
        groups = 2 * pairs if num_warps == 1 else triton.cdiv(d, 8 * num_warps)
        counters = partial_max = maximum = None
        if residual_workspace is None:
            peaks = r.new_empty((b, tiles, pairs, 2))
        else:
            counters = residual_workspace._for(wx)
            peaks = r.new_empty((b, pairs, tiles, 2))
            partial_max = wx.new_empty((b, pairs), dtype=torch.int32)
            maximum = r.new_empty(())
        vote = method == "vote"
        aligned = wx.data_ptr() % 16 == 0 and guess.data_ptr() % 16 == 0
        prefetch = double_buffer and aligned and (d % 8 == 0 if vote else num_warps == 1 and d % 16 == 0)
        full = t % 32 == 0 and d % (8 * max(num_warps, 2)) == 0
        options = "--warn-on-spills --warning-as-error"
        if not full or (num_warps > 1 and (d % 32 != 0 or counters is None)):
            options += " -O1"
        _newton_g4_kernel[_batch_grid(groups, b)](
            guess, wx, r.contiguous(), None if h0 is None else h0.contiguous(), out, t, float(eps), 1.0, d, peaks,
            GUARD_VARIANT=59, STAGES_IN_SMEM=vote, PACK_WX=method == "pack", DOUBLE_BUFFER=prefetch,
            ResidualCounters=counters, PairMax=partial_max, FinalMax=maximum, batch=b,
            FULL=full, NUM_WARPS=num_warps, num_warps=num_warps, num_stages=1, ptx_options=options,
        )
        if maximum is None:
            maximum = torch.fmax(peaks[..., 0], peaks[..., 1]).amax()
        return out, maximum
