"""FP32 per-entry binary scaling for the diagonal sLSTM affine prefix tree."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _split(x):
    # Extract the signed mantissa without forming 2**128. Lift subnormals first.
    small = tl.abs(x) < 1.1754943508222875e-38
    y = tl.where(small, x * 16777216.0, x)
    bits = y.to(tl.int32, bitcast=True)
    biased = (bits >> 23) & 255
    normal = (biased != 0) & (biased != 255)
    mantissa = (bits ^ ((biased ^ 126) << 23)).to(tl.float32, bitcast=True)
    exponent = biased - 126 - tl.where(small, 24, 0)
    return tl.where(normal, mantissa, x), tl.where(normal, exponent, 0)


@triton.jit
def _read(X, E, index, mask, RAW: tl.constexpr):
    value = tl.load(X + index, mask, 0.0)
    if RAW:
        return _split(value)
    else:
        return value, tl.load(E + index, mask, 0).to(tl.int32)


@triton.jit
def _align(x, shift):
    # Nonzero mantissa products have magnitude below one and only shift down.
    # Two normal powers of two cover even the subnormal FP32 result range.
    hi = tl.maximum(-126, tl.minimum(0, shift))
    lo = tl.maximum(-126, tl.minimum(0, shift + 126))
    first = ((hi + 127) << 23).to(tl.float32, bitcast=True)
    second = ((lo + 127) << 23).to(tl.float32, bitcast=True)
    return (x * first) * second


@triton.jit
def _dot(a, ae, b, be, c, ce):
    # Shape [row, contracted slot, channel]. Align nonzero terms before summation.
    terms = a * b
    powers = ae + be
    common = tl.max(tl.where(terms == 0, -2147483647, powers), 1)
    if c is not None:
        common = tl.maximum(common, tl.where(c == 0, -2147483647, ce))
    common = tl.where(common == -2147483647, 0, common)
    summed = tl.sum(_align(terms, powers - common[:, None, :]), 1)
    if c is not None:
        summed = summed + _align(c, ce - common)
    value, shift = _split(summed)
    return value, tl.where(value == 0, 0, common + shift)


@triton.jit
def _merge(
    J,
    JE,
    R,
    RE,
    OutJ,
    OutJE,
    OutR,
    OutRE,
    T,
    D: tl.constexpr,
    RAW: tl.constexpr,
    REVERSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One output column per program. Column 4 is the affine offset.
    pair = tl.program_id(0) // 5
    col = tl.program_id(0) % 5
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    i = tl.arange(0, 4)
    left = (pair // (T // 2)) * T + 2 * (pair % (T // 2))
    right = left + 1
    if REVERSE:
        left = (pair // (T // 2) + 1) * T - 1 - 2 * (pair % (T // 2))
        right = left - 1
    left = left.to(tl.int64)
    right = right.to(tl.int64)
    pair = pair.to(tl.int64)
    row = i[:, None, None]
    k = i[None, :, None]
    if REVERSE:
        # The reversed equation uses the transpose from one time step later.
        ji = ((right + 1) * 16 + 4 * k + row) * D + d[None, None, :]
    else:
        ji = (right * 16 + 4 * row + k) * D + d[None, None, :]
    a, ae = _read(J, JE, ji, d[None, None, :] < D, RAW)
    if col == 4:
        ri = (left * 4 + i[:, None]) * D + d[None, :]
        b, be = _read(R, RE, ri, d[None, :] < D, RAW)
        ci = (right * 4 + i[:, None]) * D + d[None, :]
        c, ce = _read(R, RE, ci, d[None, :] < D, RAW)
        v, e = _dot(a, ae, b[None, :, :], be[None, :, :], c, ce)
        oi = (pair * 4 + i[:, None]) * D + d[None, :]
        tl.store(OutR + oi, v, d[None, :] < D)
        tl.store(OutRE + oi, e, d[None, :] < D)
    else:
        if REVERSE:
            valid = pair % (T // 2) != 0
            bi = ((left + 1) * 16 + col * 4 + i[:, None]) * D + d[None, :]
            b, be = _read(J, JE, bi, (d[None, :] < D) & valid, RAW)
        else:
            bi = (left * 16 + i[:, None] * 4 + col) * D + d[None, :]
            b, be = _read(J, JE, bi, d[None, :] < D, RAW)
        v, e = _dot(a, ae, b[None, :, :], be[None, :, :], None, None)
        oi = (pair * 16 + i[:, None] * 4 + col) * D + d[None, :]
        tl.store(OutJ + oi, v, d[None, :] < D)
        tl.store(OutJE + oi, e, d[None, :] < D)


@triton.jit
def _expand(
    J,
    JE,
    R,
    RE,
    Odd,
    OddE,
    Out,
    OutE,
    T,
    D: tl.constexpr,
    RAW: tl.constexpr,
    REVERSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Emit an even endpoint and, when present, its already solved odd neighbor.
    pid = tl.program_id(0)
    count = (T + 1) // 2
    batch, t = pid // count, 2 * (pid % count)
    batch = batch.to(tl.int64)
    even = batch * T + t
    if REVERSE:
        even = batch * T + T - 1 - t
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    i = tl.arange(0, 4)
    v = i[:, None] * D + d[None, :]
    valid = d[None, :] < D
    c, ce = _read(R, RE, even * 4 * D + v, valid, RAW)
    odd_index = (batch * (T // 2) + t // 2) * 4 * D + v
    if t != 0:
        row = i[:, None, None]
        k = i[None, :, None]
        if REVERSE:
            ji = ((even + 1) * 16 + 4 * k + row) * D + d[None, None, :]
        else:
            ji = (even * 16 + 4 * row + k) * D + d[None, None, :]
        a, ae = _read(J, JE, ji, d[None, None, :] < D, RAW)
        prev, pe = _read(Odd, OddE, odd_index - 4 * D, valid, False)
        c, ce = _dot(a, ae, prev[None, :, :], pe[None, :, :], c, ce)
    odd, oe = _read(Odd, OddE, odd_index, valid & (t + 1 < T), False)
    neighbor = even - 1 if REVERSE else even + 1
    if RAW:
        c = libdevice.ldexp(c, ce)
        odd = libdevice.ldexp(odd, oe)
    else:
        tl.store(OutE + even * 4 * D + v, ce, valid)
        tl.store(OutE + neighbor * 4 * D + v, oe, valid & (t + 1 < T))
    tl.store(Out + even * 4 * D + v, c, valid)
    tl.store(Out + neighbor * 4 * D + v, odd, valid & (t + 1 < T))


def scaled_element_scan(jac, rhs, *, reverse=False):
    """Read FP32 leaves directly and only materialize exponents for internal nodes."""
    batch, time, _, width = rhs.shape
    if not jac.is_cuda or jac.dtype != torch.float32 or rhs.dtype != jac.dtype or rhs.device != jac.device:
        raise ValueError("scaled_element_triton requires FP32 inputs on one CUDA device")
    if jac.shape != (batch, time, 4, 4, width) or rhs.shape[2] != 4:
        raise ValueError("Expected [B,T,4,4,H] Jacobians and [B,T,4,H] offsets")
    if time < 2 or rhs.numel() == 0:
        return rhs.clone()
    block = min(64, max(8, triton.next_power_of_2(width)))
    tiles = triton.cdiv(width, block)
    levels = []
    j, r = jac.contiguous(), rhs.contiguous()
    je = re = None
    with torch.cuda.device(jac.device):
        while time > 1:
            raw = je is None
            levels.append((j, je, r, re))
            half = time // 2
            new_j = j.new_empty((batch, half, 4, 4, width))
            new_r = r.new_empty((batch, half, 4, width))
            # At most 128 exponent bits up or 148 down per leaf, plus the
            # alignment and renormalization shifts of the internal products.
            dtype = torch.int16 if len(levels) <= 6 else torch.int32
            new_je = torch.empty_like(new_j, dtype=dtype)
            new_re = torch.empty_like(new_r, dtype=dtype)
            _merge[(batch * half * 5, tiles)](
                j,
                je,
                r,
                re,
                new_j,
                new_je,
                new_r,
                new_re,
                time,
                width,
                raw,
                reverse and raw,
                block,
                num_warps=2,
            )
            j, je, r, re = new_j, new_je, new_r, new_re
            time = half
        while levels:
            j, je, offsets, oe = levels.pop()
            raw = je is None
            time = offsets.shape[1]
            out = torch.empty_like(offsets)
            out_e = None if raw else torch.empty_like(offsets, dtype=torch.int32)
            _expand[(batch * triton.cdiv(time, 2), tiles)](
                j,
                je,
                offsets,
                oe,
                r,
                re,
                out,
                out_e,
                time,
                width,
                raw,
                reverse and raw,
                block,
                num_warps=2,
            )
            r, re = out, out_e
    return r
