"""Tile-local scaled diagonal sLSTM scans on Triton."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from pararnn.kernels._fused_common import _tanh
from pararnn.kernels.newton_slstm import _slstm_pred_j, _slstm_pred_j_sigmoid
from pararnn.kernels.scaled_scan import _align, _split
from pararnn.kernels.slstm_register import _load4, _store4
from pararnn.solvers.newton.config import _validate_scaled_window


@triton.jit
def _dot(j, b, row: tl.constexpr, offset):
    common = tl.full(j[0][0].shape, -1000000000, tl.int32)
    if offset is not None:
        common = tl.where(offset[0] == 0, common, offset[1])
    terms = ()
    for k in tl.static_range(4):
        a, p = j[4 * row + k]
        c, q = b[k]
        v, power = a * c, p + q
        terms += ((v, power),)
        common = tl.where(v == 0, common, tl.maximum(common, power))
    total = tl.full(j[0][0].shape, 0.0, tl.float32)
    for k in tl.static_range(4):
        v, power = terms[k]
        total += _align(v, power - common)
    if offset is not None:
        total += _align(offset[0], offset[1] - common)
    value, shift = _split(total)
    return value, tl.where(value == 0, 0, common + shift)


@triton.jit
def _neighbor(x, index):
    return tl.gather(x[0], index, 0), tl.gather(x[1], index, 0)


@triton.jit
def _select(cond, x, y):
    return tl.where(cond, x[0], y[0]), tl.where(cond, x[1], y[1])


@triton.jit
def _compose(j, index, active):
    columns = ()
    for col in tl.static_range(4):
        b = ()
        for k in tl.static_range(4):
            b += (_neighbor(j[4 * k + col], index),)
        for row in tl.static_range(4):
            columns += (_select(active, _dot(j, b, row, None), j[4 * row + col]),)
    result = ()
    for row in tl.static_range(4):
        for col in tl.static_range(4):
            result += (columns[4 * col + row],)
    return result


@triton.jit
def _apply(j, rhs, left, active):
    result = ()
    for row in tl.static_range(4):
        result += (_select(active, _dot(j, left, row, rhs[row]), rhs[row]),)
    return result


@triton.jit
def _scan(j, rhs, carry, lane, WINDOW: tl.constexpr):
    rhs = _apply(j, rhs, carry, lane == 0)
    stride = 1
    while stride < WINDOW:
        index = tl.maximum(0, lane - stride)
        left = ()
        for k in tl.static_range(4):
            left += (_neighbor(rhs[k], index),)
        rhs = _apply(j, rhs, left, lane >= stride)
        if 2 * stride < WINDOW:
            j = _compose(j, index, lane >= stride)
        stride *= 2
    return rhs


@triton.jit
def _tree_kernel(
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
    WINDOW: tl.constexpr,
):
    d = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, WINDOW)
    base = b * T * (4 * D) + d
    start = b * (4 * D) + d
    ri, rf, rz, ro = _load4(R, d, True, D)
    zero = tl.full((WINDOW,), 0.0, tl.float32)
    empty = zero, tl.full((WINDOW,), 0, tl.int32)
    if H0 is None:
        init = zero, zero, zero, zero
    else:
        init = _load4(H0, start + lane * 0, lane >= 0, D)
    if Partial is None:
        carry = empty, empty, empty, empty
    else:
        p = _load4(Partial, base + (T - 1) * (4 * D) + lane * 0, lane >= 0, D)
        carry = _split(p[0]), _split(p[1]), _split(p[2]), _split(p[3])
        gi, gf, gz, go = zero, zero, zero, zero
    edge = init
    for tile in tl.range(0, T, WINDOW, num_stages=1):
        t = tile + lane if Partial is None else T - 1 - tile - lane
        valid = (tile + lane) < T
        off = base + t * (4 * D)
        xi, xf, xz, xo = _load4(WX, off, valid, D)
        cur = _load4(S, off, valid, D)
        prev = ()
        if Partial is None:
            for k in tl.static_range(4):
                prev += (tl.where(lane == 0, edge[k], tl.gather(cur[k], tl.maximum(lane - 1, 0), 0)),)
        else:
            prior = _load4(S, off - 4 * D, valid & (t > 0), D)
            for k in tl.static_range(4):
                prev += (tl.where(t > 0, prior[k], init[k]),)
        c, n, m, h = prev
        pred = (
            _slstm_pred_j_sigmoid(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
            if SIGMOID
            else _slstm_pred_j(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
        )
        j = ()
        for row in tl.static_range(4):
            for col in tl.static_range(4):
                if Partial is None:
                    j += (_split(pred[4 + row * 4 + col] + zero),)
                else:
                    j += (_split(pred[4 + col * 4 + row] + zero),)
        rhs = ()
        if Partial is None:
            for k in tl.static_range(4):
                rhs += (_split(pred[k] - cur[k]),)
        else:
            q = _load4(Partial, off - 4 * D, valid & (t > 0), D)
            for k in tl.static_range(4):
                rhs += (_split(q[k]),)
        sol = _scan(j, rhs, carry, lane, WINDOW)
        next_carry = ()
        for k in tl.static_range(4):
            next_carry += (_neighbor(sol[k], lane * 0 + WINDOW - 1),)
        if Partial is None:
            next_edge = ()
            updated = ()
            for k in tl.static_range(4):
                next_edge += (tl.gather(cur[k], lane * 0 + WINDOW - 1, 0),)
                updated += (cur[k] + omega * libdevice.ldexp(sol[k][0], sol[k][1]),)
            cur = updated
            edge, carry = next_edge, next_carry
        else:
            mu, delta = (), ()
            for k in tl.static_range(4):
                y = libdevice.ldexp(sol[k][0], sol[k][1])
                delta += (y,)
                mu += (
                    tl.where(
                        lane == 0,
                        libdevice.ldexp(carry[k][0], carry[k][1]),
                        tl.gather(y, tl.maximum(0, lane - 1), 0),
                    ),
                )
            carry = next_carry
            _store4(GradH0, start + lane * 0, t == 0, D, delta)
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
            _store4(Out, off, valid, D, (di, df, dz, do))
            gi += tl.where(valid, di * h, 0.0)
            gf += tl.where(valid, df * h, 0.0)
            gz += tl.where(valid, dz * h, 0.0)
            go += tl.where(valid, do * h, 0.0)
        if Partial is None:
            _store4(Out, off, valid, D, cur)
    if Partial is not None:
        _store4(GradR, start, True, D, (tl.sum(gi, 0), tl.sum(gf, 0), tl.sum(gz, 0), tl.sum(go, 0)))


def tree_solve(
    states, wx, r, h0, partial, out, gr, gh, eps, sigmoid, omega, steps, scaled_window,
    jacobi_blocks=0, jacobi_scaled=False, jacobi_guard=False, guard_variant=0,
):
    b, t, _, d = states.shape
    _validate_scaled_window(scaled_window)
    window = min(scaled_window, max(32, triton.next_power_of_2(t)))
    if jacobi_blocks:
        from pararnn.kernels.slstm_block_jacobi import _jacobi_kernel

        kernel = _jacobi_kernel
        width = jacobi_blocks
        grid = (triton.cdiv(d, 32 // width), b)
        warps = 1
    else:
        kernel = _tree_kernel
        width, grid, warps = window, (d, b), window // 32
    if not 1 <= steps <= (3 if partial is None else 1):
        raise ValueError("Expected 1 to 3 forward steps or 1 reverse step")
    with torch.cuda.device(states.device):
        s, wx, r = states.contiguous(), wx.contiguous(), r.contiguous()
        init = h0.contiguous() if h0 is not None else None
        grad = partial.contiguous() if partial is not None else None
        tmp = torch.empty_like(s) if steps > 1 else None
        for step in range(steps):
            dst = out if (steps - step) % 2 else tmp
            kernel[grid](
                s,
                wx,
                r,
                init,
                grad,
                dst,
                gr,
                gh,
                t,
                float(eps),
                float(omega),
                d,
                sigmoid,
                width,
                num_warps=warps,
                **({"SCALED": True, "GUARD": jacobi_guard} if jacobi_scaled else {}),
                **({"GUARD_VARIANT": guard_variant,
                    "ptx_options": "--warn-on-spills --warning-as-error"} if guard_variant else {}),
                num_stages=1,
            )
            s = dst
