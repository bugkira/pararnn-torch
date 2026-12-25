"""One register-resident scaled linear solve per diagonal sLSTM Newton step."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from pararnn.kernels._fused_common import _tanh
from pararnn.kernels.newton_slstm import _slstm_pred_j, _slstm_pred_j_sigmoid
from pararnn.kernels.picard_stream import _batch_grid
from pararnn.kernels.scaled_scan import _align, _split
from pararnn.solvers.newton.config import NewtonConfig


class ResidualWorkspace:
    """Reuse counters for one batch size, hidden width and CUDA stream across lengths."""

    def __init__(self, wx):
        if (wx.ndim != 3 or not all(wx.shape) or wx.shape[2] % 4
                or not wx.is_cuda or wx.dtype not in (torch.float32, torch.bfloat16)):
            raise ValueError("Expected nonempty CUDA FP32 or BF16 projections [B,T,4D]")
        self._batch, _, self._gates = wx.shape
        self._stream = torch.cuda.current_stream(wx.device)
        pairs = self._batch * triton.cdiv(self._gates // 4, 16)
        self._counters = wx.new_zeros((pairs + 1,), dtype=torch.int32)

    def _for(self, wx):
        if (wx.device != self._counters.device or wx.ndim != 3
                or wx.shape[0] != self._batch or wx.shape[2] != self._gates):
            raise ValueError("Residual workspace device, batch or width mismatch")
        if torch.cuda.current_stream(wx.device) != self._stream:
            raise ValueError("Residual workspace belongs to another CUDA stream")
        return self._counters


@triton.jit
def _scaled_row(coeff, carry, offset):
    # Only nonzero structural entries are passed. Each carry has its own exponent.
    x, e = _split(offset)
    common = tl.where(x == 0, -2147483647, e)
    terms = ()
    for k in tl.static_range(len(coeff)):
        a, p = _split(coeff[k])
        b, q = carry[k][0], carry[k][1]
        v, power = a * b, p + q
        terms += ((v, power),)
        common = tl.maximum(common, tl.where(v == 0, -2147483647, power))
    common = tl.where(common == -2147483647, 0, common)
    total = tl.full(x.shape, 0.0, tl.float32)
    for k in tl.static_range(len(coeff)):
        v, power = terms[k]
        total += _align(v, power - common)
    value, shift = _split(total + _align(x, e - common))
    return value, tl.where(value == 0, 0, common + shift)


_MIN_COEFF = tl.constexpr(2.0**-38)
_MIN_OFFSET = tl.constexpr(2.0**-90)


@triton.jit
def _pack(x):
    a, e = _split(x)
    return a, e, x


@triton.jit
def _row(coeff, carry, offset):
    # Bound every nonzero product to [2^-94, 2^22], including the smallest carry.
    safe = (offset == 0) | ((tl.abs(offset) >= _MIN_OFFSET) & (tl.abs(offset) <= (1 << 20)))
    for k in tl.static_range(len(coeff)):
        a, e = tl.abs(coeff[k]), carry[k][1]
        safe = safe & ((a == 0) | ((a >= _MIN_COEFF) & (a <= 1024.0))) & (e >= -55) & (e <= 12)
    if tl.min(safe.to(tl.int32), 0):
        total = tl.full(offset.shape, 0.0, tl.float32)
        for k in tl.static_range(len(coeff)):
            # Match the scaled path's separate multiplication and addition.
            y = carry[k][2]
            total += tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;",
                constraints="=f,f,f",
                args=[coeff[k], y],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        return _pack(total + offset)
    else:
        # Preserve the pair even if its visible FP32 value rounds to zero.
        x, e = _scaled_row(coeff, carry, offset)
        return x, e, libdevice.ldexp(x, e)


@triton.jit
def _load4(ptr, off, mask, D: tl.constexpr):
    return (
        tl.load(ptr + off, mask, 0.0).to(tl.float32),
        tl.load(ptr + off + D, mask, 0.0).to(tl.float32),
        tl.load(ptr + off + 2 * D, mask, 0.0).to(tl.float32),
        tl.load(ptr + off + 3 * D, mask, 0.0).to(tl.float32),
    )


@triton.jit
def _store4(ptr, off, mask, D: tl.constexpr, values):
    for k in tl.static_range(4):
        tl.store(ptr + off + k * D, values[k], mask)


@triton.jit
def _forward_step(prev, cur, gates, weights, carry, eps, omega, SIGMOID: tl.constexpr):
    c, n, m, h = prev
    xi, xf, xz, xo = gates
    ri, rf, rz, ro = weights
    a, u, v, w = carry
    (cn, nn, mn, hn, j00, _, j02, j03, _, j11, j12, j13, _, _, j22, j23, j30, j31, j32, j33) = (
        _slstm_pred_j_sigmoid(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
        if SIGMOID
        else _slstm_pred_j(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
    )
    ac = _row((j00, j02, j03), (a, v, w), cn - cur[0])
    an = _row((j11, j12, j13), (u, v, w), nn - cur[1])
    am = _row((j22, j23), (v, w), mn - cur[2])
    ah = _row((j30, j31, j32, j33), (a, u, v, w), hn - cur[3])
    updated = (
        cur[0] + omega * ac[2],
        cur[1] + omega * an[2],
        cur[2] + omega * am[2],
        cur[3] + omega * ah[2],
    )
    return updated, (ac, an, am, ah)


@triton.jit
def _register_solve(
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
    BLOCK: tl.constexpr,
    K: tl.constexpr,
):
    # Each lane owns a complete (sample, channel) trajectory in both directions.
    b = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = d < D
    base = b * T * (4 * D) + d
    start = b * (4 * D) + d
    ri, rf, rz, ro = _load4(R, d, mask, D)
    zero = tl.full((BLOCK,), 0.0, tl.float32)
    if H0 is None:
        init = (zero, zero, zero, zero)
    else:
        init = _load4(H0, start, mask, D)
    if Partial is None:
        prev = ()
        carries = ()
        empty = (zero, tl.full((BLOCK,), 0, tl.int32), zero)
        for k in tl.static_range(K):
            prev += (init,)
            carries += ((empty, empty, empty, empty),)
    else:
        p = _load4(Partial, base + (T - 1) * (4 * D), mask, D)
        a, u, v, w = _pack(p[0]), _pack(p[1]), _pack(p[2]), _pack(p[3])
        gi, gf, gz, go = zero, zero, zero, zero
    for step in tl.range(T, num_stages=1):
        t = step if Partial is None else T - 1 - step
        off = base + t * (4 * D)
        gates = _load4(WX, off, mask, D)
        if Partial is None:
            # At time t, iteration k needs only its own previous input and
            # correction, and the current result from iteration k-1.
            cur = _load4(S, off, mask, D)
            inputs = ()
            updates = ()
            for k in tl.static_range(K):
                inputs += (cur,)
                cur, delta = _forward_step(
                    prev[k], cur, gates, (ri, rf, rz, ro), carries[k], eps, omega, SIGMOID
                )
                updates += (delta,)
            prev, carries = inputs, updates
            _store4(Out, off, mask, D, cur)
        else:
            xi, xf, xz, xo = gates
            prior = _load4(S, off - 4 * D, mask & (t > 0), D)
            c = tl.where(t > 0, prior[0], init[0])
            n = tl.where(t > 0, prior[1], init[1])
            m = tl.where(t > 0, prior[2], init[2])
            h = tl.where(t > 0, prior[3], init[3])
            (cn, nn, mn, hn, j00, _, j02, j03, _, j11, j12, j13, _, _, j22, j23, j30, j31, j32, j33) = (
                _slstm_pred_j_sigmoid(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
                if SIGMOID
                else _slstm_pred_j(c, n, m, h, xi, xf, xz, xo, ri, rf, rz, ro, eps)
            )
            # Gate VJP at t uses the current adjoint. j00 is f, j22 is d(m_new)/d(left).
            mc, mn_adj, mm, mh = a[2], u[2], v[2], w[2]
            z = _tanh(rz * h + xz)
            o = tl.sigmoid(ro * h + xo)
            ig = tl.exp(ri * h + xi - mn)
            denom = nn if SIGMOID else nn + eps
            dc = mc + mh * (o / denom)
            dn = mn_adj - mh * (o * cn / (denom * denom))
            if SIGMOID:
                dn = tl.where(j00 * n + ig >= 1.0, dn, 0.0)
            di = (dc * z + dn) * ig
            df = (dc * c + dn * n) * j00
            dm = mm - di - df
            di += dm * (1.0 - j22)
            df += dm * j22
            if SIGMOID:
                df *= tl.sigmoid(-(rf * h + xf))
            dz = dc * ig * (1.0 - z * z)
            do = mh * (cn / denom) * o * (1.0 - o)
            _store4(Out, off, mask, D, (di, df, dz, do))
            gi, gf, gz, go = gi + di * h, gf + df * h, gz + dz * h, go + do * h
            # mu[t-1] = J[t]^T mu[t] + partial[t-1]. At t=0 this yields grad_h0.
            q = _load4(Partial, off - 4 * D, mask & (t > 0), D)
            ac = _row((j00, j30), (a, w), q[0])
            an = _row((j11, j31), (u, w), q[1])
            am = _row((j02, j12, j22, j32), (a, u, v, w), q[2])
            ah = _row((j03, j13, j23, j33), (a, u, v, w), q[3])
            a, u, v, w = ac, an, am, ah
    if Partial is not None:
        _store4(GradR, start, mask, D, (gi, gf, gz, go))
        _store4(GradH0, start, mask, D, (a[2], u[2], v[2], w[2]))


def register_solve(
    states,
    wx,
    r,
    h0,
    *,
    eps,
    sigmoid,
    omega=1.0,
    partial=None,
    steps=1,
    parallel=False,
    scaled_window=NewtonConfig.scaled_window,
    jacobi_blocks=0,
    jacobi_scaled=False,
    jacobi_guard=False,
    fused_newton=False,
    return_residual=False,
    guard_variant=0,
    residual_workspace=None,
):
    """Return updated states or the gate, recurrent weight and initial state gradients.

    With return_residual, return (states, final residual maximum) asynchronously.
    """
    if return_residual and not fused_newton:
        raise ValueError("return_residual requires fused_newton")
    if residual_workspace is not None:
        if not return_residual:
            raise ValueError("residual_workspace requires return_residual")
        if not isinstance(residual_workspace, ResidualWorkspace):
            raise TypeError("Expected a ResidualWorkspace")
    b, t, slots, d = states.shape
    if guard_variant and not (jacobi_guard and guard_variant in range(1, 64)):
        raise ValueError("guard_variant requires jacobi_guard and a bit mask in 1..63")
    if jacobi_guard and not (jacobi_scaled and jacobi_blocks == 4):
        raise ValueError("jacobi_guard requires jacobi_scaled and jacobi_blocks=4")
    if jacobi_scaled and not jacobi_blocks:
        raise ValueError("jacobi_scaled requires jacobi_blocks")
    if jacobi_blocks and (not parallel or jacobi_blocks not in (2, 4, 8)):
        raise ValueError("jacobi_blocks requires parallel=True and 2, 4 or 8 blocks")
    if slots != 4 or not t or wx.shape != (b, t, 4 * d) or r.shape != (4, d):
        raise ValueError("Expected nonempty diagonal sLSTM inputs")
    if h0 is not None and h0.shape != (b, 4, d):
        raise ValueError("Expected h0 of shape (B,4,H)")
    if partial is not None and partial.shape != states.shape:
        raise ValueError("Expected adjoints with the state shape")
    for x in (states, wx, r, h0, partial):
        if x is not None and (not x.is_cuda or x.device != states.device or x.dtype != torch.float32):
            raise ValueError("scaled_register requires FP32 tensors on one CUDA device")
    out = states.new_empty(states.shape if partial is None else wx.shape)
    gr = gh = None
    if partial is not None:
        gr = states.new_empty((b, 4, d))
        gh = torch.empty_like(gr)
    if fused_newton:
        if not (jacobi_guard and sigmoid and steps == 3 and partial is None):
            raise ValueError("fused_newton requires three guarded G4 sigmoid forward steps")
        from pararnn.kernels.slstm_block_jacobi import _newton_g4_kernel

        with torch.cuda.device(states.device):
            peaks = counters = partial_max = maximum = None
            grid_d = triton.cdiv(d, 8)
            if return_residual:
                # Adjacent warps own the two halves of each original 32 x 16 tile.
                tiles, pairs = triton.cdiv(t, 32), triton.cdiv(d, 16)
                grid_d = 2 * pairs
                if residual_workspace is None:
                    peaks = wx.new_empty((b, tiles, pairs, 2))
                else:
                    counters = residual_workspace._for(wx)
                    peaks = wx.new_empty((b, pairs, tiles, 2))
                    partial_max = wx.new_empty((b, pairs), dtype=torch.int32)
                    maximum = wx.new_empty(())
            _newton_g4_kernel[_batch_grid(grid_d, b)](
                states.contiguous(), wx.contiguous(), r.contiguous(),
                None if h0 is None else h0.contiguous(), out, t, float(eps), float(omega), d, peaks,
                GUARD_VARIANT=guard_variant,
                ResidualCounters=counters, PairMax=partial_max, FinalMax=maximum, batch=b,
                FULL=return_residual and t % 32 == 0 and d % 16 == 0, num_warps=1, num_stages=1,
                # Triton n_spills includes stack padding, even for a spill-free kernel.
                ptx_options="--warn-on-spills --warning-as-error",
            )
        if maximum is not None:
            return out, maximum
        if return_residual:
            return out, torch.fmax(peaks[..., 0], peaks[..., 1]).amax()
        return out
    if parallel:
        from pararnn.kernels.slstm_parallel import tree_solve

        tree_solve(
            states, wx, r, h0, partial, out, gr, gh, eps, sigmoid, omega, steps,
            scaled_window, jacobi_blocks, jacobi_scaled, jacobi_guard, guard_variant,
        )
        return out if partial is None else (out, gr.sum(0), gh)
    block = 32
    with torch.cuda.device(states.device):
        _register_solve[(b, triton.cdiv(d, block))](
            states.contiguous(),
            wx.contiguous(),
            r.contiguous(),
            None if h0 is None else h0.contiguous(),
            None if partial is None else partial.contiguous(),
            out,
            gr,
            gh,
            t,
            float(eps),
            float(omega),
            d,
            sigmoid,
            block,
            steps,
            num_warps=1,
            num_stages=1,
        )
    if partial is None:
        return out
    return out, gr.sum(0), gh
