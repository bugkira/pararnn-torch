"""Triton step, 3×3 Jacobian and packed VJP for canonical sLSTM slots ``(c̄, ν, h)``."""

import triton
import triton.language as tl

from pararnn.kernels._fused_common import _softplus, _tanh

_NEG_INF = tl.constexpr(-1.0e30)


@triton.jit
def _logsigmoid(x):
    return -_softplus(-x)


@triton.jit
def _logaddexp(a, b):
    mx = tl.maximum(a, b)
    return mx + tl.log(tl.exp(a - mx) + tl.exp(b - mx))


@triton.jit
def pred_j3(c_prev, nu_prev, h_prev, zi_x, zf_x, zz_x, zo_x, ri, rf, rz, ro):
    """Return next ``(c̄, ν, h)`` and the row-major 3×3 Jacobian."""
    zi = ri * h_prev + zi_x
    zf = rf * h_prev + zf_x
    zz = rz * h_prev + zz_x
    zo = ro * h_prev + zo_x
    log_f = _logsigmoid(zf)
    a = log_f + nu_prev
    nu = _logaddexp(a, zi)
    g = tl.sigmoid(a - zi)
    one_m_g = tl.sigmoid(-(a - zi))
    w = g * one_m_g
    z = _tanh(zz)
    zp = 1.0 - z * z
    c = g * c_prev + one_m_g * z
    o = tl.sigmoid(zo)
    op = o * (1.0 - o)
    h = o * c
    sf = tl.sigmoid(-zf)
    u = sf * rf - ri
    delta = c_prev - z
    j00 = g
    j01 = w * delta
    j02 = w * delta * u + one_m_g * zp * rz
    j10 = 0.0 * g
    j11 = g
    j12 = g * sf * rf + one_m_g * ri
    j20 = o * g
    j21 = o * w * delta
    j22 = o * j02 + c * op * ro
    return c, nu, h, j00, j01, j02, j10, j11, j12, j20, j21, j22


@triton.jit
def fwd_step3(c_prev, nu_prev, h_prev, zi_x, zf_x, zz_x, zo_x, ri, rf, rz, ro):
    c, nu, h, _, _, _, _, _, _, _, _, _ = pred_j3(
        c_prev, nu_prev, h_prev, zi_x, zf_x, zz_x, zo_x, ri, rf, rz, ro
    )
    return c, nu, h


@triton.jit
def gate_vjp3(prev, wx, r, mu):
    """Packed VJP. ``mu`` is the adjoint of the current output state."""
    c_prev, _, h_prev = prev
    ri, rf, rz, ro = r
    xi, xf, xz, xo = wx
    mc, mn, mh = mu
    zi = ri * h_prev + xi
    zf = rf * h_prev + xf
    zz = rz * h_prev + xz
    zo = ro * h_prev + xo
    log_f = _logsigmoid(zf)
    # Reconstruct g from the previous canonical state. ν_prev is prev[1].
    nu_prev = prev[1]
    a = log_f + nu_prev
    g = tl.sigmoid(a - zi)
    one_m_g = tl.sigmoid(-(a - zi))
    w = g * one_m_g
    z = _tanh(zz)
    c = g * c_prev + one_m_g * z
    o = tl.sigmoid(zo)
    d_c = mc + mh * o
    d_zo = mh * c * o * (1.0 - o)
    d_zz = d_c * one_m_g * (1.0 - z * z)
    d_delta = d_c * w * (c_prev - z)
    d_zi = mn * one_m_g - d_delta
    d_zf = (mn * g + d_delta) * tl.sigmoid(-zf)
    return d_zi, d_zf, d_zz, d_zo
