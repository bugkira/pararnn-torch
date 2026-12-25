"""Parallel Newton scan for ``ParaSLSTM(mix='head')``.

One Newton step is an affine monoid on the per-head matrix
``(4 d_head) × (4 d_head)``. On CUDA with a 16×16 head the scan is tiled: each CTA composes a
tile of leaves into one carry, one Triton program per head runs the
Blelloch scan of those carries, and the tiles then walk in parallel.
``leaf_mm`` / ``leaf_mv`` multiply a one-step Jacobian through its four
zero slot-blocks (``c←n``, ``n←c``, ``m←c``, ``m←n``) and its diagonal
slots. A product of two leaves is dense, so tile carries use a full
matmul.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda.libdevice import tanh as _nv_tanh

from pararnn.solvers.scan import (
    _blelloch_exclusive_,
    _blelloch_inclusive,
    _compose_dense,
    _fill_ident_dense,
)

# One CTA walks this many timesteps. The tile carries then meet in one
# Triton Blelloch, one row per program. 128 keeps the 16×16 chain inside
# one launch and still splits a long T across CTAs. The chain is 16-wide,
# so the recompute launches use one warp: four warps reissue the same
# sequential steps.
_TILE = 128


def _slot(t: Tensor, i: int, d: int) -> Tensor:
    return t[..., i * d : (i + 1) * d, :]


def _diag(leaf: Tensor, out_s: int, in_s: int, d: int) -> Tensor:
    block = leaf[..., out_s * d : (out_s + 1) * d, in_s * d : (in_s + 1) * d]
    return block.diagonal(dim1=-2, dim2=-1)


def _dense_h(leaf: Tensor, out_s: int, d: int) -> Tensor:
    return leaf[..., out_s * d : (out_s + 1) * d, 3 * d : 4 * d]


def leaf_mm(leaf: Tensor, mat: Tensor) -> Tensor:
    """``leaf @ mat``. ``leaf`` is one sLSTM head step, ``mat`` is ``(..., sd, sd)``."""
    d = leaf.shape[-1] // 4
    rows = []
    diag_slots = (
        ((0, 0), (0, 2)),
        ((1, 1), (1, 2)),
        ((2, 2),),
        ((3, 0), (3, 1), (3, 2)),
    )
    for out_s, slots in enumerate(diag_slots):
        acc = _dense_h(leaf, out_s, d) @ _slot(mat, 3, d)
        for _o, in_s in slots:
            acc = acc + _diag(leaf, out_s, in_s, d).unsqueeze(-1) * _slot(mat, in_s, d)
        rows.append(acc)
    return torch.cat(rows, dim=-2)


def leaf_mv(leaf: Tensor, vec: Tensor) -> Tensor:
    """``leaf @ vec`` for a packed ``(..., 4 d_head)`` vector."""
    d = leaf.shape[-1] // 4
    parts = []
    diag_slots = (
        ((0, 0), (0, 2)),
        ((1, 1), (1, 2)),
        ((2, 2),),
        ((3, 0), (3, 1), (3, 2)),
    )
    for out_s, slots in enumerate(diag_slots):
        vh = vec[..., 3 * d : 4 * d]
        acc = (_dense_h(leaf, out_s, d) @ vh.unsqueeze(-1)).squeeze(-1)
        for _o, in_s in slots:
            acc = acc + _diag(leaf, out_s, in_s, d) * vec[..., in_s * d : (in_s + 1) * d]
        parts.append(acc)
    return torch.cat(parts, dim=-1)


def _compose_leaf_right(
    j_r: Tensor, r_r: Tensor, j_l: Tensor, r_l: Tensor
) -> tuple[Tensor, Tensor]:
    return leaf_mm(j_r, j_l), leaf_mv(j_r, r_l) + r_r


def scan_head_monoid(jac: Tensor, residual: Tensor) -> Tensor:
    """Inclusive scan. ``jac`` ``(N, T, sd, sd)``, ``residual`` ``(N, T, sd)``."""
    if (
        jac.is_cuda
        and jac.shape[-1] == 16
        and jac.shape[-2] == 16
        and residual.shape[1] > 1
    ):
        return _scan_head_tiled(jac, residual)
    return _blelloch_inclusive(jac, residual, _compose_head, _fill_ident_dense)


def _compose_head(j_r: Tensor, r_r: Tensor, j_l: Tensor, r_l: Tensor) -> tuple[Tensor, Tensor]:
    """Leaf-aware when the right factor is still a one-step Jacobian.

    Products are dense, so this is the dense monoid multiply. ``leaf_mm``
    stays for the one-step factor, which the tiled kernel uses as a matvec.
    """
    return _compose_dense(j_r, r_r, j_l, r_l)


@triton.jit
def _tile_carry_kernel(
    j_ptr,
    r_ptr,
    cj_ptr,
    cr_ptr,
    time,
    stride_jn,
    stride_jt,
    stride_jr,
    stride_jc,
    stride_rn,
    stride_rt,
    stride_rd,
    stride_cjn,
    stride_cjt,
    stride_crn,
    stride_crt,
    TILE: tl.constexpr,
    SD: tl.constexpr,
):
    """Compose ``TILE`` leaves into one monoid carry. Later ⊕ earlier."""
    pid = tl.program_id(0)
    ntiles = tl.cdiv(time, TILE)
    row = pid // ntiles
    tile = pid - row * ntiles
    t0 = tile * TILE
    i = tl.arange(0, SD)
    eye = i[:, None] == i[None, :]
    acc_j = tl.where(eye, 1.0, 0.0).to(tl.float32)
    acc_r = tl.zeros((SD,), dtype=tl.float32)
    for k in tl.static_range(TILE):
        t = t0 + k
        if t < time:
            leaf = tl.load(
                j_ptr
                + row * stride_jn
                + t * stride_jt
                + i[:, None] * stride_jr
                + i[None, :] * stride_jc
            ).to(tl.float32)
            rr = tl.load(r_ptr + row * stride_rn + t * stride_rt + i * stride_rd).to(
                tl.float32
            )
            acc_j = tl.dot(leaf, acc_j, input_precision="ieee")
            acc_r = tl.sum(leaf * acc_r[None, :], axis=1) + rr
    tl.store(
        cj_ptr
        + row * stride_cjn
        + tile * stride_cjt
        + i[:, None] * SD
        + i[None, :],
        acc_j,
    )
    tl.store(cr_ptr + row * stride_crn + tile * stride_crt + i, acc_r)


@triton.jit
def _tile_apply_kernel(
    j_ptr,
    r_ptr,
    prefix_ptr,
    out_ptr,
    time,
    stride_jn,
    stride_jt,
    stride_jr,
    stride_jc,
    stride_rn,
    stride_rt,
    stride_rd,
    stride_pn,
    stride_pt,
    stride_pd,
    stride_on,
    stride_ot,
    stride_od,
    TILE: tl.constexpr,
    SD: tl.constexpr,
):
    """Walk the tile from the exclusive prefix. ``δ_{-1} = 0``, so the prefix residual is the incoming state."""
    pid = tl.program_id(0)
    ntiles = tl.cdiv(time, TILE)
    row = pid // ntiles
    tile = pid - row * ntiles
    t0 = tile * TILE
    i = tl.arange(0, SD)
    v = tl.load(prefix_ptr + row * stride_pn + tile * stride_pt + i * stride_pd).to(
        tl.float32
    )
    for k in tl.static_range(TILE):
        t = t0 + k
        if t < time:
            leaf = tl.load(
                j_ptr
                + row * stride_jn
                + t * stride_jt
                + i[:, None] * stride_jr
                + i[None, :] * stride_jc
            ).to(tl.float32)
            rr = tl.load(r_ptr + row * stride_rn + t * stride_rt + i * stride_rd).to(
                tl.float32
            )
            v = tl.sum(leaf * v[None, :], axis=1) + rr
            tl.store(out_ptr + row * stride_on + t * stride_ot + i * stride_od, v)


def _scan_head_tiled(jac: Tensor, residual: Tensor) -> Tensor:
    """Tile reduction, exclusive Blelloch of the carries, then a parallel walk."""
    n, time, sd, _ = jac.shape
    tile = _TILE
    ntiles = (time + tile - 1) // tile
    carry_j = jac.new_empty(n, ntiles, sd, sd)
    carry_r = residual.new_empty(n, ntiles, sd)
    grid = (n * ntiles,)
    _tile_carry_kernel[grid](
        jac,
        residual,
        carry_j,
        carry_r,
        time,
        jac.stride(0),
        jac.stride(1),
        jac.stride(2),
        jac.stride(3),
        residual.stride(0),
        residual.stride(1),
        residual.stride(2),
        carry_j.stride(0),
        carry_j.stride(1),
        carry_r.stride(0),
        carry_r.stride(1),
        TILE=tile,
        SD=sd,
    )
    width = 1 << (ntiles - 1).bit_length()
    j = jac.new_empty(n, width, sd, sd)
    r = residual.new_empty(n, width, sd)
    j[:, :ntiles] = carry_j
    r[:, :ntiles] = carry_r
    if width > ntiles:
        _fill_ident_dense(j[:, ntiles:])
        r[:, ntiles:] = 0
    _blelloch_exclusive_(j, r, _compose_dense, _fill_ident_dense)
    prefix = r[:, :ntiles].contiguous()
    out = residual.new_empty(n, time, sd)
    _tile_apply_kernel[grid](
        jac,
        residual,
        prefix,
        out,
        time,
        jac.stride(0),
        jac.stride(1),
        jac.stride(2),
        jac.stride(3),
        residual.stride(0),
        residual.stride(1),
        residual.stride(2),
        prefix.stride(0),
        prefix.stride(1),
        prefix.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        TILE=tile,
        SD=sd,
    )
    return out


@triton.jit
def _pack4(c, n, m, h):
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    return (
        tl.sum(tl.where(i4[None, :] == i16[:, None], c[None, :], 0.0), axis=1)
        + tl.sum(tl.where(i4[None, :] == (i16 - 4)[:, None], n[None, :], 0.0), axis=1)
        + tl.sum(tl.where(i4[None, :] == (i16 - 8)[:, None], m[None, :], 0.0), axis=1)
        + tl.sum(tl.where(i4[None, :] == (i16 - 12)[:, None], h[None, :], 0.0), axis=1)
    )


@triton.jit
def _take_rows(mat, SLOT: tl.constexpr):
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    return tl.sum(
        tl.where(
            i16[None, :, None] == (SLOT * 4 + i4)[:, None, None],
            tl.expand_dims(mat, 0),
            0.0,
        ),
        axis=1,
    )


@triton.jit
def _place_rows(block, SLOT: tl.constexpr):
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    return tl.sum(
        tl.where(
            i4[None, :, None] == (i16 - SLOT * 4)[:, None, None],
            tl.expand_dims(block, 0),
            0.0,
        ),
        axis=1,
    )


@triton.jit
def _mix4(h, r, wx):
    """``wx + R h`` with ``R`` stored ``(in, out)``."""
    return wx + tl.sum(tl.expand_dims(h, 1) * r, 0)


@triton.jit
def _exp_factors(c, n, m, h, r_i, r_f, r_z, r_o, wx_i, wx_f, wx_z, wx_o, eps):
    """One exp-gate head step and the nonzero blocks of its Jacobian."""
    z_i = _mix4(h, r_i, wx_i)
    z_f = _mix4(h, r_f, wx_f)
    z_z = _mix4(h, r_z, wx_z)
    z_o = _mix4(h, r_o, wx_o)
    left = z_f + m
    m_new = tl.where(left >= z_i, left, z_i)
    alpha = tl.where(left > z_i, 1.0, tl.where(left == z_i, 0.5, 0.0))
    i_t = tl.exp(z_i - m_new)
    f_t = tl.exp(z_f + m - m_new)
    z = _nv_tanh(z_z)
    n_new = f_t * n + i_t
    c_new = f_t * c + i_t * z
    o = 1.0 / (1.0 + tl.exp(-z_o))
    denom = n_new + eps
    h_new = o * (c_new / denom)
    j_zi = tl.trans(r_i)
    j_zf = tl.trans(r_f)
    j_zz = tl.trans(r_z)
    j_zo = tl.trans(r_o)
    beta = 1.0 - alpha
    dm = tl.expand_dims(alpha, 1) * j_zf + tl.expand_dims(beta, 1) * j_zi
    di_dm = -i_t * alpha
    df_dm = f_t * beta
    di_dh = tl.expand_dims(i_t, 1) * (j_zi - dm)
    df_dh = tl.expand_dims(f_t, 1) * (j_zf - dm)
    dz_dh = tl.expand_dims(1.0 - z * z, 1) * j_zz
    do_dh = tl.expand_dims(o * (1.0 - o), 1) * j_zo
    j_cm = df_dm * c + di_dm * z
    j_nm = df_dm * n + di_dm
    j_ch = (
        df_dh * tl.expand_dims(c, 1)
        + di_dh * tl.expand_dims(z, 1)
        + tl.expand_dims(i_t, 1) * dz_dh
    )
    j_nh = df_dh * tl.expand_dims(n, 1) + di_dh
    inv = o / denom
    dn = -o * c_new / (denom * denom)
    du = c_new / denom
    j_hh = (
        tl.expand_dims(inv, 1) * j_ch
        + tl.expand_dims(dn, 1) * j_nh
        + tl.expand_dims(du, 1) * do_dh
    )
    j_hc = inv * f_t
    j_hn = dn * f_t
    j_hm = inv * j_cm + dn * j_nm
    return (
        f_t,
        j_cm,
        j_nm,
        alpha,
        j_hc,
        j_hn,
        j_hm,
        j_ch,
        j_nh,
        dm,
        j_hh,
        c_new,
        n_new,
        m_new,
        h_new,
    )


@triton.jit
def _sigmoid_factors(c, n, m, h, r_i, r_f, r_z, r_o, wx_i, wx_f, wx_z, wx_o):
    """FlashRNN 1.0.6 step. Same Jacobian slots as ``_exp_factors``.

    Forget is ``logsigmoid``. ``n == 0`` sets ``m = z_i``. ``n`` is floored
    at 1, and the readout is ``o c / n``. ``fc`` multiplies the cell diagonal,
    ``fn`` the normalizer diagonal.
    """
    z_i = _mix4(h, r_i, wx_i)
    z_f = _mix4(h, r_f, wx_f)
    z_z = _mix4(h, r_z, wx_z)
    z_o = _mix4(h, r_o, wx_o)
    neg = -z_f
    softplus = tl.maximum(neg, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(neg)))
    log_f = -softplus
    left = log_f + m
    first = n == 0
    m_raw = tl.where(left >= z_i, left, z_i)
    m_new = tl.where(first, z_i, m_raw)
    alpha_tie = tl.where(left > z_i, 1.0, tl.where(left == z_i, 0.5, 0.0))
    alpha = tl.where(first, 0.0, alpha_tie)
    i_t = tl.exp(z_i - m_new)
    f_t = tl.exp(left - m_new)
    z = _nv_tanh(z_z)
    s_n = f_t * n + i_t
    n_new = tl.where(s_n >= 1.0, s_n, 1.0)
    n_s = tl.where(s_n >= 1.0, 1.0, 0.0)
    c_new = f_t * c + i_t * z
    o = 1.0 / (1.0 + tl.exp(-z_o))
    denom = n_new
    h_new = o * (c_new / denom)
    dleft = 1.0 / (1.0 + tl.exp(z_f))
    j_zi = tl.trans(r_i)
    j_zf = tl.expand_dims(dleft, 1) * tl.trans(r_f)
    j_zz = tl.trans(r_z)
    j_zo = tl.trans(r_o)
    beta = 1.0 - alpha
    dm = tl.expand_dims(alpha, 1) * j_zf + tl.expand_dims(beta, 1) * j_zi
    di_dm = -i_t * alpha
    df_dm = f_t * beta
    di_dh = tl.expand_dims(i_t, 1) * (j_zi - dm)
    df_dh = tl.expand_dims(f_t, 1) * (j_zf - dm)
    dz_dh = tl.expand_dims(1.0 - z * z, 1) * j_zz
    do_dh = tl.expand_dims(o * (1.0 - o), 1) * j_zo
    j_cm = df_dm * c + di_dm * z
    j_nm = n_s * (df_dm * n + di_dm)
    j_ch = (
        df_dh * tl.expand_dims(c, 1)
        + di_dh * tl.expand_dims(z, 1)
        + tl.expand_dims(i_t, 1) * dz_dh
    )
    j_nh = tl.expand_dims(n_s, 1) * (df_dh * tl.expand_dims(n, 1) + di_dh)
    inv = o / denom
    dn = -o * c_new / (denom * denom)
    du = c_new / denom
    j_hh = (
        tl.expand_dims(inv, 1) * j_ch
        + tl.expand_dims(dn, 1) * j_nh
        + tl.expand_dims(du, 1) * do_dh
    )
    j_hc = inv * f_t
    j_hn = dn * (n_s * f_t)
    j_hm = inv * j_cm + dn * j_nm
    return (
        f_t,
        n_s * f_t,
        j_cm,
        j_nm,
        alpha,
        j_hc,
        j_hn,
        j_hm,
        j_ch,
        j_nh,
        dm,
        j_hh,
        c_new,
        n_new,
        m_new,
        h_new,
    )


@triton.jit
def _leaf_factors(
    c, n, m, h, r_i, r_f, r_z, r_o, wx_i, wx_f, wx_z, wx_o, eps, SIGMOID: tl.constexpr
):
    """``recurrence='exp'`` or ``recurrence='sigmoid'``. Both return ``(fc, fn, …)``."""
    if SIGMOID:
        return _sigmoid_factors(c, n, m, h, r_i, r_f, r_z, r_o, wx_i, wx_f, wx_z, wx_o)
    f, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, c_new, n_new, m_new, h_new = (
        _exp_factors(c, n, m, h, r_i, r_f, r_z, r_o, wx_i, wx_f, wx_z, wx_o, eps)
    )
    return (
        f,
        f,
        j_cm,
        j_nm,
        alpha,
        j_hc,
        j_hn,
        j_hm,
        j_ch,
        j_nh,
        dm,
        j_hh,
        c_new,
        n_new,
        m_new,
        h_new,
    )


@triton.jit
def _hcol(block, v):
    """``(out, in) @ (in,)``."""
    return tl.sum(block * tl.expand_dims(v, 0), 1)


@triton.jit
def _hcol_basis(block, v):
    """``(out, in) @ (basis, in)`` → ``(basis, out)``."""
    return tl.sum(tl.expand_dims(block, 0) * tl.expand_dims(v, 1), 2)


@triton.jit
def _jv(fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, vc, vn, vm, vh):
    """One structured ``J @ v``. ``fc`` / ``fn`` are the cell and normalizer diagonals."""
    oc = fc * vc + j_cm * vm + _hcol(j_ch, vh)
    on = fn * vn + j_nm * vm + _hcol(j_nh, vh)
    om = alpha * vm + _hcol(dm, vh)
    oh = j_hc * vc + j_hn * vn + j_hm * vm + _hcol(j_hh, vh)
    return oc, on, om, oh


@triton.jit
def _jtv(fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, mc, mn, mm, mh):
    """One structured ``J^T @ μ``. Dense blocks contract on the output axis."""
    oc = fc * mc + j_hc * mh
    on = fn * mn + j_hn * mh
    om = j_cm * mc + j_nm * mn + alpha * mm + j_hm * mh
    oh = (
        _hcol(tl.trans(j_ch), mc)
        + _hcol(tl.trans(j_nh), mn)
        + _hcol(tl.trans(dm), mm)
        + _hcol(tl.trans(j_hh), mh)
    )
    return oc, on, om, oh


@triton.jit
def _store_head4(ptr, val, base, stride_slot, stride_chan, head, SLOT: tl.constexpr):
    i4 = tl.arange(0, 4)
    tl.store(ptr + base + SLOT * stride_slot + (head * 4 + i4) * stride_chan, val)


@triton.jit
def _jv_basis(fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, vc, vn, vm, vh):
    """``J`` applied to 16 basis columns. Each argument is ``(basis, channel)``."""
    oc = tl.expand_dims(fc, 0) * vc + tl.expand_dims(j_cm, 0) * vm + _hcol_basis(j_ch, vh)
    on = tl.expand_dims(fn, 0) * vn + tl.expand_dims(j_nm, 0) * vm + _hcol_basis(j_nh, vh)
    om = tl.expand_dims(alpha, 0) * vm + _hcol_basis(dm, vh)
    oh = (
        tl.expand_dims(j_hc, 0) * vc
        + tl.expand_dims(j_hn, 0) * vn
        + tl.expand_dims(j_hm, 0) * vm
        + _hcol_basis(j_hh, vh)
    )
    return oc, on, om, oh


@triton.jit
def _load_head4(ptr, base, stride_slot, stride_chan, head, SLOT: tl.constexpr):
    i4 = tl.arange(0, 4)
    return tl.load(ptr + base + SLOT * stride_slot + (head * 4 + i4) * stride_chan).to(tl.float32)


@triton.jit
def _load_incoming_head4(
    h_ptr,
    hin_ptr,
    batch,
    idx,
    stride_hb,
    stride_ht,
    stride_hs,
    stride_hd,
    stride_hinb,
    stride_hins,
    stride_hind,
    head,
    SLOT: tl.constexpr,
    PREPENDED: tl.constexpr,
):
    """Incoming state at step ``idx``.

    ``PREPENDED``: ``h[idx]`` is already that state. Otherwise ``idx == 0``
    is ``h0`` and ``idx > 0`` is ``S*_{idx-1}``.
    """
    if PREPENDED:
        base = batch * stride_hb + idx * stride_ht
        return _load_head4(h_ptr, base, stride_hs, stride_hd, head, SLOT)
    if idx == 0:
        base = batch * stride_hinb
        return _load_head4(hin_ptr, base, stride_hins, stride_hind, head, SLOT)
    base = batch * stride_hb + (idx - 1) * stride_ht
    return _load_head4(h_ptr, base, stride_hs, stride_hd, head, SLOT)


@triton.jit
def _load_wx4(ptr, base, stride_chan, d_h, head, GATE: tl.constexpr):
    i4 = tl.arange(0, 4)
    return tl.load(ptr + base + (GATE * d_h + head * 4 + i4) * stride_chan).to(tl.float32)


@triton.jit
def _load_r4(ptr, stride_g, stride_h, stride_in, stride_out, head, GATE: tl.constexpr):
    i4 = tl.arange(0, 4)
    return tl.load(
        ptr + GATE * stride_g + head * stride_h + i4[:, None] * stride_in + i4[None, :] * stride_out
    ).to(tl.float32)


@triton.jit
def _tile_carry_recompute_kernel(
    states_ptr,
    wx_ptr,
    r_ptr,
    h0_ptr,
    cj_ptr,
    cr_ptr,
    time,
    n_heads,
    d_h,
    eps,
    stride_sb,
    stride_st,
    stride_ss,
    stride_sd,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rh,
    stride_rin,
    stride_rout,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_cjn,
    stride_cjt,
    stride_crn,
    stride_crt,
    tile,
    SIGMOID: tl.constexpr,
):
    """Compose a tile of head steps. Leaves are rebuilt, not loaded."""
    pid = tl.program_id(0)
    ntiles = tl.cdiv(time, tile)
    row = pid // ntiles
    tile_id = pid - row * ntiles
    batch = row // n_heads
    head = row - batch * n_heads
    t0 = tile_id * tile
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    b = i16[:, None]
    r_i = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 0)
    r_f = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 1)
    r_z = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 2)
    r_o = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 3)
    # Identity in slot layout: column b is the unit vector of slot b//4, channel b%4.
    jc = tl.where((b < 4) & (i4[None, :] == b), 1.0, 0.0)
    jn = tl.where((b >= 4) & (b < 8) & (i4[None, :] == b - 4), 1.0, 0.0)
    jm = tl.where((b >= 8) & (b < 12) & (i4[None, :] == b - 8), 1.0, 0.0)
    jh = tl.where((b >= 12) & (i4[None, :] == b - 12), 1.0, 0.0)
    rc = tl.zeros((4,), dtype=tl.float32)
    rn = tl.zeros((4,), dtype=tl.float32)
    rm = tl.zeros((4,), dtype=tl.float32)
    rh = tl.zeros((4,), dtype=tl.float32)
    for k in range(tile):
        t = t0 + k
        if t < time:
            if t == 0:
                base_prev = batch * stride_h0b
                c = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 0)
                n = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 1)
                m = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 2)
                h = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 3)
            else:
                base_prev = batch * stride_sb + (t - 1) * stride_st
                c = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 0)
                n = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 1)
                m = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 2)
                h = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 3)
            base_now = batch * stride_sb + t * stride_st
            gc = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 0)
            gn = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 1)
            gm = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 2)
            gh = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 3)
            base_wx = batch * stride_wb + t * stride_wt
            (
                fc,
                fn,
                j_cm,
                j_nm,
                alpha,
                j_hc,
                j_hn,
                j_hm,
                j_ch,
                j_nh,
                dm,
                j_hh,
                c_new,
                n_new,
                m_new,
                h_new,
            ) = _leaf_factors(
                c,
                n,
                m,
                h,
                r_i,
                r_f,
                r_z,
                r_o,
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 0),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 1),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 2),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 3),
                eps,
                SIGMOID,
            )
            jc, jn, jm, jh = _jv_basis(
                fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, jc, jn, jm, jh
            )
            rc, rn, rm, rh = _jv(
                fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, rc, rn, rm, rh
            )
            rc = rc + c_new - gc
            rn = rn + n_new - gn
            rm = rm + m_new - gm
            rh = rh + h_new - gh
    # One dense carry for the short Blelloch. Columns were basis vectors, so
    # the matrix is the transpose of the slot batches.
    acc_j = (
        _place_rows(tl.trans(jc), 0)
        + _place_rows(tl.trans(jn), 1)
        + _place_rows(tl.trans(jm), 2)
        + _place_rows(tl.trans(jh), 3)
    )
    acc_r = _pack4(rc, rn, rm, rh)
    tl.store(
        cj_ptr + row * stride_cjn + tile_id * stride_cjt + i16[:, None] * 16 + i16[None, :],
        acc_j,
    )
    tl.store(cr_ptr + row * stride_crn + tile_id * stride_crt + i16, acc_r)


@triton.jit
def _tile_apply_recompute_kernel(
    states_ptr,
    wx_ptr,
    r_ptr,
    h0_ptr,
    prefix_ptr,
    out_ptr,
    time,
    n_heads,
    d_h,
    eps,
    stride_sb,
    stride_st,
    stride_ss,
    stride_sd,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_rg,
    stride_rh,
    stride_rin,
    stride_rout,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_pn,
    stride_pt,
    stride_pd,
    stride_on,
    stride_ot,
    stride_od,
    tile,
    SIGMOID: tl.constexpr,
):
    """Walk the tile from the exclusive prefix, rebuilding each leaf."""
    pid = tl.program_id(0)
    ntiles = tl.cdiv(time, tile)
    row = pid // ntiles
    tile_id = pid - row * ntiles
    batch = row // n_heads
    head = row - batch * n_heads
    t0 = tile_id * tile
    i4 = tl.arange(0, 4)
    i16 = tl.arange(0, 16)
    r_i = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 0)
    r_f = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 1)
    r_z = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 2)
    r_o = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 3)
    prefix = tl.load(
        prefix_ptr + row * stride_pn + tile_id * stride_pt + i16 * stride_pd
    ).to(tl.float32)
    vc = tl.sum(tl.where(i16[None, :] == i4[:, None], prefix[None, :], 0.0), 1)
    vn = tl.sum(tl.where(i16[None, :] == (4 + i4)[:, None], prefix[None, :], 0.0), 1)
    vm = tl.sum(tl.where(i16[None, :] == (8 + i4)[:, None], prefix[None, :], 0.0), 1)
    vh = tl.sum(tl.where(i16[None, :] == (12 + i4)[:, None], prefix[None, :], 0.0), 1)
    for k in range(tile):
        t = t0 + k
        if t < time:
            if t == 0:
                base_prev = batch * stride_h0b
                c = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 0)
                n = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 1)
                m = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 2)
                h = _load_head4(h0_ptr, base_prev, stride_h0s, stride_h0d, head, 3)
            else:
                base_prev = batch * stride_sb + (t - 1) * stride_st
                c = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 0)
                n = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 1)
                m = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 2)
                h = _load_head4(states_ptr, base_prev, stride_ss, stride_sd, head, 3)
            base_now = batch * stride_sb + t * stride_st
            gc = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 0)
            gn = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 1)
            gm = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 2)
            gh = _load_head4(states_ptr, base_now, stride_ss, stride_sd, head, 3)
            base_wx = batch * stride_wb + t * stride_wt
            (
                fc,
                fn,
                j_cm,
                j_nm,
                alpha,
                j_hc,
                j_hn,
                j_hm,
                j_ch,
                j_nh,
                dm,
                j_hh,
                c_new,
                n_new,
                m_new,
                h_new,
            ) = _leaf_factors(
                c,
                n,
                m,
                h,
                r_i,
                r_f,
                r_z,
                r_o,
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 0),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 1),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 2),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 3),
                eps,
                SIGMOID,
            )
            vc, vn, vm, vh = _jv(
                fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, vc, vn, vm, vh
            )
            vc = vc + c_new - gc
            vn = vn + n_new - gn
            vm = vm + m_new - gm
            vh = vh + h_new - gh
            base_o = out_ptr + row * stride_on + t * stride_ot
            tl.store(base_o + i4 * stride_od, vc)
            tl.store(base_o + (4 + i4) * stride_od, vn)
            tl.store(base_o + (8 + i4) * stride_od, vm)
            tl.store(base_o + (12 + i4) * stride_od, vh)


@triton.jit
def _mm16(a, b):
    """``(16, 16) @ (16, 16)`` in fp32."""
    return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _mv16(a, v):
    """``(16, 16) @ (16,)`` in fp32."""
    return tl.sum(a * v[None, :], 1)


@triton.jit
def _load_mat16(ptr, row, t, stride_n, stride_t):
    i = tl.arange(0, 16)
    return tl.load(ptr + row * stride_n + t * stride_t + i[:, None] * 16 + i[None, :]).to(
        tl.float32
    )


@triton.jit
def _store_mat16(ptr, row, t, stride_n, stride_t, block):
    i = tl.arange(0, 16)
    tl.store(ptr + row * stride_n + t * stride_t + i[:, None] * 16 + i[None, :], block)


@triton.jit
def _load_vec16(ptr, row, t, stride_n, stride_t):
    i = tl.arange(0, 16)
    return tl.load(ptr + row * stride_n + t * stride_t + i).to(tl.float32)


@triton.jit
def _store_vec16(ptr, row, t, stride_n, stride_t, vec):
    i = tl.arange(0, 16)
    tl.store(ptr + row * stride_n + t * stride_t + i, vec)


@triton.jit(do_not_specialize=["width"])
def _carry_exclusive_kernel(
    j_ptr,
    r_ptr,
    width,
    stride_jn,
    stride_jt,
    stride_rn,
    stride_rt,
):
    """In-place exclusive Blelloch of one head's tile carries. ``width`` is 2**k."""
    row = tl.program_id(0)
    i = tl.arange(0, 16)
    step = 2
    while step <= width:
        span = step // 2
        right = step - 1
        while right < width:
            left = right - span
            j_r = _load_mat16(j_ptr, row, right, stride_jn, stride_jt)
            j_l = _load_mat16(j_ptr, row, left, stride_jn, stride_jt)
            r_r = _load_vec16(r_ptr, row, right, stride_rn, stride_rt)
            r_l = _load_vec16(r_ptr, row, left, stride_rn, stride_rt)
            _store_mat16(j_ptr, row, right, stride_jn, stride_jt, _mm16(j_r, j_l))
            _store_vec16(r_ptr, row, right, stride_rn, stride_rt, _mv16(j_r, r_l) + r_r)
            right += step
        step *= 2
    _store_mat16(
        j_ptr,
        row,
        width - 1,
        stride_jn,
        stride_jt,
        tl.where(i[:, None] == i[None, :], 1.0, 0.0),
    )
    _store_vec16(r_ptr, row, width - 1, stride_rn, stride_rt, tl.zeros((16,), dtype=tl.float32))
    step = width
    while step >= 2:
        span = step // 2
        right = step - 1
        while right < width:
            left = right - span
            j_l = _load_mat16(j_ptr, row, left, stride_jn, stride_jt)
            r_l = _load_vec16(r_ptr, row, left, stride_rn, stride_rt)
            j_r = _load_mat16(j_ptr, row, right, stride_jn, stride_jt)
            r_r = _load_vec16(r_ptr, row, right, stride_rn, stride_rt)
            _store_mat16(j_ptr, row, left, stride_jn, stride_jt, j_r)
            _store_vec16(r_ptr, row, left, stride_rn, stride_rt, r_r)
            _store_mat16(j_ptr, row, right, stride_jn, stride_jt, _mm16(j_l, j_r))
            _store_vec16(r_ptr, row, right, stride_rn, stride_rt, _mv16(j_l, r_r) + r_l)
            right += step
        step = step // 2


def _exclusive_carry16_(j: Tensor, r: Tensor) -> None:
    """Exclusive scan along time. ``j`` is ``(n, 2**k, 16, 16)``, ``r`` matches."""
    _carry_exclusive_kernel[(j.shape[0],)](
        j,
        r,
        j.shape[1],
        j.stride(0),
        j.stride(1),
        r.stride(0),
        r.stride(1),
        num_warps=1,
    )


def _scan_head_recompute(
    states: Tensor,
    wx: Tensor,
    r_head: Tensor,
    h0: Tensor,
    eps: float,
    *,
    sigmoid: bool = False,
    out_in: bool = False,
) -> Tensor:
    """Inclusive head scan. ``states`` is ``(B, T, 4, d_h)``, ``d_head`` is 4.

    ``flash`` selects the FlashRNN step. ``out_in`` means ``R`` is stored
    ``(gate, block, out, in)``; the kernel still multiplies ``(in, out)``.
    """
    batch, time, _slots, d_h = states.shape
    n_heads = r_head.shape[1]
    stride_in, stride_out = r_head.stride(2), r_head.stride(3)
    if out_in:
        stride_in, stride_out = stride_out, stride_in
    n = batch * n_heads
    tile = _TILE
    ntiles = (time + tile - 1) // tile
    sd = 16
    width = 1 << (ntiles - 1).bit_length()
    carry_j = states.new_empty(n, width, sd, sd)
    carry_r = states.new_empty(n, width, sd)
    grid = (n * ntiles,)
    args = (
        states,
        wx,
        r_head,
        h0,
        time,
        n_heads,
        d_h,
        float(eps),
        states.stride(0),
        states.stride(1),
        states.stride(2),
        states.stride(3),
        wx.stride(0),
        wx.stride(1),
        wx.stride(2),
        r_head.stride(0),
        r_head.stride(1),
        stride_in,
        stride_out,
        h0.stride(0),
        h0.stride(1),
        h0.stride(2),
    )
    _tile_carry_recompute_kernel[grid](
        *args[:4],
        carry_j,
        carry_r,
        *args[4:],
        carry_j.stride(0),
        carry_j.stride(1),
        carry_r.stride(0),
        carry_r.stride(1),
        tile,
        sigmoid,
        num_warps=1,
    )
    if width > ntiles:
        _fill_ident_dense(carry_j[:, ntiles:])
        carry_r[:, ntiles:] = 0
    _exclusive_carry16_(carry_j, carry_r)
    prefix = carry_r[:, :ntiles]
    out = states.new_empty(n, time, sd)
    _tile_apply_recompute_kernel[grid](
        *args[:4],
        prefix,
        out,
        *args[4:],
        prefix.stride(0),
        prefix.stride(1),
        prefix.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        tile,
        sigmoid,
        num_warps=1,
    )
    return out


def newton_slstm_head_parallel(
    cell: torch.nn.Module,
    wx: Tensor,
    *,
    h0: Tensor | None,
    states: Tensor,
    max_iters: int,
    omega: float,
    serial_ref: bool = False,
) -> Tensor:
    """K Newton steps. Each linear correction is a scan of the head monoid.

    ``d_head=4`` on CUDA rebuilds the one-step leaf inside the tile.
    Default is the remat ``BLOCK_T=32`` path; ``serial_ref=True`` keeps the
    TILE=128 walk. Other widths materialize the packed Jacobian and scan that.
    """
    from pararnn.layout import prepend_state
    from pararnn.solvers.newton.dispatch import _head_slot_pack, _head_slot_unpack

    rec = getattr(cell, "recurrence", "exp")
    recompute = wx.is_cuda and getattr(cell, "d_head", None) == 4 and rec in ("exp", "sigmoid")
    sigmoid = rec == "sigmoid"
    out_in = getattr(cell, "r_layout", "in_out") == "out_in"
    h0_buf = None
    if recompute:
        if h0 is None:
            h0_buf = states.new_zeros(states.shape[0], states.shape[2], states.shape[3])
        else:
            h0_buf = h0
        r_head = cell.clipped_r_head()
    x_dummy = None if recompute else wx.new_zeros(wx.shape[0], wx.shape[1], cell.d_in)
    for _k in range(int(max_iters)):
        if recompute:
            if serial_ref:
                delta = _scan_head_recompute(
                    states,
                    wx,
                    r_head,
                    h0_buf,
                    float(cell.eps),
                    sigmoid=sigmoid,
                    out_in=out_in,
                )
            else:
                from pararnn.kernels.scan_slstm_head_remat import scan_head_remat

                delta = scan_head_remat(
                    states,
                    wx,
                    r_head,
                    h0_buf,
                    float(cell.eps),
                    sigmoid=sigmoid,
                    out_in=out_in,
                )
            n_heads = cell.n_heads
            d_head = cell.d_head
            shape = states.shape
        else:
            h_prev = prepend_state(states, h0)
            pred, jac = cell.step_with_jacobian(h_prev, x_dummy, wx=wx)
            residual = pred - states
            packed = _head_slot_pack(jac, residual)
            if packed is None:
                raise ValueError(
                    f"head monoid pack failed jac={tuple(jac.shape)} residual={tuple(residual.shape)}"
                )
            jac_f, res_f, shape, n_heads, d_head = packed
            delta = scan_head_monoid(jac_f, res_f)
        states = states + float(omega) * _head_slot_unpack(delta, shape, n_heads, d_head)
        if sigmoid and recompute:
            from pararnn.layout import SLSTM_NORMALIZER

            # Floor recipe after ``S ← S + δ`` (flashrnn / floored normalizer).
            states[:, :, SLSTM_NORMALIZER, :].clamp_min_(1.0)
    return states


def _reverse_hin_mu(
    h_prev: Tensor,
    partial: Tensor,
    h0: Tensor | None,
    *,
    prepended: bool,
    inplace_mu: bool,
) -> tuple[Tensor, Tensor]:
    """``h0`` for an unshifted ``S*``, and the ``μ`` buffer.

    ``prepended=False`` does not allocate a shifted trajectory. ``inplace_mu``
    requires ``partial`` to already be contiguous fp32.
    """
    batch, time, slots, d_h = h_prev.shape
    if h0 is None:
        hin = h_prev.new_zeros(batch, slots, d_h)
    else:
        if tuple(h0.shape) != (batch, slots, d_h):
            raise ValueError(f"h0 shape {tuple(h0.shape)} != {(batch, slots, d_h)}")
        hin = h0.contiguous()
    if not prepended and hin.shape[0] != batch:
        raise ValueError("h0 batch does not match states")
    if inplace_mu:
        if partial.dtype != torch.float32 or not partial.is_contiguous():
            raise ValueError("inplace_mu needs a contiguous fp32 partial")
        mu = partial
    else:
        mu = torch.empty(batch, time, slots, d_h, device=h_prev.device, dtype=torch.float32)
    return hin, mu


def reverse_slstm_head(
    h_prev: Tensor,
    wx: Tensor,
    r_head: Tensor,
    partial: Tensor,
    eps: float,
    *,
    sigmoid: bool = False,
    out_in: bool = False,
    serial_ref: bool = False,
    h0: Tensor | None = None,
    prepended: bool = True,
    inplace_mu: bool = False,
) -> tuple[Tensor, Tensor]:
    """Eq. 2.6 for ``d_head=4``: rebuild each step and apply ``J^T``.

    ``h_prev`` and ``partial`` are ``(B, T, 4, d_h)``. ``wx`` is
    ``(B, T, 4 d_h)``. ``r_head`` is the clipped ``(4, H, 4, 4)``.
    Returns ``μ`` in the same layout as ``partial``, and ``J_0^T μ_0``
    as ``(B, 4, d_h)``. Default is the remat 3-pass reverse;
    ``serial_ref=True`` keeps the single serial-in-``t`` kernel.

    ``prepended=True``: ``h_prev[:, t]`` is the incoming state of step ``t``.
    ``prepended=False``: ``h_prev`` is ``S*``; step 0 reads ``h0`` and step
    ``t>0`` reads ``S*_{t-1}``. ``inplace_mu`` writes ``μ`` over ``partial``.
    """
    if h_prev.ndim != 4 or partial.shape != h_prev.shape:
        raise ValueError(
            f"h_prev {tuple(h_prev.shape)} and partial {tuple(partial.shape)} "
            "must both be (B, T, 4, d_h)"
        )
    batch, time, slots, d_h = h_prev.shape
    if slots != 4 or r_head.shape[-1] != 4 or r_head.shape[-2] != 4:
        raise ValueError(
            f"reverse_slstm_head is the 4-wide head, got slots={slots} R={tuple(r_head.shape)}"
        )
    n_heads = int(r_head.shape[1])
    if d_h != n_heads * 4:
        raise ValueError(f"d_h={d_h} != n_heads*4={n_heads * 4}")
    if not h_prev.is_cuda:
        raise ValueError("reverse_slstm_head is the CUDA path")
    if not serial_ref:
        from pararnn.kernels.scan_slstm_head_remat import reverse_head_remat

        return reverse_head_remat(
            h_prev,
            wx,
            r_head,
            partial,
            eps,
            sigmoid=sigmoid,
            out_in=out_in,
            h0=h0,
            prepended=prepended,
            inplace_mu=inplace_mu,
        )
    h_prev = h_prev.contiguous()
    wx = wx.contiguous()
    partial = partial.contiguous()
    r_head = r_head.contiguous()
    stride_in, stride_out = r_head.stride(2), r_head.stride(3)
    if out_in:
        stride_in, stride_out = stride_out, stride_in
    hin, mu = _reverse_hin_mu(h_prev, partial, h0, prepended=prepended, inplace_mu=inplace_mu)
    h0_vjp = torch.empty(batch, 4, d_h, device=h_prev.device, dtype=torch.float32)
    _reverse_head4_kernel[(batch * n_heads,)](
        h_prev,
        wx,
        r_head,
        partial,
        mu,
        h0_vjp,
        n_heads,
        time,
        d_h,
        float(eps),
        *h_prev.stride(),
        *wx.stride(),
        *partial.stride(),
        *mu.stride(),
        *h0_vjp.stride(),
        r_head.stride(0),
        r_head.stride(1),
        stride_in,
        stride_out,
        hin,
        hin.stride(0),
        hin.stride(1),
        hin.stride(2),
        sigmoid,
        PREPENDED=prepended,
        num_warps=1,
    )
    dt = partial.dtype
    if dt == torch.float32:
        return mu, h0_vjp
    return mu.to(dt), h0_vjp.to(dt)


@triton.jit
def _reverse_head4_kernel(
    h_ptr,
    wx_ptr,
    r_ptr,
    g_ptr,
    mu_ptr,
    h0_ptr,
    n_heads,
    time,
    d_h,
    eps,
    stride_hb,
    stride_ht,
    stride_hs,
    stride_hd,
    stride_wb,
    stride_wt,
    stride_wd,
    stride_gb,
    stride_gt,
    stride_gs,
    stride_gd,
    stride_mb,
    stride_mt,
    stride_ms,
    stride_md,
    stride_h0b,
    stride_h0s,
    stride_h0d,
    stride_rg,
    stride_rh,
    stride_rin,
    stride_rout,
    hin_ptr,
    stride_hinb,
    stride_hins,
    stride_hind,
    SIGMOID: tl.constexpr,
    PREPENDED: tl.constexpr,
):
    """One ``(batch, head)`` walks ``t = T-1 … 0``: ``μ_t = J_{t+1}^T μ_{t+1} + g_t``."""
    pid = tl.program_id(0)
    batch = pid // n_heads
    head = pid - batch * n_heads
    r_i = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 0)
    r_f = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 1)
    r_z = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 2)
    r_o = _load_r4(r_ptr, stride_rg, stride_rh, stride_rin, stride_rout, head, 3)
    mc = tl.zeros((4,), dtype=tl.float32)
    mn = tl.zeros((4,), dtype=tl.float32)
    mm = tl.zeros((4,), dtype=tl.float32)
    mh = tl.zeros((4,), dtype=tl.float32)
    for k in range(time):
        t = time - 1 - k
        if t + 1 < time:
            c = _load_incoming_head4(
                h_ptr, hin_ptr, batch, t + 1,
                stride_hb, stride_ht, stride_hs, stride_hd,
                stride_hinb, stride_hins, stride_hind, head, 0, PREPENDED,
            )
            n = _load_incoming_head4(
                h_ptr, hin_ptr, batch, t + 1,
                stride_hb, stride_ht, stride_hs, stride_hd,
                stride_hinb, stride_hins, stride_hind, head, 1, PREPENDED,
            )
            m = _load_incoming_head4(
                h_ptr, hin_ptr, batch, t + 1,
                stride_hb, stride_ht, stride_hs, stride_hd,
                stride_hinb, stride_hins, stride_hind, head, 2, PREPENDED,
            )
            h = _load_incoming_head4(
                h_ptr, hin_ptr, batch, t + 1,
                stride_hb, stride_ht, stride_hs, stride_hd,
                stride_hinb, stride_hins, stride_hind, head, 3, PREPENDED,
            )
            base_wx = batch * stride_wb + (t + 1) * stride_wt
            (
                fc,
                fn,
                j_cm,
                j_nm,
                alpha,
                j_hc,
                j_hn,
                j_hm,
                j_ch,
                j_nh,
                dm,
                j_hh,
                _c_new,
                _n_new,
                _m_new,
                _h_new,
            ) = _leaf_factors(
                c,
                n,
                m,
                h,
                r_i,
                r_f,
                r_z,
                r_o,
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 0),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 1),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 2),
                _load_wx4(wx_ptr, base_wx, stride_wd, d_h, head, 3),
                eps,
                SIGMOID,
            )
            mc, mn, mm, mh = _jtv(
                fc, fn, j_cm, j_nm, alpha, j_hc, j_hn, j_hm, j_ch, j_nh, dm, j_hh, mc, mn, mm, mh
            )
        else:
            mc = tl.zeros((4,), dtype=tl.float32)
            mn = tl.zeros((4,), dtype=tl.float32)
            mm = tl.zeros((4,), dtype=tl.float32)
            mh = tl.zeros((4,), dtype=tl.float32)
        base_g = batch * stride_gb + t * stride_gt
        mc = mc + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 0)
        mn = mn + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 1)
        mm = mm + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 2)
        mh = mh + _load_head4(g_ptr, base_g, stride_gs, stride_gd, head, 3)
        base_m = batch * stride_mb + t * stride_mt
        _store_head4(mu_ptr, mc, base_m, stride_ms, stride_md, head, 0)
        _store_head4(mu_ptr, mn, base_m, stride_ms, stride_md, head, 1)
        _store_head4(mu_ptr, mm, base_m, stride_ms, stride_md, head, 2)
        _store_head4(mu_ptr, mh, base_m, stride_ms, stride_md, head, 3)
    c0 = _load_incoming_head4(
        h_ptr, hin_ptr, batch, 0,
        stride_hb, stride_ht, stride_hs, stride_hd,
        stride_hinb, stride_hins, stride_hind, head, 0, PREPENDED,
    )
    n0 = _load_incoming_head4(
        h_ptr, hin_ptr, batch, 0,
        stride_hb, stride_ht, stride_hs, stride_hd,
        stride_hinb, stride_hins, stride_hind, head, 1, PREPENDED,
    )
    m0 = _load_incoming_head4(
        h_ptr, hin_ptr, batch, 0,
        stride_hb, stride_ht, stride_hs, stride_hd,
        stride_hinb, stride_hins, stride_hind, head, 2, PREPENDED,
    )
    h0 = _load_incoming_head4(
        h_ptr, hin_ptr, batch, 0,
        stride_hb, stride_ht, stride_hs, stride_hd,
        stride_hinb, stride_hins, stride_hind, head, 3, PREPENDED,
    )
    base_wx0 = batch * stride_wb
    (
        fc0,
        fn0,
        j_cm0,
        j_nm0,
        alpha0,
        j_hc0,
        j_hn0,
        j_hm0,
        j_ch0,
        j_nh0,
        dm0,
        j_hh0,
        _c0,
        _n0,
        _m0,
        _h0s,
    ) = _leaf_factors(
        c0,
        n0,
        m0,
        h0,
        r_i,
        r_f,
        r_z,
        r_o,
        _load_wx4(wx_ptr, base_wx0, stride_wd, d_h, head, 0),
        _load_wx4(wx_ptr, base_wx0, stride_wd, d_h, head, 1),
        _load_wx4(wx_ptr, base_wx0, stride_wd, d_h, head, 2),
        _load_wx4(wx_ptr, base_wx0, stride_wd, d_h, head, 3),
        eps,
        SIGMOID,
    )
    hc, hn, hm, hh = _jtv(
        fc0,
        fn0,
        j_cm0,
        j_nm0,
        alpha0,
        j_hc0,
        j_hn0,
        j_hm0,
        j_ch0,
        j_nh0,
        dm0,
        j_hh0,
        mc,
        mn,
        mm,
        mh,
    )
    base_h0 = batch * stride_h0b
    _store_head4(h0_ptr, hc, base_h0, stride_h0s, stride_h0d, head, 0)
    _store_head4(h0_ptr, hn, base_h0, stride_h0s, stride_h0d, head, 1)
    _store_head4(h0_ptr, hm, base_h0, stride_h0s, stride_h0d, head, 2)
    _store_head4(h0_ptr, hh, base_h0, stride_h0s, stride_h0d, head, 3)
