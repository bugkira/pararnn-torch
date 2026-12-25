"""Parallel 4x4 affine scan with separate binary exponents for J and r."""

from typing import NamedTuple

import torch
from torch import Tensor

from pararnn.solvers.scan import _mm4, _mv4


class _Scaled(NamedTuple):
    value: Tensor
    exponent: Tensor

    def select(self, times: slice) -> "_Scaled":
        return _Scaled(self.value[:, times], self.exponent[:, times])


def _normalize(x: Tensor, exponent: Tensor | None = None) -> _Scaled:
    # Reduce over the state slots only. Keep batch, time and channel independent.
    slots = (2, 3) if x.ndim == 5 else (2,)
    peak = x.abs().amax(dim=slots, keepdim=True)
    shift = torch.frexp(peak).exponent
    value = torch.ldexp(x, -shift)
    if exponent is not None:
        shift = torch.where(peak == 0, 0, exponent + shift)
    return _Scaled(value, shift)


def _apply(j: _Scaled, left: _Scaled, right: _Scaled) -> _Scaled:
    """Compute J_right @ r_left + r_right without expanding either operand."""
    product = _mv4(j.value, left.value)
    power = j.exponent.squeeze(3) + left.exponent
    # A zero term must never set the scale of a nonzero, much smaller term.
    power = torch.where(product.eq(0).all(2, keepdim=True), right.exponent, power)
    offset_power = torch.where(
        right.value.eq(0).all(2, keepdim=True), power, right.exponent
    )
    common = torch.maximum(power, offset_power)
    value = torch.ldexp(product, power - common) + torch.ldexp(
        right.value, offset_power - common
    )
    return _normalize(value, common)


def _split(x: Tensor) -> _Scaled:
    return _Scaled(*torch.frexp(x))


def _dot(j: _Scaled, x: _Scaled, offset: _Scaled | None = None) -> _Scaled:
    """Per-entry matrix product or affine map. Axis 3 is the contracted slot."""
    a, e = j
    if x.value.ndim == 5:
        a, e = a.unsqueeze(4), e.unsqueeze(4)
    terms = a * x.value.unsqueeze(2)
    powers = e + x.exponent.unsqueeze(2)
    # Exclude zero terms from the maximum. This sentinel stays out of arithmetic.
    minimum = torch.iinfo(powers.dtype).min
    common = powers.masked_fill(terms == 0, minimum).amax(3)
    if offset is not None:
        common = torch.maximum(
            common, offset.exponent.masked_fill(offset.value == 0, minimum)
        )
    common = common.masked_fill(common == minimum, 0)
    total = torch.ldexp(terms, powers - common.unsqueeze(3)).sum(3)
    if offset is not None:
        total = total + torch.ldexp(offset.value, offset.exponent - common)
    mantissa, shift = torch.frexp(total)
    return _Scaled(mantissa, torch.where(total == 0, 0, common + shift))


def _prefix(j: _Scaled, r: _Scaled, per_element: bool) -> _Scaled:
    """Pair adjacent maps, solve their endpoints, then fill the missing points."""
    time = r.value.shape[1]
    if time == 1:
        return r
    left, right = slice(0, time - 1, 2), slice(1, None, 2)
    a, b = j.select(left), j.select(right)
    apply = _dot if per_element else _apply
    if per_element:
        pair_j = _dot(b, a)
    else:
        pair_j = _normalize(_mm4(b.value, a.value), b.exponent + a.exponent)
    pair_r = apply(b, r.select(left), r.select(right))
    odd = _prefix(pair_j, pair_r, per_element)

    values = torch.empty_like(r.value)
    powers = torch.empty_like(r.exponent)
    values[:, 0], powers[:, 0] = r.value[:, 0], r.exponent[:, 0]
    values[:, 1::2], powers[:, 1::2] = odd
    if time > 2:
        even = slice(2, None, 2)
        prev = odd.select(slice(0, (time - 1) // 2))
        values[:, 2::2], powers[:, 2::2] = apply(j.select(even), prev, r.select(even))
    return _Scaled(values, powers)


def scaled_scan_block4(
    jac: Tensor, residual: Tensor, *, per_element: bool = False
) -> Tensor:
    """Solve delta[t] = J[t] @ delta[t-1] + r[t] with zero incoming delta."""
    if jac.dtype not in (torch.float32, torch.float64) or residual.dtype != jac.dtype:
        raise TypeError("scaled expects matching FP32 or FP64 Jacobians and residuals")
    if residual.shape[1] <= 1:
        return residual.clone()
    split = _split if per_element else _normalize
    result = _prefix(split(jac), split(residual), per_element)
    return torch.ldexp(result.value, result.exponent)
