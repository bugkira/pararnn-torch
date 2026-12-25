"""Sequential no-floor sLSTM in canonical coordinates ``(c̄, ν, h)``."""

from __future__ import annotations

import torch
from torch import Tensor

from pararnn.layout import SLSTM3_CELL, SLSTM3_HIDDEN, SLSTM3_NEG_INF, SLSTM3_NU, SLSTM3_SLOTS


def _logsigmoid(x: Tensor) -> Tensor:
    return -torch.nn.functional.softplus(-x)


def empty_state(batch: int, hidden: int, *, device, dtype=torch.float32) -> Tensor:
    state = torch.zeros(batch, SLSTM3_SLOTS, hidden, device=device, dtype=dtype)
    state[:, SLSTM3_NU] = SLSTM3_NEG_INF
    return state


def prepare_h0(h0: Tensor | None, batch: int, hidden: int, template: Tensor) -> Tensor:
    if h0 is None:
        return empty_state(batch, hidden, device=template.device, dtype=torch.float32)
    if h0.shape != (batch, SLSTM3_SLOTS, hidden):
        raise ValueError(f"h0 shape {tuple(h0.shape)} != {(batch, SLSTM3_SLOTS, hidden)}")
    return h0.to(dtype=torch.float32).contiguous()


def step(prev: Tensor, wx: Tensor, r: Tensor) -> Tensor:
    """One frozen-or-recurrent step. ``prev`` is ``(..., 3, H)``, ``wx`` is ``(..., 4H)``."""
    hidden = prev.shape[-1]
    zi, zf, zz, zo = wx.split(hidden, dim=-1)
    c, nu, h = prev.unbind(-2)
    zi = zi + r[0] * h
    zf = zf + r[1] * h
    zz = zz + r[2] * h
    zo = zo + r[3] * h
    log_f = _logsigmoid(zf)
    a = log_f + nu
    nu_new = torch.logaddexp(a, zi)
    delta = a - zi
    g = torch.sigmoid(delta)
    one_m_g = torch.sigmoid(-delta)
    c_new = g * c + one_m_g * torch.tanh(zz)
    h_new = torch.sigmoid(zo) * c_new
    return torch.stack((c_new, nu_new, h_new), dim=-2)


def sequential(wx: Tensor, r: Tensor, h0: Tensor | None = None) -> Tensor:
    """Unroll the no-floor cell. Returns ``[B, T, 3, H]``."""
    if wx.ndim != 3 or wx.shape[-1] % 4:
        raise ValueError("Expected projected gates [B,T,4H]")
    batch, time, gates = wx.shape
    hidden = gates // 4
    prev = prepare_h0(h0, batch, hidden, wx)
    out = wx.new_empty(batch, time, SLSTM3_SLOTS, hidden, dtype=torch.float32)
    r = r.to(dtype=torch.float32)
    wx32 = wx.to(dtype=torch.float32)
    for t in range(time):
        prev = step(prev, wx32[:, t], r)
        out[:, t] = prev
    return out


def residual_amax(states: Tensor, wx: Tensor, r: Tensor, h0: Tensor | None = None) -> Tensor:
    """Maximum absolute three-slot residual of ``states``."""
    batch, time, slots, hidden = states.shape
    if slots != SLSTM3_SLOTS:
        raise ValueError(f"Expected {SLSTM3_SLOTS} slots, got {slots}")
    prev = prepare_h0(h0, batch, hidden, states)
    peak = states.new_zeros(())
    wx32 = wx.to(dtype=torch.float32)
    r = r.to(dtype=torch.float32)
    for t in range(time):
        pred = step(prev, wx32[:, t], r)
        peak = torch.maximum(peak, (pred - states[:, t].float()).abs().amax())
        prev = states[:, t].float()
    return peak


def hidden_of(states: Tensor) -> Tensor:
    return states[..., SLSTM3_HIDDEN, :]
