"""Side Newton for the FlashRNN block recipe vs its own sequential step.

``newton_apply`` is not on this path. The cell matches ``FlashSeqSLSTM``:
GHDP ``R`` (last axis is the input), extra bias ``b``, ``recurrence='sigmoid'``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layout import SLSTM_HIDDEN
from pararnn.solvers.sigmoid_block_newton import sigmoid_block_newton
from pararnn.solvers.sequential import sequential_apply


class _FlashBlock(ParaSLSTM):
    """Same step as the lab ``FlashSeqSLSTM``."""

    def __init__(self, d_h: int, d_block: int = 4) -> None:
        super().__init__(
            d_h,
            d_h,
            mix="block",
            d_block=d_block,
            max_recurrent_norm=None,
            recurrence="sigmoid",
            forget_bias_init=0.0,
        )
        self.b = nn.Parameter(torch.zeros(4, self.n_blocks, self.d_block))

    def _recurrent(self, h: Tensor) -> Tensor:
        h_v = h.reshape(*h.shape[:-1], self.n_blocks, self.d_block)
        rec = torch.einsum("...hi,ghoi->...gho", h_v, self.R_block)
        return rec.reshape(*h.shape[:-1], 4 * self.d_h)

    def step(self, state_prev: Tensor, x: Tensor, *, wx: Tensor | None = None) -> Tensor:
        if wx is None:
            wx = self.W_x(x)
        h = state_prev[..., SLSTM_HIDDEN, :]
        pre = wx + self._recurrent(h) + self.b.reshape(-1)
        return self._acts_from_pre(state_prev, pre).state_new


def test_sigmoid_block_newton_matches_sequential() -> None:
    torch.manual_seed(0)
    cell = _FlashBlock(16).eval()
    x = torch.randn(2, 16, 16)
    with torch.no_grad():
        seq = sequential_apply(cell, x)
        par = sigmoid_block_newton(cell, x, max_iters=8, picard_iters=2)
    err = (par - seq).abs().max().item()
    assert err < 1e-4, err
