"""One block, R loops, input injection: feature drift and Newton guesses.

The question is whether loop r>=2 can start Newton from the previous loop's
state. Cold guess is App. A, ``h_t^0 = f(0, x_t)`` (``picard_iters=0``).
Raw warm-start plugs the previous solved trajectory in as the unknown.
Jacobi applies one parallel step ``f(h_{t-1}^{*(r-1)}, x_t^{(r)})`` and then
measures that point's residual.

Short fit, not a paper run. AdamW lr ``1e-3``, 60 steps, batch 8, T=128,
d=64. Delay-8 reconstruction gives the cell something to store. K=3 is the
library default (Danieli et al. App. A). If the loss does not move, the
step-0 column is the init answer.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \\
        .venv/bin/python examples/looped_depth_probe.py
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor, nn

from pararnn.cells.para_lstm import ParaLSTM
from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layers.para_slstm_block import SwiGLU
from pararnn.solvers.newton import (
    NewtonConfig,
    NewtonStats,
    _init_h_prev,
    _prepend,
    newton_apply,
)

log = logging.getLogger("looped_depth_probe")

# Probe geometry. T=128 is long enough for a delay-8 task and short enough
# that K=3 on one 2080 Ti finishes a 60-step fit in one sitting.
D = 64
T = 128
B = 8
DELAY = 8
STEPS = 60
LR = 1e-3
SEED = 0
R_LOOPS = 3


class LoopedBlock(nn.Module):
    """Same weights, R passes. Each pass sees ``z + x0`` (input injection)."""

    def __init__(self, cell: nn.Module, loops: int, config: NewtonConfig) -> None:
        super().__init__()
        d = int(cell.d_h)
        self.cell = cell
        self.loops = loops
        self.config = config
        self.slot = int(cell.hidden_slot)
        self.norm_rnn = nn.RMSNorm(d)
        self.norm_mlp = nn.RMSNorm(d)
        self.mlp = SwiGLU(d, mlp_ratio=4.0)

    def forward(self, x0: Tensor) -> Tensor:
        z = x0
        stats: list[NewtonStats] = []
        drives: list[Tensor] = []
        traj: list[Tensor] = []
        stream: list[Tensor] = [x0]
        for _ in range(self.loops):
            drive = self.norm_rnn(z + x0)
            st = NewtonStats()
            states = newton_apply(self.cell, drive, self.config, stats=st)
            y = states[:, :, self.slot, :]
            z = z + y
            z = z + self.mlp(self.norm_mlp(z))
            stats.append(st)
            drives.append(drive)
            traj.append(states)
            stream.append(z)
        self.last_stats = stats
        self.last_drives = drives
        self.last_traj = traj
        self.last_stream = stream
        return z


def _batch(device: torch.device) -> tuple[Tensor, Tensor]:
    x = torch.randn(B, T, D, device=device)
    target = torch.zeros_like(x)
    target[:, DELAY:] = x[:, :-DELAY]
    return x, target


def _residual(cell: nn.Module, states: Tensor, x: Tensor) -> float:
    pred = cell.step(_prepend(states, None, None), x)
    return float((pred - states).detach().abs().amax())


def _cold_states(cell: nn.Module, x: Tensor) -> Tensor:
    return cell.step(_init_h_prev(cell, x, None), x)


def _jacobi_states(cell: nn.Module, states_prev: Tensor, x: Tensor) -> Tensor:
    return cell.step(_prepend(states_prev, None, None), x)


def _rebuild_from_h(cell: nn.Module, states_prev: Tensor, x: Tensor) -> Tensor:
    """One frozen-gate scan. ``h`` comes from the previous loop; ``m, c, n`` are redone."""
    from pararnn.layout import SLSTM_HIDDEN
    from pararnn.solvers.slstm_picard import (
        _fill_pre_wx_plus_recurrent,
        slstm_frozen_gate_scan_cell,
    )

    h = states_prev[..., SLSTM_HIDDEN, :]
    wx = cell.W_x(x)
    h_prev = wx.new_empty(h.shape)
    h_prev[:, 0].zero_()
    h_prev[:, 1:].copy_(h[:, :-1])
    work = torch.empty_like(wx)
    _fill_pre_wx_plus_recurrent(cell, wx, h_prev, work)
    return slstm_frozen_gate_scan_cell(cell, work)


def _one_newton(cell: nn.Module, states: Tensor, x: Tensor, *, omega: float = 1.0) -> float:
    """One Newton step ``states + omega * δ``, then ``max |F|``."""
    return _newton_path(cell, states, x, steps=1, omega=omega)[-1]


def _newton_path(
    cell: nn.Module, states: Tensor, x: Tensor, *, steps: int, omega: float
) -> list[float]:
    """Residuals after each damped Newton update, starting from ``states``."""
    from pararnn.solvers.jacobian import step_and_jacobian
    from pararnn.solvers.newton.dispatch import _scan

    out: list[float] = []
    cur = states
    structure = getattr(cell, "jac_structure", None)
    for _ in range(steps):
        h_prev = _prepend(cur, None, None)
        pred, jac = step_and_jacobian(
            cell, h_prev, x, wx=None, jacobian="analytic", jac_structure=None
        )
        delta = _scan(jac, pred - cur, backend="eager", structure=structure)
        cur = cur + omega * delta
        out.append(_residual(cell, cur, x))
    return out


@torch.no_grad()
def _report(model: LoopedBlock, x: Tensor) -> dict[str, float]:
    model.eval()
    model(x)
    out: dict[str, float] = {}
    for r, (drive, st) in enumerate(zip(model.last_drives, model.last_stats, strict=True)):
        out[f"newton_r{r}"] = st.max_residual
        prev_z = model.last_stream[r]
        out[f"stream_drift_r{r}"] = float((model.last_stream[r + 1] - prev_z).abs().mean())
        if r == 0:
            continue
        cold = _cold_states(model.cell, drive)
        jac = _jacobi_states(model.cell, model.last_traj[r - 1], drive)
        out[f"cold_r{r}"] = _residual(model.cell, cold, drive)
        out[f"raw_r{r}"] = _residual(model.cell, model.last_traj[r - 1], drive)
        out[f"jacobi_r{r}"] = _residual(model.cell, jac, drive)
        out[f"k1_cold_r{r}"] = _one_newton(model.cell, cold, drive)
        out[f"k1_jacobi_r{r}"] = _one_newton(model.cell, jac, drive)
        if isinstance(model.cell, ParaSLSTM):
            rebuilt = _rebuild_from_h(model.cell, model.last_traj[r - 1], drive)
            rebuilt2 = _rebuild_from_h(model.cell, rebuilt, drive)
            rebuilt4 = rebuilt2
            for _ in range(2):
                rebuilt4 = _rebuild_from_h(model.cell, rebuilt4, drive)
            out[f"scan_h_r{r}"] = _residual(model.cell, rebuilt, drive)
            out[f"scan_h2_r{r}"] = _residual(model.cell, rebuilt2, drive)
            out[f"scan_h4_r{r}"] = _residual(model.cell, rebuilt4, drive)
            out[f"k1_scan_h_r{r}"] = _one_newton(model.cell, rebuilt, drive)
            damped = _newton_path(model.cell, rebuilt, drive, steps=3, omega=0.1)
            out[f"w01_1_r{r}"] = damped[0]
            out[f"w01_2_r{r}"] = damped[1]
            out[f"w01_3_r{r}"] = damped[2]
        out[f"drive_drift_r{r}"] = float((drive - model.last_drives[r - 1]).abs().mean())
    model.train()
    return out


def _fit(
    name: str, cell: nn.Module, loops: int, device: torch.device, *, picard: int
) -> None:
    import mlflow

    mlflow.set_experiment("looped-depth-probe")
    # K=3, no early stop, no Picard: the history we compare is the App. A guess.
    config = NewtonConfig(
        max_iters=3,
        picard_iters=picard,
        residual_atol=None,
        residual_fail=None,
        scan_backend="auto",
    )
    model = LoopedBlock(cell, loops, config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    log.info(
        "probe_start",
        extra={
            "cell": name,
            "loops": loops,
            "picard": picard,
            "steps": STEPS,
            "T": T,
            "d": D,
            "lr": LR,
        },
    )
    with mlflow.start_run(run_name=f"{name}-R{loops}"):
        mlflow.log_params(
            {
                "cell": name,
                "loops": loops,
                "steps": STEPS,
                "T": T,
                "d": D,
                "batch": B,
                "delay": DELAY,
                "lr": LR,
                "newton_k": 3,
                "picard_iters": picard,
                "why": "delay-8 probe of loop warm-start vs App. A guess",
            }
        )
        for step in range(STEPS + 1):
            if step % 20 == 0 or step == STEPS:
                x, _ = _batch(device)
                info = _report(model, x)
                parts = " ".join(f"{k}={v:.3e}" for k, v in info.items())
                log.info(
                "probe_eval step=%s cell=%s R=%s P=%s %s",
                step,
                name,
                loops,
                picard,
                parts,
            )
                mlflow.log_metrics(info, step=step)
            if step == STEPS:
                break
            x, target = _batch(device)
            pred = model(x)
            loss = (pred - target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_v = float(loss.detach())
            mlflow.log_metric("loss", loss_v, step=step)
            if step % 20 == 0:
                log.info(
                    "probe_loss step=%s cell=%s R=%s loss=%.4e",
                    step,
                    name,
                    loops,
                    loss_v,
                )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        log.info("device %s", torch.cuda.get_device_name(device))
    runs: tuple[tuple[str, object, int, int], ...] = (
        ("lstm", ParaLSTM, 1, 0),
        ("lstm", ParaLSTM, R_LOOPS, 0),
        ("slstm", ParaSLSTM, R_LOOPS, 0),
        ("slstm", ParaSLSTM, R_LOOPS, 1),
    )
    for name, cls, loops, picard in runs:
        torch.manual_seed(SEED)
        cell = cls(D, D) if name == "lstm" else cls(D, D, mix="diag")
        _fit(name, cell, loops, device, picard=picard)


if __name__ == "__main__":
    main()
