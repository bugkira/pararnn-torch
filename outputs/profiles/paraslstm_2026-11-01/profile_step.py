"""A few ParaSLSTM train steps for an Nsight Systems capture.

The captured window is the steady state after warmup. Triton compile and the
first Newton launches sit in the warmup and stay outside ``cudaProfilerApi``.
"""

from __future__ import annotations

import argparse
import logging
import time

import torch
import torch.nn.functional as F

from pararnn.cells.para_slstm import ParaSLSTM
from pararnn.layers.para_rnn import ParaRNN
from pararnn.solvers.newton.config import NewtonConfig

log = logging.getLogger("profile_paraslstm")


def _step(model, emb, head, opt, batch, seq, vocab, tag):
    device = emb.weight.device
    tokens = torch.randint(0, vocab, (batch, seq), device=device)
    labels = torch.randint(0, vocab, (batch, seq), device=device)
    torch.cuda.nvtx.range_push(tag)
    torch.cuda.nvtx.range_push(f"{tag}/forward")
    hidden = model(emb(tokens))
    logits = head(hidden)
    loss = F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1))
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push(f"{tag}/backward")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push(f"{tag}/adamw")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_pop()
    return loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--vocab", type=int, default=121)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(device)
    # K=3: Danieli et al. 2025 App. A, the library default for this cell.
    cell = ParaSLSTM(
        args.d_model,
        args.d_model,
        mix="diag",
        recurrence="exp",
        max_recurrent_norm=0.5,
        device=device,
        dtype=torch.float32,
    )
    model = ParaRNN(
        cell,
        num_layers=args.layers,
        config=NewtonConfig(max_iters=3),
        solver="newton",
    ).to(device)
    emb = torch.nn.Embedding(args.vocab, args.d_model, device=device)
    head = torch.nn.Linear(args.d_model, args.vocab, bias=False, device=device)
    opt = torch.optim.AdamW(
        [*model.parameters(), *emb.parameters(), *head.parameters()],
        lr=5e-4,
        weight_decay=0.1,
        betas=(0.9, 0.95),
    )
    model.train()

    for i in range(args.warmup):
        loss = _step(
            model, emb, head, opt, args.batch, args.seq, args.vocab, f"warmup_{i}"
        )
        torch.cuda.synchronize()
        stats = model.last_stats[-1]
        log.info(
            "warmup=%s loss=%.4f residual=%.3e backend=%s iters=%s picard=%s gpu=%s",
            i,
            float(loss.detach()),
            stats.max_residual,
            stats.scan_backend,
            stats.iters,
            stats.picard_iters,
            gpu,
        )

    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    t0 = time.perf_counter()
    for i in range(args.steps):
        loss = _step(
            model, emb, head, opt, args.batch, args.seq, args.vocab, f"step_{i}"
        )
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / args.steps
    stats = model.last_stats[-1]
    log.info(
        "captured steps=%s step_ms=%.2f loss=%.4f residual=%.3e backend=%s "
        "iters=%s B=%s T=%s d=%s L=%s gpu=%s",
        args.steps,
        dt_ms,
        float(loss.detach()),
        stats.max_residual,
        stats.scan_backend,
        stats.iters,
        args.batch,
        args.seq,
        args.d_model,
        args.layers,
        gpu,
    )


if __name__ == "__main__":
    main()
