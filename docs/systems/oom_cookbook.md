# Long-T / OOM cookbook

A `CUDA out of memory` on the first train steps usually means the cell’s
memory geometry exceeds the card (hidden width, heads, or stored \(H^*\)).
Cheat sheet before you open an issue.

Silent wrong answers (Newton ↔ sequential): [`numerics_contract.md`](../core/numerics_contract.md).

## Cheat sheet

1. **Train GRU / sLSTM (diag) toward ~100k tokens?**  
   Windowed Newton + windowed eq. 2.6; peak Jacobian is \(O(C)\). Add
   `recompute=True` so Level-2 remats \(H^*\) **per window**.

   - **≤12 GiB (this lab’s 3060):** prefer
     `NewtonConfig(scan_backend="fused", chunk_len=128, recompute=True)`.
     Streams `W_x` in pack-128 windows; fused Picard+K walk per pack
     (`ceil(T/(128·C))` launches). Fwd-only peak ~1.5 GiB at \(T{=}131\mathrm{k}\),
     \(B{=}2\), \(d_h{=}256\); fwd+bwd remat ~3.3 GiB.
   - **Headroom for a full `W_x` + `S*`:** 
     `fused_time_loop=True, fused_window_len=128` — **one** Triton walk over
     tiles (Picard+K, Newton-solved carry). Same residual class as
     `chunk_len=C`; fewer host launches; fwd peak ~2.3 GiB on the same shape.

2. **Hopfield?**  
   Keep `d_h ≤ 32`. The dense Jacobian + `scan_dense` path is
   \(\mathcal{O}(d_h^3)\) per step; above 32 the cell warns at init.
   Lab: \(d_h=32\), \(T=2048\) peaks ~617 MiB (dense \(J\)).

3. **RWKV-7 on long context (consumer 12 GiB)?**  
   Slim heads: `n_heads=1`, `d_head=16`. State is
   `(B, T, n_heads, d_head, d_head)` — a fat `4×16` (or larger) layout OOMs
   near \(T \gtrsim 64\mathrm{k}\) on 12 GiB. README long-T benches use slim.

```python
from pararnn import NewtonConfig, ParaSLSTM, ParaRNN

# Long-T train on ~12 GiB: streamed windows + windowed IFT + Level-2 remat.
cfg = NewtonConfig(
    max_iters=3,
    scan_backend="fused",
    chunk_len=128,
    recompute=True,
)
# Faster one-walk when HBM holds full W_x + S* (~2.3 GiB fwd @131k B=2 d_h=256):
# cfg = NewtonConfig(..., fused_time_loop=True, fused_window_len=128, recompute=True)
model = ParaRNN(ParaSLSTM(256, 256, mix="diag"), config=cfg)
```

## Three VRAM hungers (pick the right lever)

| Hunger | Scales like | Typical cell | First lever |
|---|---|---|---|
| Stored Newton trajectory \(H^*\) | \(B\cdot T\cdot S\cdot d\) | diag GRU / sLSTM / LSTM train | `recompute=True` |
| Dense Jacobian / scan workspace | \(B\cdot T\cdot d^2\) (+ \(d^3\) work) | Hopfield, dense oracle | smaller \(d_h\), or another cell |
| Matrix state over time | \(T\cdot n_{\mathrm{heads}}\cdot d_{\mathrm{head}}^2\) | RWKV-7, M²RNN | slim heads / fewer heads |

`recompute=True` addresses the stored-trajectory row. Hopfield dense \(J\) and
RWKV matrix state need a smaller geometry first.

## Decision tree

```
OOM / near-OOM?
├─ ParaHopfield ─────────────────── d_h ≤ 32 (warn if larger)
├─ ParaRWKV7, T ≳ 32k–64k on 12 GiB ─ n_heads=1, d_head=16 (slim)
├─ diag GRU / LSTM / sLSTM train, T ≳ 64k–128k
│     └─ windowed eq. 2.6 (J is O(C)) + recompute=True
│           ├─ ≤12 GiB: chunk_len=128 (stream W_x; leaner peak)
│           └─ HBM headroom: fused_time_loop C=128 (one tile walk)
│           optional: outer torch.utils.checkpoint on blocks
└─ head-mix GRU / sLSTM ──────────── factorized path is already leaner
                                      than dense J; still store H* unless
                                      recompute=True (+ window when long-T)
```

Inference / `.eval()` / `decode_step` (\(T=1\)) rarely need `recompute`.
The pain is **train** with a stored full-sequence \(H^*\).

## Lab anchors (order of magnitude)

Measured on this repo’s cards. Use as triage envelopes.

| Setup | Note |
|---|---|
| Hopfield `d_h=32`, `T=2048` | ~617 MiB peak (dense \(J\)) |
| RWKV-7 slim `1×16` @ `T=131072` | fits long-T campaign on RTX 3060 (README) |
| RWKV-7 fat `4×16` @ `T≳64k` | OOM risk on 12 GiB |
| Diag-sLSTM fwd \(B{=}2\) \(d_h{=}256\) \(T{=}131\mathrm{k}\) | `chunk_len=128` ~1.3 GiB; `fused_time_loop` C=128 ~2.3 GiB (full `W_x`+`S*`) |
| Diag-sLSTM / GRU long-T | K* often flat; VRAM of \(H^*\) still grows with \(T\) |

More scan/T limits: [`backward_scan.md`](../core/backward_scan.md).
Cell snippets: [`cells/api.md`](../cells/api.md).

## Peak-memory smoke (paste into a bug)

```python
import torch
from pararnn import NewtonConfig, ParaRNN, ParaGRU  # or your cell

device = torch.device("cuda")
torch.cuda.reset_peak_memory_stats(device)
model = ParaRNN(ParaGRU(64, 64), config=NewtonConfig(max_iters=3, recompute=True)).to(device)
x = torch.randn(1, 8192, 64, device=device)  # your B, T, d_in
model.train()
y = model(x)
y.sum().backward()
peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
print(f"peak_mib={peak_mib:.1f} T={x.shape[1]} recompute=True")
```

Log `peak_mib`, cell, `mix` / `n_heads` / `d_head`, dtype, and GPU name with
the issue.

## Related knobs

| Knob | Role |
|---|---|
| `NewtonConfig(recompute=True)` | Level-2: drop \(H^*\) from the Autograd Function; rematerialize in backward |
| `chunk_len` | Streamed windows: lean peak (`W_x` live tile only) |
| `fused_time_loop` | One Triton walk over tiles; needs full `W_x`+`S*` resident |
| `torch.utils.checkpoint` | Outer rematerialization across stacked blocks |
| `max_iters=None` | Measured \(K^*(T)\) — Newton iteration budget; VRAM still scales with geometry |

Tests: `tests/numerics/test_recompute.py`.
