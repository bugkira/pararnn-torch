# Changelog

All notable changes to this project are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions use [SemVer](https://semver.org/). This is 0.x: a **minor** may include a break; **1.0.0** waits until the public API is a contract.

## [0.18.0] - 2026-09-13

ParaSLSTM long-T / Picard / eq. 2.6 remat and pack squeezes.

### Added
- `ParaSLSTM(mix='diag')` fused fail rail: Triton `slstm_residual_amax`
  (+ `residual_max_out` on the fused impl) so default `residual_fail` /
  `NewtonStats` evaluate `max |F(H*)|` without a host 4-slot `cell.step`.
- `ParaSLSTM(mix='diag')` eq. 2.6: Triton `slstm_block4_jacobian`
  rematerializes channelwise `J` as `(B,T,4,4,d_h)` on CUDA
  `scan_backend in {triton,fused}`; packed VJP accepts shared `wx=`
  (one fewer `W_x` GEMM in bwd). Head mix keeps `reverse_factor_scan_slstm_head`.
- `reverse_scan_block4` on CUDA `backend='triton'`: in-kernel reverse walk
  (`pararnn::reverse_scan_block4`) — eq. 2.6 drops host `aten::flip` +
  forward scan. Ragged `cu_seqlens` keeps the eager flip path. On 3060
  B=8 d_h=256 T=2048, eq. 2.6 reverse ~10.4→~1.6 ms; fwd+bwd fail=None
  ~47→~38 ms (post-squeeze baseline).

### Changed
- Diag sLSTM eq. 2.6 pack **zero-copy**: ``slstm_eq26_states_fused`` reads
  ``H*`` + ``h0`` by strides and adds μ-carry in-kernel (drops
  ``prepend_state`` / ``partial.clone`` / forced ``.contiguous()`` on the
  pack). 3060 B=2 T=131k d_h=256 remat: ``aten::copy_`` CPU total
  ~801→**~70 ms**; ``_NewtonFixedPointBackward`` CPU ~1.0→**~0.30 s**;
  fwd+bwd wall ~2.4→**~1.9 s** (eq26 still 8 launches).
- Diag sLSTM ``chunk_len`` long-T squeeze: lean Picard in
  ``_slstm_window_walk`` (``h``-only intermediate passes; full ``(c,n,m,h)``
  on the last pass), ``WALK_BLOCK_D=4`` on ``C=128`` (``8`` on short
  windows — ``D=4@C=32`` fails Triton), ``num_warps=4`` / ``num_stages=2``,
  and **pack-128** fused walks (``_SLSTM_CHUNK_PACK_TILES``) so ``chunk_len=C``
  streams ``W_x`` at ``pack·C``. Remat eq. 2.6 uses the same pack size for
  Newton **and** one eq26 launch per pack (continuous reverse ≡ per-window
  μ-carry; was 1024 window launches). 3060 d_h=256 P=3 K=3 C=128: leaf
  ~1.62→**~1.2 ms**; fwd T=1M B=1 ~7.87→**~3.5 s** (64 walks); fwd T=131k
  B=2 ~1195→**~650–680 ms** / ~1.5 GiB; fwd+bwd recompute (pre zero-copy)
  ~4163→**~2.4 s** / ~3.3 GiB (eq26 1024→**8** launches; profiler CPU
  ~5.1→~3.4 s). Pack>128 raises peak toward FTL without a matching
  wall-clock win; ``tl.range`` Picard was ~3× slower (step-serial latency).
- Diag sLSTM eq. 2.6 on ``T ∈ {32,64,128}``: **one** Triton launch remats
  block4 ``J``, runs the reverse scan, and packs the cell VJP (no
  ``(B,T,4,4,d)`` Jacobian HBM). Packed VJP tiles also use ``BLOCK_T=T`` on
  those lengths. 3060 B=2 d_h=256: window eq26 remat+rev+vjp ~1.12→**0.50 ms**
  (~2.25×); `_eq26_vjp` ~1.04 ms (GEMMs dominate the rest).
- Long-T window recipe (oom cookbook): on ≤12 GiB prefer ``chunk_len=128``
  (stream ``W_x``; fwd peak ~1.5 GiB @131k B=2 d_h=256; pack-128 walks).
  ``fused_time_loop`` is the one-tile Picard+K walk when HBM holds full
  ``W_x``+``S*`` (~2.26 GiB).
- Diag sLSTM window / leaf: **Picard+K in one** `_slstm_window_walk` launch
  (Newton-solved left carry per tile). Drops host serial frozen-gate + K
  cell launches on ``T∈{32,64,128}`` and on ``fused_time_loop``. Short-T
  global Picard (``T≤128``) also uses the one-launch windowed kernel.
  3060 B=2 d_h=256: leaf Picard+K ~1.49 ms; chunk C=128 @131k ~1187 ms;
  FTL C=128 @131k ~1073 ms (was ~1542 / ~2.8 ms Picard+Newton split).
- Fused diag sLSTM: when ``T ∈ {32,64,128}`` (chunk window lengths), Alg. 1
  uses a single leaf ``BLOCK_T=T`` — no in-window `_chunk_incl`. On 3060
  B=2 d_h=256: one-window Newton ~1.93→1.66 ms; chunked T=131k C=128
  ~1845→1542 ms.
- Picard / frozen-gate Triton: bf16 on Ampere+ (`is_fused_dtype_supported`),
  same fp32 `load_acc` algebra as fused Newton. Numerics (3060): Picard
  `|Δh|` vs fp32 cast ~7e-4; Newton `|h−seq|` bf16 ~2e-3…6e-3 (K=3).
  Keep `fp32_newton_work`. Absolute `residual_fail` on bf16 is dominated by
  slot `n` — prefer `residual_fail=None` for bf16 benches.
- `fused_time_loop` eq. 2.6 backward: same window as forward
  (`_eq26_vjp_chunked`); peak block4 `J` is `O(C)` (was full-T / OOM at
  T=131k on 12 GiB). `recompute=True` + window remats `H*` per tile.
  Chunked diag-sLSTM fail rail uses Triton `slstm_residual_amax` (no host
  full-T `cell.step`). 2080 Ti B=2 d_h=256 T=131k fwd+bwd: global OOM;
  `chunk_len=128` / `fused_time_loop` C=128 ~3.5 GiB.
- Newton / Picard buffer discipline (diag fused): one `S*` trajectory —
  Picard writes `out=`; eager Newton mutates in place (no second full-T
  clone). `_newton_chunked` streams `W_x` per window into a preallocated
  `S*` (no `cat` of clones); residual is `max` over window amaxes.
  Fwd-only @131k: chunked ~1.27 GiB; FTL ~2.27 GiB (`wx`+`S*` for one
  launch).
- `slstm_auto_picard(T)`: replace the coarse `{1,3,5}` ladder with the
  measured SPMD envelope `P(T)=max(1, ceil(0.75 log2 T - 2))` (phase grid
  through `T=131072`, `d_h=256`, K=3). Windowed solve (`chunk_len` /
  `fused_time_loop`) keeps static `P=3`. `picard_adapt` climbs to the
  envelope, then `+1` up to envelope + 2.
- Windowed Picard (`slstm_picard_init(..., chunk_len=C)`): **one** Triton
  launch over all tiles × `1+P` passes with diag `R⊙h` fused; `O(C)` h
  ping-pong (no mid-pass copy); full state written once per tile.
  `fused_time_loop` uses the same window for Picard (closes
  global-Picard-then-windowed-Newton). On 2080 Ti B=2 d_h=256 T=131k
  windowed P=3 C=128: ~212 ms, peak ~2.00 GiB. Also:
  `frozen_gate_scan_triton(..., out=)` keeps the caller's storage
  (no orphaning `states[:, t0:t1]` views).
- CUDA `mix='diag'` global Picard: serial mega-fuse per pass with in-kernel
  `R⊙h` (no host `(B,T,4 d_h)` `work` buffer). On 2080 Ti B=2 d_h=256
  T=131k P=11: ~872→794 ms, peak ~3.25→2.25 GiB.
- ParaSLSTM `mix='head'` packed VJP: SRAM loop-`T` Triton (`_slstm_head_vjp_sram_kernel`)
  accumulates `∇R += h⊗∂z` in regs per `(B, head)` then host `.sum(0)` —
  drops host `einsum` / fp32 materialize of `h`/`∂z` and the `(B·H, T)` launch
  grid (GRU head SRAM pattern; zero `tl.atomic*`).
- ParaSLSTM Picard warm-start: `slstm_picard_init` runs under `torch.no_grad`
  (eq. 2.6 already differentiates only `S*`) and reuses one `states` /
  `work` / `h_prev` buffer across outer passes — peak HBM is `O(1)`
  trajectories instead of a fresh `(B,T,4,d_h)` (+ `pre`) per Picard step.
  `frozen_gate_scan_*` accept optional `out=`.
- ParaSLSTM mega-fuse (Picard A + Newton B): default frozen-gate Picard is
  one Triton serial walk (`_frozen_gate_serial_kernel`; legacy two-level as
  `frozen_gate_scan_triton_parallel`). Fused Newton multi-chunk path matches
  CfC: chunk aggregates only + `APPLY_CARRY` recompute-apply (no full-T
  `j_loc`/`r_loc`; HBM scales with `T/BLOCK_T`). `T≤BLOCK_T` still uses
  `APPLY_OMEGA` (cell+scan+ω). Lab:
  `pararnn-lab` `labs/slstm/docs/ParaSLSTM/reviews/2026-09-12-mega-fuse-plan.md`.
- ParaSLSTM tile scan ablations (`scan_tile=seq` / Thomas): row extract uses
  `tl.gather` instead of `tl.sum(tl.where(sel, …))` reduction trees per
  timestep (same algebra; default `assoc` path unchanged).
- `fused_time_loop` window walk (`_slstm_window_walk_kernel`): K Newton
  steps keep `(c,n,m,h)` in registers; one HBM store per tile after the
  K-loop; solved last row stays in regs as the next tile's left carry.
- ParaSLSTM `_chunk_incl_kernel`: `_CHUNK_D=16` / `_CHUNK_PAD=128` (was
  `1` / `512`) — coalesced `d` warps; ~160 KiB leaf sized for server SM
  shared (Triton leaf through `T≤4096`, then eager Blelloch).
- ParaSLSTM native tile scan leaf pairs: even/odd packing stays on
  double-`tl.trans`+`gather` expand (exclusive shift on axis 0). A reshape /
  mid-axis-gather + `broadcast_to` interleave was tried and **reverted**:
  leaf-only microbench on 2080 Ti (`BLOCK_T=32`) was ~1.11–1.18× slower;
  at `BLOCK_T=64` the reshape interleave needed 81 KiB shared (limit 64 KiB).
  Lab: `diag_leaf_pair_reshape.py`.
- ParaSLSTM native tile scan: two-phase leaf pairs — sparse×sparse
  `_compose_block4_sparse_leaves` (~48 mul vs 80) then dense
  `associative_scan` on `T/2`; expand with sparse-right compose. Log
  coords keep dense assoc (different zero pattern).
- ParaSLSTM cell local scan / residual amax: one tile load of `S(t)`,
  register shift for interior `S(t-1)`; `h0` only on `pid_c==0`, else one
  boundary row at `t0-1`. App. A init skips `h0` on later chunks.
- ParaSLSTM `mix='head'` packed VJP: SRAM loop-`T` per `(B, head)` accumulates
  `∇R` in regs + writes `∇wx`; host `.sum(0)` over batch (supersedes the
  short-lived `(B·H, T)` + host-`einsum` path).
- ParaSLSTM diag eq. 2.6 / fail-rail squeeze (3060 B=8 d_h=256 K=3,
  Picard auto): at T=2048, default fail apply ~34.8→~29.1 ms; eq. 2.6
  total ~31.4→~17.3 ms; fwd+bwd fail=None ~60.7→~47.0 ms. Picard init
  remains ~40% of fail=None apply (defaults unchanged). Lab note:
  `pararnn-lab` `labs/slstm/docs/ParaSLSTM/reviews/2026-09-12-slstm-squeeze.md`.
- Experimental `NewtonConfig(fused_early_exit=True)`: GPU ``max|r_loc|``
  after each fused cell+J kernel (before scan/ω); one D2H per checked
  iter for the Python break. Drops the extra host ``cell.step`` residual
  path. Fixed K remains the train default.

## [0.19.0] - 2026-09-13

ParaCfC timescale init, no_gate update, fused VJP / residual amax.

### Added
- `ParaCfC` **timescale init** (default `timescale_init='auto'`): log-uniform
  \(W_b.bias\) over step horizons \(\tau\in[\tau_{\min},\tau_{\max}]\) via
  \(b=-\log(\tau-1)\) (LRU / Liquid-S4 spectrum). Helpers
  `tau_to_time_bias`, `log_uniform_time_bias`, `infer_tau_range_from_dt`.
  `configure_timescales(dt|x)` sets \(\tau\) from \(\Delta t\) metadata
  (Nyquist \(\tau_{\min}=2\), trajectory \(\tau_{\max}\)).
  `timescale_init='scalar'` keeps legacy constant `time_bias_init=-3`.
- `ParaCfC(update='no_gate')`: liquid decay \(a(\Delta t)\odot h\) with the
  candidate **unscaled** by \((1-a)\) (Hasani CfC-noGate analogue). Default
  `update='convex'` unchanged. Fused Newton / packed VJP cover both update
  modes when `gate_mix='input'`.

### Changed
- ParaSLSTM eager micro-alloc / fail-rail sync (#7): `_maximum_subgrad_left`
  is mask arithmetic in `left.dtype` (skips float32 `where` promote +
  downcast on fp16/bf16); `_jac_channelwise` fills a single `(…,4,4,d_h)`
  buffer; `slstm_residual_amax` / `cfc_residual_amax` return 0-d CUDA
  tensors and `_fill_stats` takes `.item()` only at the residual_fail /
  `NewtonStats` boundary.
- `ParaCfC._recurrence`: compute `soft_prime=σ(z)` only for
  `gate_mix='diag_h'` (needed in `∂a/∂h`); default `input` skips the
  unused sigmoid on every eager `step` / residual re-eval.
- Fused `newton_apply` residual gate (`residual_fail` / `NewtonStats`)
  reuses the already-computed input affine in `_fill_stats` instead of a
  second `W_x`/`W_xb` GEMM (~−1 ms on ParaCfC B=8 d_h=256 T=2048, 3060).
  ParaCfC `gate_mix='input'` and diag ParaSLSTM then evaluate final
  `max |F(H*)|` in thin Triton epilogues (`cfc_residual_amax` /
  `slstm_residual_amax`) so the fail rail skips the host `cell.step`.
  The amax launch runs only when stats or `residual_fail` need a number.
  Hot benches that do not need the fail rail still set
  `residual_fail=None` (or `compile_safe_config`) to skip the check.
- ParaCfC eq. 2.6 backward: Triton `cfc_diag_jacobian` rematerializes
  diagonal `J` (skips eager `step_with_jacobian`); packed VJP folds the
  raw-`Δt` `clamp_min` mask into `_cfc_vjp_kernel` and writes `∇dt` directly
  when `d_h ≤ 32`. Eq. 2.6 passes the same `project_wx` into packed VJP
  (one fewer `W_xb` GEMM in bwd). On 3060 B=8 d_h=256 T=2048 K=2, fwd+bwd
  ~9.2→~6.6 ms; J rematerialize ~1.4→~0.21 ms.
- Default `ParaCfC` \(W_b.bias\) is a **per-channel log-uniform spectrum**
  (`timescale_init='auto'`, \(\tau\in[1,1000]\)) instead of the constant
  \(-3\). Pin `timescale_init='scalar'` for the previous init.
- `ParaCfC.project_wx` pack is **`(f_pre, c_x, b) = 3 d_h`**; per-step
  \(\Delta t\) is no longer expanded across \(d_h\) into `wx`. Fused
  `pararnn::newton_cfc_fused` and packed VJP take a separate `(B, T)` `dt`
  (Triton loads once per time row and broadcasts). Cuts ~25% of `wx`/`g_wx`
  HBM traffic on the fused path.
- `ParaCfC` input affines are a **single** `W_xb: feat → 3 d_h` GEMM
  (was `W_x` + `W_b` + `cat`). Compat views `cell.W_x` / `cell.W_b` slice
  `W_xb`; `load_state_dict` migrates legacy `W_x`/`W_b` keys.
- Fused ParaCfC Newton (`gate_mix='input'`): precompute gate
  ``a=σ(-(softplus(f)·Δt+b))`` once in the App. A init kernel; Newton
  iters load ``a`` and only evaluate ``tanh(c+u⊙h)`` (+ diag J).

## [0.20.0] - 2026-09-13

ParaNLRU and Titans fused Newton squeezes.

### Changed
- Fused App. A init (CfC / NLRU / Titans / GRU) uses a step-only
  `_pred` helper so discarded Jacobian FMAs (`n_p`, \(j\)) are not
  emitted on the guess kernel; Newton iters still call `_pred_j`.
- Fused Newton chunk carry: `scan_chunk_aggregates` /
  `incl_block_aggregates` take optional `out=` so call sites drop the
  per-iter `incl_r.copy_(…)` D2D (CfC/GRU/NLRU/Titans/LSTM/sLSTM).
- Triton softplus (CfC Newton/VJP, Titans): ``log1p(exp)`` via CUDA
  libdevice with threshold 20 — matches ``F.softplus``; avoids fp32
  ``log(1+exp)`` crushing large-negative tails to 0.
- Fused ParaNLRU Newton: same pattern — write ``a=σ(a_x)`` once in init;
  K-loop loads ``a`` + ``c_x`` and evaluates only ``tanh``.
- Fused ParaTitans Newton: write ``α=σ(α_pre)`` and ``θ=softplus(θ_pre)``
  once in init; K-loop reloads them + ``(k,v,n_pre)`` and still evaluates
  grad/tanh from ``h``.
- Fused diag Newton (CfC / NLRU / Titans): drop full-T ``j_loc``/``r_loc``
  HBM buffers. Keep chunk aggregates (``T/BLOCK_T`` smaller); apply
  recomputes the local scan. ``T≤BLOCK_T`` fuses cell+scan+ω in one
  launch. Early-exit (experimental) reduces per-tile ``max|F|``.

## [0.21.0] - 2026-09-13

ParaLSTM fused leaf expand (BLOCK_T/CHUNK_PAD) and related hygiene.

### Changed
- ParaLSTM fused leaf expand: ``BLOCK_T`` 64→**128**, ``CHUNK_PAD`` 64→**256**
  (Triton chunk-incl through **T≤32768**; was eager ``scan_block2`` on
  aggregates past T=4096). Shared ``wx`` into ``_lstm_vjp``. 3060 B=2
  d_h=256 K=3: fwd T=8192 ~34→**~6.2 ms** (~5.5×); T=16384 ~40→**~13 ms**;
  T=32768 ~45→**~25 ms**. fwd↔eager maxabs ~2e-7.


## [0.17.5] - 2026-09-09

Docs reproduce-from-spec DoD, cell catalog by state/Jacobian, ParaCfC \(W_b\) pack.

### Added

- Cell docs **reproduce-from-spec DoD**: Diff **Kind**
  (`author` | `para` | `numerics`); Jacobian sections with real \(J\) /
  \(J[\Delta]\) operators; pack-order Reproduce snippets that reimplement
  `step` without calling the library cell. Specs for all nine public cells
  including [`para_hopfield`](docs/cells/matrix/para_hopfield.md),
  [`para_rwkv7`](docs/cells/matrix/para_rwkv7.md),
  [`para_titans`](docs/cells/matrix/para_titans.md). Hub
  [`jacobian_classes.md`](docs/core/jacobian_classes.md) lists operator
  sketches. Template / fidelity / audit matrix updated.

- Cell docs **shapes + linear-solve contract**: every cell page documents
  tensor shapes / broadcasts and the Newton primitive
  (\(\delta_t=J_t[\delta_{t-1}]+F_t\) via associative scan or factorized JVP
  walk). Explicit: no Sylvester / CG / `linalg.solve` on \((Td)\times(Td)\).
  [`newton_scan.md`](docs/core/newton_scan.md) states residual \(F=f-H\).

- Cell docs **Agreement check** blocks are copy-paste runnable
  (`verify_agreement` + `assert res.ok`); ParaM2RNN pins `max_iters=5`.

- Cell catalog regrouped by **state / Jacobian**: Classic gated ·
  Normalized & resonant · Matrix & associative memory · Continuous & liquid
  (folders `classic/`, `normalized/`, `matrix/`, `continuous/`).

- Docs information architecture: nav clusters **Getting Started / Core /
  Cell Catalog (by family) / Systems / Audit**; files under
  `docs/{getting_started,core,cells,systems,audit}/`. Cells sorted by family
  (Classic gated → Normalized → Matrix → Continuous) with alphabetical listing
  on the catalog overview.

- Architecture docs rebuild: **Diff** (upstream → Para-native) + **Strict Spec
  Contract** (YAML) lead every cell page; apology-style `Deviations` removed.
  Exemplar [`para_cfc.md`](docs/cells/continuous/para_cfc.md); template
  [`TEMPLATE.md`](docs/cells/spec_template.md); zoo index
  [`audit-matrix.md`](docs/cells/audit_matrix.md). MkDocs nav grouped
  **Engine / Cells / Systems**.
- Per-cell pack/init/τ contracts (earlier) folded into the YAML blocks;
  shared τ remains [`numerics-contract.md`](docs/core/numerics_contract.md)
  (fp32 `atol=1e-4`).
- Architecture fidelity spec for `ParaCfC`
  ([`docs/cells/continuous/para_cfc.md`](docs/cells/continuous/para_cfc.md)):
  **research-variant** vs Hasani et al. 2022 eq. (10) / `ncps` CfCCell
  (update target, time gate, no backbone/heads); linked from the fidelity
  index, cell catalog, and adoption Liquid slot.
- `ParaCfC(gate_mix='diag_h')`: liquid rate
  \(a=\sigma(-(\mathrm{softplus}(f+v\odot h)\,\Delta t+W_b(x)))\)
  with channelwise Jacobian; fused Triton stays on `gate_mix='input'`
  (default); `diag_h` uses triton/eager scan + Autograd VJP.
- `ParaCfC` time bias is input-conditioned
  \(b=W_b(\mathrm{feat})\) (bias init \(-3\)); gate
  \(a=\sigma(-(\mathrm{softplus}(f)\,\Delta t+b))\). Fused pack is
  `(f_pre, c_x, Δt, b)` = `4 d_h`. Jacobian stays diag because \(b\)
  omits \(h\).

## [0.17.4] - 2026-09-07

Public GitHub launch, ParaSLSTM Zenodo v2, inference contract, wheel smoke.

### Added

- [`docs/inference.md`](docs/inference.md) — inference contract: recurrent
  carry size, `decode_step` / `out=` / CUDA Graph, `generate()`, paged pool;
  [`examples/recurrent_state_loop.py`](examples/recurrent_state_loop.py).
- [`docs/shapes-layout.md`](docs/shapes-layout.md) — contiguity contract,
  `cu_seqlens` × fused/eager/raise matrix, non-contig smoke for bugs.
- [`scripts/check_wheel.sh`](scripts/check_wheel.sh) — pre-release
  `uv build` + twine + clean-venv smoke outside the repo.
- [`assets/social-preview.png`](assets/social-preview.png) /
  [`.github/social-preview.png`](.github/social-preview.png) — 1280×640
  K*(T) bar card (`k_star_wall_131k.png`) for GitHub Social preview.

### Changed

- Docs prose pass: tighten user-facing markdown (affirmative claims, less
  filler); [`docs/vllm.md`](docs/vllm.md) `MambaBase` / `mamba_type=MAMBA1`
  boundaries; `SECURITY.md` supported line → 0.17.x.
- PyPI / GitHub summary aligned:
  `Train nonlinear RNNs in parallel (Newton+scan); decode one step at a time.`
- ParaSLSTM Zenodo **v2** DOI `10.5281/zenodo.22558086` (concept
  `10.5281/zenodo.22302586`); badge tracks the concept DOI.
- Ignore `docs/sources/positioning/user-friction/` dumps (large JSONL lab
  cache); peer README snapshots under `positioning/` stay tracked.

## [0.17.3] - 2026-09-07

Long-T / OOM cheat sheet and `torch.compile` / AMP wrapper docs.
Public `compile_safe_config()` for `fullgraph=True`.

### Added

- [`docs/oom-cookbook.md`](docs/oom-cookbook.md) — long-T / OOM cheat sheet:
  `recompute=True` for ~100k train, Hopfield `d_h≤32`, RWKV-7 slim heads;
  three VRAM hungers + peak-mem smoke for bug reports.
- [`docs/compile-amp.md`](docs/compile-amp.md) — `torch.compile` / autocast
  contract; public `compile_safe_config()` (fixed `K`, no residual host sync)
  for `fullgraph=True`. FAQ compile section restored.

## [0.17.2] - 2026-09-07

Numerics contract against silent wrong answers: residual gate, measured
\(K^*(T)\), opt-in `verify_agreement` / `verify_first_step`, and docs that
keep those thresholds separate. Triton dialect preflight on first fused
launch.

### Added

- `pararnn.verify_agreement(module, x)` — numerics contract helper: compare
  Newton+scan to the sequential unroll and return `AgreementReport`
  (`ok`, `max_abs`, tolerances). Accepts a cell, `ParaRNN`, or
  `ParaSLSTMBlock`. Optional `raise_on_fail=True` → `AgreementError`.
- `NewtonConfig(verify_first_step=True)` — one-shot `verify_agreement` on the
  first `ParaRNN` Newton forward (skipped under `torch.compile` / packed
  `cu_seqlens`); `ParaRNN.reset_agreement_check()` to re-arm.
- [`docs/core/numerics_contract.md`](docs/core/numerics_contract.md) — brand invariant:
  residual gate (`max|F|`) and agreement τ; four echelons (runtime / K*(T) /
  opt-in oracle / docs).
- Bug report template: env one-liner (torch / CUDA / Triton / GPU) plus
  `verify_agreement` paste hint.
- BabyLM train: optional `verify_first_step` in YAML (default on in
  `babylm.yaml`); `AgreementError` aborts the run; `newton_residual` already
  logged to MLflow each step.

### Changed

- Install / README / FAQ hardware honesty: fp32/fp16 fused on Linux+NVIDIA
  including Turing (lab: 2080 Ti); bf16 fused needs Ampere+; CPU/Mac/Windows
  → eager `scan_backend="auto"`.
- FAQ / README glossary: residual gate and agreement τ as separate thresholds.
- `pararnn.kernels._compat`: Triton 3.6.x pin + capability probes; first fused
  / Triton scan launch also runs a lazy one-shot CUDA JIT smoke
  (`check_triton_environment` / `require_fused_triton`).

## [0.17.1] - 2026-09-06

``NewtonConfig(max_iters=None)`` fills Newton depth from a measured
``K*(T)`` envelope. Triton launches pin the tensor's CUDA device.

### Added

- `NewtonConfig(max_iters=None)` resolves `K` via `auto_newton_iters`
  (cell tables: CfC / Hopfield / Titans; RWKV-7 returns 0; M²RNN log-ramp).
  Pin `max_iters=int` or pass `newton_iters_by_t={T: K, …}` (left-step).
  Envelopes: CfC/Titans ceiling 3; Hopfield `{1: 2, 64: 3}`; τ≈1e-4 through
  T=131072.

### Changed

- README capability-first (News, Models, Install, Quickstart); `pyproject.toml`
  description matches. Colab demo is a short API poke (no in-notebook train).
- Hopfield / CfC / Titans recipes use `max_iters=None`. App. A GRU/LSTM keep
  default `K=3`. Numerics pins for Hopfield drop from 6 to 3.

### Fixed

- Fused/Triton dtype gate calls `torch.cuda.set_device` so the launch matches
  the tensors' card.

## [0.17.0] - 2026-09-06

`ParaTitans`: shallow L=1 Titans-inspired neural memory (vector state;
channelwise-diagonal Newton Jacobian). Deep multi-layer MLP memory is parked.

### Added

- `ParaTitans`: surprise GD on elementwise associative loss
  $`\ell=\tfrac12\|h\odot k-v\|^2`$ plus diagonal tanh polish
  $`u\odot\tanh(W_n x+r\odot h)`$; gates from `Linear(d_in → 5 d_h)`;
  analytic diag `step_with_jacobian`; eager / Triton diag scan; fused Alg. 1
  (`pararnn::newton_titans_fused`); Autograd eq. 2.6 VJP. Adoption slot in
  [`docs/getting_started/adoption.md`](docs/getting_started/adoption.md).

## [0.16.0] - 2026-09-06

`ParaRWKV7`: RWKV-7 Goose matrix-state delta monoid (linear in $S$;
factorized apply + associative scan; Newton redirects).

### Added

- `ParaRWKV7`: per-head state $`S\in\mathbb{R}^{d_{\mathrm{head}}\times d_{\mathrm{head}}}`$
  with Goose transition
  $`S_t = S_{t-1}G_t + v_t^\top k_t`$,
  $`G_t=\mathrm{diag}(w_t)-\hat\kappa_t^\top(a_t\odot\hat\kappa_t)`$
  (Peng et al., arXiv:2503.14456). Gates from `Linear(d_in → 6 n_heads d_head)`;
  factorized `step` (no dense $G$); receptance readout
  $`y=\mathrm{flatten}(S@r)`$; Hillis–Steele associative scan of the
  $(G,U)$ monoid (`scan_apply` / `newton_apply` default).
  `newton_apply` redirects to the linear scan (or `sequential_apply` when
  `scan_backend='eager'`). Adoption slot in
  [`docs/getting_started/adoption.md`](docs/getting_started/adoption.md).

## [0.15.0] - 2026-09-06

`ParaHopfield`: recurrent Modern-Hopfield slot
$`h_t = V_t\,\mathrm{softmax}(\beta K_t h_{t-1})`$ with dense Newton Jacobian
and `scan_dense` (small d_h).

### Added

- `ParaHopfield`: $`K_t,V_t\in\mathbb{R}^{d_h\times d_h}`$ from
  `Linear(d_in → 2 d_h²)`; default $`\beta=1/\sqrt{d_h}`$; analytic dense
  `step_with_jacobian`; eager / Triton `scan_dense` (no fused cell+scan yet);
  Autograd eq. 2.6 VJP (`uses_packed_vjp` false). Docs/tests cap d_h ≤ 32
  (warn above). Adoption slot in [`docs/getting_started/adoption.md`](docs/getting_started/adoption.md).
  Honest smoke (`scripts/bench_hopfield.py`, CUDA events min, B=8,
  T=2048, d_h=16): measured K*=2 (~1e-7 vs sequential);
  recipe `max_iters=3`. RTX 3060 Triton `scan_dense` ~12.5 ms vs sequential
  ~504 ms (~40×) at K=3; RTX 2080 Ti at K=6 was ~16.1 ms vs ~525 ms
  (~33×). Eager Newton loses to sequential at short T (`T≲64`); `auto`
  picks Triton. Fused cell+scan / packed VJP parked. Peak mem at
  d_h=32, T=2048 ~617 MiB (dense $J$).
- Lab: [`scripts/bench_hopfield.py`](scripts/bench_hopfield.py).

## [0.14.0] - 2026-09-06

`ParaCfC`: Liquid-style closed-form continuous-time cell with irregular Δt
and diagonal nonlinear mix (Newton Jacobian stays channelwise diagonal).

### Added

- `ParaCfC`: features in `x[..., :-1]`, Δt in `x[..., -1]` (`d_in >= 2`);
  gate `a = σ(-softplus(f)·Δt)` and candidate `tanh(c + u⊙h)` with App. C.1
  clip on `u`. Eager Newton, fused Triton Alg. 1 (`pararnn::newton_cfc_fused`,
  3-wide `project_wx`), packed VJP (softplus·Δt chain; tile `tl.sum`, no
  atomics), compile-safe fullgraph path. `scan_backend='auto'` picks fused on
  CUDA. Honest smoke (`scripts/bench_cfc.py`, CUDA events min, K=3,
  B=8, T=2048, d_h=256): RTX 3060 fused ~2.79 ms vs sequential
  ~643 ms (~230×), max \|err\| ~2e-7; RTX 2080 Ti fused ~2.86 ms vs ~656 ms.
  K=2 already reaches ~1e-7 agreement; packed VJP ~8× vs eager formula on
  3060. At short T (`T≤8`) fused still beats sequential; eager Newton loses
  to sequential below ~T=32.
- Adoption: Liquid / irregular-Δt slot in [`docs/getting_started/adoption.md`](docs/getting_started/adoption.md).
- Lab: [`scripts/bench_cfc.py`](scripts/bench_cfc.py) (seq / eager / triton /
  fused + residual-vs-K + optional fwd+bwd / packed VJP).

## [0.13.0] - 2026-09-06

Product entry (block / CausalLM) plus `ParaNLRU`: a nonlinear RG-LRU-style
diag cell for Griffin / RecurrentGemma slots.

### Added

- `ParaNLRU`: nonlinear RG-LRU-style cell (input-only gate + diagonal `u` +
  `tanh` in the step) with eager Newton, fused Triton Alg. 1
  (`pararnn::newton_nlru_fused`), packed VJP (no atomics), compile-safe
  fullgraph path. Smoke (RTX 3060, B=8, T=2048, d_h=256,
  K=3): fused ~2.7 ms vs sequential ~549 ms.
- Product entry path: README Quickstart leads with `ParaSLSTMBlock` /
  `ParaSLSTMForCausalLM`; [`docs/getting_started/adoption.md`](docs/getting_started/adoption.md) covers
  Attention swap, CausalLM, Dreamer RSSM slot, and the Griffin / NLRU slot.
- `ParaSLSTMForCausalLM.forward(..., labels=)` returns shifted CE loss;
  `save_pretrained` / `from_pretrained` write and prefer `model.safetensors`
  (dependency `safetensors`), with `pytorch_model.bin` fallback.
- Examples: `examples/causal_lm_smoke.py`, `examples/rssm_recurrent.py`.

### Changed

- CI: merge gate is lint + CPU tests only; self-hosted CUDA moved to
  `gpu.yml` (offline lab runners no longer leave the `ci` badge queued/red).
  Release: GitHub Release always publishes on tag; PyPI Trusted Publishing is
  best-effort until the PyPI publisher is linked.

## [0.12.0] - 2026-09-06

Research cell `ParaM2RNN`: factorized parallel Newton for matrix-state
M²RNN (Mishra et al. arXiv:2603.14360), answering the dense-Jacobian /
unknown-K objections in their §2.5.3 with structured $J$ and measured
K*(T)=Θ(log T).

### Added

- Research cell `ParaM2RNN` (Mishra et al. arXiv:2603.14360): matrix state
  `H∈R^{K×V}`, factorized Newton (`m2rnn_jvp` / `newton_m2rnn_factorized`)
  without dense `(KV)²`, wired through `newton_apply` + eq. 2.6 reverse
  (autograd cell VJP). CUDA Triton fused: SRAM `K,V≤64`; hybrid tiled scan for
  larger `K,V` with `residual_atol` early-stop (avoids losing to sequential when
  fixed `K` overshoots `K*`); packed VJP (`m2rnn_recurrence_vjp`). `auto` picks
  fused on CUDA. Optional frozen-`W` warm-start via `picard_iters=1`
  (`m2rnn_frozen_w_scan`); under default `W=I` measured ΔK* ≈ 0,
  class still Θ(log T). Compile-safe + fullgraph CUDA fused and
  deterministic bitmatch covered in `tests/numerics/test_compile.py` /
  `test_vjp_determinism.py`. Recipe: `scripts/bench_m2rnn_k_scale.py --init both`.

### Changed

- Literature PDF cache path: `docs/papers/` → `docs/sources/`
  (`scripts/fetch_papers.sh`, gitignore).

## [0.11.0] - 2026-09-06

Beck-style `ParaSLSTM(mix='head')`: factorized CUDA Newton, reverse, and VJP.

### Added

- Factorized fused Newton for `ParaSLSTM(mix='head')`: `slstm_head_jvp` /
  `slstm_head_jt_mvp`, `pararnn::newton_slstm_head_fused` /
  `pararnn::reverse_slstm_head_factor` (no dense `(4d)×(4d)`). CUDA tiers:
  `d_head ≤ 32` fused (all four `R_g` in SRAM), `32 < d_head ≤ 128`
  streamed-`R`, larger / CPU factorized eager. Picard / zero-hidden warm
  start unchanged. Recipe from measured snaps: `K=4`, `omega=1`.
  `scan_backend='eager'` keeps the dense-J oracle. Rectangular batches;
  `cu_seqlens` + explicit `fused` raises; `auto` remaps to `eager`.
- Packed closed-form VJP for `ParaSLSTM(mix='head')`:
  `slstm_head_recurrence_vjp` (SRAM Triton `d_head ≤ 32`, eager else) wired
  through `uses_packed_vjp` / eq. 2.6 (`∇R_head` via outer `h⊗d_z`).
- Bench [`scripts/bench_slstm_head.py`](scripts/bench_slstm_head.py)
  (`--scan-backend compare|fused`, `--d-head-grid`). RTX 2080 Ti float32
  medians — `B=4 K=4`: Newton `d_head=32` ~20 ms / seq ~880 ms at `T=1024`;
  stream `d_head=64` ~31 ms; `96/128` ~174–180 ms. Reproduce:
  `uv run python scripts/bench_slstm_head.py --device cuda`.

### Changed

- `ParaSLSTM(mix='head')` warning: factorized CUDA path (diag remains the
  default 4×4 SRAM product cell).
- Hot-path `log.debug` in Picard / fused sLSTM gated for `torch.compile`
  (`fullgraph=True` head-sLSTM infer/train).

## [0.10.0] - 2026-09-06

Dreamer-style `ParaGRU(mix='head')`: factorized CUDA Newton, reverse, and VJP.

### Added

- `ParaGRU(mix='head', n_heads=…)`: block-diagonal recurrent `A_z,A_r,A_n`
  (Dreamer-style block recurrence) with full `W_x` input mix. Cho gates only —
  Dreamer LN-GRU keeps LayerNorm outside the cell. Default remains `mix='diag'`.
  Head default `max_recurrent_norm=None` (no silent clamp on dense `A_*`).
- Factorized head Jacobian matvecs (`gru_head_jvp` / `gru_head_jt_mvp`) and
  CUDA fused Newton for `ParaGRU(mix='head')` via
  `pararnn::newton_gru_head_fused` / `pararnn::reverse_gru_head_factor`
  custom ops (Dynamo-opaque; `register_fake`): one Triton program per
  `(batch, head)` does gates + residual + factorized `J δ`; `d_head ≤ 64`
  full SRAM, `64 < d_head ≤ 128` streamed-`A` SRAM, larger heads PyTorch
  gates + tiled Triton factor scan. `scan_backend` in
  `{auto,triton,fused}` on CUDA; `eager` keeps the dense-J oracle.
- Packed closed-form VJP for `ParaGRU(mix='head')`: CUDA Triton
  (`gru_head_recurrence_vjp`; SRAM for `d_head≤64`, T-parallel tiled pre +
  outer kernels for larger) with eager oracle (`gru_head_recurrence_vjp_eager`).
  Deterministic `∇A` via per-batch fp32 tiles + `.sum` (outer: one write per
  `(B,head,i_tile,o_tile)`, no atomics).
- Factorized reverse for `d_head>64`: streamed-`A` SRAM path through
  `d_head≤128` (gates+`J^T` in one kernel); above that, tiled Triton `J^T`
  with fused `A_z`/`A_n` tile pass.
- CUDA `scan_dense` / `reverse_scan_dense` (`backend='triton'`): tiled row-wise
  Triton inclusive / reverse scans (any `d_head`; fp32 algebra). Bench
  [`scripts/bench_gru_head.py`](scripts/bench_gru_head.py) (`--scan-backend compare`,
  `--d-head-grid`).
- Head long-T (checked through `T=4096`): no hard pad on fused/stream/hybrid.
  RTX 2080 Ti float32 medians — `B=4 T=128 K=3`: Newton `d_head=64` ~2.4 ms,
  `96/128` ~9–10 ms, `192` ~30 ms; `B=1 T=4096`: Newton `64` ~51 ms / `96`
  ~220 ms, reverse ~63–86 ms, VJP ~4–14 ms, fwd+bwd ~83 / ~293 ms. Reproduce:
  `uv run python scripts/bench_gru_head.py --device cuda`.
- `NewtonConfig(recompute=True)` covered for `ParaGRU(mix='head')` fused
  (Level-2 rematerialize for long-T VRAM; same knob as diag).

### Changed

- Head-cell honesty: `UserWarning` on `ParaGRU(mix='head')`; docs state
  factorized CUDA path, eager dense oracle, and LN mismatch.
- Head + `cu_seqlens`: explicit `scan_backend='fused'` raises `TypeError`
  (no silent fused→eager); `auto` remaps to `eager` with `UserWarning`.
  Ragged packs use `scan_backend='eager'`.

## [0.9.0] - 2026-09-06

LM trunk, continuous-batch serve, vLLM plugin, and public API docs.

### Added

- `ParaSLSTMBlock` / `SwiGLU`: pre-norm RMSNorm + fused-ready `ParaSLSTM` +
  SwiGLU residual trunk (`layers/para_slstm_block.py`).
- Standalone `ParaSLSTMForCausalLM` + `ParaSLSTMConfig` (`pararnn.models`):
  HF-shaped `config.json`, tied LM head, `generate()` via `decode_step`.
- Continuous-batch serve path: `BlockStackPool` / `forward_continuous`
  (packed `cu_seqlens` + shared `slot_ids` → `paged_apply` /
  `decode_step(..., block_table=)`). Example
  [`examples/continuous_batch.py`](examples/continuous_batch.py).
- vLLM engine path: `ParaSLSTMRecurrentLayer` (`MambaBase`, `mamba_type=MAMBA1`)
  consumes worker cache pages + `Mamba1AttentionMetadata` indices; decoder
  stack + `get_mamba_state_*` / copy funcs (`docs/vllm.md`).
- vLLM out-of-tree plugin: `vllm.general_plugins` entry
  `pararnn_paraslstm` → `ModelRegistry.register_model("ParaSLSTMForCausalLM", …)`
  (lazy string). Optional extra `vllm`.
- `pararnn.determinism`: under `torch.use_deterministic_algorithms(True)`, one-shot
  warnings for missing `CUBLAS_WORKSPACE_CONFIG` and packed eq. 2.6 param-grad
  drift; wired from `cell_vjp` (`tests/numerics/test_vjp_determinism.py`).
- Numpydoc-style docstrings on root `__all__` (cells, Newton config/apply,
  paged/decode, CausalLM); Triton `@jit` kernels stay module-level
  (`docs/README.md`).

## [0.8.0] - 2026-09-06

Solver coverage, long-T memory knobs, and the Colab API demo.

### Added

- Colab / Jupyter demo [`notebooks/paraslstm_demo.ipynb`](notebooks/paraslstm_demo.ipynb):
  short API tour (forward, trust, latency, decode) plus citation links
  ([`notebooks/README.md`](notebooks/README.md)).
- Fused CUDA numerics for odd d_h / odd T (GRU/LSTM/sLSTM, incl. T=127).
- Overflow-stress tests: NaN / exploded sLSTM → `NewtonDivergenceError`;
  log-decode huge $n$ stays finite (`tests/numerics/test_overflow_stress.py`).
- `NewtonConfig(recompute=True)`: Level-2 selective activation checkpointing —
  rematerialize H* in eq. 2.6 backward for ultra-long train T
  (`tests/numerics/test_recompute.py`).
- Experimental `NewtonConfig(fused_early_exit=True)`: host ``max|F|`` stop
  between fused Newton steps (fixed K remains the train default).

### Changed

- Direct Triton pin on Linux: `triton>=3.6.0,<3.7` (matches torch 2.11 cu128).
- Parity demo / [`examples/parity.py`](examples/parity.py): explicit `picard_iters=3`
  at T=16 (library auto is P=1) and quiet `pararnn.solvers.newton` WARNING
  so `newton_residual_high` does not flood Colab / stdout; divergence still raises.
- Demo notebook is an API poke only; Z₂ training stays in
  [`examples/parity.py`](examples/parity.py).

## [0.7.0] - 2026-09-05

Compile-safe Newton, paged decode path, and OSS front-door polish.

### Added

- Compatibility tests: `torch._dynamo.explain` reports **0** graph breaks under
  the compile-safe preset; `fullgraph=True` inference/training match eager;
  `torch.autocast` smoke; non-reentrant checkpoint + `state_dict`
  (`tests/numerics/test_{compile,autocast,checkpoint}.py`).
- Eager Newton / Blelloch: fp32 accumulators for bf16 DRAM (same path as fp16).
- Triton scans as `torch.library.custom_op` (`pararnn::scan_diag` /
  `scan_block2` / `scan_block4`) with `register_fake` for Dynamo meta
  (`kernels/custom_ops.py`, `tests/numerics/test_custom_ops.py`).
- `newton_apply`: top-level `_NewtonFixedPoint`; non-tensor backward state on
  `ctx` (no TLS — autograd may run backward on a worker thread). Pure fixed-K
  loop (`_newton_forward_pure`); stats / residual early-stop / logging only
  outside `torch.compiler.is_compiling()`.
- Fused Alg. 1 as `pararnn::newton_{gru,lstm,slstm}_fused` custom ops with
  `register_fake` (Dynamo-opaque Triton). Eq. 2.6 remains on
  `_NewtonFixedPoint` (fused inputs lack `W_x`).
- `PagedStatePool` / `paged_apply`: O(1) GPU slot per request (sLSTM
  `(c,n,m,h)`, LSTM `(c,h)`, GRU `h`). Host free-list, `index_select` /
  `index_copy_`, mixed packed prefill+decode via `cu_seqlens`. Sequential
  CUDA writes slots in-kernel through `block_table` for every T. Fused Newton
  loads pool `h0` via the same ids (`newton_apply(..., block_table=)`). `offload` /
  `reload` copy a slot to pinned host RAM and back (`host_capacity` defaults to
  GPU `capacity`). Torchrun demo: `examples/paged_cache.py` on
  [`archive/distributed-demos`](https://github.com/bugkira/pararnn-torch/tree/archive/distributed-demos).
- `decode_step`: T=1 Triton kernel for the recurrent step (gates + mix in one
  SRAM trip). `decode_wx` fills `W_x(x)` into a buffer. `out=` reuses storage;
  `block_table` indexes a pool `(C, …)`. App. C.1 clip is in-kernel so a CUDA
  graph of GEMM → step does not allocate. `sequential_apply` / `ParaRNN.eval()`
  take this path on CUDA when `T=1` and gradients are off
  (`examples/decode_step.py`).
- `SECURITY.md`, bug-report / PR templates, optional `.pre-commit-config.yaml`.
- [`scripts/README.md`](scripts/README.md) index of benches vs diagnostics.
- README Results table and Reproduce commands (2080 Ti medians; Z₂ parity).

### Changed

- `newton_apply` disables outer CUDA/CPU autocast for the solve and eq. 2.6
  backward so `W_x` and states share one dtype. Half-precision training still
  uses explicit `.to(dtype)`.
- README Compatibility blurb: compile, AMP policy, DDP/FSDP / checkpoint
  pointers; Zenodo + ParaRNN ICLR badges. Install path is git until the first
  PyPI Trusted Publishing upload.
- FlashRNN Dyck comparison lives under `scripts/slstm_vs_flashrnn.py`; examples
  stay onboarding.
- Two-card TP / CP / paged-pool demos removed from `examples/` on `main`
  (history on `archive/distributed-demos`). API + numerics tests stay;
  `docs/distributed.md` keeps the architecture.
- `examples/toy_copy.py` → `train_smoke.py`: standalone script (inlined knobs,
  no YAML / repo `sys.path`); stderr only; per-step identity CE. Same style
  across `examples/` (`print`, no MLflow; dyck/parity knobs in-file).
- CI: self-hosted GPU jobs use `continue-on-error` so an offline runner leaves
  lint + CPU tests as the merge gate.
- Docs honesty: CHANGELOG / `docs/structure.md` point archived torchrun demos
  at `archive/distributed-demos`; surface version matches the package.

## [0.6.0] - 2026-09-04

Ragged time, data/tensor/context parallel, and greedy linear-draft verify.
Patch-scale work from the same day (CI pin, ruff format, README onboarding)
sits here too.

### Added

- Packed ragged sequences: `cu_seqlens` on `ParaRNN` / Newton / sequential,
  `h0` length $S$. Segmented scan (eager Hillis–Steele; Triton `scan_diag`
  vs `offs_t`; block2/4 `J=0` at heads). Fused in-kernel packing is ParaGRU.
- `pararnn.distributed`: `warmup_scan_kernels` and `last_newton_residuals`.
  `ParaRNN` wraps with DDP or FSDP2 `fully_shard` (`examples/ddp_fsdp.py`).
- Tensor parallel along d_h for channelwise-diagonal cells:
  `tensor_parallel_diag_block`, one AllReduce on the output projection.
  Torchrun demo: `examples/tensor_parallel.py` on `archive/distributed-demos`.
- Context-parallel diag scan: `scan_diag_context_parallel` AllGathers the
  tile monoid $`(P_{\mathrm{end}}, \delta_{\mathrm{end}})`$. Rank 1 applying
  that carry is the numeric check. `NewtonConfig(scan_backend="context_parallel")`
  shards scan work $T/N$ on a replicated Newton trajectory. Torchrun demo:
  `examples/context_parallel.py` on `archive/distributed-demos`.
- `verify_linear_draft`: greedy speculative verify of a K-token chain. One
  Newton (or sequential) unroll from `h0`, first mismatch k*, state
  truncated to h_{k*}, bonus token from the leftover logit
  (`examples/speculative_draft.py`).
- Long-T scan past SRAM pads: chunked adjoint; hierarchical / eager-aggregate
  tile scan (`docs/backward-scan-cap.md`).
- CUDA tests that fused Newton and eq. 2.6 agree with sequential BPTT on
  time-strided, feature-strided, and permute-roundtrip `x`
  (`tests/numerics/test_noncontiguous.py`).

### Changed

- Packed `_linear_vjp` uses `.reshape(x.shape)` on the input-map VJP so a
  strided `(B, T, d_in)` view keeps the caller layout.
- Fused sLSTM Newton keeps the guess, J tiles, and scan residual in fp32 when
  DRAM is fp16/bf16 (`fp32_newton_work`). `W_x` stays a GEMM in the tensor
  dtype (App. B algebra).
- CI: `setup-uv` pinned to v10.0.1.

## [0.5.0] - 2026-09-03

Windowed / Thomas fused Newton, and the library `xLSTMBlock` comes off the
installable surface.

### Removed

- Public `xLSTMBlock` (LayerNorm + residual around `ParaRNN(ParaSLSTM)`).
  Use `ParaRNN(ParaSLSTM(...))`; LN/FFN stacking is the caller's, or
  `examples/xlstm_hybrid.py` for an NX-AI `sLSTMBlock` around the same cell.

### Added

- `NewtonConfig.scan_tile`: `thomas` / `thomas4` (C=4 sequential compose then
  PCR of T/C) and `thomas2` (C=2). Default `assoc` until a bench on the target
  GPU prefers Thomas.
- `NewtonConfig.fused_time_loop`: one fused launch walks `fused_window_len`
  (default 64) with solved-state carry (same residual as `chunk_len`).
- `NewtonConfig.fused_window_len`: `32` / `64` / `128`. `64` sat at ~2e-4 vs
  sequential at T=1024 `d_h=256` P=3 in this repo; `32` trips
  `newton_residual_high`.
- `examples/xlstm_hybrid.py`: NX-AI pre-norm / skip / FFN with
  `ParaRNN(ParaSLSTM mix='diag')` in the recurrent slot (`uv add xlstm`;
  Python 3.11+).
- Zenodo DOI for the ParaSLSTM preprint
  ([10.5281/zenodo.22302587](https://doi.org/10.5281/zenodo.22302587)).

### Changed

- `ParaSLSTM`: `mix='diag'` remains the fused default. `mix='head'` warns as
  an unfused ablation (`scan_dense`). `mix='dense'` raises if
  `hidden_size > 8` (Jacobian oracle for tests).
- README quickstart runs `.backward()` on the Newton path.

### Breaking

- Importing `xLSTMBlock` from `pararnn` fails. Callers that wrapped
  `ParaRNN(ParaSLSTM)` themselves keep working.

## [0.4.0] - 2026-09-03

### Added

- `ParaSLSTM` with 4×4 Newton scan (channelwise block Jacobian per feature).
- Analytic sLSTM Jacobian; Newton auto path selects it.
- Triton 4×4 scan and fused diagonal-mix sLSTM kernel.
- Zero-hidden Newton init for sLSTM (running max-plus `m` / linear `n` from the `h=0` unroll); App. A `f(0, x_t)` alone needs many more Newton steps at long `T`.
- xLSTM head-block mixing (`mix='head'`): dense `d_head×d_head` Jacobian per head in the scan.
- Auto Picard iteration count for sLSTM from sequence length (`P=1` for `T≤64`, else `P=3`).
- sLSTM Picard and log-coordinate solvers split into `solvers/slstm_picard.py` and `solvers/slstm_log.py`.
- `xLSTMBlock` (pre-norm residual sLSTM layer).
- Dyck-language smoke test for parallel training with eq. 2.6 backward.
- `device=` / `dtype=` / `reset_parameters()` on `ParaRNN` and `xLSTMBlock`; `extra_repr()` on cells; `dropout` between layers; input validation in `forward`.
- Top-level re-exports: `newton_apply`, `sequential_apply`, `NewtonStats`, `NewtonDivergenceError`, `RNNCell`.
- `gradcheck` coverage for the hand-written eq. 2.6 adjoint; `torch.compile` limits pinned by tests.
- CUDA test marker (`@pytest.mark.cuda`), `tests/conftest.py` `cuda_device` fixture, and `--strict-markers` so CPU runs report skipped GPU coverage instead of silently passing.
- CI: ruff lint job; Python 3.10/3.11/3.12 matrix; self-hosted GPU matrix on Ampere (RTX 3060) and Turing (RTX 2080 Ti) with `CUDA_DEVICE_ORDER=PCI_BUS_ID` pinning.
- Ruff adopted with ruleset `E,F,W,I,UP,B,SIM,RUF,C4,PT` and 100-char line length.

### Changed

- Library surface trimmed to cells, solvers, and `xLSTMBlock`; training smokes and MLflow helpers moved under `examples/` and `scripts/`.
- Fused/Triton bf16 gated by compute capability ≥ 8.0 on the tensor device; `scan_backend="auto"` falls back on Turing-class GPUs.
- Newton fails loud if residual stays huge after `K=3` on sLSTM.
- Packed VJP: single formula source per cell; deterministic tile-sum reduction replaces fp32 atomics (GRU parameter gradients were previously not reproducible run to run).
- Picard buffer reuse and in-kernel GRU `a_*` reduction to cut VRAM.
- bf16 numerics tolerance calibrated to bf16 unit roundoff (1 ULP = 2⁻⁸) instead of reusing the fp16 constant.
- Fused Newton and block-scan scaffolding shared between cells (`kernels/_fused_common.py`, `kernels/_scan_common.py`).
- `solvers/newton.py` split into a package (`config`, `dispatch`, `picard`, public API).

### Breaking

- `ParaRNN` with `hidden_layout="pytorch"` now returns `(output, (h_n, c_n))` like `nn.LSTM`, and final states stack as `(num_layers, B, H)`; `hidden_layout="paper"` is unchanged.

## [0.3.0] - 2026-09-01

### Added

- `NewtonStats` (residual history, iteration count) on the Newton API.
- `scan_backend="auto"`: fused Triton on CUDA when supported, else Triton scan + `step`, else eager Blelloch.
- Fused kernels prepend `h0` (App. A init inside the kernel).
- `ParaRNN` accepts a cell list; `return_hidden` / `output_hidden` flags.

### Changed

- Default `scan_backend` follows the input tensor device instead of a silent fused default.

## [0.2.0] - 2026-08-31

### Added

- `ParaRNN` as a trainable `nn.Module`: `train()` uses Newton+scan, `eval()` sequential unroll.
- `ParaGRU`, `ParaLSTM` cells with Newton + associative scan solvers.
- Fused Triton Newton kernels for GRU/LSTM (diagonal Jacobian blocks).
- Generic-cell autograd path and sequential reference solver.
- Numerics tests: parallel vs sequential agreement, layer forward/backward.

[Unreleased]: https://github.com/bugkira/pararnn-torch/compare/v0.17.3...HEAD
[0.17.3]: https://github.com/bugkira/pararnn-torch/compare/v0.17.2...v0.17.3
[0.17.2]: https://github.com/bugkira/pararnn-torch/compare/v0.17.1...v0.17.2
[0.17.1]: https://github.com/bugkira/pararnn-torch/compare/v0.17.0...v0.17.1
[0.17.0]: https://github.com/bugkira/pararnn-torch/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/bugkira/pararnn-torch/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/bugkira/pararnn-torch/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/bugkira/pararnn-torch/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/bugkira/pararnn-torch/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/bugkira/pararnn-torch/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/bugkira/pararnn-torch/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/bugkira/pararnn-torch/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/bugkira/pararnn-torch/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/bugkira/pararnn-torch/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/bugkira/pararnn-torch/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/bugkira/pararnn-torch/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/bugkira/pararnn-torch/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/bugkira/pararnn-torch/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/bugkira/pararnn-torch/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/bugkira/pararnn-torch/releases/tag/v0.2.0
