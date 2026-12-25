# ParaSLSTM, Nsight Systems, 2026-11-01

Два коротких train-step на RTX 2080 Ti. Открывать в `nsys-ui` (пакет `nsight-systems-2026.3.2`, бинарник `/usr/local/bin/nsys-ui`).

| файл | что внутри |
|---|---|
| `paraslstm_exp_diag_c5_b256_t128_ranges.nsys-rep` | форма шага C5: B=256, T=128, 4 шага после прогрева |
| `paraslstm_exp_diag_b32_t4096_ranges.nsys-rep` | длинный контекст: B=32, T=4096, 2 шага после прогрева |
| `*_cuda_gpu_kern_sum.csv`, `*_nvtx_*.csv` | те же цифры текстом |
| `profile_step.py` | ровно тот процесс,` который снят |

Счётчики SM/DRAM в отчёт не вошли: у драйвера `RmProfilingAdminOnly: 1`, запись в `/proc/driver/nvidia/params` вернула EIO. В `.nsys-rep` есть CUDA API, ядра и NVTX-диапазоны `step_i/forward`, `step_i/backward`, `step_i/adamw`.

## Что запускалось

Один слой `ParaSLSTM(128, mix="diag", recurrence="exp", max_recurrent_norm=0.5)` через `ParaRNN(..., NewtonConfig(max_iters=3), solver="newton")`. Сверху embedding vocab=121 и tied-ширины `Linear` в 121 логит, cross-entropy по случайным токенам. AdamW lr 5e-4, wd 0.1, betas (0.9, 0.95), clip grad 1.0. fp32. K=3 — библиотечное значение (Danieli et al., App. A). Глубина Picard в логе солвера: 4 при T=128 и 7 при T=4096. Backend обоих прогонов: `fused`.

Карта: `CUDA_VISIBLE_DEVICES=1`, NVIDIA GeForce RTX 2080 Ti, драйвер 580.65.06. Torch 2.11.0+cu128. Nsight Systems 2026.3.2.476. Прогрев (компиляция Triton) сидит до `cudaProfilerStart` и в отчёт не попал.

Стена без профилировщика, среднее по снятым шагам: **12.73 ms** при B=256 T=128 и **90.21 ms** при B=32 T=4096. Сумма GPU-ядер в том же окне: **12.30 ms** и **86.03 ms** на шаг. На обеих длинах шаг упирается в GPU.

Остаток Ньютона на этих шагах: 2.9e-6…5.7e-6 при T=128 и 9e-5…3e-4 при T=4096.

## Куда уходит GPU, B=256 T=128

12.30 ms на шаг, 4 шага.

| доля | ms/шаг | запусков/шаг | ядро |
|---|---:|---:|---|
| 49.7% | 6.12 | 1 | `_slstm_window_walk_kernel` |
| 21.6% | 2.66 | 8 | cuBLAS `volta_sgemm_*` (W_x, голова, обратные GEMM) |
| 11.3% | 1.39 | 1 | `_picard_diag_all_tiles_kernel` |
| 4.5% | 0.55 | 1 | `_slstm_eq26_window_kernel` |
| 4.2% | 0.51 | 29 | elementwise / copy |
| 2.3% | 0.29 | 1 | `_slstm_residual_max_kernel` |
| 1.3% | 0.17 | 12 | foreach AdamW |

NVTX на хосте под nsys (он раздувает стену до ~14.5 ms): forward ~9.6 ms, backward ~3.6 ms, AdamW ~1.2 ms. Проекция ядер кладёт window-walk, Picard и 0.79 ms GEMM внутрь `forward`.

## Куда уходит GPU, B=32 T=4096

86.03 ms на шаг, 2 шага. Рецепт запуска другой: window-walk в этом отчёте нет.

| доля | ms/шаг | запусков/шаг | ядро |
|---|---:|---:|---|
| 39.0% | 33.51 | 6 | `_slstm_cell_local_scan_kernel` |
| 25.6% | 22.06 | 8 | `_frozen_gate_serial_kernel` |
| 11.0% | 9.45 | 1 | `_slstm_block4_jac_kernel` |
| 9.5% | 8.16 | 9 | cuBLAS sgemm |
| 4.3% | 3.66 | 49 | elementwise / copy |
| 3.7% | 3.20 | 1 | `_reverse_block4_kernel` |
| 2.4% | 2.07 | 1 | `_slstm_vjp_kernel` |
| 1.2% | 0.99 | 1 | `_slstm_residual_max_kernel` |
| 1.1% | 0.95 | 3 | `_chunk_incl_kernel` |

Три ядра с именами обратного прохода (`block4_jac`, `reverse_block4`, `vjp`) вместе 14.7 ms, это 17% GPU-времени шага. Scan и frozen-gate вместе 55.6 ms, 65% шага.

## Как повторить

```bash
cd /home/maxwell/hexlet/pararnn-torch
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -f true \
  -o outputs/profiles/paraslstm_2026-11-01/paraslstm_exp_diag_c5_b256_t128_ranges \
  .venv/bin/python -u outputs/profiles/paraslstm_2026-11-01/profile_step.py \
  --batch 256 --seq 128 --warmup 2 --steps 4
```
