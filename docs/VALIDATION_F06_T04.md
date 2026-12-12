# F06-T04 — validation (2026-12-12)

F06-T04 PASS real T4 SM75, same Colab host Intel Xeon 2.00GHz, 2 logical/affinity CPUs (reported 1 core, 2 threads), cgroup cpu.max=max 100000. NVCC 13.0.88, GCC 13.3.0, Python 3.13.18. Colab 17/17 CTest (3.16 s), 64/64 Python (1.003 s), 16/16 commands; Windows 11/11 CTest (2.82 s), 64/64 Python (5.872 s). Formal 200 measured + 40 warmup, 8110080 runner-checked logits, max abs 9.5367431640625e-6, max tolerance fraction 0.005540670706663009; smoke 16+8, 122880 logits, max abs 7.450580596923828e-8. CPU bit-exact, all argmax match. Independently audited 264 timing rows, 716800 captured FP32 values (675840 formal +40960 smoke), repeat digests and all summaries; 49 source hashes, 12 frozen artifacts per mode, 163/170 bundle members (151 raw, 12 newline-equivalent), seven course files absent locally. No executable binary received; recorded executable hash only. GPU naive best formal median prefill/decode/total at all five lengths, peak prefill 22.659x vs seq (N=64), 14.229x vs MT-2; peak decode 2.013x vs seq (N=8); peak total 4.701x vs seq (N=192). Tiny smoke CPU seq faster. GPU variability substantial at some sizes. No new sanitizer run, prior F06-T03 evidence retained. Host-ready forced-token timings, not end-to-end generation; no isolated causal attribution. F06 technically complete; strict audit and PR #23 pending.

## Formal medians (ms; decode ms/token)

| N | Backend | Prefill | Decode | Total | Prefill speedup vs seq | Decode speedup vs seq | Total speedup vs seq |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | seq | 48.5631 | 6.8617 | 266.9048 | 1.000 | 1.000 | 1.000 |
| 8 | MT-1 | 48.7706 | 6.5225 | 258.1066 | 0.996 | 1.052 | 1.034 |
| 8 | MT-2 | 40.7606 | 7.5634 | 284.0677 | 1.191 | 0.907 | 0.940 |
| 8 | CUDA-naive | 4.0018 | 3.4082 | 113.0807 | 12.135 | 2.013 | 2.360 |
| 32 | seq | 189.9790 | 6.8490 | 408.3095 | 1.000 | 1.000 | 1.000 |
| 32 | MT-1 | 195.4997 | 6.5915 | 404.1408 | 0.972 | 1.039 | 1.010 |
| 32 | MT-2 | 132.0192 | 7.6924 | 377.0229 | 1.439 | 0.890 | 1.083 |
| 32 | CUDA-naive | 10.0255 | 4.2252 | 145.2325 | 18.950 | 1.621 | 2.811 |
| 64 | seq | 379.6421 | 6.9563 | 604.3074 | 1.000 | 1.000 | 1.000 |
| 64 | MT-1 | 386.5123 | 6.6304 | 598.5694 | 0.982 | 1.049 | 1.010 |
| 64 | MT-2 | 238.3892 | 7.6675 | 484.1772 | 1.593 | 0.907 | 1.248 |
| 64 | CUDA-naive | 16.7543 | 4.2498 | 152.7467 | 22.659 | 1.637 | 3.956 |
| 128 | seq | 761.4871 | 7.1140 | 990.0698 | 1.000 | 1.000 | 1.000 |
| 128 | MT-1 | 785.5350 | 6.7708 | 1001.2136 | 0.969 | 1.051 | 0.989 |
| 128 | MT-2 | 461.6017 | 7.9929 | 719.7208 | 1.650 | 0.890 | 1.376 |
| 128 | CUDA-naive | 47.5178 | 6.1085 | 243.0127 | 16.025 | 1.165 | 4.074 |
| 192 | seq | 1151.7086 | 7.2978 | 1386.1322 | 1.000 | 1.000 | 1.000 |
| 192 | MT-1 | 1181.6246 | 6.9848 | 1400.3500 | 0.975 | 1.045 | 0.990 |
| 192 | MT-2 | 696.5856 | 8.3118 | 957.1790 | 1.653 | 0.878 | 1.448 |
| 192 | CUDA-naive | 99.3160 | 6.0795 | 294.8330 | 11.596 | 1.200 | 4.701 |

## CUDA variability (p05 / median / p95, ten samples per cell)

| N | Prefill ms | Decode ms/token | Total ms |
|---:|---|---|---|
| 8 | 3.8518 / 4.0018 / 7.4027 | 3.2506 / 3.4082 / 6.2516 | 107.8900 / 113.0807 / 207.4547 |
| 32 | 7.5430 / 10.0255 / 19.1687 | 3.4301 / 4.2252 / 6.6109 | 117.3060 / 145.2325 / 230.6996 |
| 64 | 13.5536 / 16.7543 / 35.8190 | 3.3678 / 4.2498 / 6.7616 | 121.3224 / 152.7467 / 252.1890 |
| 128 | 25.5645 / 47.5178 / 66.0104 | 3.5540 / 6.1085 / 7.2068 | 139.2924 / 243.0127 / 296.6085 |
| 192 | 99.2341 / 99.3160 / 101.2120 | 5.5266 / 6.0795 / 6.9030 | 276.1289 / 294.8330 / 321.5998 |

Percentiles are linearly interpolated empirical statistics from ten measured runs, not confidence intervals. Total median is computed from paired per-run totals, not summed phase medians. Tiny smoke is diagnostic (two measured runs per cell), not a formal crossover sweep. CUDA naive vs CPU acceleration is specific to this Colab session; compare optimized vs naive together in a new same-host experiment. Host scheduling, allocation and synchronization, memory traffic and attention complexity are hypotheses, not isolated causes. No fresh Compute Sanitizer execution in this benchmark; previous mathematical kernels unchanged.

Run `python -X utf8 scripts/verify_f06_t04_evidence.py` before commit. Historical auditors pin source snapshots; later CMake changes intentionally invalidate that snapshot. F07: preserve naive, implement tiled GEMM/GEMV, parallel reductions, buffer reuse and optimized attention; validate each change on T4 and measure same-session naive vs optimized.
