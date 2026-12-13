# F07-T04 validation — same-host inference and profiling

Base PR #26 c525864; no engine, CMake, timing or tolerance changes in validation. Original Windows CTest 11/11 (3.23 s), Python 87/90 due to SQLite connection lifetime (WinError 32). After closing fix, Windows targeted 3/3 (0.188 s), full 90/90 (6.137 s), package 214 files including seven pinned course files. CTest was not repeated after Python-only fix. Original error and fix documented in F07_T04_CUDA_OPT_BENCHMARK.md.

Real Colab Tesla T4 SM75 15360 MiB, driver 580.82.07, NVCC 13.0.88, GCC 13.3.0, Python 3.13.18, Nsight Systems 2025.3.1.0; Intel Xeon 2.00 GHz host, two logical/affinity CPUs, cgroup cpu.max=max 100000. 23/23 commands, 20/20 CTest (4.55 s), 90/90 Python (1.162 s). FP32 Release -O3 --fmad=false. Both benchmark and profiling PASS.

Formal 250 measured +50 warmups; 10,137,600 runner-checked logits; 844,800 captured FP32. Smoke 20 measured +10 warmups; 153,600 runner-checked; 51,200 captured. Independently recomputed all 330 rows, 896,000 representative FP32 values, FNV64 repeat digests, errors and summaries. CPU bit-exact, all argmax match, tolerance 1e-3 + 1e-4*abs(ref). Formal max abs 1.621246337890625e-5, max tolerance fraction 0.00811142978774346; smoke max abs 1.4901161193847656e-7. 64 LF source hashes and 12 frozen artifacts per mode. 207/214 bundle members checked (191 raw, 16 newline-equivalent); seven course files absent locally, strict auditor checks them on Windows. Executable hashes recorded, binaries not received.

## Formal medians

| Prompt | Backend | Prefill ms | Decode ms/token | Total ms | Prefill vs seq | Decode vs seq | Total vs seq | Prefill vs naive | Decode vs naive | Total vs naive |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | seq | 48.116320 | 6.657849 | 261.140040 | 1.000 | 1.000 | 1.000 | 0.084 | 0.501 | 0.423 |
| 8 | MT-1 | 49.576139 | 6.750069 | 265.578360 | 0.971 | 0.986 | 0.983 | 0.081 | 0.494 | 0.416 |
| 8 | MT-2 | 44.863181 | 7.752474 | 295.390544 | 1.073 | 0.859 | 0.884 | 0.090 | 0.430 | 0.374 |
| 8 | CUDA-naive | 4.018476 | 3.333623 | 110.557908 | 11.974 | 1.997 | 2.362 | 1.000 | 1.000 | 1.000 |
| 8 | CUDA-opt | 0.806686 | 0.383139 | 13.065849 | 59.647 | 17.377 | 19.986 | 4.981 | 8.701 | 8.462 |
| 32 | seq | 185.437297 | 6.663031 | 397.411917 | 1.000 | 1.000 | 1.000 | 0.045 | 0.564 | 0.324 |
| 32 | MT-1 | 194.855485 | 6.632062 | 407.390926 | 0.952 | 1.005 | 0.976 | 0.043 | 0.567 | 0.316 |
| 32 | MT-2 | 138.055483 | 7.583974 | 384.560421 | 1.343 | 0.879 | 1.033 | 0.061 | 0.495 | 0.335 |
| 32 | CUDA-naive | 8.360318 | 3.757094 | 128.906770 | 22.181 | 1.773 | 3.083 | 1.000 | 1.000 | 1.000 |
| 32 | CUDA-opt | 1.008625 | 0.473301 | 16.138806 | 183.852 | 14.078 | 24.625 | 8.289 | 7.938 | 7.987 |
| 64 | seq | 369.125586 | 6.728310 | 585.454544 | 1.000 | 1.000 | 1.000 | 0.046 | 0.632 | 0.262 |
| 64 | MT-1 | 387.455072 | 6.601979 | 599.134622 | 0.953 | 1.019 | 0.977 | 0.044 | 0.644 | 0.256 |
| 64 | MT-2 | 254.359078 | 7.718307 | 505.301476 | 1.451 | 0.872 | 1.159 | 0.067 | 0.551 | 0.304 |
| 64 | CUDA-naive | 16.991533 | 4.252627 | 153.663795 | 21.724 | 1.582 | 3.810 | 1.000 | 1.000 | 1.000 |
| 64 | CUDA-opt | 1.388380 | 0.547468 | 18.896723 | 265.868 | 12.290 | 30.982 | 12.238 | 7.768 | 8.132 |
| 128 | seq | 752.931911 | 7.019201 | 976.643840 | 1.000 | 1.000 | 1.000 | 0.081 | 0.857 | 0.264 |
| 128 | MT-1 | 793.494277 | 6.910027 | 1013.764797 | 0.949 | 1.016 | 0.963 | 0.077 | 0.871 | 0.254 |
| 128 | MT-2 | 467.595960 | 7.969307 | 722.729512 | 1.610 | 0.881 | 1.351 | 0.131 | 0.755 | 0.357 |
| 128 | CUDA-naive | 61.102490 | 6.016926 | 257.951193 | 12.322 | 1.167 | 3.786 | 1.000 | 1.000 | 1.000 |
| 128 | CUDA-opt | 2.963172 | 0.813352 | 28.983023 | 254.097 | 8.630 | 33.697 | 20.621 | 7.398 | 8.900 |
| 192 | seq | 1140.020437 | 7.114231 | 1366.646254 | 1.000 | 1.000 | 1.000 | 0.087 | 0.851 | 0.214 |
| 192 | MT-1 | 1203.022858 | 7.003968 | 1428.276497 | 0.948 | 1.016 | 0.957 | 0.082 | 0.865 | 0.205 |
| 192 | MT-2 | 721.088390 | 8.097779 | 983.066123 | 1.581 | 0.879 | 1.390 | 0.137 | 0.748 | 0.298 |
| 192 | CUDA-naive | 98.621434 | 6.055901 | 292.539557 | 11.560 | 1.175 | 4.672 | 1.000 | 1.000 | 1.000 |
| 192 | CUDA-opt | 5.476320 | 1.108483 | 41.160688 | 208.173 | 6.418 | 33.203 | 18.009 | 5.463 | 7.107 |

CUDA opt fastest by median for prefill/decode/total at all five formal lengths. Peak prefill 265.868x vs seq N64 and 20.621x vs naive N128. Peak decode 17.377x vs seq and 8.701x vs naive N8. Peak total 33.697x vs seq and 8.900x vs naive N128. Peak median prefill throughput 46137.96 tokens/s N64; peak decode 2610.02 tokens/s N8. Total median is computed per run, not sum of separate medians. Smoke tiny model: CPU seq faster for both decode lengths and N1 prefill; opt faster for N8 prefill (1.424x vs seq); CPU seq wins both total medians. Smoke only two repetitions per cell, different model, not a formal crossover estimate.

## Nsight profiling (separate from benchmark)

One synchronized request per backend after two warmups, N64 +32 forced tokens. Same frozen model/tokens. Both original .nsys-rep and SQLite exports preserved in evidence archive. Independently reran auditor on both SQLite databases, all fields exactly equal. Native .nsys-rep hashes checked, not re-exported locally.

| Phase | Backend | Wall ms | Kernel calls | Kernel sum ms | Malloc | Free | Explicit sync calls | GPU kernel/copy union ms | Uncovered ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill | naive | 13.673418 | 105 | 12.881486 | 65 | 65 | 9 | 12.884398 | 0.789020 |
| prefill | opt | 2.730173 | 87 | 2.510910 | 0 | 0 | 2 | 2.515902 | 0.214271 |
| decode | naive | 113.415118 | 3168 | 92.469498 | 2048 | 2048 | 288 | 92.524153 | 20.890965 |
| decode | opt | 29.337112 | 2592 | 24.904077 | 0 | 0 | 64 | 25.061893 | 4.275219 |

Decode: 64 allocations and frees per token naive, 0 opt in measured regions; launches 99 to 81 per token (18.18% fewer), explicit synchronizations 9 to 2 (77.78% fewer). Prefill launches 105 to 87. Opt introduces one D2D copy per decode step (1024 bytes each), same H2D/D2H bytes. GPU activity interval union is not occupancy/utilization; overlapping CPU API and GPU durations cannot be added as independent causes. No isolated attribution of full speedup to individual optimization. Profile wall times are instrumented, not formal benchmark medians.

## Scope and next steps

Host-ready batch-1 forced-token latencies including D2H and synchronization, optimized workspace prepared outside measurement; no tokenization, sampling, queueing or cold start. No new sanitizer runs in F07-T04: F07-T03 sanitizers remain applicable to unchanged engines. Benchmark/profile executable binaries absent, source and archive hashes audited. No new GPU runs performed locally. F07 ready for PR #27 after strict Windows auditor. F08 sampling/generation, F09 concurrency/batching, F10 PyTorch comparison, scaling, roofline and tokenize/sample NVTX remain pending.
