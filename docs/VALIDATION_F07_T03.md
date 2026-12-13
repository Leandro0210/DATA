# F07-T03 — Optimized Transformer validation (2026-12-13)

Base PR #25 `5d4bf98`, branch `feature/cuda-transformer-optimized`. No code, weights or tolerance changes in this validation patch.

F07-T03 PASS real T4 SM75 (15360 MiB, driver 580.82.07, NVCC 13.0.88, GCC 13.3.0, Python 3.13.18, Compute Sanitizer 2025.3.1.0). Colab 20/20 CTest (4.55 s), 80/80 Python (1.239 s), 16/16 commands; Windows CPU-only 11/11 CTest (4.84 s), 80/80 Python (7.317 s). Nine synthetic width/window combinations, independent states, all splits, reset, invalid inputs, workspace reuse. Four synthetic sanitizers and trained Memcheck zero reported errors. 78 vectors, 79872 logits per PyTorch/CPU/naive reference, 327680 full logits per CPU/naive reference, 3072 last-row consistency values; all 898048 scalar comparisons independently recomputed exactly. Max abs PyTorch 1.13980713e-5, CPU 1.145e-5, naive 1.05e-5, full CPU 1.15e-5, full naive 1.34e-5, last-row 4.8e-6. All 78 argmax and 3 full/prefill final argmax match. 16 greedy sequences/371 frozen IDs exact; 24 rejected CLI cases. Trained Memcheck trace 5120 finite logits, five frozen greedy argmax IDs, position 12, cache 3164160 bytes. 37 source hashes, 11 frozen artifacts, 197/204 bundle members independently matched (182 raw, 15 newline-equivalent); seven course files absent locally. Executable hashes recorded only; repeat exact and rejection status reported by original verifier. No measured full-engine speedup or allocation profiling yet. PR #26 pending strict user audit.

## Numerical results

| Comparison | Values | Max absolute error |
|---|---:|---:|
| Frozen PyTorch vectors | 79872 | 1.13980713e-5 |
| CPU sequential vectors | 79872 | 1.145e-5 |
| CUDA naive vectors | 79872 | 1.05e-5 |
| Full matrices vs CPU | 327680 | 1.15e-5 |
| Full matrices vs naive | 327680 | 1.34e-5 |
| Full final row vs prefill | 3072 | 4.8e-6 |

All metrics recomputed from captured logits and frozen references with atol=0.001, rtol=0.0001; maximum fraction of allowed error 0.006985921382271667 (less than 0.7%). Full/prefill consistency is tolerance-based because the final GEMM/GEMV reduction order differs. Independent repeats of the same operation are exact according to the runner. The raw vectors and full matrices are archived inside the original Colab evidence ZIP. Greedy IDs and states verified against frozen generation artifacts; sanitizer capture verified for finiteness and expected argmax, not exact equality to a separately captured football trace.

## Reproduce the audit

`python -X utf8 scripts/verify_f07_t03_evidence.py` before changing CMake or source files. Strict audit requires all seven course references on the original computer. Local reconstruction used `--allow-missing-course` and passed all available checks. No GPU rerun needed for this audit. Executables not supplied, so their hashes are recorded, not independently recomputed. Sanitizers cover exercised scenarios, not all possible inputs.

## Next task

F07-T04: compare naive and optimized on the same Colab host, prepare workspace before timing, host-ready FP32 logits, identical inputs, warmups and repeated measurements, capture correctness and Nsight Systems profiling. No speedup claimed from correctness tests.
