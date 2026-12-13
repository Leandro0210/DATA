# F07-T02 validation — Retry 1

F07-T02 Retry 1 PASS real T4 SM75 (15360 MiB, driver 580.82.07, NVCC 13.0.88, Python 3.13.18, Compute Sanitizer 2025.3.1.0). Original attempt Memcheck exit 91, 18 errors, no benchmark; archived unchanged. Corrected scalar shared-score access, initialized aligned padding, four additional shapes and -lineinfo: 20/20 commands, 19/19 CTest (3.73 s), 76/76 Python (0.975 s), 19 attention shapes, 8 norm/softmax widths, 8 invalid synthetic cases. Memcheck/Racecheck/Initcheck/Synccheck and trained Memcheck zero reported errors. Windows initial 11/11 CTest (2.80 s), 76/76 Python (6.284 s), corrected bundle packaged 194 files; no post-patch Windows regression run received. Six cases, 96 GPU stages, 100928 values per reference, 302784 independent scalar comparisons, max abs PyTorch 5.72561401e-06, CPU 4.77e-06, naive 4.77e-06; 55296 trained Memcheck values exactly match normal diagnostic. 40 configurations, 400 measured +80 warmup, 19095552 runner-checked values, 1591296 captured FP32 values, all 480 rows, digests, metrics and statistics audited. Benchmark max abs 2.02655792e-06. All 20 groups opt faster by median; max speedups norm 10.992x, softmax 7.341x, full attention 1.643x, window128 1.705x. 30 diagnostic and 71 benchmark source hashes, 187/194 bundle members matched (173 raw, 14 newline-equivalent), seven course files absent locally. Executable hashes recorded, binaries not received. No exact instruction-level causal proof; corrected version passes all exercised sanitizers. Microbenchmarks not full-engine speedups. PR #25 pending strict user audit.

## Measured wrapper latencies (milliseconds)

steady_clock; norm/attention output allocation + wrapper + device sync included; softmax in-place with reset outside timer; weights/input upload, output download and validation excluded; not kernel-only

| Operation | N | Naive median | Opt median | Opt p05 | Opt p95 | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| norm | 1 | 0.031802 | 0.010776 | 0.010451 | 0.011230 | 2.951x |
| norm | 8 | 0.034874 | 0.010870 | 0.010569 | 0.011983 | 3.208x |
| norm | 64 | 0.063400 | 0.011876 | 0.011440 | 0.013832 | 5.338x |
| norm | 192 | 0.167322 | 0.015650 | 0.014415 | 0.016847 | 10.692x |
| norm | 512 | 0.245119 | 0.022301 | 0.021008 | 0.026422 | 10.992x |
| softmax | 1 | 0.030807 | 0.008547 | 0.008400 | 0.012792 | 3.605x |
| softmax | 8 | 0.033744 | 0.008707 | 0.008241 | 0.021119 | 3.876x |
| softmax | 64 | 0.082074 | 0.014602 | 0.011451 | 0.015474 | 5.621x |
| softmax | 192 | 0.222061 | 0.030250 | 0.024244 | 0.031691 | 7.341x |
| softmax | 512 | 0.319962 | 0.060346 | 0.054182 | 0.061176 | 5.302x |
| attention_full | 1 | 0.020283 | 0.012870 | 0.011769 | 0.017955 | 1.576x |
| attention_full | 8 | 0.023183 | 0.015175 | 0.014105 | 0.015428 | 1.528x |
| attention_full | 64 | 0.079108 | 0.048141 | 0.047417 | 0.063216 | 1.643x |
| attention_full | 192 | 0.341720 | 0.233504 | 0.230722 | 0.240832 | 1.463x |
| attention_full | 512 | 1.815411 | 1.336407 | 1.328040 | 1.341272 | 1.358x |
| attention_window128 | 1 | 0.019437 | 0.012317 | 0.011688 | 0.012746 | 1.578x |
| attention_window128 | 8 | 0.023330 | 0.014127 | 0.013714 | 0.016350 | 1.651x |
| attention_window128 | 64 | 0.082358 | 0.048305 | 0.047270 | 0.054082 | 1.705x |
| attention_window128 | 192 | 0.290856 | 0.198265 | 0.196453 | 0.200654 | 1.467x |
| attention_window128 | 512 | 0.837720 | 0.582592 | 0.577133 | 0.586255 | 1.438x |

## Reproduction

Integrate this validation patch on feature/cuda-norm-attention-opt after the original implementation and Retry 1 patch. Run `python -X utf8 scripts/verify_f07_t02_evidence.py` with frozen inference artifacts and original course files available. No recompilation needed for archive audit. Do not use --allow-missing-course for the merge gate. The failed attempt JSON remains historical and unchanged; this validation JSON records retry_gpu_validated=true.

The archive includes all raw diagnostic captures and representative FP32 benchmark outputs. Other benchmark repetitions were checked by the runner; their individual values are not archived. No change to algorithms or tolerances in this validation patch.
