# F10-T03B validation

Base PR37 merge `bb3c658`. Windows terminal records 15/15 CTest (3.79 s), 136/136 Python (8.191 s), S4 smoke 16 measured +8 warmups, 3072 captured values, max abs 0, 321-member bundle. Colab T4 SM75 FP32 Release, NVCC 13.0.88, Torch 2.14.1+cu130, tokenizers 0.23.3, NumPy 2.4.6: 12/12 commands, 24/24 CTest (4.34 s), 136/136 Python (1.537 s).

## S4 attention

36 groups, 360 measured +72 warmups, 11010048 captured output values compared independently, 132120576 repeat-checked values as recorded by runner; max abs 1.7881393432617188e-7. N2048 full/window128 DATA CUDA-opt 19.824743/3.6784605 ms (5.389x); Torch GPU math SDPA 3.940201/3.797064 ms. CPU seq full 965.2002555 ms. Timers include operation/allocation/synchronization, exclude output transfer and prepared input/mask. Not kernel-only timing.

## S6 BPE

60 rounds, 50 measured. Median training seconds CPU seq 4.879473, MT2 5.686508, CUDA naive 0.675616, CUDA opt 0.583005, HF ByteLevel 1.055522. CUDA opt 8.37x vs seq and 1.81x vs HF training call. All 48 DATA merge artifacts match frozen SHA; 872312 output IDs. HF 12 runs yield one model hash, 919989 IDs and 64/64 document roundtrips per run as recorded. Compression input bytes/output IDs 2.952 vs 2.799. Different pretokenization/ties, not equivalent algorithms. HF wall time additionally includes encoding/roundtrip; use training time for headline comparison. No validation/test leakage.

## S7 serving

48 waves, 4608 requests /33792 IDs incl warmups; 3840 measured requests /28160 IDs. 44 independent baseline decisions, 22528 equal-prefix logits, max abs 5.719383544544598e-6; all three natural baseline cases match. Median tokens/s DATA FIFO 2006.727, static 2418.096, continuous 2505.399, Torch GPU FIFO 187.777. Continuous vs Torch FIFO 13.34x aggregate throughput, DATA FIFO vs Torch FIFO 10.69x. Continuous vs DATA FIFO 1.25x. p95 client latency 64.888/56.807/57.686/857.609 ms, respectively; static p95 slightly better than continuous in this session. Continuous occupancy 97.94%, 933 dynamic refills. PyTorch FIFO is not equivalent to a batched serving system; language, BPE, sampling and scheduler overhead included. No network.

## Compiled retry

TORCHINDUCTOR_COMPILE_THREADS=1. Worker passed first prompt but aborted with exit -6 and `LLVM ERROR: Broken module found, compilation aborted!`; no accepted compiled timings. Do not claim T4 incompatibility or a completed compiled benchmark.

## Strict closure

Local independent audit verified 310/321 bundle files (274 raw, 36 newline-equivalent), 11 missing (seven course files, original BPE path and three corpus files). Exact BPE recovered from archived DATA merge bytes for local serving audit. S6 locally checks frozen corpus hash pins and all model artifacts/statistics; original corpus bytes and per-document hash verification require user machine, HF roundtrip counts are recorded from original execution (not independently rerun). Local CPU smoke, long attention and synthetic serving archives audited. Original Windows smoke directory and executable not supplied locally. Run `python -X utf8 scripts/verify_f10_t03b_evidence.py` in existing Windows repo before commit. NumPy required, no Torch/HF install required. No new GPU sanitizer runs. Seven scoreboard scenarios have results; compiled variant unavailable, F10-T04 consolidation still pending.
