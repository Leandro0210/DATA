# F10-T04B final — Accepted experimental closure

**PASS** for the four implemented complementary experiments. Base `3cc921ecc6006d20ac89ad82815009b4e244e7fe` (PR #40 merged). Windows: four focused Python tests and strict 344-member bundle verified (329/330 prior members exact, one explicit supersession, four newline reconstructions). Colab: T4 SM75, 15360 MiB, CUDA 13.0, driver 580.82.07, Torch 2.14.1+cu130, tokenizers 0.23.3, two CPU threads available, 12/12 commands, 24/24 CTest and 4/4 focused Python.

Original ZIP `docs/evidence/DATA_F10_T04BFinal_ColabEvidence.zip`, SHA-256 `a233fb4eb05c16d2244b1927a73ca9aa46c724d65778855e99dd240a95e0f891`: 169 entries including the manifest, 168/168 recorded hashes matched. Acceptance JSON preserves all raw archive and bundle member hashes, summaries and limitations. `docs/results/f10_t04_final/` contains separate reproducible summaries and derived CSV; do not pool sessions with the original F10-T04A dashboard.

## Reproduce the offline audit

```bash
python -X utf8 scripts/audit_f10_final_closure.py --repo
python -X utf8 scripts/consolidate_experiments.py --verify
```

The first command checks original archive identity, all raw rows and recomputed distributions, exact DATA model/hash and encoded ID comparisons, 6120 server responses vs isolated baselines, request and decode histogram conservation, 540 linear event rows and crossovers. `--repo` additionally checks 344 original bundle members, frozen merge prefixes and independently decodes 71 DATA documents against the original byte ranges. The original implementation doc `F10_T04B_FINAL.md` is a pinned pre-run snapshot, not the current acceptance status. No GPU rerun or independent recomputation of the C++ kernel logits from raw arrays: the kernel archive retains numerical error values, not full tensors. HF roundtrips and reference checks were executed in Colab. The previous consolidation command verifies the prior accepted scope, not the new archive.

## Results

- BPE: 120 trials (100 measured, 20 warmup); 96 DATA files, matching frozen prefixes and token counts. 256 merges CUDA-naive 0.380307 s vs CUDA-opt 0.405271 s; 512 CUDA-opt 0.480535 s vs CPU-seq 2.562275 s. Prior 768 CUDA-opt 0.583005 s is not rerun/pooled. HF different algorithm.
- Encoding: 12 groups × 12 passes, 71 documents and 2,861,180 payload bytes per backend; 971,386 DATA IDs exact vs HF 1,024,747. Aggregate split medians: CUDA-opt 11.6557 MB/s, CPU-seq 3.1488, CPU-MT 3.3069, HF 1.9558. Sum of independently timed splits, not a single concatenated pass.
- Serving: 48 waves, 6120 requests, 44,880 generated IDs including warmup (5100 requests, 37,400 tokens measured); B1/B4/B16/B64 medians 1783.160/2864.813/4602.073/5303.184 tokens/s. B64 364 measured decode steps of actual width 64; p95 request latency 169.8069 ms and TTFT 54.4286 ms; 202,506,240 bytes persistent KV+conv state (193.125 MiB), not full VRAM. Original public engine cap 16 unchanged; benchmark-only variant, no network transport or new B64 sanitizer run.
- Linear: 540 rows (450 measured) across three operations, five sizes and three backends. CUDA events measure a device-resident call interval, not summed CUPTI kernel durations; host wall includes activation H2D/D2H and output allocation, not weights transfer. Max measured absolute error 1.9073486e-6. FC2 naive crossover bracket N1–N8 vs CPU-MT; optimized wins every sampled size, no threshold extrapolation. PCIe is not isolated and coverage is not universal.

## Final disposition

F10-T04A + F10-T04B1 + F10-T04B final close the experimental milestone after local verification and merge. Seven official scoreboard scenarios have accepted measurements; Torch Compiled remains unavailable after actual failures. `REQUIREMENTS.md` separates accepted scope, partial coverage (including explicit greedy-50 audit, compiled, PCIe and TTFT distinctions), and F11 deliverables. No claim of universal compliance. The F11 report, final notebook/reproduction audit, README, presentation and three-minute demo are still pending. No further benchmark task is introduced by this closure.
