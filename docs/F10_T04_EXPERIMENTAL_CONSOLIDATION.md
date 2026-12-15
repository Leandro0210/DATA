# F10-T04A — Experimental consolidation

Base: PR #38 merged at `732f75f` (`ee0782d`), strict 321/321 verified by the Windows transcript. This task synthesizes existing measurements; it does not modify or retime engines. F10-T04 is **not yet fully closed** because supplementary measurements in the course PDF remain outstanding.

## Reproduce

From repository root, Python 3.11+ standard library only:

```bash
python -X utf8 scripts/consolidate_experiments.py
python -X utf8 scripts/consolidate_experiments.py --verify
python -X utf8 -m unittest discover -s tests/unit -p 'test_experimental_consolidation.py' -v
```

11 canonical validation JSON digests and 10 original ZIP SHA-256 hashes are checked before synthesis. Raw S4/S6/S7 summaries must match the accepted F10-T03B pin; measured S4, S6 and S7 throughput samples are used to recompute medians, p05/p95 and min/max. A missing archive, changed pin, mismatched median or non-reproducible output fails the command. LF-normalized verification of generated text handles Git CRLF. This is an integrity and synthesis check, not a replacement for the earlier strict numerical audits (including raw logit replay and original Windows binaries).

## Outputs

`docs/results/f10_t04/dashboard.html` is offline and self-contained. `metrics.csv` contains 711 metric rows; these are *not* 711 independent trials. `speedups.csv` contains 174 ratios within matched configurations and sessions. `roofline.csv` has 54 modeled points. `profile.csv` summarizes four archived NVTX phases. `crossovers.json` has nine series with observed brackets; `training_history.csv`, `summary.json`, `provenance.json` and `manifest.json` provide reproducible numbers and sources. A row may describe a quantile aggregated over requests, a cache size, or a distribution over ten measured rounds; missing statistics are blank, not zero. S2 step latency and amortized latency per generated token are separate.

## Conclusions

- S1 trained sampled decode: CUDA Batch vs Torch GPU latency speedup 8.85x at context 32 and 3.64x at 256. The short-context benefit does not generalize to every architecture.
- F10-T01 trained prefill: Torch GPU / DATA CUDA-opt latency ratio falls from 1.4453 at N128 to 0.6010 at N241; only the bracket is observed. DATA wins against CPU-seq at all five sampled lengths, including N1. No CPU/GPU crossover size can be inferred below N1.
- F10-T02 full decode B1: ratios 1.9757, 1.4692, 0.7600 for D512, D768, D1024. Dimension, layer count and context vary, so it is an observed configuration crossover, not an isolated dimensional threshold.
- S4 W128: Torch GPU / CUDA-opt ratio 0.6013 at N1024 and 1.0322 at N2048. A small median advantage at N2048 does not establish statistical significance. Full causal does not cross within these sizes.
- S5 top-p: batch 1 favors host DATA C++; batch 64 favors vectorized GPU Torch. The observed interval is B1–B64, not an exact threshold.
- S6: CUDA-opt 0.583005 s vs CPU-seq 4.879473 s and HF 1.055522 s. HF pretokenization differs; compression and timings are empirical, not identical algorithm equivalence. F02-T04's earlier slower optimized kernel is preserved in the experiment history; sessions should not be combined to infer a causal optimization effect.
- S7: continuous vs Torch FIFO 13.34x aggregate throughput; DATA FIFO vs Torch FIFO 10.69x. The first comparison changes scheduling. Static p95 can be better while continuous throughput is higher. The server excludes network transport.

## Roofline methodology

NVIDIA T4 official specification: https://www.nvidia.com/en-us/data-center/tesla-t4/ (8.1 TFLOP/s FP32 and 320+ GB/s published memory bandwidth, use 320 decimal GB/s nominal). The modeled ridge is 8100/320 = 25.3125 FLOP/B. No Tensor Core peak is used.

- Linear: `F = 2*M*K*N`; `Q = 4*(M*K + K*N + M*N + N)` bytes (ideal input, weights, output and bias once). Winning F07-T01 measured algorithm per shape, not all algorithms.
- Attention: `P = N(N+1)/2` full; `P = w*N - w*(w-1)/2`, `w=min(W,N)`, for sliding window. Useful `F = 4*D*P`; ideal `Q=16*N*D` bytes for Q/K/V/O. Softmax, dense masked work and intermediate traffic are excluded; the count is not executed FLOPs.
- Decode: use F10-T02 D1024 L12 B1/B16, mean measured visible position 2043.5, or W128. Matrix elements `M=L*(12*D*D+D*conv_width)+V*D`; `F=2*B*M+4*L*B*D*visible`; `Q=4*M+8*L*B*D*(visible+1)`. This assumes one shared matrix read and logical KV reads/stores. It excludes other traffic and physical cache effects.
- Prefill: `F=2*N*L*(12*D*D+D*conv_width)+2*V*D+4*L*D*P`; ideal `Q=4*(L*(12*D*D+D*conv_width)+V*D)+8*L*N*D`. Last-logit projection only, ideal matrix payload + KV writes. Reads, activations, normalization and other work excluded.
- `AI=F/Q`, `GFLOP/s=F/(t_ms*1e6)`, modeled `GB/s=Q/(t_ms*1e6)`, theoretical `min(8100,320*AI)`, ratio to roof and ratio to FP32 peak. These are **modeled** useful-operation rates, not hardware counters, and some observations are host-ready wall times. Regimes are on the ideal memory or compute side; not conclusive hardware bottleneck classifications. KV batching multiplies separate histories while enabling shared matrix reuse; full-cache reservation is not measured VRAM.

## Nsight and outstanding coverage

F07-T04 B1 profile: N64 + 32 decode steps, raw `.nsys-rep` and SQLite in `docs/evidence/F07_T04_ColabEvidence.zip`. Decode launches 3168 -> 2592, syncs 288 -> 64, malloc/free 2048/2048 -> 0/0, kernel sum 92.4695 -> 24.9041 ms, range wall 113.4151 -> 29.3371 ms. The union of kernels/copies avoids overlap double counting; uncovered time is not a direct GPU idle counter. Explicit CUPTI copy bytes are not DRAM bytes. BPE F02-T04 profile and sanitizer/TSAN evidence remain archived in their original phases.

### Requirement gap register (PDF sections 6.2, 6.6, 6.7)

- Seven scoreboard scenarios have accepted measurements; Torch Compiled is unavailable after two actual failures. No valid compiled timing.
- One-request prefill/decode Nsight evidence is available. Full `tokenize`, `prefill`, `decode`, `sample` ranges for B1/B16 and a matching Torch timeline are still required for complete 6.6 coverage. Nsight Compute access has not been established; do not claim a permission error without running it.
- Server workload measured 1/4/16 clients with FIFO or 4 slots; scaled decode covers B1/B4/B16; S5 covers B64. B64 **server** batching is not measured (existing public engine cap 16); sampling B64 is not a substitute.
- BPE 768 merges formal comparison available; 256 and 512 merge formal training sweep and cross-backend whole-corpus encoding throughput are not in the consolidated formal evidence. F02-T05 single diagnostic encoding pass and roundtrip are not ten-repeat comparative results.
- S3 prefill host-ready logits is not complete user-perceived TTFT. Actual TTFT is recorded separately in serving. Full kernel-only versus end-to-end CUDA event/PCIe coverage is not universal in the archived wall-clock measurements.
- F09/F07 prior sanitizer and ThreadSanitizer evidence covers their original configurations; not a new run in this phase. No claim of fresh GPU validation.

This register deliberately separates accepted scoreboard results from all PDF requirements. Do not label the entire project complete before evaluating these gaps and documenting any remaining limitations in the report.

## F10-T04B — Final experimental acceptance

PR #40 merged at `3cc921e`; Windows 4/4 focused tests, strict 344-member bundle. Colab T4: 24 CTest and 4 Python tests passed, four experimental stages PASS, 168/168 evidence hashes. BPE 256/512 formal and 768 prior, encoding 71 documents with exact DATA IDs and roundtrip, serving B1/B4/B16/B64 (364 measured width-64 steps), CUDA event/host-ready QKV/FC1/FC2. Offline audit recomputes raw distributions and verifies archive/response consistency. No repeated model training or prior scoreboard retiming. See `docs/VALIDATION_F10_T04B_FINAL.md`, `docs/REQUIREMENTS.md`, `docs/SCOREBOARD.md` and `docs/results/f10_t04_final/`. The original F10-T04A outputs and pre-run bundle inputs stay frozen. Torch Compiled unavailable; non-universal PCIe and TTFT scope and other partial coverage remain explicit. F10 experimental milestone accepted subject to local strict verification and merge; next F11 final deliverables (notebook, README, report, demo and presentation). Historical pending notes above refer to their original date.
