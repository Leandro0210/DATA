# F10-T03A — Sampled scoreboard validation

Status: GPU evidence passes independent same-prefix replay audit; strict original Windows capture/executable audit required before PR #37.

## Provenance and numerical incident

- Initial Colab attempt: T4 SM75, NVCC 13.0.88, Release, 306 members; nine commands succeeded (including build, 24 CTest and 131 Python), formal command exited 1 at `capture tolerance` after all 22 groups ran. Original archive retained unchanged; no performance data recovered from that attempt.
- Diagnostic rerun reused the same build, repeated regression tests and all six cases/22 groups. 220 measured and 44 warmup rounds; 3,143,680 captured logits; all 3,070 natural sampling decisions independently verified. Performance statistics below are from this complete diagnostic rerun, not the failed first attempt or replay.
- S2-B16, Torch-GPU, first decode (warmup round 0, context 2037), slot 4: fixed uniform 0.9771986135744078; near-tied logits for IDs 589 and 903 reversed rank under FP32 rounding. DATA selects 589, Torch selects 903. Each selection matches its own FP64 top-p distribution. Subsequent histories differ, invalidating direct same-input comparisons. Original strict audit intentionally fails and captures are retained.
- Equal-history audit checks 3,132,416 logits, all argmax and original tolerance (atol 0.001, rtol 0.0001); max abs 1.239776611328125e-5. 11,264 natural logits from the divergent slot are deferred, not dropped or declared equal. All other cases/slots pass.
- Teacher-forced replay uses DATA's full original prompt and recorded decode IDs for all 16 slots, same deterministic weights, Torch version/device/precision/SDPA settings; compares 212,992 logits (including prefill) to DATA with max abs 6.318092346191406e-6 and all argmax. Covers all 11,264 deferred same-input comparisons. 192 additional sampled decisions independently checked; one near-tie still selects different IDs, but forced inputs prevent propagation. No timing claims from replay. This is evidence of numerical equivalence under identical inputs, not identical natural trajectories.

## Results: diagnostic rerun, median host-ready decode plus sampling

| Case | DATA CUDA Batch ms | Torch GPU ms | DATA tokens/s | Torch tokens/s |
|---|---:|---:|---:|---:|
| S1-C32 | 0.519058 | 4.595451 | 1926.57 | 217.61 |
| S1-C256 | 1.17139 | 4.26127 | 853.70 | 234.68 |
| S2-B1 | 13.92093 | 8.54052 | 71.83 | 117.11 |
| S2-B16 | 42.63156 | 32.93765 | 375.31 | 485.77 |

S5 isolated top-p throughput (sampled IDs/s), B1: DATA CPU 12274.92, Torch CPU 3360.94, Torch GPU 1770.26. B64: DATA CPU 11525.77, Torch CPU 17265.02, Torch GPU 106405.53. C++ sampling runs on host; Torch vectorized FP64 sampling runs on its device, logits initially resident there. Uniforms supplied outside timing. These are not measurements of a custom CUDA sampler. S1 repeats independent exact-context decode; S2 measures successive steps 2039–2048 (warmup 2037–2038), naturally sampled, correlated, not identical trajectories after divergence. Prefill excluded. PyTorch SDPA math, FP32 model; no TF32. Random weights for S2. No new GPU sanitizer runs.

## Closure

Windows terminal: 15 CTest, 131 Python, 10 measured + 5 warmup, 228352 logits and 223 independently verified decisions, max abs 0. Linux both smoke captures independently re-audited. Local 298/306 bundle members (266 exact, 32 newline-equivalent); eight unavailable originals are seven course files and real BPE. Strict mode checks every file and original Windows report/capture/executable. NumPy required to regenerate large weights and compare replay; already installed in Windows 2.4.6. No recompilation, GPU or Torch needed for strict archival audit. Run `python -X utf8 scripts/verify_f10_t03a_evidence.py`. Only `--allow-missing-local` is for incomplete offline reproduction, never use it to close PR.

The original benchmark and all pinned sources stay unchanged. For reproduction, use the original notebook, archive the initial failure if observed, run `scripts/diagnose_sampled_colab.py` and `scripts/replay_sampled_colab.py` per CLI options; the latter deliberately accepts only the documented divergence and exact counts, rather than waiving new divergences. The closure auditor validates archived evidence and is not a general replacement for the original benchmark's strict equal-trajectory policy. S4/S6/S7 and compiled retry remain F10-T03B.
