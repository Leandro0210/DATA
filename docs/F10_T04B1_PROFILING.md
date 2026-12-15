# F10-T04B.1 — Complementary profiling (PASS)
Base 7e715bff06137dc9542cd10168d94a6bd72d0419; branch feature/complementary-profiling. Opt-in CMake include adds a diagnostic executable only; existing kernels, public slot limit, original scoreboard and CMakeLists are unchanged. PDF §§6.6, 6.7 and R20. Four timelines (DATA CUDA-batch and Torch eager math SDPA, B1/B16) on the same T4, FP32, frozen trained weights and BPE. The same raw football prompt is encoded for every slot, per-slot prefill, eight real batched decode calls, and nine top-p sampling calls. Two warmups outside NVTX ranges. Forced token histories are deliberately independent of the sampled output; sample decisions are independently checked from each backend's logits. This is a controlled profiling diagnostic, not a natural text trajectory, server latency, or formal benchmark. Existing end-to-end generation/serving validation is separate. Torch returns host-ready logits for comparable capture and samples on GPU; DATA samples on CPU. The NVTX range timing includes instrumentation and synchronization. The union of kernels and copies avoids double counting; uncovered range time is not measured GPU idle. CUPTI explicit copy bytes are not physical DRAM traffic. Runtime allocation APIs are not allocator-internal allocations.

The package reconstitutes all 321 previous members exactly against the F10-T03B canonical validation pin, permits newline conversion only when it recovers exact pinned bytes outside protected artifact/reference/model/data trees, adds a separate validation pin and eight new files. No original evidence is overwritten. Use `python -X utf8 scripts/package_f10_profile_colab.py --out PATH` on the pinned branch. The Colab runner verifies every member, records environment, builds Release SM75, runs CTest and focused Python tests, exports four original .nsys-rep and SQLite files and runs a real NCU single-launch counter probe. If NCU fails, preserve exact diagnostic and use existing modeled roofline fallback; do not assume permission denial. One launch is an access probe, not a full roofline counter sweep. NCU absent requires environment/tool setup or explicit limitation; no fabricated counters.

Acceptance: all prior pins and new manifest verified; GPU T4 SM75, Release build, CTest and focused tests pass; exactly 1 tokenize/1 prefill/8 decode/9 sample ranges per profile; GPU work in prefill/decode and Torch sample, complete original report and SQLite, no phase crossings; 156672 common-history logits within 1e-3 + 1e-4*abs(Torch), 306 independently verified sampled IDs; report actual max absolute/relative errors and sampled disagreements, no timing claims from forced history. NCU status separately recorded. Colab evidence was reviewed: PASS. See results below. B64 server batching, BPE sweep, kernel-only/PCIe coverage, and full requirement audit remain open.

## Accepted evidence

- Tesla T4 SM75, 15360 MiB; CUDA 13.0; Torch 2.14.1+cu130; Nsight Systems/Compute 2025.3.1.0.
- Release build and all 24 CTests / 4 focused Python tests passed; four original reports and SQLite databases, each with 19 NVTX ranges; 38/38 evidence manifest hashes verified.
- 156,672 logits, 306 independently checked sample decisions, zero argmax or sampled-ID mismatches. Independent review rechecked FP32 tolerances and SQLite integrity.
- NCU PASS: one `embed` launch, 108576 DRAM read bytes and 448 write bytes; no permission error. Not full-engine traffic.

| Batch | Phase | DATA wall ms | Torch wall ms | DATA kernels | Torch kernels | DATA kernel+copy union / wall | Torch kernel+copy union / wall |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | tokenize | 0.252909 | 8.879254 | 0 | 0 | 0.00% | 0.00% |
| 1 | prefill | 1.284572 | 7.349338 | 81 | 214 | 90.14% | 25.57% |
| 1 | decode | 4.205573 | 46.812905 | 648 | 1232 | 80.02% | 14.64% |
| 1 | sample | 0.753772 | 6.155465 | 0 | 189 | 0.00% | 35.94% |
| 16 | tokenize | 3.637532 | 225.307975 | 0 | 0 | 0.00% | 0.00% |
| 16 | prefill | 34.201038 | 152.781849 | 1296 | 3425 | 93.98% | 19.67% |
| 16 | decode | 12.787555 | 63.075843 | 648 | 1280 | 89.08% | 18.84% |
| 16 | sample | 11.342185 | 8.196053 | 0 | 180 | 0.00% | 38.04% |

The eight decode calls are real batched calls; DATA launches 648 kernels at both B1 and B16. Torch sampling is faster at B16 in this trace; DATA sampling remains host-side. Tokenization compares different implementations (C++ vs Python), not isolated GPU acceleration. Uncovered time includes host work and instrumentation; it is not a GPU-idle counter. These single instrumented traces are not formal benchmark medians.

Evidence: `docs/evidence/DATA_F10_T04B1_ColabEvidence.zip` (SHA-256 `2797a759994159dcb9e9af4d3903eac0136275f2a1de918372639dd658c85d58`), `docs/evidence/F10_T04B1_validation.json`. The archived bundle manifest retains the original pre-run documentation hash; this file alone is updated after the run. The packaging script is pinned to the pre-closeout base/branch; historical source pins describe the actual run, not the subsequent documentation commit.
