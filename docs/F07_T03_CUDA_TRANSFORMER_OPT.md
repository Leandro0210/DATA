# F07-T03 — Optimized CUDA Transformer

Base: PR #25 merge `5d4bf98`, feature commit `bd59d70`. Prior strict audit 194/194 per user terminal. Preserve all previous backends and the corrected F07-T02 kernel unchanged.

## Implementation

- `cuda::opt::forward/prefill` stateless, and `cuda::opt::InferenceState` incremental. FP32, no FMA, tile16 GEMM for multiple rows and warp128 GEMV for one row. Final last-token projection uses GEMV. Cooperative LayerNorm and fused shared-score causal/cached attention use validated F07-T02 code.
- Reusable exact-shape workspace: one permanent decode workspace, one prompt workspace replaced only when a different multi-token length is prepared. `prepare(n)` can reserve before timing; it does not mutate KV state. No device allocation/free calls in decode after construction (code-path property, not allocator profiler measurement). One token upload per decode, final device synchronization and explicit host logits download by caller. No intermediate CPU activations. Borrowed logits valid only until next mutating call or destruction. Do not retain pointer across workspace rebuild. Stateless methods return owning matrices.
- Fused causal depthwise convolution + residual, with one channel per thread updating history on decode. Normalized inputs are separate from residual destination. Preserve exact causal/window semantics, width=1 special case, full token-major K/V and right-aligned LN1 history. Reset is logical. Invalid input checked before mutation; failed inference invalidates logical position. States are independent and single-thread-owned; shared immutable weights must outlive them.
- Workspace: X, normalized, QKV, attention, projection, FF, last row, last norm, logits, integer token buffer. Payload per workspace with R rows and last-only logits: `4*(11*R*D + 2*D + V + R)` bytes (FP32 and int32); excludes allocator overhead, cache and weights. Base decode 17412 bytes; base prompt 192 rows 2169600 bytes, plus permanent decode workspace. KV payload remains 3164160 bytes.
- `data_cuda_transformer_opt_cli WEIGHTS forward|prefill|trace|greedy [COUNT] TOKEN...` preserves prior schema. Greedy selection in host. Full forward final row vs prefill uses tolerance, not bit equality (different GEMM/GEMV accumulation order). Repeat same operation must remain exact; greedy IDs and argmax must match.

## Validation targets (not yet GPU results)

20 CUDA CTest, 80 Python tests, 78 frozen vectors (79872 logits per each of PyTorch, CPU and naive CUDA), 327680 additional full logits per CPU and naive reference, 3072 last-row consistency values, 16 greedy sequences/371 IDs, 24 invalid CLI invocations. Raw logits captured for independent audit. Four Compute Sanitizer modes plus trained Memcheck. Nine synthetic width/window combinations, all splits, independent states, pointer reuse, context/reset/invalid inputs. Full benchmark and profiling belong to F07-T04.

## Local checks

10/10 CPU CTest (course header absent), 80/80 Python using -S; CLI/test strict host syntax, 71 previous source pins and 11 frozen artifacts. Temporary serial emulation of new engine plus serial reduction models: nine synthetic cases and trained five-vector trace (5120 logits, max abs 1.05e-5 vs CPU/naive emulation, all argmax match). No actual GPU or NVCC locally, no speedup claimed. Earlier Python runs hit tool timeout; complete rerun passed. See local_checks JSON. Shared-score attention remains capped at 4096 visible keys; no online/Flash-style tiled softmax, batch decode or sampling beyond greedy yet.
