# F04-T04 — CPU KV cache and incremental decode

Base: merge PR #15 `27e4179`, commit `547e410`.

- `InferenceState` borrows immutable `ModelWeights` (must outlive state; no moves/replacements), allocates independent full K/V matrices `[context,D]` per layer, plus right-aligned LN1 convolution history `[W-1,D]`. State is noncopyable; distinct states can share weights. One state is not thread-safe. Cache payload capped at 2 GiB with checked arithmetic. Sliding window limits attention reads, not cache allocation.
- Batched prefill runs all layers, stores K/V and LN1 history, projects last hidden row only. Decode computes one position, uses cached K/V and causal convolution history; all attention heads use `1/sqrt(head_dim)`, only permitted keys. No recomputation of earlier positions. Reuses existing FP32 operations. Stateless forward and prefill untouched.
- Reset invalidates logically; no secure erase. Invalid prompt/token/context is rejected before mutations; exceptions after mutation invalidate position to zero and require a new prefill. No context wrap or eviction.
- Greedy uses lowest ID on ties. Maximum new tokens = context - prompt length + 1, matching teacher export. Final predicted token is not fed back; cache position refers only to consumed tokens. Zero requested tokens returns empty after prefill. No stochastic sampling yet.
- CLI `data_cpu_cache_cli WEIGHTS trace N PROMPT... DECODE_INPUTS...` outputs one logit row for prefill plus each decode, position and cache bytes. `greedy N PROMPT...` outputs generated IDs, position, cache bytes. N is requested generation count in greedy. Cache bytes exclude model, temporary buffers and container overhead.
- Python stdlib verifier pins all 11 artifact hashes, compares each of 14 prefill and 35 decode vectors with frozen PyTorch and stateless C++ full forward at corresponding absolute positions (atol=1e-3, rtol=1e-4), requires argmax and repeated trace equality. Tests 15 official greedy sequences + football prompt, 18 malformed CLI requests. Synthetic tests cover 9 conv-width/window combinations, all possible prompt/decode splits, independent interleaved states, reset, invalid inputs, context cap and greedy.

## Actual local Linux evidence

GCC 14.2.0, Release CPU; 8/8 CTest (0.37 s; course emulation omitted because pinned header unavailable), 41/41 Python tests (5.396 s), UBSan synthetic test and strict warnings pass. 49 vectors, 50,176 logits vs PyTorch, max abs 1.3395129395021854e-5; same 50,176 values exactly equal to stateless CPU (reported max abs 0). 16 greedy sequences / 371 new tokens exact. Base KV 3,145,728 bytes, conv 18,432 bytes, total 3,164,160 bytes. Evidence `docs/evidence/F04_T04_cache_linux.json`.

Windows: configure Release with course references, compile, CTest (expected 9), Python unit regression, `python -X utf8 scripts/verify_cpu_cache.py`. Save original `docs/evidence/F04_T04_cache_windows.json`. No PyTorch required. No GPU, multi-threading, sampling beyond greedy, or formal latency/throughput measurements yet. Exact equality to stateless is observed locally, not imposed across platforms; numerical tolerance remains fixed.
