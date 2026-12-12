# F04-T01 — Shared TLLM weight loader

Base: merge PR #12 `508ebbb`. This task implements weight loading, not forward inference.

## Format and memory

TLLM v1 = 4-byte magic, little-endian uint32 version 1, seven little-endian signed int32 fields in order (vocab, d_model, layers, heads, context, conv_width, window), contiguous IEEE-754 float32 payload. Exact tensor names and shapes follow the pinned teacher model/export (F03). Per-layer count = 12D² + (16+conv_width)D. Total = (V+C)D + L times per-layer count + 2D. No separate output weights (tied embedding). Rank-1 vector has `rows=D, cols=1` (or expanded bias length); rank-2 tensors are row-major. Offsets in TensorSpec are in float elements from payload start. CLI reports byte offsets including 36-byte header.

`ModelWeights::load(path)` owns one contiguous `std::vector<float>`. `tensor(i)`, `layer(i, LayerTensor::qkv_weight)`, `token_embedding()`, `position_embedding()` and final norm access return borrowed read-only views. Views remain valid while storage lives and is not replaced/moved. Copying a ModelWeights copies storage. The weight layout allows a later GPU backend to upload one contiguous payload without changing the format. No BLAS or framework dependency.

## Defensive reading

Exact file size and checked uint64 arithmetic before allocation; positive model dimensions, divisible head dimension, window in [0,context]. Default file cap 2 GiB (override in C++ API) and layer cap 4096 are implementation policies, not format restrictions. All assigned scaling configurations fit the limits. File bytes are decoded explicitly little-endian, without unaligned pointer casts; NaN and +/-Inf rejected by IEEE bits. Finite subnormals and signed zero preserved. `write`/CLI roundtrip is diagnostic, not a performance benchmark. File loader cannot detect arbitrary finite-value corruption by structure alone; the Python verifier compares SHA-256 against the frozen F03 manifest. The CLI refuses an existing roundtrip destination (not a concurrent atomic reservation).

## Reproduce

```
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
python -X utf8 -m unittest discover -s tests/unit -p 'test_*.py' -v
python -X utf8 scripts/verify_tllm_loader.py
```

Run from repo root; Windows needs `source scripts/use_mingw.sh`. The verifier requires the three previously extracted models in `artifacts/inference/f03_base_v1`; no PyTorch. It verifies the pinned manifest/weight/audit hashes, C++ CLI tensor names, shapes, offsets, lengths, parameters, exact roundtrip SHA and each tensor SHA. Temporary dumps are removed, original files untouched. Default output `docs/evidence/F04_T01_loader_windows.json` refuses overwrite; use `--out` for a separate rerun. `--artifacts` and `--build-dir` support alternate local paths.

## Actual local diagnostic evidence

Linux GCC 14.2.0, CMake 3.31.6, Release CPU-only, course CUDA compatibility header unavailable locally, so emulation omitted. CTest 5/5 (0.36 s), Python unit regressions 41/41 (5.464 s); compiler warning check and UBSan synthetic test PASS. All three real F03 exports were loaded by C++: 100+36+36 = 172 tensors, exact roundtrip SHA-256 and per-tensor hashes. See `docs/evidence/F04_T01_loader_linux.json`. No Windows, GPU, forward/prefill/decode or performance claims yet. This task leaves the prior tokenizer/trainer/exports unchanged.
