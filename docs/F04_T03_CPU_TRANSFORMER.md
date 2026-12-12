# F04-T03 — CPU Transformer forward and prefill

Base: `0c5c45f` (PR #14, CPU mathematical operations, integrated). The existing `ModelWeights` and `cpu_ops` implementations are unchanged. `data_cpu_transformer` is a C++17 library with stateless, single-sequence FP32 `forward(model, tokens)` returning [N,V], and `prefill(model, tokens)` returning [1,V]. `prefill` computes all hidden states but only normalizes/projects the final row; there is no persistent cache yet. Positions start at zero, and prompts must be nonempty, within context, and contain valid token IDs. Nonfinite output is rejected. Model weights remain immutable and activations are local to each call.

Each block applies LN1 → causal depthwise convolution → residual; LN2 → QKV → causal multi-head attention (window 0 or positive) → projection → residual; LN3 → FC1 → exact GELU → FC2 → residual. After all layers, final LN and tied vocabulary projection use the existing FP32 operations. No Python, BLAS, Torch or CUDA dependencies in the C++ library. No sampling or decode implemented in this milestone.

## Reproducible validation

- Release CMake/CTest: `inference.cpu_transformer` tests analytic tied logits, full-context/prefix causality, sliding window, prefill vs full, determinism and invalid inputs; assertions remain active in Release.
- `python -X utf8 scripts/verify_cpu_transformer.py`: checks the F03-pinned manifest, three weights and six reference files by raw SHA-256, then verifies 15 official last-logit vectors and 14 incremental-prefill reference vectors, 29,696 FP32 values at atol=1e-3 and rtol=1e-4. Argmax must match all 29, including the first official greedy token in 15 cases. It checks full-forward shape, last-row equivalence, prefix invariance, repeat determinism and five invalid CLI inputs per model. The report defaults to `docs/evidence/F04_T03_forward_windows.json`; use `--out` for a repeat, `--build-dir` and `--artifacts` for alternate directories. No Torch needed.
- Optional `python scripts/check_cpu_forward_full.py --out /tmp/full_logits.json`: independently uses torch.nn.functional and the frozen `model.pt` to compare all output rows for one official max-context prompt per model, not just last logits. The default executable is Linux; Windows can specify `--exe build/data_cpu_transformer_cli.exe`. Requires PyTorch; not required for the Windows milestone. This is a separate diagnostic from the 29 official vectors.
- Linux GCC 14.2.0 Release: 7/7 CTest (teacher emulation header unavailable locally), 41/41 Python unit regressions, strict warnings on new translation units and synthetic UBSan PASS. Official vectors 29/29 (29,696 values), max abs 1.05373291e-5; independent full matrices 327,680 values, max abs 1.43177002e-5. See both Linux JSON reports. Exact errors are platform-dependent.

## CLI

`build/data_cpu_transformer_cli WEIGHTS forward|prefill TOKEN [TOKEN ...]` emits JSON with `shape` and row-major `values`. On Windows use `.exe`. Diagnostic I/O is not a benchmark. Example: `build/data_cpu_transformer_cli.exe artifacts/inference/f03_base_v1/trained/weights.bin prefill 445 475 98 867 275 328 102 962`.

## Limitations and next step

Single sequence; no persistent KV/conv history, incremental decode, generation, batching, parallelism or performance claims. F04-T04 will add per-request state, K/V and normalized convolution history, compare the remaining 35 incremental decode references, and validate greedy sequences. Historical verifiers F04-T01/T02 pin their original CMake snapshot: run them at their corresponding revision, or rerun their operational tests with new report paths. Do not overwrite historical evidence. Windows validation and PR #15 pending.
