# F04-T01 — Validation (2026-12-12)

Base: PR #12 merge `508ebbb`. Windows MinGW Release, CPU-only, course reference required: build PASS, CTest 6/6 (2.65 s), Python unit regressions 41/41 (5.692 s). Loader CTest 1.28 s (unit test suite, not a load benchmark). Linux diagnostic: 5/5 CTest, 41/41 Python, synthetic UBSan PASS; course compatibility test omitted locally.

| Model | Parameters | Tensors | TLLM bytes | Roundtrip SHA-256 |
|---|---:|---:|---:|---|
| trained | 5077504 | 100 | 20310052 | `01bf50b1e6af6ef517625fe23d6f5b98406fa9db920557b16b8f3d4984b40b3a` |
| tiny_random | 59712 | 36 | 238884 | `5956f4daa6134435cb09ec264b45774dcaaa8f6fe008f5bdc6e5cbd518698e02` |
| tiny_window8 | 59712 | 36 | 238884 | `24c49143628272645f366bc77fdb444c89050d51af5ea1a600946a23f97cc61a` |

All 172 tensors (5,196,928 values) verified; Linux and Windows model/config/source reports agree exactly. Eight source SHA-256 values checked against distributed F00/F04 packages. F03 artifact ZIP inspected independently: manifest, three weight files and all per-tensor payload digests agree. Windows executable hash is reported, not independently acquired; verify it locally with `python -X utf8 scripts/verify_f04_t01_evidence.py`. This script compares the original Windows report semantically rather than assuming terminal text is identical to disk bytes. It checks the frozen artifact hashes and the existing executable on Windows. It does not run the loader again. Keep the original Windows JSON; this validation archive does not overwrite it.

No weights, code or build configuration modified by validation. No performance benchmark, GPU execution or numerical forward/decode results in this task. Next: F04-T02 sequential FP32 math, then forward/prefill and cached decode. PR #13 pending.
