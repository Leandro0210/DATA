# F04-T02 — Validation (2026-12-12)

Windows MinGW Release: 7/7 CTest (6.11 s), 41/41 Python unit tests (3.943 s). Linux diagnostic: 6/6 CTest, 41/41 Python, synthetic UBSan PASS. Both compare six cases, 96 propagated stages and 100928 scalar values to the same frozen PyTorch FP32 fixture.

| Model | N | Linux max abs | Windows max abs |
|---|---:|---:|---:|
| trained | 1 | 4.772807618e-06 | 5.248671875e-06 |
| trained | 8 | 6.677528076e-06 | 7.628330078e-06 |
| tiny_random | 1 | 4.765661621e-07 | 4.765661621e-07 |
| tiny_random | 10 | 7.192266844e-07 | 7.192266844e-07 |
| tiny_window8 | 1 | 4.765661621e-07 | 4.765661621e-07 |
| tiny_window8 | 10 | 7.192266844e-07 | 7.192266844e-07 |

Tolerance: `abs(actual-ref) <= 0.001 + 0.0001*abs(ref)`. Maximum tolerance fraction: Linux 0.00439005862; Windows 0.00474914251 (0.475% of allowed combined error). Eleven source hashes, fixture, input manifest and three weight hashes agree. Windows report preserved separately; validation JSON contains its parsed terminal copy. Original Windows executable hash must be checked locally before rebuilding. Report aggregates, shapes/counts, finite metrics and tolerance bounds audited; Windows raw probe outputs were not supplied and individual error values cannot be independently recomputed from this report alone.

Scope: first Transformer block plus diagnostic final normalization and tied projection, not a complete forward. Correctness only, not a performance benchmark. No GPU, thread scaling or KV cache conclusions. F04-T03 next: full forward and prefill with frozen references.
