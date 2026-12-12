# F05-T01 — Validation (2026-12-12)

Base main: `176c23c` (PR #16). Branch `feature/cpu-parallel-operations`.

| Metric | Windows (reported) | Linux (audited) |
|---|---:|---:|
| CTest | 10/10 | 9/9 |
| Python | 41/41 | 41/41 |
| Cases / stages | 30 / 480 | 30 / 480 |
| Values per comparison | 504640 | 504640 |
| Max abs vs PyTorch | 7.628330077835699e-6 | 6.6775280762598754e-6 |
| Max abs vs CPU seq | 0 | 0 |
| Synthetic TSAN / UBSan | not run | PASS / PASS |

18 source hashes, fixture, artifact manifest and all three weights match. Windows terminal summary and 30 printed maxima are preserved in `docs/evidence/F05_T01_validation.json`; the original full Windows report was not transmitted and must be checked locally. The auditor validates all 480 stage records, case identities, reference sizes, finite metrics, exact sequential equality, repeat flags, maxima and executable hashes. It does not reconstruct missing Windows evidence or independently recompute errors from raw Windows activations. Linux evidence audit and original Linux executable checks ran successfully. Run `python -X utf8 scripts/verify_f05_t01_evidence.py` on Windows before recompilation and commit. `--linux-only` is explicitly limited to the Linux evidence. Preserve the original reports.

Scope: first Transformer block plus diagnostic projection only. No formal performance benchmark or full-model concurrency claim. PR #17 pending local audit and merge. Next: F05-T02 multithreaded Transformer and cache.
