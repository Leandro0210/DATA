# F06-T01 — validation (2026-12-12)

Base `5fc68591d872f8ba6d7b426ef10592d086a9320f`; branch `feature/cuda-basic-operations`. PASS real T4 (SM 7.5, 15360 MiB), CUDA Toolkit 13.0, NVCC 13.0.88, driver 580.82.07, GCC 13.3.0, CMake 3.31.10, Python 3.13.18, Compute Sanitizer 2025.3.1.0. Release, `USE_CUDA=ON`, course reference required. All 15 commands exited 0. Windows CPU-only regression 11/11 CTest (2.62 s), 51/51 Python (5.656 s); Colab 15/15 CTest (2.63 s), 51/51 Python (0.905 s).

| Model | Prompt tokens | GPU stages | Max abs PyTorch | Max abs CPU |
|---|---:|---:|---:|---:|
| trained | 1 | 15 | 4.76907227e-06 | 3.82e-06 |
| trained | 8 | 15 | 7.15561401e-06 | 3.82e-06 |
| tiny_random | 1 | 15 | 4.76566162e-07 | 0 |
| tiny_random | 10 | 15 | 7.19226684e-07 | 6.00000001e-08 |
| tiny_window8 | 1 | 15 | 4.76566162e-07 | 0 |
| tiny_window8 | 10 | 15 | 7.19226684e-07 | 6.00000001e-08 |

90 stages, 97920 values per comparison, six exact repeats, three weight round-trip checks and five controlled invalid CLI inputs. Tolerance atol=1e-3, rtol=1e-4. Max tolerance fraction PyTorch 0.00446089374993, CPU 0.00213103716898. The 15 GPU stages include operations after the temporary CPU attention bridge; attention itself is excluded. Softmax has synthetic tests, not a claim of GPU attention. No full-model GPU inference or benchmark yet.

Synthetic memcheck, initcheck: zero errors; racecheck: zero hazards/errors/warnings. Trained N=8 memcheck: zero errors. All 53248 scalar GPU outputs from its captured JSON independently compared against the frozen PyTorch fixture; every per-stage metric exactly matches Colab report. Other GPU values and CPU comparator outputs were not captured, so their individual errors cannot be independently recomputed from the evidence. Report shapes/counts, metrics, hashes and tolerance bounds audited.

Original evidence ZIP stored byte-for-byte at `docs/evidence/F06_T01_ColabEvidence.zip` (17 members), with original numerical report copied beside it. 127/134 bundled files independently matched in reconstructed checkout: 118 raw hashes and 9 verified LF/CRLF equivalents. Seven original course files not present in this reconstruction; terminal and runner report verified them. Strict verifier on the original checkout checks all 134, including exact Git blob/SHA-256 for the seven course files. Colab executable hashes recorded but binaries not supplied, so not independently rehashed. Windows regression has no GPU claim.

Run `python -X utf8 scripts/verify_f06_t01_evidence.py` before commit; no recompilation or GPU required. Historical source hash checks apply to this milestone snapshot. Local reconstruction only: `--allow-missing-course` passed; never use that flag for merge gate.
