# F06-T02 — Validation (2026-12-12)

Base main `0b805a0`, branch `feature/cuda-causal-attention`.

F06-T02 PASS real T4 SM75: NVCC 13.0.88, driver 580.82.07, GCC 13.3.0, Python 3.13.18, Compute Sanitizer 2025.3.1.0. Colab 16/16 CTest (2.81 s), 54/54 Python (1.130 s); Windows CPU-only 11/11 CTest (3.06 s), 54/54 Python (6.188 s). 15/15 runner commands exit 0; six model cases, 96 GPU stages, 100928 values per reference, 3008 attention values, exact repeated diagnostic, three weight round-trips and five invalid CLI inputs. All 201856 scalar comparisons independently recomputed from captured GPU and CPU activations and frozen PyTorch fixture; metrics exactly match report. Max absolute error PyTorch 6.195737304537374e-6, CPU 4.299999999624049e-6; max tolerance fraction 0.0038680776809898866 and 0.002852622498406. Attention-only max abs PyTorch 5.914389038519374e-7, CPU 8.900000003642106e-8. Synthetic memcheck/racecheck/initcheck and trained N=8 memcheck zero reported errors; 55296 captured values in trained memcheck exactly match normal GPU diagnostic. 20 source hashes and 137/144 bundle members independently matched (127 raw, 10 newline-equivalent); seven course files absent locally, strict user-side audit required. Original evidence ZIP retained including all raw activations; Colab executables not received, hashes recorded only. First block plus diagnostic head, not complete GPU inference; no speedup claim.

## Evidence and reproduction

- `docs/evidence/F06_T02_ColabEvidence.zip`: unmodified uploaded evidence; includes full GPU/CPU raw activations, original report, build, test and sanitizer logs, runner status and bundle manifest.
- `docs/evidence/F06_T02_cuda_attention_colab.json`: original report copy.
- `docs/evidence/F06_T02_validation.json`: evidence member and bundle hashes, source pins, numerical maxima and Windows terminal digest/summary.
- `python -X utf8 scripts/verify_f06_t02_evidence.py`: strict offline audit, no CUDA required. Only in local reconstruction with absent teacher files was `--allow-missing-course` used; never use that option as merge gate.
- No algorithm, original tolerance, weight or reference was changed. All six real cases are first-block diagnostics. Compute Sanitizer covers executed workloads, not all possible workloads. GPU binary hashes cannot be independently confirmed without executables. No timing comparison was attempted.
