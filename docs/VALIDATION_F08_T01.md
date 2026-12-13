# F08-T01 — Sampling validation

Base main `c1e9bc5` (PR #27); implementation unchanged during validation.

| Check | Linux local | Windows (terminal supplied) |
|---|---:|---:|
| CPU CTest | 11/11 (course header absent) | 12/12, 8.51 s |
| Python unittest | 94/94 | 94/94, 6.010 s |
| Frozen logit vectors | 64 | 64 |
| Sampling configurations | 448 | 448 |
| Probabilities compared by runner | 234429 | 234429 |
| Selected IDs | 7168 | 7168 |
| Invalid CLI cases | 11 | 11 |
| Reported maximum probability absolute error | 6.994405055138486e-15 | 0 |

Windows manual probe: candidates [[0,0.5],[1,0.5]], samples [1,1,0,0,0,1,0,0] for temperature 1, k 2, p 0.9, seed 1337, 8 draws. Linux strict warnings and UBSan were already validated in implementation.

## Evidence scope

Original Windows terminal archived in `docs/evidence/F08_T01_windows_terminal.txt`. The Windows JSON was created locally but not supplied in chat. Do not replace or synthesize it. `scripts/verify_f08_t01_evidence.py` independently reconstructs the expected candidate counts and sampled IDs from the frozen inputs, verifies the seven source and ten artifact hashes, and checks reported errors and totals. Local `--linux-only` audit passed. Strict default additionally requires the actual Windows JSON, its rows and the hash of the Windows probe executable; run it on Windows before commit. Raw probabilities are not in the report, so the error magnitudes are runner-reported; the original verifier can be rerun with a new output path to recompute them. No GPU execution needed for this host-only module. Frozen logits, not end-to-end generation. No changes to sampling or inference implementation, tolerances, weights or historical evidence.

Next: F08-T02 BPE plus autoregressive text generation with four engines; F08-T03 cached vs recomputation comparison.
