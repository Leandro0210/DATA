# F10-T02 scaling benchmark validation

## Evidence and method
- Windows MinGW Release: 15/15 CTest (3.27 s), 126/126 Python (5.977 s); 20 measured +10 warmup, 61,440 captured/comparison logits, max abs 0, bundle generated with 298 members. The original Windows JSON, binary FP32 capture and executable must remain in place and pass the strict auditor.
- Colab Tesla T4 SM75, 15360 MiB, driver 580.82.07, NVCC 13.0.88, GCC 13.3.0, Torch 2.14.1+cu130, two logical/affinity CPU cores, CPU quota max 100000. 11/11 commands, 24/24 CTest (4.50 s), 126/126 Python (1.215 s). 13 scenarios, 34 groups, 340 measured +68 warmup, 1,314,816 captured/comparison logits. All argmax match, max abs 6.496906280517578e-6. Four generated model weight hashes independently regenerated. Original and generated CUDA source compared: only cache guard and factory name changed. No new kernel math or sanitizer runs.
- Local Linux smoke 32+16 rounds / 108544 logits max abs 1.1920929e-7; no-Torch smoke 20+10 / 61440 logits max abs 0; 14 CTest, 126 Python. Local closure checks 290/298 members (260 exact and 30 newline-equivalent), eight BPE/course files unavailable. Strict Windows audit required before merge.

## Formal results (median host-ready ms per step)

| Scenario | CUDA Batch | Torch GPU |
|---|---:|---:|
| D512 full decode B1 | 2.0389 | 4.0283 |
| D512 full decode B4 | 3.2498 | 6.1055 |
| D768 full decode B1 | 7.5651 | 11.1148 |
| D1024 full prefill N512 | 315.8774 | 56.7135 |
| D1024 full prefill N2048 | 2621.8758 | 364.3934 |
| D1024 full decode B1 | 13.8357 | 10.5155 |
| D1024 full decode B16 | 50.0366 | 34.4794 |
| D1024 window128 prefill N2048 | 1437.8607 | 409.7506 |
| D1024 window128 decode B1 | 4.3509 | 7.8078 |
| D1024 window128 decode B16 | 12.8056 | 8.4586 |

CUDA batch wins D512 and D768 decode B1, Torch wins D1024 full decode B1/B16 and long prefill. Window128 improves DATA D1024 B16 decode latency by 3.91x; Torch still faster in B16. Cache remains fully allocated even with sliding window. A full factorial design is not used; dimensions, depth, head count and context change together. The largest model has 154388480 parameters; cache guard expanded only for benchmark. Decode observations are successive, not independent repeated requests; initial prefill is excluded from decode. The results are for random weights and Torch eager math SDPA; no sampling, tokenization, full VRAM measurements, quality claims or new GPU sanitizer evidence. Official scoreboard and compiled retry remain pending.

Run `python -X utf8 scripts/verify_f10_t02_evidence.py` on Windows with original captures and executable. Do not commit if strict audit fails.
