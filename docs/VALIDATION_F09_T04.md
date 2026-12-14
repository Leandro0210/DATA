# F09-T04 — Formal benchmark validation

Original Colab archive and Windows terminal retained. Full raw Colab report is inside the ZIP. Run `python -X utf8 scripts/verify_f09_t04_evidence.py` before commit.

## F09-T04 validation

Windows real BPE smoke PASS: 15/15 CTest (10.04 s), 116/116 Python (7.450 s), 756 requests and 5544 matching IDs including warmup. Colab T4 SM75 Release PASS on first attempt: 281-member bundle, 11/11 commands, 24/24 CTest (4.08 s), 116/116 Python (1.639 s); 9 configurations, 108 waves (90 measured), 4536 successful requests / 33264 matching IDs, 3780 measured requests / 27720 measured tokens, 22 independent sampling decisions. For 16 clients, FIFO/static/continuous median throughput 1879.409/2485.214/2855.736 tokens/s; p95 client latency 70.084/54.132/50.315 ms. Continuous vs static: 1.149x throughput, occupancy 98.19% vs 63.73%, 923 dynamic refills. Isolated relaxed atomic counter speedups 3.129x/9.088x/12.442x for 1/4/16 clients; 10500000 measured increments per mode. Internal ITL p95 increases relative to FIFO; no network/streaming or full VRAM measurement. Local closure recalculated raw responses, statistics and sampling, verified 273/281 bundle members (247 raw, 26 newline-equivalent); eight original BPE/course files unavailable. Windows original JSON/binaries remain on user machine; strict audit required before PR #34. No scheduler/kernel changes and no new GPU sanitizer tests. Next F10 after merge. See docs/VALIDATION_F09_T04.md.

## Formal T4 results (warmups excluded)

| Clients | Policy | Tokens/s | Requests/s | Latency p50/p95/p99 ms | TTFT p95 ms | ITL p95 ms | Queue p95 ms | Mean batch | Occupancy | Decode rounds | Refills |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | fifo | 1747.380 | 238.279 | 3.484 / 6.228 / 6.985 | 1.285 | 0.523 | 0.011 | 1.000 | 100.00% | 380 | 0 |
| 1 | static | 2040.763 | 278.286 | 2.969 / 5.151 / 5.324 | 1.123 | 0.458 | 0.022 | 1.000 | 25.00% | 380 | 0 |
| 1 | continuous | 2067.022 | 281.867 | 2.942 / 5.375 / 5.997 | 1.098 | 0.449 | 0.027 | 1.000 | 25.00% | 380 | 0 |
| 4 | fifo | 2061.770 | 281.150 | 13.598 / 17.717 / 18.191 | 14.090 | 0.454 | 13.110 | 1.000 | 100.00% | 1520 | 0 |
| 4 | static | 2377.820 | 324.248 | 9.618 / 19.765 / 20.545 | 10.322 | 2.735 | 8.602 | 2.262 | 56.55% | 672 | 0 |
| 4 | continuous | 2851.318 | 388.816 | 8.084 / 17.720 / 20.455 | 3.329 | 2.835 | 1.377 | 3.762 | 94.06% | 404 | 216 |
| 16 | fifo | 1879.409 | 256.283 | 61.144 / 70.084 / 75.828 | 66.650 | 0.507 | 65.631 | 1.000 | 100.00% | 6080 | 0 |
| 16 | static | 2485.214 | 338.893 | 44.989 / 54.132 / 55.745 | 44.135 | 2.865 | 42.178 | 2.549 | 63.73% | 2385 | 0 |
| 16 | continuous | 2855.736 | 389.418 | 38.608 / 50.315 / 53.549 | 35.616 | 2.890 | 34.520 | 3.928 | 98.19% | 1548 | 923 |

## Counter microbenchmark (host CPU in Colab)

| Clients | Mutex ns/update | Atomic ns/update | Speedup | Measured increments/mode |
|---:|---:|---:|---:|---:|
| 1 | 21.014 | 6.715 | 3.129 | 500000 |
| 4 | 63.688 | 7.008 | 9.088 | 2000000 |
| 16 | 91.571 | 7.360 | 12.442 | 8000000 |

## Interpretation and limitations

Throughput is median wave throughput; latency percentiles pool measured requests; ITL percentiles pool token intervals. Continuous improves aggregate capacity and p95 latency at 16 clients, but ITL is higher than FIFO. One-client policies have the same active batch size; differences cannot be attributed to multi-row batching. Configuration order rotated by client count but not randomized per repetition. No confidence intervals or independent hardware replications; results are for this short, closed-loop workload and one T4 session. One-slot FIFO uses same batched backend, not the older FIFO engine. Four-slot cache payload 12656640 bytes vs one-slot 3164160 bytes; not peak VRAM. Counter timings are host CPU aggregate per update, not inference speedups. Windows smoke has one measured wave and CPU batch adapter executes sequentially. Local audit checks sampling, reference IDs/bytes and all raw timings, but cannot independently decode real BPE without original file; strict audit on Windows must use it. No new sanitizers on GPU; F09-T03 evidence is retained.
