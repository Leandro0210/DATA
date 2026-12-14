# F08-T03 — KV cache experiment validation

F08-T03 Colab PASS: T4 SM75, NVCC 13.0.88, 15/15 commands, 22/22 CTest (4.14 s), 103/103 Python (1.773 s). Formal 400+80 runs, smoke 32+16, greedy replay 8+8; 544 rows total, 8929280 runner-checked logits and 1146880 captured FP32 independently re-audited against frozen controls. 204 source hashes, 11 artifact hashes per mode; 234/242 bundle members available locally (214 raw, 20 newline-equivalent), eight absent (real BPE and seven original course files). Formal max abs vs sequential 1.14440918e-5, paired cache/recompute max 6.67572021e-6; greedy replay max abs 1.23977661e-5, 50 frozen argmax per variant, 400 captured argmax across eight variants. Windows terminal PASS 13/13 CTest (3.70 s), 103/103 Python (4.899 s), smoke 16+8, greedy 4+4, 532480 runner-checked logits, reported max abs 0. Windows archive generated in Downloads but not supplied to assistant; strict auditor requires copied original and checks executable on Windows. Linux CPU evidence separately audited. Cache reduces median decode in all 20 formal pairs, peak seq 166.9188x, MT2 100.9926x, CUDA naive 5.6304x, CUDA opt 5.2721x. Opt N192 total 70.0660 -> 16.2007 ms (4.3249x); 207 vs 3192 processed positions. Opt cached fastest formal total in all five lengths. Timing host-ready FP32, forced IDs, 16 predictions (prefill + 15 decode steps), workspace/state prepared outside timer, stateless temporary allocations included. Greedy replay is forced reference continuation, not fresh sampling. No isolated causal KV-only or end-to-end speedup claim, no new kernels/sanitizers. PR #30 pending strict Windows audit and merge; F09 concurrent server next. See docs/VALIDATION_F08_T03.md.

## Formal results

All times in ms, decode per consumed token. Statistics are from ten measured repetitions; warmups excluded. Total is independently summarized per execution, not a sum of medians.

| N | Backend | Prefill median | Decode median | Total median | Total p05 | Total p95 | Decode speedup vs recompute |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | CPU-seq/cache | 48.332807 | 6.854450 | 150.375128 | 146.772558 | 156.679514 | 14.0920x |
| 8 | CPU-seq/recompute | 47.725971 | 96.593001 | 1498.566347 | 1464.140294 | 1547.727489 | — |
| 8 | CPU-MT2/cache | 43.064549 | 7.640272 | 157.575537 | 151.818286 | 183.880019 | 10.0298x |
| 8 | CPU-MT2/recompute | 44.298113 | 76.630571 | 1189.538242 | 1136.351142 | 1686.799395 | — |
| 8 | CUDA-naive/cache | 9.179038 | 7.520796 | 121.986937 | 73.210465 | 128.201515 | 1.1346x |
| 8 | CUDA-naive/recompute | 9.051557 | 8.532989 | 136.434247 | 102.001647 | 175.099134 | — |
| 8 | CUDA-opt/cache | 1.080059 | 0.485265 | 8.359039 | 6.695702 | 11.832055 | 2.3839x |
| 8 | CUDA-opt/recompute | 1.087953 | 1.156823 | 18.440303 | 14.421585 | 27.613937 | — |
| 32 | CPU-seq/cache | 189.508548 | 6.753395 | 290.176852 | 286.657787 | 309.296376 | 35.6391x |
| 32 | CPU-seq/recompute | 190.655804 | 240.684997 | 3802.351073 | 3726.039426 | 4023.669818 | — |
| 32 | CPU-MT2/cache | 132.459850 | 7.698042 | 249.721550 | 239.871575 | 319.531741 | 21.1710x |
| 32 | CPU-MT2/recompute | 137.521505 | 162.975595 | 2579.319194 | 2540.555412 | 3595.309792 | — |
| 32 | CUDA-naive/cache | 19.145457 | 7.752293 | 135.428270 | 130.816986 | 143.761949 | 1.8705x |
| 32 | CUDA-naive/recompute | 18.995849 | 14.500778 | 232.496709 | 206.748375 | 282.935733 | — |
| 32 | CUDA-opt/cache | 1.010388 | 0.449928 | 7.761019 | 7.413054 | 11.299556 | 2.5678x |
| 32 | CUDA-opt/recompute | 1.022790 | 1.155335 | 18.352412 | 17.024886 | 23.842355 | — |
| 64 | CPU-seq/cache | 380.201291 | 7.142715 | 485.473478 | 475.976811 | 518.246658 | 60.5533x |
| 64 | CPU-seq/recompute | 383.457038 | 432.514652 | 6870.450262 | 6721.168205 | 7100.258374 | — |
| 64 | CPU-MT2/cache | 245.862172 | 7.880890 | 364.767082 | 345.601757 | 565.293962 | 42.1438x |
| 64 | CPU-MT2/recompute | 246.442104 | 332.130349 | 5387.684995 | 4368.322336 | 5664.333390 | — |
| 64 | CUDA-naive/cache | 35.559597 | 7.870909 | 153.622955 | 146.956224 | 154.444968 | 2.3195x |
| 64 | CUDA-naive/recompute | 32.439914 | 18.256925 | 306.068330 | 284.745076 | 351.968754 | — |
| 64 | CUDA-opt/cache | 1.292855 | 0.500613 | 8.799625 | 8.762249 | 11.638893 | 2.7682x |
| 64 | CUDA-opt/recompute | 1.315030 | 1.385795 | 22.093730 | 22.015967 | 28.100094 | — |
| 128 | CPU-seq/cache | 764.681376 | 7.029778 | 870.964312 | 859.678689 | 938.394567 | 118.7598x |
| 128 | CPU-seq/recompute | 761.291839 | 834.855323 | 13282.950200 | 13113.118460 | 13403.109906 | — |
| 128 | CPU-MT2/cache | 474.560597 | 8.022857 | 595.028879 | 572.962471 | 747.528610 | 71.0601x |
| 128 | CPU-MT2/recompute | 472.171269 | 570.104933 | 9079.137721 | 7988.677049 | 9372.877383 | — |
| 128 | CUDA-naive/cache | 65.498745 | 7.428086 | 176.871424 | 170.440125 | 191.226703 | 3.8723x |
| 128 | CUDA-naive/recompute | 48.680598 | 28.763844 | 480.790071 | 458.179184 | 531.304673 | — |
| 128 | CUDA-opt/cache | 2.380917 | 0.678885 | 12.565787 | 12.489864 | 15.350326 | 3.9844x |
| 128 | CUDA-opt/recompute | 2.400093 | 2.704949 | 42.964332 | 42.338193 | 52.525434 | — |
| 192 | CPU-seq/cache | 1165.030256 | 7.367313 | 1276.897617 | 1247.321905 | 1378.632055 | 166.9188x |
| 192 | CPU-seq/recompute | 1173.558605 | 1229.742962 | 19641.988528 | 19286.399123 | 19889.056691 | — |
| 192 | CPU-MT2/cache | 700.695744 | 8.123656 | 823.595045 | 810.177275 | 1146.068527 | 100.9926x |
| 192 | CPU-MT2/recompute | 710.897445 | 820.428789 | 13064.099143 | 12949.801514 | 13226.027991 | — |
| 192 | CUDA-naive/cache | 98.495514 | 7.125303 | 205.242000 | 195.380335 | 222.952421 | 5.6304x |
| 192 | CUDA-naive/recompute | 69.165176 | 40.117979 | 669.647566 | 643.613765 | 744.449504 | — |
| 192 | CUDA-opt/cache | 3.637366 | 0.837847 | 16.200681 | 16.156971 | 25.000132 | 5.2721x |
| 192 | CUDA-opt/recompute | 3.845130 | 4.417182 | 70.066003 | 68.972700 | 86.939921 | — |

## Audit and reproducibility

Copy `DATA_F08_T03_WindowsEvidence.zip` from Downloads into `docs/evidence/F08_T03_WindowsEvidence.zip`. Run `python -X utf8 scripts/verify_f08_t03_evidence.py` in the repo on Windows before committing. Requires the original Windows executable in build, all original bundle files and both evidence archives. `--allow-missing-local` is a partial audit only. No need to rerun Colab. Raw capture contains first-round logits per variant and length; remaining rounds are verified by runner and repeated digests, not all separately archived. GPU executable hash recorded but binary absent. Windows raw evidence not independently received in assistant environment.
