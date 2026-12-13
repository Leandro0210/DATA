# F07-T01 — validation

F07-T01 real T4 SM75 PASS, NVCC 13.0.88. Colab 18/18 CTest (3.35 s), 70/70 Python (0.974 s), 20/20 commands; Windows 11/11 CTest (2.72 s), 70/70 Python (5.406 s). 96 stages, 100928 values per PyTorch/CPU/naive reference, 302784 scalar comparisons recomputed, max abs respectively 6.1957373e-06, 5.25e-06, 6.67e-06. Synthetic 19 shapes, six invalid cases, four sanitizers and trained memcheck zero reported errors; 55296 captured trained values match normal diagnostic. 75 configurations, 750 measured + 150 warmup, 42292224 runner-checked values; independently audit 900 raw rows, 3524352 representative FP32 values, repeated FNV64 digests and all statistics. Max benchmark error 1.9073486328125e-06. 63 benchmark source hashes, 25 diagnostic source hashes; 175/182 bundle members locally matched (162 raw, 13 newline-equivalent), seven course files absent locally. Executable hashes recorded, binaries not received. Keep tile16 and warp128 as general defaults; alternatives measured per shape. Peak GEMM vocab N192 tile32 14.300x; peak GEMV FC2 warp256 15.674x vs naive. Wrapper timings include output allocation and device synchronization, not kernel-only or full Transformer speedups. No algorithm or tolerance changes in validation. PR #24 pending strict user audit.

## All 75 configurations (median and empirical percentiles in ms)

| Operation | N | Algorithm | p05 | Median | p95 | Speedup vs naive | Max abs |
|---|---:|---|---:|---:|---:|---:|---:|
| qkv | 1 | naive | 0.057121 | 0.057720 | 0.071918 | 1.000 | 0 |
| qkv | 1 | warp128 | 0.010461 | 0.011232 | 0.012773 | 5.139 | 5.06639e-07 |
| qkv | 1 | warp256 | 0.010329 | 0.010903 | 0.012469 | 5.294 | 5.06639e-07 |
| qkv | 8 | naive | 0.096005 | 0.096643 | 0.098585 | 1.000 | 0 |
| qkv | 8 | tile8 | 0.019526 | 0.020155 | 0.021075 | 4.795 | 0 |
| qkv | 8 | tile16 | 0.021199 | 0.021653 | 0.025271 | 4.463 | 0 |
| qkv | 8 | tile32 | 0.029636 | 0.029963 | 0.032146 | 3.225 | 0 |
| qkv | 64 | naive | 0.444476 | 0.445885 | 0.456455 | 1.000 | 0 |
| qkv | 64 | tile8 | 0.058423 | 0.059434 | 0.064290 | 7.502 | 0 |
| qkv | 64 | tile16 | 0.041831 | 0.042963 | 0.044117 | 10.378 | 0 |
| qkv | 64 | tile32 | 0.051321 | 0.052864 | 0.059770 | 8.435 | 0 |
| qkv | 192 | naive | 1.280324 | 1.301670 | 1.304009 | 1.000 | 0 |
| qkv | 192 | tile8 | 0.141586 | 0.143309 | 0.151805 | 9.083 | 0 |
| qkv | 192 | tile16 | 0.097459 | 0.100321 | 0.101273 | 12.975 | 0 |
| qkv | 192 | tile32 | 0.097085 | 0.098330 | 0.104711 | 13.238 | 0 |
| projection | 1 | naive | 0.055805 | 0.056399 | 0.061610 | 1.000 | 0 |
| projection | 1 | warp128 | 0.010056 | 0.010596 | 0.028908 | 5.323 | 2.38419e-07 |
| projection | 1 | warp256 | 0.009843 | 0.010856 | 0.012667 | 5.195 | 2.38419e-07 |
| projection | 8 | naive | 0.056216 | 0.056634 | 0.066417 | 1.000 | 0 |
| projection | 8 | tile8 | 0.018539 | 0.018710 | 0.029541 | 3.027 | 0 |
| projection | 8 | tile16 | 0.017116 | 0.017257 | 0.019353 | 3.282 | 0 |
| projection | 8 | tile32 | 0.026606 | 0.026807 | 0.029324 | 2.113 | 0 |
| projection | 64 | naive | 0.180627 | 0.181665 | 0.183250 | 1.000 | 0 |
| projection | 64 | tile8 | 0.025685 | 0.026555 | 0.028523 | 6.841 | 0 |
| projection | 64 | tile16 | 0.022697 | 0.023519 | 0.027589 | 7.724 | 0 |
| projection | 64 | tile32 | 0.027324 | 0.027640 | 0.031309 | 6.572 | 0 |
| projection | 192 | naive | 0.440199 | 0.444508 | 0.449536 | 1.000 | 0 |
| projection | 192 | tile8 | 0.058140 | 0.059466 | 0.080111 | 7.475 | 0 |
| projection | 192 | tile16 | 0.042316 | 0.045751 | 0.047528 | 9.716 | 0 |
| projection | 192 | tile32 | 0.050696 | 0.053292 | 0.073884 | 8.341 | 0 |
| fc1 | 1 | naive | 0.056480 | 0.056930 | 0.057881 | 1.000 | 0 |
| fc1 | 1 | warp128 | 0.010494 | 0.010849 | 0.011169 | 5.248 | 5.96046e-07 |
| fc1 | 1 | warp256 | 0.010674 | 0.011357 | 0.021469 | 5.013 | 5.96046e-07 |
| fc1 | 8 | naive | 0.095897 | 0.096984 | 0.100167 | 1.000 | 0 |
| fc1 | 8 | tile8 | 0.019947 | 0.020333 | 0.021689 | 4.770 | 0 |
| fc1 | 8 | tile16 | 0.022360 | 0.022689 | 0.028380 | 4.275 | 0 |
| fc1 | 8 | tile32 | 0.029541 | 0.029988 | 0.039341 | 3.234 | 0 |
| fc1 | 64 | naive | 0.597897 | 0.614242 | 0.619355 | 1.000 | 0 |
| fc1 | 64 | tile8 | 0.071129 | 0.074236 | 0.076010 | 8.274 | 0 |
| fc1 | 64 | tile16 | 0.053111 | 0.054652 | 0.065894 | 11.239 | 0 |
| fc1 | 64 | tile32 | 0.054786 | 0.056802 | 0.059957 | 10.814 | 0 |
| fc1 | 192 | naive | 1.690530 | 1.692180 | 1.728411 | 1.000 | 0 |
| fc1 | 192 | tile8 | 0.182942 | 0.184818 | 0.188569 | 9.156 | 0 |
| fc1 | 192 | tile16 | 0.124287 | 0.126766 | 0.127523 | 13.349 | 0 |
| fc1 | 192 | tile32 | 0.118022 | 0.118601 | 0.120727 | 14.268 | 0 |
| fc2 | 1 | naive | 0.196605 | 0.198461 | 0.200671 | 1.000 | 0 |
| fc2 | 1 | warp128 | 0.012280 | 0.012834 | 0.024868 | 15.464 | 1.90735e-06 |
| fc2 | 1 | warp256 | 0.011644 | 0.012662 | 0.014656 | 15.674 | 1.90735e-06 |
| fc2 | 8 | naive | 0.198501 | 0.199045 | 0.200150 | 1.000 | 0 |
| fc2 | 8 | tile8 | 0.046109 | 0.046449 | 0.047020 | 4.285 | 0 |
| fc2 | 8 | tile16 | 0.040436 | 0.040729 | 0.041747 | 4.887 | 0 |
| fc2 | 8 | tile32 | 0.077491 | 0.078042 | 0.090692 | 2.550 | 0 |
| fc2 | 64 | naive | 0.693327 | 0.694673 | 0.709904 | 1.000 | 0 |
| fc2 | 64 | tile8 | 0.073817 | 0.074902 | 0.078448 | 9.274 | 0 |
| fc2 | 64 | tile16 | 0.062131 | 0.063488 | 0.074720 | 10.942 | 0 |
| fc2 | 64 | tile32 | 0.080101 | 0.080899 | 0.082585 | 8.587 | 0 |
| fc2 | 192 | naive | 1.724942 | 1.727004 | 1.734689 | 1.000 | 0 |
| fc2 | 192 | tile8 | 0.189176 | 0.190454 | 0.193086 | 9.068 | 0 |
| fc2 | 192 | tile16 | 0.128374 | 0.129761 | 0.133661 | 13.309 | 0 |
| fc2 | 192 | tile32 | 0.162115 | 0.163254 | 0.181371 | 10.579 | 0 |
| vocab | 1 | naive | 0.055863 | 0.056161 | 0.057075 | 1.000 | 0 |
| vocab | 1 | warp128 | 0.010713 | 0.010938 | 0.013495 | 5.134 | 1.19209e-06 |
| vocab | 1 | warp256 | 0.010921 | 0.011309 | 0.011988 | 4.966 | 1.19209e-06 |
| vocab | 8 | naive | 0.096160 | 0.097019 | 0.098665 | 1.000 | 0 |
| vocab | 8 | tile8 | 0.020301 | 0.021024 | 0.023921 | 4.615 | 0 |
| vocab | 8 | tile16 | 0.021890 | 0.022682 | 0.023657 | 4.277 | 0 |
| vocab | 8 | tile32 | 0.029445 | 0.030337 | 0.033236 | 3.198 | 0 |
| vocab | 64 | naive | 0.610747 | 0.612204 | 0.615045 | 1.000 | 0 |
| vocab | 64 | tile8 | 0.070740 | 0.071968 | 0.074253 | 8.507 | 0 |
| vocab | 64 | tile16 | 0.052496 | 0.053399 | 0.079572 | 11.465 | 0 |
| vocab | 64 | tile32 | 0.054553 | 0.054905 | 0.055656 | 11.150 | 0 |
| vocab | 192 | naive | 1.683986 | 1.686899 | 1.709824 | 1.000 | 0 |
| vocab | 192 | tile8 | 0.183703 | 0.184864 | 0.188021 | 9.125 | 0 |
| vocab | 192 | tile16 | 0.123499 | 0.126509 | 0.130990 | 13.334 | 0 |
| vocab | 192 | tile32 | 0.117548 | 0.117963 | 0.125153 | 14.300 | 0 |

## Integration decision

Retain validated automatic dispatch tile16 for N>1 and warp128 for N=1; tile16 wins 9 of 15 GEMM groups, warp128 wins 3 of 5 GEMV groups. Tile32 wins QKV, FC1, vocab at N=192; tile8 wins those at N=8. Warp256 wins QKV and FC2, but absolute gains are small relative to warp128. These are median rankings, not statistical significance or a validated adaptive dispatch policy. No kernel edits in this validation. Rebenchmark full engine same-session in F07-T04. Synthetic inputs with real layer-0 weights; no inference latency claims. Next F07-T02 parallel LayerNorm, softmax and attention.

Run `python -X utf8 scripts/verify_f07_t01_evidence.py` before commit. Later source changes intentionally invalidate snapshot hashes.
