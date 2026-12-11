# F02-T03 — CUDA naive byte-pair encoding
Base: main 330ae3f (PR #6). GPU target: T4 SM 7.5. CPU sequential and multithreaded unchanged.

## Algorithm
Flatten document tokens and attach a uint32 document identifier to each. Keep token and document IDs in ping-pong device buffers throughout training. For each iteration:
1. Clear a fixed 1024² uint32 histogram; global atomicAdd for every adjacent pair within the same document. Overlapping occurrences count. Limit corpus to 2^31-1 tokens so uint32 counts and scan cannot overflow.
2. Reduce packed uint64 keys `(count << 32) | (UINT32_MAX - pair_index)` using shared-memory tree reductions. Zero count maps to zero. Copy one winning key to host; smallest pair index wins a tie. IDs remain in lexicographic order with stride 1024.
3. Mark removed positions (the right token). Unequal pairs never overlap. Equal pairs use one thread per maximal run, marking its second, fourth, etc. positions; run owners write disjoint addresses. The flag array is cleared before the equal-run kernel. This deliberately naive approach may serialize long runs.
4. Inclusive prefix scan using per-block Hillis-Steele shared-memory scans, recursively scan block totals and add previous block prefixes. Out-of-range lanes contribute zero. All lanes reach every barrier.
5. Scatter retained tokens at `i-prefix[i]`, replacing a retained left token by the new ID when its successor is marked and belongs to the same document. Scatter document IDs as well. Copy one scalar (number removed) to host, swap buffers and continue. No merges across documents.

The implementation uses CUDA runtime, own kernels, no Thrust/CUB. All buffers allocated before iteration loop. Histograms use uint32 with explicit corpus bound; CPU uses uint64. Timing is synchronized host wall, includes GPU launches/copies/synchronization and stage-specific zeroing; total includes allocation/cleanup, excludes input reading and output saving. No GPU event-only speedup claims. No measured GPU results yet.

## Validation workflow
Windows: configure/build with USE_CUDA=OFF, run CTest and Python regressions. Bundle via `python scripts/package_bpe_colab.py --out "$HOME/Downloads/DATA_F02_T03_ColabBundle.zip"`. Includes tracked files, explicit patch additions, frozen corpus and pinned teacher references; no raw snapshots, .git or build dirs. Dataset transferred for academic work, with attribution; do not publicly distribute reference materials without permission.
Colab: use notebooks/01_bpe_cuda_naive.ipynb, select T4, upload bundle, verify all member hashes, configure `-DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, build Release. Run CTest and compute-sanitizer memcheck/racecheck on GPU unit tests, then benchmark 10 runs + 1 warmup for seq, MT-1, MT-2 and CUDA naive, exact TSV vs reference every time. CPU comparison uses same Colab instance, not Windows times. Preserve source manifest and logs. GPU unit cases include cross-block/recursive scan, equal runs, randomized lengths, boundaries, exhaustion and UTF-8. Sanitizer tests small corpus only; not proof of no races everywhere.

## Local checks at delivery
Linux diagnostic CTest 4/4 (course header unavailable), CLI and CUDA test host C++ syntax checked, Python syntax checked. No nvcc/GPU in authoring environment: CUDA compilation, execution, sanitizers and benchmark pending Colab. No fabricated GPU metrics. Expected Windows CTest 5/5, Colab 7/7 when both teacher smoke tests enabled.
