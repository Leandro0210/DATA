# F05-T01 — Persistent thread pool and CPU parallel operations

Base merge `176c23c`, PR #16 integrated. Keep F04 sequential code unchanged.

## Implementation

- `mt::ThreadPool` owns N persistent workers for N > 1 (caller waits); N=1 executes inline. Non-copyable; pool must outlive calls and Ops. Destruction requires callers to be finished. Synchronous static balanced ranges, target grain controls active worker count. No work on count=0. All workers acknowledge each dispatch; small dispatches run inline. Submit mutex serializes concurrent submissions; condition variables coordinate dispatch and completion. Worker exceptions are rethrown after the barrier; no cancellation or rollback of partial output. Nested pool submissions prohibited, including cross-pool nesting. Callbacks must not destroy the pool or indirectly wait on other submissions.
- `mt::Ops` borrows pool; embedding and LayerNorm by row, linear and convolution by flattened output cell (also useful at N=1), attention by query/head with private scores, GELU and residual by elements. Each output has one owner; accumulation order unchanged. Softmax remains sequential within each independent query/head. Target grains: embedding 4 rows, LayerNorm 2 rows, linear 16 cells, convolution 64 cells, GELU/residual 256 elements, attention 1 query/head. These are fixed initial heuristics, not tuned performance claims. Static query/head ranges can be imbalanced for causal attention. Full wake/barrier overhead and false sharing possible.
- Diagnostic first-block probe, not full inference. CPU seq library and frozen fixture untouched. 1/2/4/8/16 workers validated; each of six fixture cases is executed twice per setting (60 MT invocations and six seq invocations). 480 stages/504640 values counted once per setting per reference; repeated executions not counted again. Comparison to PyTorch and CPU seq uses atol=1e-3/rtol=1e-4, exact repeat required. No formal timing.

## Reproduce

Configure CMake Release as in prior tasks. Run CTest, Python unit suite, `python -X utf8 scripts/verify_cpu_ops_mt.py`. Windows default report `docs/evidence/F05_T01_ops_mt_windows.json` (fresh path). Linux diagnostic uses `--out docs/evidence/F05_T01_ops_mt_linux.json` on a fresh checkout. Existing reports cannot be overwritten. CLI accepts `WEIGHTS THREADS TOKEN...`.

## Linux observed results

9/9 CTest (0.35 s, course header unavailable; emulation omitted), Python 41/41 (5.253 s). GCC 14.2.0. Strict warnings, UBSan and TSAN on new synthetic pool/operations executable passed. Real fixture: 30 cases, 480 stages, 504640 values vs each reference; max abs PyTorch 6.6775280762598754e-6, CPU seq 0; exact repeat, six invalid CLI invocations rejected. Evidence JSONs in docs/evidence. TSAN only covers the synthetic test workload, not proof of absence of races in all schedules. Windows pending. F05-T02 integrates full Transformer and KV cache; F05-T03 formal scaling and sanitizer coverage. No speedup claimed.
