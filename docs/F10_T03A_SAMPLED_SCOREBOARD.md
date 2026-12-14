# F10-T03A — Official scoreboard: sampled decode and top-p

Base: PR #36 merged at `6b0039c`, feature `19916aa`, strict 298/298 validated. Split F10-T03 into A (S1/S2/S5) and B (S4/S6/S7 and compiled retry) to keep experiments independently reproducible. S3 reuses the validated F10-T02 long-prefill results; do not rerun or relabel them.

## Method

- S1: trained frozen FP32 weights, batch 1, exact context lengths 32 and 256 after the decoded input token; 2 warmup and 10 measured independent reset/prefill/one-step trials for each of CPU-seq, CPU-MT2, CUDA-naive, CUDA-batch, Torch-CPU and Torch-GPU.
- S2: same random D1024 L12 H16 C2048 full causal model as F10-T02, batch 1 and 16, CUDA-batch and Torch-GPU. Prefill at 2036 per slot, then 2 warmup +10 measured successive autoregressive steps (measured context 2039–2048); these observations are correlated. Per-slot prefill and existing enlarged benchmark-only 4GiB cache guard. No prefill timing in decode metric.
- S5: V1024, batch 1/64, T=1, k=0, p=.9, deterministic FP32 logits and shared SplitMix64 uniforms, DATA host C++ vs Torch CPU and GPU vectorized stable FP64 sorting. Input logits and uniforms already resident on the corresponding device before timing. Isolated benchmark, no CUDA sampling kernel claimed.
- S1/S2: same uniform schedule for all backends, actual sampled token fed into next decode for trajectories; prefill and initial sampling excluded; timer includes decode, top-p and host-ready output IDs/logits. RNG preparation outside timed interval. DATA sampler operates on host, Torch sampler on backend device. Every initial and measured logit vector captured; independent Python probability and sample recomputation, argmax and ID equality cross-backend, weight hashes, timing and cache-size checks. No tokenization, network or streaming; no new math kernels. S1 CUDA-batch is not identical to F10-T01 CUDA-opt single-sequence backend.

## Validation gates

Windows smoke: 5 groups, 10 measured +5 warmup, 228352 logits, 223 sampled decisions, max abs 0 expected; 15 CTest and 131 Python. Colab formal: 6 cases, 22 groups, 220 measured +44 warmup, 3143680 logits and 3070 decisions; 24 CTest and 131 Python. Archive raw report/capture, build and environment logs. NumPy needed for formal weight regeneration and later strict audit. No commit before audit. No new GPU performance or sanitizer evidence yet.
