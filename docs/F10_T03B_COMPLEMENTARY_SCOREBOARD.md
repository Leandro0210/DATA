# F10-T03B — Complementary scoreboard

Base PR37 merge `bb3c658`; branch `feature/complementary-scoreboard`. S1/S2/S5 use validated natural trajectories and replay from F10-T03A; S3 uses F10-T02. This patch adds the remaining S4/S6/S7 measurements and an optional compiled retry, without modifying engine math.

## Protocol

- S4: packed QKV, D256/H4, N512/1024/2048, full causal or W128. Shared deterministic integer LCG input. CPU seq, CPU MT2, CUDA naive, CUDA opt, Torch CPU/GPU math SDPA; 2 warmups + 10 measured per shape/backend. FP32, input already resident, output allocation and synchronization included, output download and validation outside interval. Torch mask prepared outside timer; Torch output layout conversion included. Separate processes, no kernel-only claim. Compare every captured output element to CPU seq with unchanged abs/rel tolerance, require identical within-backend repeats; no argmax requirement on attention activations. Windows smoke D32 N8/16, W0/4, two C++ variants, 1+2 rounds.
- S6: exact frozen 64-document training split, 2,575,039 text bytes, 768 merges, vocabulary 1024. CPU seq, CPU MT2, CUDA naive, CUDA opt, HF ByteLevel BPE (2 Rayon threads), seeded shuffled order, 2+10 rounds. DATA merges must match frozen SHA, HF has different pretokenization and tie-breaking, so report its actual model/token count and 64 document roundtrips, not identical merges. Training timers exclude corpus loading; HF pretokenization is part of its train call. HF subprocess wall additionally includes post-training roundtrip; do not compare wall as equal work. No validation/test leakage. Existing HF version recorded; if absent Colab attempts install 0.22.2. No HF requirement for Windows smoke.
- S7: same six requests/client, 16 closed-loop producers, trained FP32 model and real BPE as F09-T04; DATA FIFO/static/continuous with 1/4/4 slots versus Torch GPU FIFO with one owner, one cache slot, math SDPA, Python BPE encode and GPU top-k/top-p sampling with the same SplitMix64 uniforms. No network. Throughput, requests/s, TTFT, ITL, queue and latency percentiles; every response must match its isolated baseline; every baseline sampling decision independently verified. Cross-engine logits compared only while histories match; any natural divergence is recorded, not hidden. Timings include scheduling, tokenization, generation and client response, so implementation/language differences remain; not a kernel-only comparison or a PyTorch batched serving benchmark.
- Compiled: retry original five F10-T01 lengths, `TORCHINDUCTOR_COMPILE_THREADS=1`, same worker, 900-second timeout, numerical comparison against archived CPU FP32 capture and graph-count stability. Optional, no times accepted if unavailable; log retained. The prior reference comes from a previous T4 session, so comparative timing is not same-session.

## Usage

`python -X utf8 scripts/benchmark_complementary.py --mode smoke --build-dir build --out docs/evidence/F10_T03B_windows`

`python -X utf8 scripts/benchmark_complementary.py --mode smoke --build-dir build --out docs/evidence/F10_T03B_windows --verify`

`python -X utf8 scripts/package_complementary_colab.py --out ~/Downloads/DATA_F10_T03B_ColabBundle.zip`

Notebook 22, T4. Each raw measurement saved before audit; runner preserves partial archive and failure log. NumPy required for attention comparison. Formal S4 36 groups, 360+72 rounds, 11,010,048 captures; S6 50+10 rounds; S7 four policies/baselines, 48 waves, 4,608 requests and 33,792 IDs including warmups. Compiled optional 50+10 rounds. No commit until strict evidence audit.
