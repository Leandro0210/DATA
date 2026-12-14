# F10-T01 — Validation

Base PR #34 `44985e8`. Windows smoke: 15/15 CTest (2.64 s), 121/121 Python (5.717 s), 8 measured + 4 warmup, 20480 captured logits, 61440 runner-checked logits, 2 backends, 290-member bundle. The first terminal shows an audit before generation; the follow-up records successful generation and audit. Original Windows JSON and FP32 capture must remain in `docs/evidence` and are audited with the original executable before merge.

Colab Tesla T4 SM75, NVCC 13.0.88, GCC 13.3.0, Torch 2.14.1+cu130, Release, 2 logical/affinity CPUs, cgroup `max 100000`. 11/11 commands successful; 24/24 CTest (4.09 s), 121/121 Python (1.174 s). Six mandatory backends passed. 300 measured + 60 warmup, 491520 captured logits, 5898240 runner-checked logits; all captured argmax agree. Archived audit recalculates all raw summary statistics and verifies every capture, C++ row digest and Torch row capture hash. Runner-checked counts are recorded by the runner; not all repeated logits are archived separately. Torch eager CPU/GPU frozen model comparisons: 23552 logits each, max absolute errors 1.049041748046875e-5 and 1.1444091796875e-5.

## Formal results

Batch 1, FP32, TF32/AMP disabled, PyTorch SDPA math backend, 15 forced decode steps, 2 warmups + 10 measured repetitions. Host-ready wall clock, including D2H/synchronization, excluding tokenization/sampling/model initialization. C++ and Torch measured in separate sequential passes. Median times:

| N | CPU-seq prefill ms | CPU-MT2 | CUDA-naive | CUDA-opt | Torch-CPU | Torch-GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|6.5473|7.2851|4.1659|0.4486|7.1990|5.3817|
|8|46.1653|41.7574|5.8128|1.1293|6.1641|4.6950|
|32|183.6351|133.3708|12.8213|1.4838|11.5205|4.9558|
|128|746.3458|463.4152|45.9166|3.4503|21.3666|4.9868|
|241|1425.3897|870.1065|86.3159|8.3332|38.5777|5.0081|

CUDA-opt decode ms/token: 0.4019/0.4964/0.6123/0.8817/1.0658. Torch-GPU: 4.0590/4.0970/4.1039/4.0845/4.0748. CUDA-opt total median speedup versus CPU-seq peaks at 60.33x (N=241). Torch-GPU prefill is faster than CUDA-opt at N=241, despite slower decode. CPU-MT2 slower than CPU-seq for decode throughout. Results are specific to this workload and math SDPA, not all PyTorch configurations.

Max captured absolute error vs CPU-seq: CPU-MT2 0, CUDA-naive 9.5367431640625e-6, CUDA-opt 1.430511474609375e-5, Torch-CPU 1.52587890625e-5, Torch-GPU 1.621246337890625e-5.

## Compiled variant

`torch.compile(mode="reduce-overhead")` worker exited 1; TorchInductor reports `A compilation subprocess exited unexpectedly`. Full traceback retained in original JSON and formal log. No compiled measurements accepted; do not infer hardware incompatibility. A targeted retry using `TORCHINDUCTOR_COMPILE_THREADS=1` is a follow-up for F10, preserving existing results. The official S1–S7 scoreboard, scaled experiments and roofline remain pending.

## Closure

Local audit: 282/290 bundle members (254 exact, 28 newline-equivalent), eight original BPE/course files unavailable. Colab capture and Linux smoke/frozen references audited; 50176 additional local frozen logits. Strict user-side audit required: `python -X utf8 scripts/verify_f10_t01_evidence.py`. No engine/kernel changes or new sanitizers.
