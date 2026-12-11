# Matriz de requisitos

Fuente: TinyLLM_final_project(2).pdf, §§1–8. Estado inicial por requisito: NOT RUN/PENDING; no se declara cumplimiento por diseño.

| ID | Requisito | Fase | Evidencia de aceptación | Estado |
|---|---|---|---|---|
| R01 | §2 corpus público ≥1 MB | F01 | manifest bytes, licencias, splits | PENDING |
| R02 | §1/5 BPE GPU propio; encode/decode prompt y corpus; merges idénticos CPU/GPU | F02 | round-trip, overlaps, ties, merges/IDs exactos | PENDING |
| R03 | §2/3 entrenamiento PyTorch con IDs propios, curvas y export | F03 | losses, weights, prompts | PENDING |
| R04 | §2/5 forward CPU/GPU: embedding, LN, conv causal, atención full/window, MLP, final LN y unembedding | F04–F07 | logits contra PyTorch abs/rel, tolerancia justificada | PENDING |
| R05 | §5 greedy mismos 50 tokens cuando contexto permite; near-tie diagnosticado | F08 | comparación por prompt, primer desacuerdo | PENDING |
| R06 | §1/2 prefill, decode y KV cache | F08 | cached vs recompute + historial conv | PENDING |
| R07 | §1 sampling greedy, temperature, top-k, top-p | F08 | casos límite y pruebas distribución | PENDING |
| R08 | §1/5 servidor concurrente, único dueño GPU, mutex/CV/futures, continuous batching, no busy wait | F09 | concurrencia, cierre, batches reales | PENDING |
| R09 | §5 CPU por kernel y unit test CPU/GPU tolerancia; cuda_compat; CMake CPU/CUDA; librerías prohibidas | F00/F06–F08 | CTest, emulación, compute-sanitizer, auditoría | PENDING |
| R10 | §6.1 seis implementaciones CPU-seq/mt GPU-naive/opt Torch-CPU/GPU/compiled; SDPA | F10 | tabla misma máquina/FP32 | PENDING |
| R11 | §6.2 kernel-by-kernel, PCIe, crossover CPU-mt | F10 | curvas + raw CSV | PENDING |
| R12 | §6.2 TTFT 32/128/512/2048 según contexto | F10 | curvas prefill | PENDING |
| R13 | §6.2 decode con/sin KV y sliding window | F10 | ms/token por contexto | PENDING |
| R14 | §6.2 batch 1/4/16/64 + memoria KV | F09/F10 | tokens/s, bytes, OOM explícito | PENDING |
| R15 | §6.2 BPE 256/512/768 y encoding corpus CPU/GPU + HF | F02/F10 | tiempo y throughput | PENDING |
| R16 | §6.2 clientes 1/4/16; p50/p95; atomics vs mutex | F09/F10 | latencias y throughput | PENDING |
| R17 | §6.2/3 warmup, ≥10 runs (excepción CPU lento documentada), mediana, spread, CUDA events/steady_clock, outputs iguales, FP32, T4 | F10 | metadatos por ejecución | PENDING |
| R18 | §6.3 scoreboard S1–S7 y ratio | F10 | scoreboard inicial y final | PENDING |
| R19 | §6.4/5 experimentos completos, fallos, decisiones, éxitos dentro PDF | F00–F11 | bitácora y reporte | PENDING |
| R20 | §6.6 nsys NVTX tokenize/prefill/decode/sample, 1/16, copies/kernels/gaps, ncu o fallback, sanitizers | F10 | perfiles, logs, errores | PENDING |
| R21 | §6.7 roofline y siete preguntas de análisis | F10/F11 | gráficos + análisis | PENDING |
| R22 | §7 notebook Colab reproducible, Drive, hardware/versiones, CPU hilos 1/2 | F00/F11 | notebook completo + raw logs | PENDING |
| R23 | §8 repo, CMake, tests, run_all_tests.sh, report.pdf, tokenizer/pesos o reproducción, demo 3 min | F11 | auditoría final | PENDING |
