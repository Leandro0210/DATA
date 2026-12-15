# Matriz de requisitos — cierre experimental F10

Fuente: TinyLLM_final_project(2).pdf, §§1–8. Los IDs y alcance provienen de la matriz inicial. PASS = evidencia aceptada para el alcance indicado; PARTIAL = cobertura incompleta o limitación explícita; F11 = entregable de cierre pendiente. La aceptación de un experimento no equivale a cumplimiento universal. Las referencias Fxx-Tyy apuntan a los archivos `docs/evidence/Fxx_Tyy_validation.json` o al reporte de fase correspondiente. No se inventan resultados. La auditoría de F10 final conserva las evidencias previas; no reejecuta todos los tests históricos.

| ID | Requisito | Fase | Evidencia / alcance | Estado |
|---|---|---|---|---|
| R01 | §2 corpus público ≥1 MB | F01 | F01-T03 split reported: 71 documentos, 2,861,180 bytes, atribución, hashes y splits | PASS |
| R02 | §1/5 BPE GPU propio; encode/decode prompt y corpus; merges idénticos CPU/GPU | F02 | F02-T03/T04/T05; F10-T04B final, 96 archivos DATA de 256/512 merges exactos y 71 documentos con IDs iguales y roundtrip | PASS |
| R03 | §2/3 entrenamiento PyTorch con IDs propios, curvas y export | F03 | F03-T02/T03; checkpoint seleccionado, losses y export auditado | PASS |
| R04 | §2/5 forward CPU/GPU, embedding, LN, conv causal, atención full/window, MLP, final LN y unembedding | F04–F07 | F04-T02/T03/T04, F06-T01/T02/T03, F07-T01/T02/T03; comparaciones y tolerancias archivadas | PASS |
| R05 | §5 greedy mismos 50 tokens cuando contexto permite; near-tie diagnosticado | F08 | F08-T02 generation y F10-T03A replay; equivalencia y diagnóstico disponibles; no se declara aquí una nueva verificación exhaustiva de 50 tokens por prompt | PARTIAL |
| R06 | §1/2 prefill, decode y KV cache | F08 | F04-T04, F06-T03, F08-T03, F10-T02; cache vs recompute, historial conv | PASS |
| R07 | §1 sampling greedy, temperature, top-k, top-p | F08 | F08-T01/T02, F10-T03A, F10-T04B1 (306 decisiones) | PASS |
| R08 | §1/5 servidor concurrente, único dueño GPU, mutex/CV/futures, continuous batching, no busy wait | F09 | F09-T01–T04; F10-T04B final (variante aislada de benchmark B64, no cambio al servidor original) | PASS |
| R09 | §5 CPU por kernel y unit test CPU/GPU tolerancia; cuda_compat; CMake CPU/CUDA; librerías prohibidas | F00/F06–F08 | F06/F07 tests y sanitizer originales, 24/24 CTest final incluyendo emulación y CUDA real; auditoría de dependencias de entrega en F11 | PASS |
| R10 | §6.1 CPU-seq/mt GPU-naive/opt Torch-CPU/GPU/compiled; SDPA | F10 | F10-T01/T02/T03A/T03B; Torch Compiled falló en intentos reales, no hay timing válido | PARTIAL |
| R11 | §6.2 kernel-by-kernel, PCIe, crossover CPU-mt | F10 | F07-T01/T02 y F10-T04B final: eventos y host-ready QKV/FC1/FC2, N1/8/32/128/512; no cobertura universal de PCIe/eventos ni medición aislada de cada transferencia | PARTIAL |
| R12 | §6.2 TTFT 32/128/512/2048 según contexto | F10 | F10-T01/T02/T04A, prefill host-ready por longitud; TTFT real separado en F09-T04/F10-T04B final, no equivalente a toda la curva de prefill | PARTIAL |
| R13 | §6.2 decode con/sin KV y sliding window | F10 | F08-T03 y F10-T02/T03B; no extrapolar fuera de contexto | PASS |
| R14 | §6.2 batch 1/4/16/64 + memoria KV | F09/F10 | F10-T04B final, 364 pasos medidos de ancho 64; caché KV+conv, no VRAM total ni comparación Torch B64 | PASS |
| R15 | §6.2 BPE 256/512/768 y encoding corpus CPU/GPU + HF | F02/F10 | F10-T03B 768; F10-T04B final 256/512 y corpus completo (CPU-seq/MT/CUDA-opt/HF); HF distinta pretokenización; sesiones separadas | PASS |
| R16 | §6.2 clientes 1/4/16; p50/p95; atomics vs mutex | F09/F10 | F09-T04 y F10-T03B; F10-T04B final amplía capacidad experimental | PASS |
| R17 | §6.2/3 warmup, ≥10 runs (excepción CPU lento documentada), mediana, spread, CUDA events/steady_clock, outputs iguales, FP32, T4 | F10 | F10-T01–T04; formal nuevo 2+10, 450 filas kernel medidas; perfiles diagnósticos y excepciones no mezclados; near-tie conservado y replay a igual prefijo | PASS |
| R18 | §6.3 scoreboard S1–S7 y ratio | F10 | `docs/SCOREBOARD.md`, `docs/results/f10_t04/` y `docs/results/f10_t04_final/`; siete escenarios con mediciones aceptadas, compiled no disponible | PASS |
| R19 | §6.4/5 experimentos completos, fallos, decisiones, éxitos dentro PDF | F00–F11 | EXPERIMENT_LOG e informes de fase; síntesis dentro del PDF final pendiente | F11 |
| R20 | §6.6 nsys NVTX tokenize/prefill/decode/sample, 1/16, copies/kernels/gaps, ncu o fallback, sanitizers | F10 | F07-T04 y F10-T04B1 (4 trazas DATA/Torch B1/B16 y NCU embed); sanitizer/TSAN previos, no nuevos para variante B64 | PASS |
| R21 | §6.7 roofline y siete preguntas de análisis | F10/F11 | F10-T04A roofline modelado, crossovers, datos finales; respuestas y discusión integradas en informe F11 | F11 |
| R22 | §7 notebook Colab reproducible, Drive, hardware/versiones, CPU hilos 1/2 | F00/F11 | Notebooks de fase y evidencias existen; notebook de entrega y prueba de restauración final pendientes | F11 |
| R23 | §8 repo, CMake, tests, run_all_tests.sh, report.pdf, tokenizer/pesos o reproducción, demo 3 min | F11 | Auditoría de entrega, PDF y demo pendientes | F11 |

F10 se cierra como hito experimental validado con limitaciones registradas; no equivale a declarar los 23 requisitos completos. F11 debe incluir discusión explícita de R05/R10/R11/R12 y no ocultar los resultados no disponibles.
