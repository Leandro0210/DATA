# F02-T03 — Validación CUDA naive (2026-12-11)
Base Git 330ae3f; rama feature/bpe-cuda-naive. PR #7 pendiente.
Windows: CTest 5/5 (4.78 s), Python 33/33 (4.803 s), bundle 113 archivos y siete referencias verificadas (terminal del usuario). Compute Sanitizer no instalado localmente; ejecutar en Colab.
Colab: Tesla T4, 15360 MiB, SM75, driver 580.82.07, nvcc 13.0.88, GCC 13.3.0, Intel Xeon 2 GHz, 2 CPU lógicas (1 core/2 threads reportados), Python 3.13.18, Release. CTest 7/7 (1.57 s), memcheck 0 errores, racecheck 0 hazards/errores/advertencias en los tests. Todos los comandos registrados exit 0. No es prueba de ausencia universal de errores; TSAN CPU pendiente.

## EXP-F03
Cuatro backends, 10 muestras + 1 calentamiento cada uno, semilla 1337, más 4 ejecuciones preliminares. 48/48 resultados exactos en total; 64 documentos, 2575039 bytes, 768 merges, vocab 1024 y 872312 tokens finales. Hash TSV 06fa2360b041dc44f703f641be76f52a8866b2dee01d29236e1ae97d08c04c10.

| Backend | Mediana interna (s) | Mediana externa (s) | Speedup interno | Speedup externo |
|---|---:|---:|---:|---:|
| cpu_seq | 3.613485122 | 3.629418195 | 1.000000 | 1.000000 |
| cpu_mt_1 | 4.307136587 | 4.326126966 | 0.838953 | 0.838953 |
| cpu_mt_2 | 4.753299909 | 4.772354281 | 0.760206 | 0.760509 |
| cuda_naive | 0.648973596 | 0.742241412 | 5.568000 | 4.889808 |

| Backend | Histograma (s) | Argmax (s) | Compactación (s) |
|---|---:|---:|---:|
| cpu_seq | 2.411874100 | 0.363668432 | 0.833846314 |
| cpu_mt_1 | 2.135751617 | 0.350703589 | 1.850694116 |
| cpu_mt_2 | 2.513349755 | 0.339370422 | 1.821488923 |
| cuda_naive | 0.081583731 | 0.049314920 | 0.216123703 |

Medianas independientes de fases no son aditivas. CUDA 5.568x interno, 4.8898x externo; reducción interna 82.04%. Compactación es la mayor etapa instrumentada GPU; diferencia entre tiempo total y suma de medianas incluye costes no desglosados (contexto, alloc/free, transferencias y coordinación), no atribuir causalmente sin perfil. Histogramas incluyen zeroing y sincronización, argmax incluye copia escalar, compact incluye scan/scatter y copia escalar. training_seconds incluye preparación/cleanup del trainer y H2D/D2H pero no lectura de corpus ni guardado de modelo; wall incluye subprocess e I/O. No comparar con tiempos Windows como denominador. CPU MT más lento en este host; 2 vCPU son threads de un core reportado, no dos cores independientes.

## Auditoría
Se conservan los 14 archivos originales del ZIP de Colab (JSON formal en docs/evidence/F02_T03_colab_benchmark.json y restantes en docs/evidence/F02_T03_colab/). Recalculadas estadísticas de 40 muestras y 4 smoke, validados 4 warmups y hashes/contadores de 48 ejecuciones; digest del manifiesto y ocho hashes de fuente coinciden con ZIPs de implementación y manifiesto. No se recompiló GPU independientemente, ni se dispone de binarios ni corpus dentro del ZIP de evidencia. El manifiesto registra hashes, no sustituye esos archivos. Pendiente usuario verifica checkout local contra hashes. No se midió crossover, roofline o perfiles Nsight todavía. F02-T04 optimizar scan/compactación, reducción/sincronización y estudiar arranque por separado; comparar naive y opt en misma sesión. F02-T05 exportar dataset tokenizado para entrenamiento.
