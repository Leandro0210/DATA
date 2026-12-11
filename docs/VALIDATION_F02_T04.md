# F02-T04 — Validación CUDA optimizado (2026-12-11)

Base 10a294f, rama feature/bpe-cuda-optimized. Windows según terminal: 5/5 CTest (1.13 s), 33/33 Python (3.901 s); bundle 140 archivos y 7 referencias. Colab T4 15360 MiB, driver 580.82.07, NVCC 13.0.88, GCC 13.3.0, Xeon 2.00 GHz, 2 CPU lógicas (1 core/2 threads reportados), Release SM75. CTest 8/8 (1.96 s), memcheck 0 errores, racecheck 0 hazards/errores/warnings; sólo casos ejecutados.

## EXP-F04
10 muestras + 1 warmup por configuración, orden intercalado semilla 1337, más 5 smoke separados. 60/60 entrenamientos reportan exactitud de TSV y conteos (64 docs, 2575039 bytes, 768 merges, 1024 vocab, 872312 tokens). Los dos TSV de profiling también tienen el hash de referencia exacto. No son muestras formales. 13 hashes de fuentes comparados contra ZIPs originales y manifiesto; 50 muestras y estadísticas recalculadas.

| Backend | Mediana interna (s) | Mediana wall (s) | Speedup vs seq interno |
|---|---:|---:|---:|
| cpu_seq | 3.641845765 | 3.658803096 | 1.000000 |
| cpu_mt_1 | 4.122528496 | 4.138451163 | 0.883401 |
| cpu_mt_2 | 4.499191932 | 4.515394373 | 0.809444 |
| cuda_naive | 0.569304023 | 0.666614409 | 6.397014 |
| cuda_opt | 0.619640663 | 0.711274670 | 5.877351 |

CUDA naive es más rápido por mediana en esta sesión. CUDA opt/naive speedup interno 0.918765x; opt tarda 8.84% más. Wall speedup opt/naive 0.937211x; CUDA opt vs CPU seq 5.877351x interno y 5.144009x wall. Naive vs seq 6.397014x interno, 5.488635x wall. Dispersión relevante: naive min/max 0.478407/0.665074 s, SD 0.080941 s; opt 0.423764/0.653009 s, SD 0.086800 s. No se prueba significancia estadística ni ventaja universal.

| Etapa | Naive mediana s | Opt mediana s |
|---|---:|---:|
| histogram_seconds | 0.076238610 | 0.093992615 |
| argmax_seconds | 0.047345370 | 0.032682514 |
| compact_seconds | 0.211429131 | 0.192912959 |

Las etapas GPU son tiempos de host sincronizados, no tiempos exclusivos de kernels. Medianas independientes no son aditivas. Histograma empeora; argmax y compactación mejoran. No hay ablación de cambios individuales.

## Nsight Systems (una ejecución por backend, fuera de benchmark)
| Métrica | Naive | Opt |
|---|---:|---:|
| Lanzamientos | 8448 | 7679 |
| Suma tiempos kernels (ms) | 306.004612 | 318.055560 |
| count_pairs (ms) | 62.228922 | 99.518426 |
| reduce_counts (ms) | 33.371080 | 17.053315 |
| add_offsets (ms) | 29.373506 | 1.610382 |
| add_offsets llamadas | 1536 | 768 |
| cudaMemcpy llamadas | 1538 | 1538 |
| cudaDeviceSynchronize llamadas | 2304 | 2304 |
| cudaMalloc llamadas | 15 | 15 |

El perfil muestra menos lanzamientos y reducción de offsets/argmax, pero más tiempo de conteo y scatter. La agregación warp tiene overhead potencial cuando hay pocas claves repetidas; no medimos frecuencia de colisiones ni ocupación. Las llamadas API incluyen espera; no sumar sus tiempos con kernels. Primer cudaMalloc domina asignaciones, posible inicialización del contexto (no aislada). Tiempos bajo profiling no comparables al benchmark. No hay NVTX de inferencia todavía.

## Evidencia y decisión
Conservar backend opt y naive, usar naive como opción GPU más rápida observada en este corpus, sin afirmar que opt acelera el total. Priorizar F02-T05 y entrenamiento. TSAN CPU y crossover/roofline pendientes. Fuentes y logs de texto en Git, archivo ZIP original exacto (24 miembros, incluyendo ambos .nsys-rep y .sqlite) en artifacts/f02_t04_evidence_original.zip, ignorado por Git: respaldar fuera del repo. Verificador comprueba 13 fuentes, 20 archivos de evidencia versionables, estadísticas y, si existe, ZIP original. Las fuentes corresponden a esta versión; futuras modificaciones de CMake invalidarán ese hash hasta volver al snapshot del PR. No se han repetido pruebas GPU en entorno independiente.
