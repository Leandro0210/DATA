# F02-T02 — Validación Windows y EXP-F02 (2026-12-11)

Estado: PASS funcional y experimental según terminal; PR #6 pendiente. CMake Release MinGW GCC 14.2.0 (configuración previa), Windows, AMD64 Family 25 Model 80 Stepping 0, 16 CPU lógicas, Python 3.11.9. CTest 5/5 (5.32 s), Python 33/33 (2.490 s). No se ejecutó TSAN.

## Protocolo y evidencia

66 ejecuciones: 1 calentamiento + 10 mediciones por cada una de seis configuraciones, orden intercalado semilla 1337. 64 documentos, 2575039 bytes de train, 768 merges, vocabulario 1024, 872312 tokens finales. Todas las ejecuciones reportan igualdad exacta del TSV y conteos. Se analizaron las 60 muestras y seis calentamientos del JSON completo pegado por el usuario; se recalcularon medianas, extremos, desviaciones muestrales, speedups y eficiencias. No se volvieron a ejecutar los binarios en el entorno del asistente.

- Datos crudos: `docs/evidence/F02_T02_cpu_benchmark.json` (no sobrescribir).
- Resumen y digest canónico: `docs/evidence/F02_T02_cpu_benchmark_reported.json`.
- SHA-256 del modelo: `06fa2360b041dc44f703f641be76f52a8866b2dee01d29236e1ae97d08c04c10`.
- HEAD al medir: `166a1d9f507244ce3ba384b21fbbc863549e6bba`, dirty=true por implementación aún sin commit. Los hashes de los binarios se conservan en la evidencia. Verificar fuentes distribuidas antes del commit, sin cambiar código. No equivale a verificar que el binario se construyó exclusivamente desde esas fuentes.

## Resultados

| Configuración | Mediana interna (s) | Mín (s) | Máx (s) | SD (s) | Speedup vs CPU-seq |
|---|---:|---:|---:|---:|---:|
| cpu_seq | 2.754860 | 2.704454 | 2.940670 | 0.079730 | 1.000000 |
| cpu_mt_1 | 2.055367 | 1.889771 | 2.398025 | 0.148380 | 1.340325 |
| cpu_mt_2 | 2.606492 | 2.438786 | 3.383683 | 0.275126 | 1.056922 |
| cpu_mt_4 | 4.740844 | 4.275356 | 6.421175 | 0.634153 | 0.581091 |
| cpu_mt_8 | 9.239104 | 8.640450 | 10.007585 | 0.461817 | 0.298174 |
| cpu_mt_16 | 18.536922 | 17.433933 | 21.379133 | 1.055983 | 0.148615 |

| Configuración | Histograma (s) | Argmax (s) | Compactación (s) | Wall (s) |
|---|---:|---:|---:|---:|
| cpu_seq | 1.885332 | 0.344079 | 0.526829 | 2.800234 |
| cpu_mt_1 | 1.222302 | 0.236011 | 0.562958 | 2.093530 |
| cpu_mt_2 | 1.815913 | 0.301879 | 0.463084 | 2.646693 |
| cpu_mt_4 | 3.996252 | 0.361937 | 0.391096 | 4.780940 |
| cpu_mt_8 | 8.511226 | 0.414535 | 0.272295 | 9.287949 |
| cpu_mt_16 | 17.662921 | 0.495409 | 0.296080 | 18.577835 |

Medianas por etapa calculadas por separado; no deben sumarse como si fueran una sola ejecución. Tiempo interno incluye setup y destrucción del pool; no carga ni guardado; wall incluye arranque/E/S. Histograma MT incluye reducción y sincronización asociada.

## Escalabilidad dentro del mismo backend

| Configuración | Speedup vs MT-1 | Eficiencia relativa |
|---|---:|---:|
| cpu_mt_1 | 1.000000 | 100.0000% |
| cpu_mt_2 | 0.788557 | 39.4278% |
| cpu_mt_4 | 0.433545 | 10.8386% |
| cpu_mt_8 | 0.222464 | 2.7808% |
| cpu_mt_16 | 0.110880 | 0.6930% |

MT-1 reduce tiempo interno 25.3912% respecto a CPU-seq. No es evidencia de aceleración por múltiples trabajadores: CPU-seq limpia toda la matriz y valida IDs cada iteración; MT limpia región activa y valida bytes al inicio. MT-1 tiene además un hilo coordinador. Eficiencia reportada vs CPU-seq no equivale a utilización física de CPU; 134% no es eficiencia pura de paralelismo. Para escalabilidad usar MT-1 como base y distinguir número de trabajadores de número total de hilos.

La reducción de histogramas densos, tráfico de memoria, caché y barreras son hipótesis de sobrecoste. Histograma MT-16 17.662921 s frente a MT-1 1.222302 s; compactación MT-8 0.272295 s frente a MT-1 0.562958 s. No se midieron por separado los costes de reducción, caché ni barreras; no atribuir causalidad definitiva.

## Decisión

Conservar esta versión y sus resultados negativos, sin alterar el benchmark. MT-1 es la configuración más rápida medida en este equipo/corpus; CPU-seq permanece como referencia de correctitud. No generalizar a otros tamaños/hardware. Próxima tarea F02-T03 CUDA naive; comparar en una misma sesión Colab CPU y GPU, no usar la mediana Windows como denominador de speedup GPU. Mantener pendiente TSAN y evaluación de crossover.
