# Registro de incidencias
- I001 — 2026-12-10. El entorno de generación no resuelve github.com para git directo. Diagnóstico: git ls-remote falló por DNS; el conector GitHub sí confirmó SHA y blobs. Mitigación: importador verificable en Git Bash/Colab; validación remota pendiente.
- I002 — 2026-12-10. nvcc no disponible en el entorno de generación. Validación CUDA real pendiente en Colab. No se afirma ausencia de errores CUDA.
- I003 — Revisión inicial de bench_torch.py: reset de decode restablece pos pero no parece restaurar historial conv. Pendiente reproducir y estudiar antes de comparar; mantener upstream intacto.


## Seguimiento 2026-12-11
- I001 — Resuelto para el entorno del usuario: las siete referencias se importaron y verificaron correctamente en Windows; verify-only en Colab retornó 0. La restricción de red original del entorno de generación no se ha reevaluado.
- I002 — Validación CUDA de arranque completada en Colab: run_all_tests.sh --cuda retornó 0. La falta de nvcc en el entorno de generación no se ha reevaluado.
- I004 (INC-001 en la conversación) — 2026-12-11. Build MinGW falló con No such file or directory y DependInfo.cmake ausente; ruta de Computación mostrada con caracteres corruptos. Hipótesis: manejo Unicode de la ruta; OneDrive también fue eliminado como variable. Solución: mover repo a una ruta ASCII fuera de OneDrive y eliminar build para regenerar CMake. Evidencia: compilación completa y CTest 3/3, 2.09 s. Resuelto; no se aisló experimentalmente Unicode frente a OneDrive.
- I005 — 2026-12-11. environment.py reportó git rev-parse exit 128 en Colab, por ejecución desde ZIP sin .git. No bloquea pruebas. En próximas ejecuciones usar checkout de Git para registrar commit; pendiente confirmar en un clon.
- I006 — 2026-12-11. F01-T01: descubrimiento devuelve artículos de otros códigos de fútbol (p. ej. fútbol americano y australiano); también se observan caracteres invisibles en muestras. El round-robin equilibra etiquetas de procedencia, no relevancia. Pendiente F01-T02: reglas explícitas, revisión y medición de descartes; preservar snapshots.

- I006 — Mitigación parcial: filtro excluyó 12 documentos y aisló 5; 68 conservados. Validación temática final pendiente.
- I007 — 2026-12-11. Club Blooming, Roy Keane y Estadio Presidente Perón quedaron en review por señal insuficiente. Propuesta: verificar lead local y aplicar overrides auditables; no afirmar revisión hasta inspeccionar snapshots.

- I006 — Mitigación validada: 12 excluidos y 2 en revisión, fuera de 71 conservados. La pertinencia de los tres casos recuperados se comprobó mediante leads y categorías reportados. No equivale a auditoría completa de calidad factual.
- I007 — Resuelto para los tres falsos negativos detectados: overrides conservan Blooming, Roy Keane y Estadio Presidente Perón; la política revisada recuperó 45 849 bytes. Se mantienen filtros de longitud y deduplicación. Bill Walsh y Estadio siguen fuera del corpus.
- I008 — 2026-12-11. Multiproceso más lento y variable en el corpus de 85 documentos; mediana total 0.6696 s (1), 1.5553 s (2), 0.9419 s (4). Hipótesis: coste spawn, serialización y granularidad, sin aislamiento causal. Decisión: un proceso para este corpus; conservar implementación y mediciones.

- I009 — 2026-12-11. CTest BPE Windows exit 0xc0000139; compilación correcta. `where.exe` mostró DLL de Git Bash antes de las de MinGW GCC 14.2.0. Anteponer `/c/mingw64/bin` a PATH resolvió test directo (exit 0), CTest 4/4 y entrenamiento real. No se identificó DLL/símbolo exacto. Mitigación reproducible mediante `source scripts/use_mingw.sh` (helper pendiente de validación Windows). No copiar DLL al repo.

- I009 — Helper `source scripts/use_mingw.sh` validado en Windows: CTest 4/4 (0.24 s) antes del PR #5 y CTest 5/5 en F02-T02.
- I010 — 2026-12-11. BPE MT denso escala negativamente: MT-16 18.5369 s vs MT-1 2.0554 s. Histograma incluye reducción; hipótesis de tráfico de memoria y barreras, no aislada. Conservar baseline y resultados, no cambiar código medido. TSAN y optimización adicional pendientes; priorizar GPU requerida.

- I002 — F02-T03 compilación CUDA 13.0.88 real en Colab y CTest 7/7 confirmados; memcheck/racecheck 0 en tests BPE.
- I011 — Compute Sanitizer command not found en Git Bash Windows; no CUDA local. Resuelto para este hito mediante Colab (ambos exit 0), no instalar innecesariamente en Windows.
- I012 — F02-T03 GPU tiempo total supera suma de fases instrumentadas; arranque/contexto, asignaciones y transferencias son hipótesis, no aisladas. Registrar y medir por separado en optimización.

- I012 — F02-T04 Nsight ejecutado en ambos backends; 1538 cudaMemcpy y 2304 cudaDeviceSynchronize por ejecución, primer cudaMalloc costoso; no aislar causalmente contexto/transferencias.
- I013 — 2026-12-11. CUDA opt no mejora mediana total vs naive (0.619641 vs 0.569304 s), pese a argmax/compactación menores. Conservar resultados, elegir naive para corpus medido; no asumir causa única ni superioridad universal. Priorizar export tokenizado y entrenamiento.
- I014 — Logs GPU originales contienen espacios finales; preservar evidencia, excluir sólo logs de comprobación whitespace cuando corresponda; no alterar bytes para hacer pasar diff.
