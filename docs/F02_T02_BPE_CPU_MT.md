# F02-T02 — CPU BPE multihilo

Base: PR #5, merge 166a1d9. El algoritmo secuencial y su CLI permanecen intactos.

- Pool de `std::thread` persistente durante un entrenamiento. El coordinador publica una fase por generación bajo mutex; condition variables despiertan trabajadores y esperan que todos terminen. Excepciones de trabajadores se propagan; shutdown hace join. No se crean hilos por merge.
- Asignación estática longest-document-first según tamaño inicial; cada documento tiene un dueño. El balance puede cambiar al compactar. No se fusionan límites de documentos.
- Histograma privado denso uint64, stride 1024, 8 MiB por trabajador. Se limpian solo celdas activas. Reducción paralela por filas disjuntas (incluida en tiempo de histograma). Argmax secuencial de referencia con desempate lexicográfico. Compactación paralela por documento usando merge_in_place original.
- Memoria de histogramas: (workers + 1) * 8 MiB (136 MiB para 16), además del corpus y otros datos. El coordinador espera y no cuenta como trabajador de cómputo. El coste de reducción, memoria y barreras puede superar el beneficio.
- CLI `data_bpe_mt_cli train TEXT OFFSETS VOCAB MERGES_TSV WORKERS` (1–16). El script `benchmark_bpe_cpu.py` verifica corpus congelado y modelo versionado, ejecuta secuencial y multihilo de forma no simultánea, orden aleatorizado reproducible por ronda (1337), un warmup y diez runs por defecto. Compara todos los bytes TSV y los conteos en cada ejecución, incluso warmup. No entrena sobre val/test.
- `training_seconds` incluye inicialización, fases y destrucción del pool; excluye carga de corpus y guardado de merges. `subprocess_wall_seconds` incluye arranque y E/S. Histogramas MT incluyen reducción. Mediana, mín, máx, desviación estándar muestral; speedup contra secuencial en la misma sesión, eficiencia = speedup/workers. No comparar los tiempos sintéticos con los reales.
- El reporte guarda muestras, warmup, orden, hashes del corpus/modelo/ejecutables, HEAD y estado dirty (normal antes del commit). Se niega a sobrescribir evidencia. Guardar el reporte y el código exacto en el mismo PR; repetir si cambia el binario.

## Validación de desarrollo

Linux Release CTest 4/4 con REQUIRE_COURSE_REFERENCE=OFF (header oficial no disponible; emulación y CUDA real no ejecutadas). Pruebas MT cubren empates, solapamientos, límites, UTF-8/NUL, trabajadores ociosos, corpus desbalanceado, argumentos inválidos y corpus agotado. Prueba adicional de CLI en fixture ASCII determinista: 16 documentos, 79240 bytes, 768 merges, 68982 tokens; TSV exacto para 1/2/4/8/16 trabajadores. No se ha ejecutado sobre DATA-Small ni Windows en este entorno. TSAN pendiente; equivalencia no prueba ausencia de races.
