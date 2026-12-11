# F02-T01 — BPE CPU secuencial (C++17)

Referencia de correctitud: 256 IDs de byte (0..255), 768 merges ordenados (256..1023). No pretokenización por palabras ni tokens especiales. El histograma cuenta todos los pares adyacentes, incluidos solapamientos; la sustitución es no solapada, de izquierda a derecha. Empate: menor par lexicográfico (left,right). Nunca cruzar límites de documento durante el aprendizaje. Si se agotan pares antes del objetivo, abortar; no inventar merges.

## Diseño

- `data_bpe`: biblioteca C++17 reutilizable, tokens uint16_t; corpus vector de secuencias. Histograma denso uint64_t de 1024×1024 (8 MiB), stride fijo; scan row-major del vocabulario activo; compactación in-place. Coste aproximado por merge O(N_i + V_i² + 1024²), con N_i tokens restantes y V_i vocabulario activo. Baseline deliberadamente simple, no incremental.
- `data_bpe_cli train TEXT OFFSETS VOCAB MERGES_TSV`: trainer. TSV binario con LF, cabecera `id\tleft\tright\tcount`; count es frecuencia previa al merge (no cantidad de reemplazos). Identificadores ASCII decimales, mismo formato futuro para CPU y GPU. Las funciones encode y decode existen en biblioteca; CLI de exportación de splits queda para F02-T05.
- `scripts/train_bpe_cpu.py`: verifica manifiesto congelado, SHA256 de train.txt y offsets, identidad y hash de cada rango UTF-8; excluye separadores LF LF; no lee texto val/test. Invoca ejecutable y guarda `artifacts/bpe/cpu_seq/merges.tsv` y `report.json` sin reemplazar un directorio existente. `--verify-repeat` compara TSV exacto; no equivale a benchmark formal. El CLI directo valida estructura de offsets, no calcula SHA256 por sí solo: usar wrapper para DATA-Small.
- Tiempos por fase: histograma, argmax, compactación y entrenamiento completo (steady_clock); tiempo externo del subprocess incluye lectura y escritura. No comparar tiempos de distintos ámbitos. Benchmark formal y comparación cruzada pendientes. Ratio bytes/token calculado sobre tokens finales del train sin separadores.

## Validación de desarrollo

Linux diagnóstico sin header docente, CMake Release: 3/3 CTest (2 foundation, 1 BPE con 8 grupos de comprobaciones activas incluso en Release). El test BPE cubre empate, solapamientos, límites, round-trip UTF-8 y bytes arbitrarios, determinismo, rechazo de entradas/modelos inválidos, persistencia y offsets. Wrapper y CLI ejecutados sobre fixture sintético de 69 423 bytes, 3 documentos, 768 merges y vocabulario 1024; dos ejecuciones produjeron TSV idéntico. No se usaron datos reales del usuario; no se informa tiempo sintético como benchmark real. Prueba de emulación docente, Windows, entrenamiento real, comparación GPU y round-trip de splits reales aún pendientes.

## Reproducción Windows (Git Bash)

```bash
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF -DREQUIRE_COURSE_REFERENCE=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure -V
python -X utf8 scripts/train_bpe_cpu.py --verify-repeat
```

Conservar modelo y reporte fuera de Git y respaldar. No modificar DATA-Small V1. La evidencia de entrenamiento real se incorpora después de validación del usuario.
