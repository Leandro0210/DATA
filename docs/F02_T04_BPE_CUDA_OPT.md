# F02-T04 — CUDA optimizado
Base: PR #7, merge 10a294f. Backend naive intacto.

- Histograma de stride activo v, memset v*v, agrupación de claves iguales dentro de warp con ballot y match_any (SM >=70). Argmax empaquetado con índice de stride fijo para desempate idéntico.
- Reducción warp shuffle, scan inclusivo por warp y totales de warps; scan jerárquico de totales de bloque. Scatter incorpora offset del bloque sin materializar scan global de nivel cero.
- Los runs de tokens iguales conservan el marcado secuencial por propietario de naive. No hay CUB/Thrust. Se conservan transferencias y sincronizaciones por etapa para medir tiempos comparables.
- Bench formal con CPU seq, MT-1, MT-2, CUDA naive, CUDA opt; diez mediciones + calentamiento cada uno, semilla 1337, mismo host, mismos hashes y conteos. Speedup vs CPU y vs naive. Profiling opcional posterior mediante nsys; no se afirma aceleración antes de medir.
- Requiere T4, CMake Release SM75. Windows: USE_CUDA=OFF; Colab: notebook 02. Sanitizers sobre casos de prueba, no garantía general.
- Pendiente compilación nvcc, ejecución CUDA real y benchmark.
