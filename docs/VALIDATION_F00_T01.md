# Validación F00-T01
Validación técnica completada el 2026-12-11 en Windows y Colab según las salidas compartidas por el usuario. Pendientes: commit, PR y merge. El contenedor de generación ejecuta un diagnóstico CPU sin referencias (no equivale a aceptación completa); ver resultados abajo.

## Resultados del entorno de generación
- Linux / GCC 14.2.0: CMake CPU diagnóstico con REQUIRE_COURSE_REFERENCE=OFF, compilación Release y CTest: PASS, 2/2 (foundation.config y foundation.cli).
- data_info: head_dim=64; KV teórico batch 1 = 3145728 bytes. No es medición de memoria ni benchmark.
- Sintaxis Python, shell y celdas notebook: PASS.
- Función hash Git blob: PASS contra git hash-object; bytes alterados rechazados.
- Descarga de referencias y CTest emulación: NOT RUN (red directa no disponible).
- CUDA real: NOT RUN (nvcc no disponible).
- Colab y Windows: no ejecutados en el entorno de generación; ver evidencia del usuario abajo.
- No se valida todavía la inferencia ni el rendimiento.

## Resultados del usuario — 2026-12-11
### Windows
- Git 2.55.0.windows.5; Python 3.11.9; CMake 3.31.5; GCC MinGW 14.2.0; AMD, 16 procesadores lógicos.
- Importación y verify-only: PASS, 7 pinned course files.
- Primer build falló por ruta Unicode; después de mover a ruta ASCII y regenerar build, compilación PASS. Ver I004.
- CTest Release: foundation.config PASS (0.67 s), foundation.cli PASS (0.34 s), foundation.cuda_emulation PASS (1.06 s); total 3/3, 2.09 s.
- data_info: DATA 0.1.0 | foundation only; vocab=1024 d_model=256 layers=6 heads=4 head_dim=64 context=256 conv_width=4 window=0; theoretical KV bytes (batch=1): 3145728.
### Colab
- Tesla T4, 15360 MiB reportados; driver 580.82.07; nvcc 13.0.88; GCC 13.3.0; CMake 3.31.10; Python 3.13.18; Intel Xeon @ 2.00 GHz, 2 vCPU, MemTotal 13286932 kB.
- import_references.py --verify-only: exit 0.
- bash run_all_tests.sh --cuda: exit 0. El script usa set -euo pipefail y ejecuta builds/CTest CPU y CUDA con --no-tests=error; CMake incluye foundation.cuda_real en modo CUDA. No se compartió el desglose de CTest ni tiempos de Colab; conservar los logs completos en una próxima ejecución.
- environment.py: 2026-12-11T15:55:11.918947+00:00. Git rev-parse falló (128) por ejecutar desde ZIP sin .git; no afecta la validación de arranque.
- nsys, ncu y compute-sanitizer reportan versión 2025.3.1.0; disponibilidad de binarios verificada, ejecución de profiling/sanitizers aún pendiente.
- Evidencia: transcripciones del usuario, no mediciones independientes del asistente. No hay benchmarks de inferencia ni resultados de rendimiento todavía.
