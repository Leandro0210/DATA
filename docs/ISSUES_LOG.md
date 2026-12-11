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
