# DATA — Decoder Architecture for Text Acceleration
Motor académico de inferencia Transformer en C++17/CUDA, especializado en texto futbolístico en español. Entrega: 19 de diciembre de 2026.

## Estado
F00-T01: infraestructura inicial. No contiene todavía tokenizador, modelo entrenado ni motor de inferencia. Las pruebas son de infraestructura, no resultados de rendimiento.

## Requisitos
Git, Python 3.9+, CMake 3.21+, compilador C++17 (GCC/Clang recomendado), CUDA Toolkit y GPU NVIDIA para el modo CUDA. Windows: Git Bash para comandos; CMake necesita un compilador instalado, no basta Git Bash. Para cuda_compat.h se recomienda GCC/Clang (Colab/Linux o MSYS2 MinGW-w64).

## Importar referencias y probar
```bash
python scripts/import_references.py
python scripts/import_references.py --verify-only
cmake -S . -B build -DUSE_CUDA=OFF -DREQUIRE_COURSE_REFERENCE=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```
En Colab/Linux con GPU:
```bash
bash run_all_tests.sh --cuda
```
`bash run_all_tests.sh` ejecuta CPU nativo y emulación; `--cuda` añade GPU real. Para diagnóstico sin referencias: CMake con REQUIRE_COURSE_REFERENCE=OFF (no constituye aceptación de F00).

## Documentación
- [Requisitos](docs/REQUIREMENTS.md), [arquitectura](docs/ARCHITECTURE.md), [roadmap](docs/ROADMAP.md).
- [Estado](docs/PROJECT_STATUS.md), [handoff](docs/HANDOFF.md), [scoreboard](docs/SCOREBOARD.md).
- [Referencias y procedencia](reference/PROVENANCE.md).

Los datos, checkpoints, binarios y perfiles pesados se guardan fuera de Git. Los resultados reales se registran junto con revisión, configuración y hardware.
