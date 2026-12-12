# F04-T02 — Sequential CPU mathematical operations

Base: `944cb3e` (PR #13). No modifica pesos, BPE ni entrenamiento.

## Contratos
- `cpu::Matrix`: activaciones densas row-major [N,D], dimensiones positivas, overflow comprobado. Vistas de pesos `TensorView` prestadas; no guardar tras mover/destruir el propietario. Las matrices movidas sólo deben reasignarse o destruirse.
- `embedding`: suma token y posición aprendida; admite offset de posición y rechaza IDs/rangos inválidos.
- `linear`: X [N,I] por W [O,I] transpuesta, sesgo opcional; acumulación float32. Sin bibliotecas BLAS.
- `layer_norm`: media y varianza poblacional por fila en dos pasadas; epsilon 1e-5, affine.
- `causal_conv`: convolución depthwise con padding izquierdo de width-1; orientación exacta del docente, sin mezclar canales.
- `softmax`: resta máximo, exp, normalización; rechaza entradas vacías/no finitas.
- `causal_attention`: QKV [N,3D], layout Q/K/V, cabezas contiguas; escala 1/sqrt(head_dim), claves hasta t inclusive, ventana 0 completa o últimas W posiciones. Scratch O(N), no matriz N*N. Sin KV cache todavía.
- `gelu_inplace`: fórmula exacta con erf; `add_inplace`: residual sin broadcasting. Las operaciones asumen activaciones finitas representables en FP32; no se promete estabilidad para magnitudes arbitrarias.

## Correctitud y reproducción
`data_cpu_ops_probe WEIGHTS TOKEN...` ejecuta el primer bloque y una LN/proyección tied diagnósticas (no es un forward completo). `scripts/generate_cpu_ops_reference.py` genera fixture mediante funciones PyTorch CPU FP32, con hashes del modelo original. Fixture congelada `tests/fixtures/cpu_ops_reference.json`, no regenerarla para ajustar los resultados; SHA LF fijado en `verify_cpu_ops.py`.

`scripts/verify_cpu_ops.py` usa sólo stdlib, ejecuta el probe C++, compara todas las formas y valores con |actual-ref| <= 1e-3 + 1e-4*|ref|, verifica hashes de los pesos y del manifiesto, registra error absoluto, RMSE y fracción de tolerancia. 6 casos: trained N=1/8, tiny_random N=1/10, tiny_window8 N=1/10. La última secuencia supera la ventana 8; los casos N=1 verifican la frontera inicial. El probe propaga las activaciones C++, no inyecta entradas ideales por etapa. Ocho grupos sintéticos adicionales comprueban formas, errores, bias, padding, estabilidad softmax, máscaras, escala, GELU y residual.

## Diagnóstico Linux
GCC 14.2.0, Release, CTest 6/6 en 0.36 s (sin header docente, emulación omitida), Python unit 41/41 en 5.603 s, prueba sintética UBSan PASS y compilación -Wall -Wextra -Wpedantic -Werror PASS. PyTorch 2.10.0+cpu, un hilo para referencia. 96 etapas / 100928 valores; max abs 6.67752808e-6. Reporte original `docs/evidence/F04_T02_ops_linux.json`.

## Pendiente Windows
`source scripts/use_mingw.sh`; configurar CMake Release USE_CUDA=OFF REQUIRE_COURSE_REFERENCE=ON; build; CTest (esperado 7/7); Python unit (41); `python -X utf8 scripts/verify_cpu_ops.py`. Reporte `docs/evidence/F04_T02_ops_windows.json` (no sobrescribe). No se necesita PyTorch. No hay benchmark formal, forward completo, KV cache, CUDA ni multihilo todavía.
