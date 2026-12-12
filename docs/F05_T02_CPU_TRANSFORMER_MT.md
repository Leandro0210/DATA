# F05-T02 — Transformer multihilo y KV cache

Base: PR #17, main b05c463. No se cambian las primitivas F05-T01 ni el motor secuencial. `mt::Ops` ejecuta proyecciones, LN, conv, atención, GELU y residual. Para decode cacheado, cada cabeza tiene su vector temporal de puntuaciones privado; las regiones de salida no se solapan. La convolución incremental se distribuye por canal y el historial se actualiza después de la barrera. Los buffers K/V son token-major y tienen idéntica capacidad que CPU seq. Copias del cache y control de posición permanecen secuenciales. Se mantiene el orden de las acumulaciones FP32.

El pool es prestado y persistente; estados independientes pueden compartir pool y pesos inmutables. Un estado no admite uso simultáneo. Las operaciones del pool se serializan entre productores; no hay continuous batching. Se conserva el límite de contexto y la convención de que la última predicción no se consume.

CLI: `data_cpu_transformer_mt_cli WEIGHTS WORKERS forward|prefill TOKEN...`, o `WEIGHTS WORKERS trace|greedy COUNT TOKEN...` (COUNT en trace = longitud inicial).

## Validación

Linux Release, GCC 14.2.0, 10/10 CTest, 41/41 Python, compilación estricta de nuevas unidades, UBSan y TSAN sintéticos. 45 combinaciones de 5 workers, 3 anchos de conv y 3 ventanas, incluyendo estados concurrentes, todos los splits de la fixture, reset, invalidaciones y greedy. La emulación del curso no se ejecutó por ausencia del header local.

Verificador stdlib `scripts/verify_cpu_transformer_mt.py`: cinco configuraciones 1/2/4/8/16, 29 vectores stateless y 49 cacheados por configuración, 390 vectores y 399360 logits frente a PyTorch y seq. Max abs PyTorch 1.3395129395021854e-5; seq exacto. Adicionalmente tres matrices completas por configuración, 1638400 logits exactos frente a seq, repetición exacta. 80 greedy y 1855 tokens exactos. 30 entradas CLI inválidas rechazadas. Los archivos originales F03 están fijados por hash. No se modifica la tolerancia 1e-3/1e-4. Evidencia Linux en docs/evidence/F05_T02_transformer_mt_linux.json y F05_T02_tests_linux.json.

Windows: compilar con MinGW Release y REQUIRE_COURSE_REFERENCE=ON; ejecutar CTest, Python unit y verificador (reporte por defecto F05_T02_transformer_mt_windows.json). Conservar reporte y ejecutables originales hasta auditoría. Sin benchmarks; TSAN no demuestra ausencia universal de carreras. F05-T03 medirá escalabilidad, además de cubrir TSAN pendiente de BPE.
