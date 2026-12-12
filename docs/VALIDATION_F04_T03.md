# F04-T03 — Validación del Transformer CPU secuencial

Base merge `0c5c45f`. Windows MinGW Release reportado por terminal: CTest 8/8 (2.54 s), Python 41/41 (3.289 s), verificador real PASS. Linux diagnóstico: CTest 7/7, Python 41/41, UBSan sintético y warnings estrictos PASS. La diferencia de CTest se debe a la emulación CUDA no disponible en Linux de diagnóstico.

| Métrica | Windows | Linux |
|---|---:|---:|
| Vectores de referencia (15 oficiales + 14 prefill) | 29 | 29 |
| Logits | 29696 | 29696 |
| Error absoluto máximo | 1.3337329100693296e-5 | 1.0537329100693296e-5 |
| Argmax coincidente | 29/29 | 29/29 |

Los 14 hashes fuente (normalizados LF) y los 10 hashes de artefactos coinciden con ambos reportes y las fuentes/artefactos locales auditados. Se comprobaron identidad de casos, argmax de referencia, RMSE y fracción de tolerancia. Cada plataforma reportó determinismo, prefijos causales y última fila exactos para los tres modelos; cinco prompts inválidos rechazados por modelo. Atol=1e-3, rtol=1e-4, sin ajustes.

Auditoría adicional Linux independiente PyTorch CPU: 327680 logits completos a contexto máximo, max abs 1.431770019522105e-5. No se repitió esta auditoría completa en Windows. Para el prompt futbolístico de ocho tokens se recuperó la salida Windows de 1024 logits directamente del terminal y se ejecutó el binario Linux: error máximo entre plataformas 4.7699999985439945e-6, argmax 263 en ambos, idéntico al primer token greedy congelado en F03. Los dos vectores y sus métricas están en la metadata de validación.

Conservar `F04_T03_forward_windows.json` original; la metadata copia semánticamente su JSON reportado, no reconstruye todos los logits Windows de los 29 casos. El verificador comprueba también el hash del ejecutable Windows en la máquina original. No es un benchmark, no hay KV cache persistente ni generación completa en C++. PR #15 pendiente; siguiente F04-T04: cache K/V, historial conv, decode incremental, paridad greedy.
