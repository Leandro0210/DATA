# F03-T01 — Validación del pipeline Transformer

Base 36a66b9. Windows: 10 pruebas aprobadas, 2 omitidas por falta de torch (12 descubiertas, 0.095 s). Cargador real: 872312 train tokens y 48125 val; 855928/47101 ventanas. Bundle de 24 archivos excluye test. Colab T4 15360 MiB, driver 580.82.07, CUDA 13.0, PyTorch 2.14.1+cu130; 12/12 pruebas (7.939 s), 7 referencias fijadas. Modelo oficial de 5077504 parámetros, FP32, batch 2, contexto 256, semilla 1337. Primer tramo hasta paso 2, reanudación hasta 4. Identidad, baseline, prefijo de historial y CSV coinciden.

| Paso | Train loss | Val loss | Perplexity | Posiciones procesadas |
|---:|---:|---:|---:|---:|
| 0 | — | 7.003827095 | 1100.838119 | 0 |
| 2 | 6.971266270 | 6.964178324 | 1058.045190 | 1024 |
| 4 | 6.942093134 | 6.918870926 | 1011.177655 | 2048 |

Mejor checkpoint observado: paso 4; descenso de perplexity 8.14%. No mide calidad definitiva: dos batches de evaluación, cuatro pasos y muestreo fijo con reemplazo. Tiempo acumulado reportado 0.700818571 s, no benchmark de throughput. AMP desactivado. El test sintético CPU verifica equivalencia con ejecución continua, pero el smoke oficial GPU sólo demuestra reanudación exitosa, no igualdad bit a bit frente a ejecución continua. Los hashes de ckpt.pt y best.pt se reportaron, pero no se recibieron los pesos; no se verifican sus bytes. No reutilizar pesos smoke para F03-T02.

Evidencia original: docs/evidence/F03_T01_ColabEvidence.zip (16 miembros), copias textuales en docs/evidence/F03_T01_colab/; resumen en docs/evidence/F03_T01_validation.json. El ZIP original preserva los bytes exactos, las copias textuales se verifican con LF normalizado para tolerar Git en Windows. Se verificaron los siete archivos de implementación incluidos en el bundle contra el ZIP distribuido, además de los hashes publicados del dataset. El verificador local comprueba los 24 archivos del bundle (incluidas referencias y dataset), evidencia y consistencia interna de métricas. No se repitió el entrenamiento GPU. Siguiente F03-T02: preflight AMP con batch 32 y entrenamiento nuevo de 3000 pasos, checkpoints persistentes, selección con validation; test reservado.
