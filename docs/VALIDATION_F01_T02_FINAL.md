# F01-T02 — Validación final (2026-12-11)
Fuente: salida de terminal del usuario en Windows. Política revisada, 25/25 pruebas aprobadas (2.571 s). Se verificaron los cinco hashes SHA-256 de los archivos reales en las dos ejecuciones (1 y 4 procesos). Los manifiestos completos difieren por tiempos y workers, correctamente.

## Corpus
85 documentos de entrada, 3 005 159 bytes; 71 conservados, 12 excluidos, 2 en revisión no incluidos; 2 861 180 bytes limpios (95.21% del volumen de entrada; 143.059% de la meta). La revisión recuperó 3 documentos y 45 849 bytes respecto de la línea base. No se reportaron descartes por duplicados exactos ni aproximados bajo la política aplicada.

Los leads y categorías mostrados confirman la relevancia de Club Blooming, Roy Keane y Estadio Presidente Perón. Bill Walsh corresponde a fútbol americano; Estadio es un concepto deportivo general. Ambos quedan fuera de los 71 conservados, con etiqueta review en el manifiesto. Blooming muestra avisos de neutralidad y referencias: pertinencia no equivale a veracidad. No se auditó el texto completo de cada artículo.

Fuente definitiva de limpieza: `data/processed/football_clean_reviewed/`; preservar línea base y raw. La división y validación del corpus para entrenamiento son F01-T03, pendientes. BPE definitivo solo sobre train.

## Benchmark
Windows, AMD, 16 procesadores lógicos, Python 3.11.9 (diagnóstico anterior de la misma máquina). 85 documentos, política revisada, 1 calentamiento y 10 repeticiones medidas por configuración (1, 2, 4 procesos). Once rondas reportadas OK. Se alterna el orden de configuraciones y se comprueba el fingerprint de artículos y decisiones fuera del cronómetro. El alcance de `processing_seconds` incluye preparación, arranque del pool y deduplicación serial; excluye E/S de disco y hashing de verificación.

| Procesos | Mediana preparación (s) | Mediana total (s) | Mín. total (s) | Máx. total (s) | Desv. estándar total (s) | Speedup total | Eficiencia (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.341849100 | 0.669570500 | 0.628766800 | 0.725998400 | 0.027733428 | 1.000000 | 100.0000 |
| 2 | 1.224349950 | 1.555346500 | 0.785044000 | 1.640565700 | 0.395619078 | 0.430496 | 21.5248 |
| 4 | 0.540599300 | 0.941940150 | 0.788077800 | 2.045215400 | 0.490834205 | 0.710842 | 17.7710 |

La versión secuencial fue más rápida y estable; 2 y 4 procesos aumentaron la mediana total un 132.29% y 40.68%, respectivamente. Hipótesis: overhead de spawn, serialización, granularidad y planificación; no se aisló causalidad. Decisión: usar un proceso para este corpus, mantener las versiones paralelas como comparación. No se generaliza a corpus mayores.

Evidencia cruda generada por el usuario: `docs/evidence/F01_T02_benchmark.json` (conservar intacta; contiene muestras y metadatos). Resumen de consola: `docs/evidence/F01_T02_final_reported.json`. El resumen no inventa muestras individuales. La validación del JSON local frente al resumen está pendiente al generar este paquete.

F01-T02: PASS técnico según salidas aportadas, pendiente commit y PR #3.
