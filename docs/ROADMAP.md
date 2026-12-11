# Roadmap (diciembre 2026)
| Fecha | Fase | Salida crítica |
|---|---|---|
| 10 | F00 | Base, referencias, CPU/compat/CUDA smoke, Colab |
| 11 | F01/F02 | Corpus ≥1 MB y BPE CPU determinista |
| 12 | F02/F03/F04 | BPE GPU exacto, entrenamiento, export aleatorio e inicio CPU |
| 13 | F04/F05/F06 | Loader/forward CPU, CPU-mt, primeras pruebas CUDA |
| 14 | F06/F07 | Forward CUDA naive, parity, empezar optimización |
| 15 | F07/F08 | KV/conv history, sampling, generación, atención optimizada |
| 16 | F09 | Cola, scheduler, batching real, pruebas concurrencia |
| 17 | F10 | Scoreboard, perfiles, roofline, pendientes |
| 18 | F11 | Informe, notebook, auditoría, demo |
| 19 | Entrega | Defensa |
Ruta crítica: corpus → tokenizer GPU → entrenamiento/export → inferencia entrenada → servidor → evaluación. En paralelo: export aleatorio → CPU/GPU → pruebas; benchmarks largos se guardan desde que cada backend es válido. El plan es agresivo; P0 precede a mejoras extra, no se fabrican resultados ni se garantiza cobertura total.
