# Scoreboard final — F10

Medianas aceptadas de los escenarios del docente, con configuraciones y sesiones originales. Tablas completas, todos los backends, spreads, ratios y fuentes: `docs/results/f10_t04/metrics.csv`, `speedups.csv`, `summary.json`. No se sustituyen los escenarios oficiales por los experimentos complementarios. Tiempo: ratio referencia/DATA; throughput: ratio DATA/referencia. Torch Compiled no disponible tras dos fallos reales; sin tiempos imputados.

| ID | Escenario | Unidad | DATA | Referencia | Ratio DATA | Estado |
|---|---|---|---|---|---|---|
| S1 | Decode entrenado B1 C32 / C256 | ms/token | CUDA-batch 0.519 / 1.171 | Torch-GPU 4.595 / 4.261 | 8.85× / 3.64× | PASS |
| S2 | Decode D1024 L12 C2048 B1 / B16 | ms/step | CUDA-batch 13.921 / 42.632 | Torch-GPU 8.541 / 32.938 | 0.61× / 0.77× | PASS |
| S3 | Prefill D1024 L12 full B1 N512 / N2048 | ms host-ready | CUDA-batch 315.877 / 2621.876 | Torch-GPU 56.714 / 364.393 | 0.18× / 0.14× | PASS |
| S4 | Atención N2048 full / W128 | ms | CUDA-opt 19.825 / 3.678 | Torch-GPU 3.940 / 3.797 | 0.20× / 1.03× | PASS |
| S5 | Top-p V1024 B1 / B64 | ms/step | CPU-seq 0.08147 / 5.55278 | Torch-GPU 0.56495 / 0.60147 | 6.93× / 0.108× | PASS |
| S6 | BPE train 768 merges | s | CUDA-opt 0.583005 | HF CPU 1.055522 | 1.81× | PASS |
| S7 | 16 clientes, FIFO / continuo | tokens/s | DATA FIFO 2006.727 / continuo 2505.399 | Torch FIFO 187.777 | 10.69× / 13.34× | PASS |

S2 latencia por paso compartido, no por token amortizado. S3 no es TTFT completo. S4 W128 tiene una ventaja pequeña, no prueba significancia. S6 HF no es semánticamente equivalente. S7 continuo vs FIFO cambia planificación; la comparación FIFO vs FIFO es más próxima. Pesos escalados aleatorios no son el modelo entrenado. El replay de prefijos iguales comprueba equivalencia sin retimar.

## Complementos finales (sesión independiente)

- F10-T04B1: cuatro trazas Nsight B1/B16 DATA/Torch, 156672 logits y 306 decisiones; NCU real. Tiempos instrumentados, no medianas.
- F10-T04B final: 256/512 merges (768 de sesión previa), encoding de 71 documentos, serving 1/4/16/64 y eventos CUDA QKV/FC1/FC2. Resultados completos en `docs/results/f10_t04_final/`, auditoría en `docs/VALIDATION_F10_T04B_FINAL.md`.
- La matriz `docs/REQUIREMENTS.md` conserva cobertura parcial cuando procede. PASS de S1–S7 no implica PASS de todos los requisitos.
