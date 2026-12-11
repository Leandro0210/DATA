# Scoreboard inicial (sin resultados)
| ID | Escenario | Casos | Unidad | DATA | Torch-GPU | Torch-compiled | Ratio | Estado |
|---|---|---|---|---|---|---|---|---|
| S1 | Decode entrenado + sampling | B1 C32/256 | ms/token | — | — | — | — | NOT RUN |
| S2 | Decode escalado | D1024 L12 C2048 B1/16 | ms/token | — | — | — | — | NOT RUN |
| S3 | Prefill escalado | D1024 L12 N512/2048 | ms TTFT | — | — | — | — | NOT RUN |
| S4 | Atención | N512–2048 causal/window128 | ms | — | — | — | — | NOT RUN |
| S5 | Top-p 0.9 | V1024 B1/64 | ms | — | — | — | — | NOT RUN |
| S6 | BPE | 768 merges corpus; HF CPU | ms | — | N/A | N/A | — | NOT RUN |
| S7 | Serving | 16 clientes | tok/s | — | — | — | — | NOT RUN |
Tiempo: Torch/DATA. Throughput: DATA/Torch. En S6 comparar HF CPU y registrar diferencias semánticas; S7 distinguir baseline PyTorch estático y servidor. S1/S2 contexto máximo: separar medición de último paso válido de generación fuera de límite.
