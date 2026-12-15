# DATA — Decoder Architecture for Text Acceleration

Motor académico Transformer en C++17/CUDA, especializado en texto futbolístico en español. Proyecto final de Computación Concurrente, Paralela y Distribuida (UCB Santa Cruz, diciembre de 2026).

**Estado:** F00–F10 implementadas y evaluadas; PR #41 (`21d017e`) cierra el hito experimental. F11: reproducción técnica validada en Tesla T4 (15/15 etapas). Informe final y documentación; grabación de la demo y entrega externa pendientes. La matriz de requisitos distingue cobertura aceptada, parcial y entregables pendientes; no equivale a cumplimiento universal.

## Qué incluye

- Corpus Wikipedia en español: 71 documentos, 2.861.180 bytes de texto; train/val/test por documento, sin merges entre documentos.
- BPE byte-level propio CPU secuencial, CPU multihilo, CUDA naive y optimizado; 768 merges, vocabulario 1024. Tokenizer y pesos se conservan fuera de Git con hashes.
- Modelo Transformer pre-LN con convolución causal depthwise, atención causal/sliding, MLP GELU, embeddings ligados; 5.077.504 parámetros, D256/L6/H4, contexto 256. Entrenamiento PyTorch, inferencia C++/CUDA FP32.
- Motor secuencial, multihilo y CUDA; caché KV e historial de convolución; greedy, temperature, top-k/top-p; servidor in-process con un dueño GPU, cola, mutex/CV, futures y continuous batching. Variante aislada de evaluación con B64.

## Comparación CPU vs GPU (Tesla T4)

Modelo entrenado D256/L6/H4/C256, FP32, F10-T01. Mediana de diez repeticiones; tiempos en ms para prefill y ms/token para decode. Los mejores tiempos de cada fila se resaltan en negrita. El prefill termina con logits disponibles en host; no es TTFT de usuario.

| Operación | CPU sec. | CPU MT2 | CUDA naive | CUDA opt. | Torch CPU | Torch GPU | MT2 / CUDA opt. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill N32 | 183.635 | 133.371 | 12.821 | **1.484** | 11.520 | 4.956 | 89.89× |
| Prefill N128 | 746.346 | 463.415 | 45.917 | **3.450** | 21.367 | 4.987 | 134.31× |
| Prefill N241 | 1425.390 | 870.106 | 86.316 | 8.333 | 38.578 | **5.008** | 104.41× |
| Decode N32 | 6.470 | 7.454 | 5.366 | **0.612** | 4.626 | 4.104 | 12.17× |
| Decode N128 | 6.768 | 7.793 | 5.809 | **0.882** | 4.879 | 4.084 | 8.84× |
| Decode N241 | 6.969 | 8.134 | 5.245 | **1.066** | 5.395 | 4.075 | 7.63× |

### Otros resultados medidos

| Experimento | CPU / referencia | DATA GPU | Ventaja DATA |
|---|---:|---:|---:|
| BPE 768 merges | CPU sec. 4.879 s | 0.583 s | 8.37× |
| Encoding 71 documentos | CPU sec. 3.149 MB/s | 11.656 MB/s | 3.70× |
| S1 decode C32, sampling | Torch GPU 4.595 ms/token | 0.519 ms/token | 8.85× |
| S2 escalado B16 | Torch GPU 2.059 ms/token | 2.664 ms/token | 0.77× |
| S3 escalado N2048 | Torch GPU 364.393 ms | 2621.876 ms | 0.14× |
| S7 FIFO, 16 clientes | Torch FIFO 187.777 tok/s | 2006.727 tok/s | 10.69× |

El servidor experimental (sin transporte de red) alcanza 5303.184 tokens/s en B64, con 193.125 MiB de caché KV + convolución y p95 de 169.807 ms. No hay baseline Torch B64 equivalente. S2 usa pesos aleatorios; S3 mide host-ready; HF pretokeniza de forma diferente. Torch Compiled no produjo una medición válida. Las sesiones no se mezclan. Ver [scoreboard](docs/SCOREBOARD.md) y [matriz de requisitos](docs/REQUIREMENTS.md).

### Correctitud y reproducibilidad

| Validación final | Resultado |
|---|---:|
| Inputs restaurados | 344/344 |
| Etapas Colab | 15/15 |
| CTests CPU / CUDA | 15/15 / 24/24 |
| Pruebas Python | 149/149 |
| Greedy contra PyTorch | 600/600 IDs |
| Logits comparados | 614 400 |
| Error absoluto máximo | 1.435e-5 |

Tres prompts, cuatro backends propios, FP32. Tolerancia absoluta + relativa: 0.001 + 0.0001 × abs(Torch). [Evidencia F11](docs/F11_VALIDATION.md).

## Reproducir

Requisitos: Git, CMake 3.21+, compilador C++17, Python 3.9+ (3.11+ recomendado), CUDA Toolkit y NVIDIA para pruebas GPU, NumPy/PyTorch/tokenizers para referencias. En Windows usar Git Bash y MinGW-w64; para GPU reproducible, Colab Tesla T4.

```bash
python scripts/import_references.py
python scripts/import_references.py --verify-only
bash run_all_tests.sh             # CPU y emulación
bash run_all_tests.sh --cuda      # CPU, emulación y CUDA real (Linux/Colab)
python -X utf8 -m unittest discover -s tests/unit -v
```

La entrega se restaura con [notebook 25](notebooks/25_final_reproduction.ipynb), a partir de `DATA_F11_DeliveryBundle.zip`. El paquete contiene un mirror Git superficial del commit aceptado y los artefactos externos fijados; no requiere acceso público ni compartir credenciales. Ver [guía de entrega](docs/F11_DELIVERY.md). Las tablas se regeneran desde evidencias archivadas; las pruebas y la demo se ejecutan nuevamente. Los notebooks 00–24 conservan la trayectoria de experimentación y comandos de cada fase.

```bash
python -X utf8 scripts/audit_f10_final_closure.py --repo
python -X utf8 scripts/consolidate_experiments.py --verify
```

No se usan bibliotecas de álgebra o primitivas GPU externas en los componentes propios; PyTorch y HF son referencias separadas. El servidor académico no expone transporte de red. El modelo genera texto estadístico, no respuestas factuales verificadas.

## Entregables

- [Informe final PDF](report.pdf): comparativas CPU/GPU, scoreboard, análisis, gráficos, bitácora y apéndices.
- [Notebook de reproducción](notebooks/25_final_reproduction.ipynb).
- Bundle externo `DATA_F11_DeliveryBundle.zip` (pesos, tokenizer y revisión fijada; no subir a Git).
- [Demo de tres minutos](docs/F11_DEMO.md): ejecución validada; grabación pendiente.

```bash
python -m pip install reportlab matplotlib
python -X utf8 scripts/audit_f11_closure.py
python -X utf8 scripts/build_final_report.py
```

## Navegación

- [Arquitectura](docs/ARCHITECTURE.md) · [Requisitos](docs/REQUIREMENTS.md) · [Roadmap](docs/ROADMAP.md)
- [Scoreboard](docs/SCOREBOARD.md) · [Dashboard offline](docs/results/f10_t04/dashboard.html) · [Resultados complementarios](docs/results/f10_t04_final/)
- [Bitácora](docs/EXPERIMENT_LOG.md) · [Estado](docs/PROJECT_STATUS.md) · [Referencias y procedencia](reference/PROVENANCE.md)
- [Entrega final](docs/F11_DELIVERY.md) · [Guion demo](docs/F11_DEMO.md)

Los artefactos originales y la evidencia se mantienen por SHA-256. Los resultados nuevos se identifican por sesión; no se sustituyen fallos históricos por resultados inventados.
