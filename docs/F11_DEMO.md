# Demo de tres minutos — DATA

**0:00–0:30.** Explicar problema y objetivo: ejecutar el mismo Transformer en CPU/CUDA, comparar con PyTorch, y atender múltiples solicitudes mediante un único dueño GPU. Enseñar el repo y el tokenizer/modelo entrenado.

**0:30–1:00.** Mostrar configuración de GPU y resultado de pruebas. Enseñar el scoreboard: DATA aventaja a Torch en decode entrenado de contexto corto, pero Torch gana en prefill escalado y decode D1024. No presentar al modelo como fuente de hechos.

**1:00–2:10.** En Colab, ejecutar la celda de demo (o el comando siguiente tras la compilación). El programa lanza clientes reales concurrentes 1/4/16 con el servidor original y cuatro slots; cada cliente hace solicitudes con prompts de fútbol, usando futures y continuous batching. Mostrar texto generado, TTFT, throughput, p50/p95, slots, bytes de caché y distribución del ancho de decode de cada onda. La métrica se imprime cuando termina la onda; no es streaming por token.

```bash
python -u scripts/f11_delivery.py demo --root . --out /tmp/data_demo
```

Crear primero `/tmp/data_demo`; necesita la compilación `build-cuda` y los pesos/tokenizer originales. En Colab, si se ejecuta desde el notebook, el script está en `/content/f11_delivery.py`, y se usan las rutas `ROOT` y `DEMO_OUT` de la celda. Estos resultados son diagnósticos en vivo; no reemplazan medianas formales.

**2:10–3:00.** Explicar que las 64 secuencias se midieron en una variante aislada, no en el servidor original. Mostrar resultados de Nsight y la conclusión: el batching amortiza las proyecciones lineales, mientras que atención depende de la historia de cada secuencia. Cerrar con limitaciones: Torch Compiled no tuvo timings válidos, PCIe y TTFT no tienen cobertura universal, generación no tiene garantía factual.
