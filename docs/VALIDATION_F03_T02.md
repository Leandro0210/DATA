# F03-T02 — Validación

Base 3614f00, Tesla T4, AMP FP16, 19/19 pruebas Colab. Preflight 8 pasos, run desde cero 3000 pasos, 0 AMP skips. Test excluido.

| Paso | Train loss | Validation loss | Perplexity |
|---:|---:|---:|---:|
|0|—|6.984643722|1079.921596|
|250|5.582344183|4.118059850|61.439924|
|500|3.377966061|3.324172568|27.776006|
|750|2.751694715|3.124548566|22.749623|
|1000|2.352460295|3.133733153|22.959531|
|1250|2.009123126|3.246806300|25.708105|
|1500|1.684482509|3.425742888|30.745477|
|1750|1.391939412|3.634718287|37.891177|
|2000|1.128645217|3.833861411|46.240748|
|2250|0.915403167|4.021261907|55.771440|
|2500|0.757668921|4.199672854|66.664518|
|2750|0.646881053|4.336782873|76.461158|
|3000|0.564391420|4.447543216|85.416835|

Seleccionado paso 750 (mínimo entre evaluaciones); sobreajuste posterior. Loss train es promedio del intervalo, validation usa batches fijos. No ajustar con test.

162.179517 s acumulados reportados por trainer; 165.680193 s wrapper; 24 576 000 posiciones, no tokens únicos. Pico memoria PyTorch 733222912 bytes allocated, 824180736 reserved; no incluye todo el consumo CUDA. Una ejecución, no benchmark formal.

best.pt recibido y cargado con torch.load(weights_only=True, map_location=cpu), 100 tensores FP32 finitos con shapes y counts idénticos a auditoría, 5077504 parámetros, paso 750 y loss correctos. SHA-256: c7ed7cbfe363f8e5a400a0ece104261a1884218fa84ccc4b286c51d8f32b05e3. El checkpoint final no se recibió; su identidad es reportada. El corpus real y referencias faltantes se verificarán localmente por el usuario. No se repitió GPU ni evaluación de loss. No se recibió log Windows F03-T02.

Conservar best.pt en artifacts/training/f03_base_v1/best.pt y ckpt.pt en Drive. No versionar pesos.
