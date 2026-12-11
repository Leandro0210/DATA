# F01-T03 — Dataset validation and deterministic split
Base: PR #3, merge 6dca120 (terminal del usuario). Entrada esperada: corpus revisado de 71 documentos y 2 861 180 bytes. Resultados reales del split pendientes.

## Procedimiento
1. Verificar los cuatro hashes del corpus raw y los cinco del corpus limpio, la política revisada y la correspondencia de IDs/revisiones. Reejecutar la limpieza secuencial y comparar artículos y decisiones byte a byte.
2. Asignar documentos completos por cuotas 90/5/5 mediante mayores restos (empate por orden train, val, test). Para 71, las cuotas son 64/4/3. Probar 4096 ordenaciones SHA-256 de seed:trial:page_id con semilla 1337. Exigir todas las etiquetas temáticas en train. Minimizar la suma de desviaciones absolutas de las proporciones objetivo de bytes; desempatar por mayor diversidad temática conjunta de val y test y menor índice de ensayo. Es una búsqueda determinista, no una garantía de óptimo global. No usar resultados del modelo para seleccionar el split.
3. Comprobar disjunción de page IDs, revision IDs, hashes y Jaccard de shingles de cinco palabras entre particiones; exigir Jaccard <0.85. Registrar máxima similitud y contención. No es prueba de ausencia de pasajes compartidos ni de exactitud factual.
4. Exportar train/val/test JSONL, TXT UTF-8 y offsets TSV (start_byte, length_bytes, SHA-256, page/revision ID). Los rangos excluyen separadores LF LF. El tokenizador deberá respetar estos límites al aprender merges y codificar. No usar val/test para aprender merges. No introducir tokens especiales fuera de los 1024 previstos.
5. Conservar atribución, índice de documentos y manifiesto de hashes. Una segunda ejecución verifica la reproducción exacta; no sobrescribe un destino existente que difiera.

## Reproducción
```bash
python -X utf8 scripts/split_football.py
python -X utf8 scripts/split_football.py --verify-only
```
Directorio: data/processed/football_small_v1 (ignorado por Git). Guardar manifiesto y respaldar raw, clean y split fuera de Git. La verificación de tamaños mínimos en tokens para train.py se hará tras encoding; tener bytes suficientes no demuestra tener secuencias suficientes.

## Pruebas y límites
33 pruebas acumuladas aprobadas en Linux sobre fixtures sintéticos (8 nuevas); verificar en Windows con datos reales. Solo 3/4 artículos de evaluación previstos: las métricas pueden depender del tema y de la longitud. Las etiquetas son heredadas de adquisición, no una anotación temática exhaustiva. La selección utiliza tamaños y etiquetas antes del entrenamiento; no consultar el test para ajustar el modelo.
