# F01-T01 — Adquisición del corpus futbolístico
Base: PR #1 integrado, merge 2ed9ceb, commit 8a5d566; main limpio (evidencia de Git del usuario, 2026-12-11). F00 validado. F01-T01 implementado, pendiente descarga real. Requisito PDF §2: corpus público >=1 MB. Meta DATA-Small: 2 MB limpios (decimal). Se adquieren inicialmente 3 000 000 bytes de párrafos preliminares, no 3 MB de HTML, para dejar margen de limpieza. No contar separadores.

## Diseño y decisiones
D007: descubrimiento por semillas, búsqueda y categorías directas de ocho temas, intercalados round-robin, sin recursión ilimitada. Las consultas y categorías son candidatas, no una garantía de relevancia; F01-T02 revisará y filtrará. El mismo page ID no se encola dos veces. La cola se congela en candidates.json. Solicitudes secuenciales con pausa de 1.5 s, User-Agent identificable, maxlag=5 y reintentos limitados con backoff/Retry-After. No paralelizar la red por respeto a la fuente: el paralelismo se medirá en BPE y operaciones CPU/CUDA, no mediante saturación de la API.
D008: action=parse devuelve HTML, page ID y revision ID de la página consultada. Guardar el HTML exacto recibido y párrafos extraídos por documento mediante escritura temporal + replace. Las revisiones antiguas pueden renderizarse con plantillas cambiantes: el snapshot y su hash, no solo el oldid, son la fuente reproducible. Los datos crudos no se suben a Git.
D009: extracción preliminar conserva texto Unicode, excluye tablas, listas, referencias y navegación identificables. Deduplicación exacta SHA-256 de texto, mínimo 1000 bytes por artículo. F01-T02 añadirá normalización NFC, filtrado temático, secciones no pertinentes y casi duplicados; F01-T03 hará split determinista por documento y validación. Todavía NO entrenar BPE con corpus_preview.txt (incluye futuros documentos val/test).

## Ejecución (desde raíz)
```bash
python -X utf8 -m unittest discover -s tests/unit -p test_football_acquisition.py -v
python -X utf8 scripts/acquire_football.py --target-bytes 100000
python -X utf8 scripts/acquire_football.py --target-bytes 3000000
```
La segunda adquisición conserva la cola y los snapshots de la primera. No ejecutar simultáneamente dos procesos sobre la misma carpeta. Código 0: objetivo preliminar alcanzado; 2: objetivo no alcanzado (datos parciales conservados); 1: error; 130: interrupción. Repetir el mismo comando para reanudar. Si se agota la cola, ampliar fuentes en otro directorio, no cambiar la configuración de una cola existente.

## Artefactos locales (data/raw/football/)
- candidates.json: orden y procedencia de candidatos, hash de configuración.
- pages/<pageid>.json: snapshot HTML, texto preliminar y hashes, título, tema, categorías, idioma, fecha, enlaces de revisión e historial, licencia.
- articles.jsonl: registros aceptados sin HTML.
- corpus_preview.txt: párrafos concatenados, SOLO inspección.
- ATTRIBUTION.txt: licencia, transformaciones y enlaces de atribución por artículo.
- manifest.json: conteos, bytes, temas, revisiones, hashes SHA-256 de los archivos exportados y estado de objetivo.

Conservar toda la carpeta, no solamente el TXT. La licencia general es CC BY-SA 4.0, con posibles excepciones y requisitos adicionales por artículo. No descargar imágenes como dataset ni confundir corpus público con dominio público. Mantener avisos de licencia y atribución si se redistribuye texto derivado. Fuentes consultadas 2026-12-11:
- https://www.mediawiki.org/wiki/API:Etiquette
- https://www.mediawiki.org/wiki/API:Parsing_wikitext
- https://www.mediawiki.org/wiki/API:Categorymembers
- https://www.mediawiki.org/wiki/API:Continue
- https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits
- https://foundation.wikimedia.org/wiki/Terms_of_Use/es

## Validación y registro experimental
Pruebas offline con HTML y respuestas simuladas: 9 pruebas de extracción, UTF-8, integridad, deduplicación, reanudación, intercalado, paginación, errores y backoff. No son benchmarks. Descarga real, calidad temática, tamaño definitivo y distribución: NOT RUN al crear el paquete. El usuario debe enviar salida de tests, resumen manifest y muestras. No declarar corpus válido hasta F01-T03. Registrar cualquier 429, timeout, página omitida y cambios de fuentes; el tiempo de red no es una medición de speedup del motor.
