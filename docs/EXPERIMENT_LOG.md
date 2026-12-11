# Registro de experimentos
No existen mediciones científicas todavía. Las pruebas de arranque no son benchmarks.

## Plantilla para cada experimento
ID, fecha, pregunta, hipótesis, variable independiente, controles, commit, configuración, hardware, warmup y runs, raw data, resultado y figura, conclusión, siguiente decisión. Registrar resultados negativos y fallos también.

## F01-T01 — Validación exploratoria de adquisición (2026-12-11)
Pregunta: ¿se puede adquirir y reanudar un corpus futbolístico preliminar desde Wikipedia con el extractor? Hipótesis: alcanza objetivos de 100000 y 3000000 bytes manteniendo snapshots. Variable: objetivo de bytes; misma cola, configuración y máquina Windows. Una ejecución por objetivo, sin warmup: no es benchmark controlado. Resultado: 220419 bytes/2 documentos en smoke, 3005159 bytes/85 documentos al reanudar; 87 snapshots, 2 descartes por longitud, 0 duplicados exactos detectados. Pruebas offline 9/9. Evidencia: docs/evidence/F01_T01_acquisition.json. Conclusión: extracción y reanudación funcionan según salida; etiquetas no garantizan relevancia. Siguiente: limpieza y revisión temática. Figura/tablas para informe final pendientes de generar con resultados de F01-T02/T03.
