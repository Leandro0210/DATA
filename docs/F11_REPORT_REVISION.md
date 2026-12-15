# F11 — Revisión del informe y README

El informe enfatiza CPU vs GPU mediante tablas comparativas de los seis backends, speedup CPU-MT/GPU, medianas y dispersión p05–p95 cuando existe. S2 diferencia paso compartido y token amortizado; los escenarios sin medición válida se dejan vacíos. Se preservan todas las secciones de la consigna, bitácora original, análisis y apéndices. No se cambian datos ni motores.

Corrección Windows: `sqlite3.Connection` como context manager maneja transacciones, pero no cierra la conexión. `contextlib.closing` garantiza el cierre antes de limpiar el directorio temporal. No se ignoran errores ni se altera la evidencia.

Construir desde el repositorio real con `python -X utf8 scripts/build_final_report.py`. El modo `--preview` excluye la bitácora y marca cada página como no entregable. El PDF de entrega debe generarse sin esa opción; el generador exige la bitácora original y rechaza fixtures. No se requiere una presentación; retirar `docs/DATA_Defensa.pptx` si quedó del paquete anterior. El manifiesto de cierre F11 se actualiza para los archivos revisados. `F11_PATCH_MANIFEST.json` es el registro histórico de la implementación inicial, no un manifiesto de README final.

La sección 8 de TinyLLM exige una demo de tres minutos del servidor con clientes concurrentes y métricas en vivo; la grabación queda pendiente. La reproducción técnica, auditoría y resultados previos no se repiten.
