# Handoff
DATA, entrega 2026-12-19. Fuente oficial PDF TinyLLM §§1–8 y commit fijo en reference/upstream_manifest.json. ZIP por tarea, Git Bash, commits/PR exclusivamente por el usuario.
F00-T01 mergeado PR #1 (2ed9ceb). F01-T01 mergeado PR #2 (2eac082), commit f4be3f1, 85 documentos, 3005159 bytes, 4/4 hashes exportados.
F01-T02 validado técnicamente, pendiente PR #3. Mantener intactos raw, línea base y corpus revisado. 25/25 pruebas, 71 documentos, 2861180 bytes, equivalencia 5/5 hashes, benchmark real de 1/2/4 procesos. Evidencia cruda de benchmark en docs/evidence/F01_T02_benchmark.json (no sobrescribir).
Siguiente F01-T03: entrada `data/processed/football_clean_reviewed/`, división determinista por documento 90/5/5, comprobar integridad, disjunción de IDs y hashes, duplicados y límites de documentos, balance temático, proporciones efectivas. BPE exclusivamente sobre train; no entrenar sobre corpus_clean.txt. Preservar snapshots y respaldar fuera de Git.
