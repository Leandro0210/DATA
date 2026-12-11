# Estado
Inicio: 2026-12-10. Actualización: 2026-12-11.
- F00-T01: PASS técnico, PR #1 integrado (2ed9ceb; 8a5d566). Windows CTest 3/3; Colab T4 script exit 0, desglose no registrado.
- F01-T01: PASS, PR #2 integrado (2eac082; f4be3f1). Windows 9/9; 85 documentos, 3 005 159 bytes, 4/4 hashes verificados.
- F01-T02: PASS, PR #3 integrado (6dca120; 6f0b70b). 25/25 pruebas, 71 documentos y 2 861 180 bytes, 5/5 hashes iguales. Evidencia de 30 mediciones verificada por usuario.
- F01-T03: PASS técnico según terminal Windows: 33/33 pruebas (3.157 s), 71 documentos, 2 861 180 bytes, split 64/4/3, 460 pares inter-split, 0 duplicados exactos o casi duplicados según umbral Jaccard 0.85; verify-only PASS. PR #4 integrado (c5d0d96; 559cbf2), manifiesto y 11/11 hashes verificados por usuario. Dataset `data/processed/football_small_v1/`. Evidencia: `docs/evidence/F01_T03_split_reported.json`. F01 completa e integrada. BPE aprende exclusivamente rangos train.
- F02-T01: PASS técnico, PR #5 pendiente. Windows CTest 4/4, Python 33/33; 64 documentos, 2575039 bytes, 768 merges y 872312 tokens finales; entrenamiento 3.4047464 y 3.3753018 s, hash idéntico. I009 mitigada con PATH MinGW. Evidencia: docs/evidence/F02_T01_cpu_seq_reported.json. Modelo real debe guardarse y verificarse antes de commit.
- F02-T02–F11: pendientes; no hay todavía backends paralelos, dataset tokenizado, pesos, inferencia ni servidor.
