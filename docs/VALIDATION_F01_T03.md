# F01-T03 — Validación real del split DATA-Small V1

Fecha: 2026-12-11. Rama: `feature/corpus-validation`. Base: merge PR #3 `6dca120`. Fuente de evidencia: salida Git Bash aportada por el usuario; no ejecución independiente sobre el corpus en el entorno de generación.

## Pruebas
- `python -X utf8 -m unittest discover -s tests/unit -p "test_football_*.py" -v`: 33/33, 3.157 s.
- `python -X utf8 scripts/split_football.py`: manifiesto generado.
- `python -X utf8 scripts/split_football.py --verify-only`: `PASS: all output bytes reproduced`. Los dos manifiestos impresos son semánticamente idénticos. El script compara los once archivos de salida y manifest.json.

## Resultados
Semilla 1337, 4096 distribuciones, índice elegido 3429. Los 71 documentos contienen 2 861 180 bytes de texto UTF-8; 2 861 316 bytes en los tres TXT incluyendo separadores LF LF.

| Split | Documentos | Bytes texto | Bytes TXT | % documentos | % texto |
|---|---:|---:|---:|---:|---:|
| train | 64 | 2575039 | 2575165 | 90.140845 | 89.999196 |
| val | 4 | 139562 | 139568 | 5.633803 | 4.877778 |
| test | 3 | 146579 | 146583 | 4.225352 | 5.123026 |
| Total | 71 | 2861180 | 2861316 | 100 | 100 |

Train conserva las ocho etiquetas temáticas. Val tiene cuatro etiquetas; test dos. Se comprobaron 460 pares inter-split, 0 duplicados exactos, 0 pares con Jaccard >=0.85 (shingles de cinco palabras). Jaccard máximo 0.11179154658981748 (page_ids 386572 y 4962750); contención máxima 0.41396176078257, no necesariamente el mismo par.

## Limitaciones y decisiones
- Las comprobaciones no excluyen fragmentos compartidos ni errores factuales. La contención elevada merece cautela al interpretar generalización. Val/test tienen pocos artículos; no son representativos de todo el dominio.
- Los archivos de offsets excluyen separadores y preservan los límites documentales para BPE. El tokenizer aprende solo train; los otros conjuntos se codifican con vocabulario congelado. La estrategia de ventanas de entrenamiento del modelo se definirá por separado.
- No se realizó benchmark de velocidad de split.
- `docs/evidence/F01_T03_split_reported.json` reproduce los valores JSON impresos por el usuario, no pretende ser una copia byte a byte del archivo local; verificar igualdad semántica antes de commit. No contiene textos completos. Los hashes reportados deben comprobarse con los datos locales.
- Conservar snapshots, corpus revisado, split y atribuciones en copia de seguridad fuera de Git.

Estado: PASS técnico, pendiente PR #4.
