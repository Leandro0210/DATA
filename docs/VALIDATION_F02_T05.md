# F02-T05 — Validación real (2026-12-11)

Base main 0d1516c; rama feature/bpe-dataset-export. Windows MinGW Release, CTest 5/5 (1.64 s), Python 41/41 (5.004 s). Exportación, verify-only y exportación independiente PASS; cuatro manifiestos impresos equivalentes, ocho archivos y manifiesto idénticos byte a byte según terminal. 71/71 documentos reconstruidos. El manifiesto reconstruido con la serialización del exportador coincide con el SHA-256 reportado. Los binarios no se copiaron al entorno del asistente; el verificador permite confirmarlos localmente.

| Split | Documentos | Bytes fuente | Tokens | Bytes binarios | Ventanas contexto 256 + target | Encoding s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 64 | 2575039 | 872312 | 1744624 | 855928 | 0.9741183 |
| Val | 4 | 139562 | 48125 | 96250 | 47101 | 0.0572307 |
| Test | 3 | 146579 | 50949 | 101898 | 50181 | 0.0830246 |
| Total | 71 | 2861180 | 971386 | 1942772 | 953210 | 1.1143736 |

Formato plano uint16 little-endian. Sin tokens especiales. Los separadores LF LF de los textos fuente no se codifican; cada documento se codifica independientemente. Los offsets en unidades token permiten muestreo sin cruces; el entrenador F03 todavía debe implementarlo. Las ventanas válidas se calculan sumando max(0, longitud-256) por documento; no representan observaciones independientes. Val/test no intervienen en el aprendizaje del BPE.

Prompt: `La selección boliviana de fútbol` → `[445, 475, 98, 867, 275, 328, 102, 962]` → texto idéntico; 34 bytes, 8 tokens, 4.25 bytes/token.

Tiempos diagnósticos de una ejecución; no son benchmark formal. Encoding excluye E/S y carga del modelo. Reporte completo en docs/evidence/F02_T05_export_reported.json. SHA de manifiesto: b5c911a380ea025f293f75b9eadb12233c0fd2de8e57c1debab8e0e539ab4236. Mantener datos y perfiles fuera de Git, respaldar en Drive. TSAN CPU y benchmark formal de encoding pendientes. PR #9 pendiente; siguiente F03 entrenamiento y export de pesos.
