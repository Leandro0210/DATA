# Handoff
DATA, entrega 2026-12-19. Fuente oficial PDF TinyLLM §§1–8 y commit fijo indicado en reference/upstream_manifest.json. Metodología: ZIP por tarea, Git Bash, commits/PR del usuario únicamente.
F00-T01 mergeado vía PR #1 (2ed9ceb). Windows 3/3, Colab T4 exit 0; conservar desglose Colab cuando sea posible.
F01-T01: adquisición real PASS según logs: 9/9 pruebas, 85 aceptados de 87 snapshots, 3005159 bytes preliminares. Ver VALIDATION_F01_T01.md y evidencia JSON. Verificar hashes locales antes del commit; PR y merge aún pendientes. Conservar data/raw/football/ íntegro fuera de Git y respaldarlo.
Siguiente: F01-T02 en feature/corpus-cleaning desde main actualizado. Limpiar UTF-8/NFC, caracteres invisibles, contaminación de otras modalidades, duplicados exactos y casi duplicados; revisar artículos sospechosos y medir bytes y temas. F01-T03 split determinista por documentos y validación. No entrenar BPE sobre corpus_preview.txt ni usar val/test en el entrenamiento de merges.
