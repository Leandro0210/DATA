# F02-T01 — Validación CPU secuencial
Fecha: 2026-12-11. Evidencia: salidas Git Bash del usuario, transcritas en `docs/evidence/F02_T01_cpu_seq_reported.json`. No se ha ejecutado independientemente el corpus real en el entorno de generación.

## Correctitud
Windows GCC MinGW-W64 14.2.0, C++17 Release, CPU AMD 16 hilos lógicos (entorno previamente reportado). CTest 4/4, 0.23 s después de corregir PATH: config, CLI, emulación CUDA y BPE secuencial. Ocho grupos internos BPE: empate lexicográfico, conteo solapado y merge no solapado, límites documentales, UTF-8/NUL/256 bytes/prompt vacío, determinismo, modelos y argumentos inválidos, persistencia, offsets binarios y rangos inválidos. Python 33/33, 4.717 s. Los mensajes simulados HTTP 429/maxlag corresponden a tests exitosos, no fallos reales de adquisición.

## Entrenamiento real
Train DATA-Small V1: 64 documentos, 2 575 039 bytes excluyendo separadores, 768 merges, 1024 vocabulario, 872 312 tokens finales. Reducción de posiciones 66.1243%; 2.951970 bytes/token. Como uint16 LE sin metadatos ocuparían 1 744 624 bytes (32.2486% menos que el texto de entrada). No se midió aún un archivo binario real. `--verify-repeat` comparó bytes de merges, repeat_verified=true. SHA-256: `06fa2360b041dc44f703f641be76f52a8866b2dee01d29236e1ae97d08c04c10`. Guardar modelo íntegro local, verificar hash y copiar a `models/bpe/cpu_seq/merges.tsv` antes de commit. El ZIP no contiene el modelo real, solo evidencia reportada.

| Métrica (s) | Ejecución 1 | Ejecución 2 |
|---|---:|---:|
| Histograma | 2.2919273 | 2.2510300 |
| Argmax | 0.4445055 | 0.4306339 |
| Compactación | 0.6656362 | 0.6912164 |
| Entrenamiento interno | 3.4047464 | 3.3753018 |
| Wall subproceso | 7.7340390 | 3.4787185 |

Primera ejecución: histograma 67.3157%, argmax 13.0555%, compactación 19.5502%, resto 0.0786%. El histograma es el mayor coste interno. La media de dos entrenamientos es 3.3900241 s; no es benchmark formal (sin warmup controlado, solo 2 ejecuciones). Wall incluye costes externos al algoritmo; diferencia no aislada causalmente. Próxima implementación CPU multihilo: histogramas privados y reducción; exigir mismos merges y conteos, mismo hash y tokens de salida. Comparaciones finales en el mismo entorno, con warmup y diez repeticiones según protocolo.

## Incidencia I009
CTest inicialmente 3/4; BPE exit 0xc0000139, error de entrada de DLL. `where.exe` listó DLL de Git antes de MinGW; anteponer `C:/mingw64/bin` al PATH permitió test directo exit 0 y CTest 4/4 sin cambios en C++. No se identificó símbolo ni DLL concreta. Solución reproducible: `source scripts/use_mingw.sh` en Git Bash antes de compilar o ejecutar. Helper opcional, no cambia PATH global ni el algoritmo; Windows debe verificarlo. Si usa otro compilador, pasar ruta de su bin como argumento. No copiar DLL a Git.

## Estado
PASS técnico CPU secuencial; PR #5 pendiente. No se ha validado todavía backend CPU multihilo, CUDA BPE, exportación de tokens del dataset completo ni entrenamiento Transformer.
