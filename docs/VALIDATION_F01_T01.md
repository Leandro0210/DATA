# F01-T01 — Validación de adquisición real
Fecha: 2026-12-11. Evidencia: salida Git Bash aportada por el usuario. Base main 2ed9ceb (PR #1). Rama feature/football-acquisition. No se ha realizado aún el commit de F01-T01.

## Pruebas y adquisición
- Windows, Python 3.11.9 según diagnóstico F00. unittest: 9/9, 0.361 s. Los mensajes 429/maxlag corresponden a pruebas simuladas, no a fallos observados en Wikipedia.
- Smoke real: 2 artículos, 220419 bytes, objetivo 100000 alcanzado; 35 solicitudes (incluye descubrimiento), 736 candidatos.
- Reanudación: 85 solicitudes adicionales, 87 snapshots totales, 85 documentos aceptados, 2 excluidos por longitud, 0 duplicados exactos detectados, 3005159 bytes de texto preliminar (meta 3000000 alcanzada).
- Temas asignados: 11 cada uno en fundamentos, clubes, selecciones, competiciones, jugadores, entrenadores y táctica; 8 Bolivia. No implica equilibrio en bytes ni relevancia confirmada.
- Muestras: Historia del fútbol, Real Madrid, selección española, Copa Mundial, Maradona, Bielsa, fútbol total, selección boliviana. Se observan caracteres invisibles y espacios de puntuación irregulares.
- El manifest impreso declara hashes de cuatro archivos. Ver evidencia JSON; sus bytes reales no se recibieron en el chat, por lo que se requiere recomputar hashes localmente antes del commit.

## Incidencia temática
Se identificaron títulos ajenos al fútbol asociación: Fútbol americano, Fútbol australiano, Posiciones de fútbol americano, Selección de fútbol americano de México, Fútbol de reglas internacionales y Knute Rockne. Bill Walsh, Estadio, fútbol sala y playa requieren revisión de alcance. Las etiquetas de descubrimiento no equivalen a clases verificadas. No alterar los snapshots crudos; aplicar reglas explícitas y revisión en F01-T02.

## Gate
Adquisición real y reanudación PASS según salida. Verificación independiente de archivos locales pendiente hasta ejecutar el comando de hashes. Corpus limpio >=2 MB, casi duplicados, licencia por documento, split y validez del corpus para BPE: pendientes. No hay benchmark controlado de red ni de rendimiento del motor. No entrenar con corpus_preview.txt. Conservar todos los snapshots en almacenamiento persistente.
