# Decisiones
- D001 (2026-12-10): fijar SHA upstream y verificar blobs; alternativa: rama móvil, descartada por reproducibilidad.
- D002: CMake CPU por defecto, CUDA explícito; emulación es tercera ruta diferenciada de CPU nativo y GPU real.
- D003: corpus Wikipedia es de 2 MB inicial; escalar solo tras medir; verificar licencias y atribución.
- D004: usar Config dinámica, validar divisibilidad y tamaño KV con overflow; no asignar memoria todavía.
- D005: importador de referencias, no copiar manualmente; permisos de redistribución pendientes.
- D006: usar el mismo smoke kernel con cuda_compat y nvcc; el caso 37/16 prueba bloque parcial.
