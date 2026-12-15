# F11 — Entrega reproducible

Base experimental: `21d017e4257160de972fb171fc58a2de73b17622`, PR #41. El paquete final restaura esa revisión exacta para reproducir la evaluación; no incorpora tiempos nuevos a las tablas históricas. Estado del notebook: PASS, 15 etapas, verificado en Colab. Ver F11_VALIDATION.md.

## Preparación local

En el repositorio original (con pesos y corpus preservados), crear `feature/final-delivery` desde main y extraer el patch. Ejecutar:

```bash
python -X utf8 -m unittest discover -s tests/unit -p 'test_f11_delivery.py' -v
python -X utf8 scripts/f11_delivery.py pack --out "$HOME/Downloads/DATA_F11_DeliveryBundle.zip"
```

El empaquetador compara los 344 inputs de la fase experimental con la aceptación congelada. El ZIP incluye un mirror Git bare superficial del commit exacto de main (no un commit nuevo, ni credenciales), más los artefactos externos ausentes de ese commit. El origen del mirror local se elimina. Git fsck y SHA-256 protegen la integridad. El tamaño puede superar los paquetes de fases anteriores: incluye la evidencia histórica versionada. No subir este ZIP al repositorio; entregar por Drive con permisos limitados al docente/equipo.

## Colab

Abrir `notebooks/25_final_reproduction.ipynb`, elegir Tesla T4, cargar el bundle desde Drive (preferido) o desde el navegador. El notebook clona el mirror Git y verifica SHA-256 antes de añadir artefactos externos. No necesita un token GitHub. La copia del repositorio en Colab es de solo reproducción; no hacer push desde ella.

Etapas: entorno y versiones; recuperación 344 inputs; auditoría completa F10 final y regeneración F10-T04A; build CPU y GPU con `run_all_tests.sh --cuda`; pruebas Python; verificación greedy 50 contra Torch FP32 (tres prompts, cuatro backends propios, sin timing); demo concurrente real 1/4/16 clientes. Se conservan divergencias naturales si ocurren, comparando sólo prefijos iguales. El demo imprime resultados de ondas completadas y no pretende ser un benchmark formal.

Las tablas del informe se reproducen con los datos archivados, no con números nuevos de otra sesión. El programa no vuelve a entrenar los pesos ni repite el profiling o todos los experimentos. Para repetir mediciones independientes, consultar los notebooks 00–24 y los scripts/guías de fase; algunas fases fijan commits anteriores y sus bundles originales. Restauración y pruebas finales no garantizan igualdad de tiempos entre sesiones.

Guardar `DATA_F11_ColabEvidence.zip` en Drive y descargarlo. Si un paso falla, conservar el ZIP parcial y no marcar PASS. En caso de fallo previo a la restauración, conservar la salida de la celda. Informe PDF, demo grabada y auditoría final se cierran en esta misma rama; no hay otra fase experimental.
