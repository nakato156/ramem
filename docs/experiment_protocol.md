# Experiment protocol

Selection uses development data only. Trained modules use seeds 13, 42, and 2026, while paired
comparisons preserve example order. Each run must retain resolved configuration, code revision,
environment, dataset hashes, timings, predictions, and per-example errors. Release tests are run
only after a configuration is frozen.

CI validates schemas, policies and pure infrastructure without downloading benchmark rows. Scientific
metrics are produced only from versioned public or manually reviewed RaMem datasets downloaded by an
explicit experiment command.

## Memoria conversacional

Las comparaciones de ventana reciente, historial truncado, oráculo y recuperación usan exactamente
los mismos casos, generador, prompt y orden. Registrar IDs recuperados, chunks empaquetados, tokens
descartados, citas, latencia de recuperación, tiempo al primer token y salida completa. No seleccionar
dimensión, chunking, top-k y presupuesto sobre el holdout.

## Evaluadores aprendidos

Una métrica con juez LLM registra proveedor, modelo y revisión, prompt, ejemplos adaptados, idioma,
temperatura, caché y coste. Antes de usarla como gate debe compararse con etiquetas humanas y
conservar desacuerdos. Actualizar el juez o Ragas crea una nueva serie experimental; no se mezclan
scores entre versiones.

## Estructura de un experimento nuevo

Cada experimento vive en su propia carpeta. `experiments/slm-finetune/` es el modelo a seguir.

```
experiments/<nombre>/
  README.md     informe: decisión, tablas, límites y órdenes de reproducción
  params.yaml   modelos, revisiones, huellas y semilla
  generate.py   solo si hay que generar datos sintéticos
  prepare.py    solo si hay que construir datos
  train.py      ajuste, en Colab o en otra máquina con tarjeta gráfica
  benchmark.py  generación de respuestas y puntuación
```

1. Las variantes van en `params.yaml`, no en guiones nuevos.
2. Los resultados crudos van en `artifacts/<nombre>/` y se versionan con `dvc add` (Data Version
   Control, la herramienta que versiona datos y resultados). Los datos de entrada van en
   `data/processed/<nombre>/`. El nombre es el mismo en los tres sitios.
3. Cada ejecución guarda junto a sus resultados un archivo JSON con la revisión del modelo, la
   semilla, las huellas SHA-256 de entradas y guiones, el equipo y el commit de git.
4. Al cerrar el experimento se borran los archivos temporales y los guiones no se vuelven a editar.
   Un cambio es un experimento nuevo.

`experiments/v2/` es anterior a este estándar y está cerrado. La rama conserva sus informes. El código de
los experimentos cerrados y `dvc.yaml` están en las etiquetas de git `slm-v3-run` y `slm-v4-run`.
