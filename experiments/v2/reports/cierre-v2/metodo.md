# Reproducción de la comparación final

La [primera ejecución](../arquitectura-v2/metodo.md) fija los cuatro conjuntos, los modelos y sus dependencias. Reutilizar en Google Colab el paquete de [preparación](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/package_pilot.py) desde la revisión `d4d2cae`. Añadir al archivo comprimido, respetando las rutas, `experiments/v2/reports/arquitectura-v2/resultados/run.json` y `experiments/v2/reports/arquitectura-v2/resultados/scores.jsonl`. El primer archivo contiene las huellas y el segundo las salidas originales del planificador. Solo se cargan EmbeddingGemma y el generador de RaMem. Los pesos se verifican antes de ejecutar.

Desde la raíz extraída, con las dependencias de [la ejecución](resultados/run.json), usar una tarjeta gráfica T4 y precisión de 32 bits.

```sh
export PYTHONPATH=src RAMEM_WEIGHTS=/content/weights RAYON_NUM_THREADS=4
python experiments/v2/planner_ablation.py smoke --smoke
python experiments/v2/planner_ablation.py smoke --answers /content/weights/generator
```

Comprobar la lectura de las llamadas nativas, los identificadores y la generación de los dos primeros casos de desarrollo antes del lote completo.

```sh
python experiments/v2/planner_ablation.py result
python experiments/v2/planner_ablation.py result --answers /content/weights/generator
```

La primera versión (V1) reconstruye el contexto original. La segunda (V2) recibe el plan previamente generado para esa misma pregunta. El programa comprueba las citas, la ventana reciente, los mensajes visibles y las entradas del generador contra el registro anterior. El control sin planificador (`neutral`) usa los valores predeterminados del contrato de búsqueda. Solo el control con evidencia anotada (`ideal`) usa las etiquetas para preparar el contexto. Conserva fecha, autor, formato, instrucciones y ventana reciente. Las preguntas que piden evidencia en este conjunto requieren un único mensaje y las demás reciben memoria adicional vacía.

El generador recibe juntas las tres condiciones de cada pregunta, con dos preguntas por lote y un límite de 128 símbolos por respuesta. Se reutilizan las respuestas de V1 de la comparación anterior. El criterio de valor, cita, truncamiento y versión rival se describe en el [método original](../arquitectura-v2/metodo.md). Un bloque de V1 puede contener varios mensajes y es más fácil acertar una cita de bloque que una referencia exacta a un mensaje. Una respuesta irrelevante ante una ausencia cuenta como falta de abstención.

Para recalcular desde la raíz con las [mediciones descargadas](resultados/scores.jsonl) y las etiquetas de [revisión](resultados/revision.csv), ejecutar `PYTHONPATH=src:experiments/v2 python experiments/v2/scripts/architecture/analyze_ablation.py`. Los intervalos usan 10 000 remuestreos de familias emparejadas, reiniciando la semilla 42 en cada contraste. Los intervalos secundarios son descriptivos. Se conservan las particiones conocidas, con fondo sintético compartido entre algunas historias. Se estudian 590 consultas, no 590 historias independientes.

Se verificaron los archivos descargados mediante sus huellas, los 72 archivos registrados en el manifiesto de fuentes, las entradas de generación y las revisiones del generador. Los dos casos iniciales reprodujeron sus identificadores en el lote. Los 590 pares reprodujeron el contexto medido de V1 y V2. Las 50 respuestas de V2 coincidieron literalmente con la ejecución anterior. Las etiquetas son una valoración asistida, sin validación humana. Se admitió como respuesta la cita textual completa que identifica la función de Ana Ríos en la mesa de lingüística. Tras una segunda revisión se aplicó el mismo criterio a los dos controles porque ambos reprodujeron la frase completa. Al excluir los encabezados copiados, ambos pierden ese acierto. Se contabilizó «sin recuerdos relevantes» como abstención y se indica por separado el impacto de esa decisión.
