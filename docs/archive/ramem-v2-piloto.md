# RaMem · Piloto de recuperación de la segunda versión

> Documento archivado. Las rutas de guiones que menciona existen en la etiqueta de git `slm-v4-run`.

[Resultados del piloto y recomendación](../../experiments/v2/reports/pilot-01/README.md)

El [protocolo de investigación](../ramem-v2.md) plantea dos preguntas. ¿Ayuda filtrar mensajes por autor, posición y fecha? ¿Pueden dos modelos pequeños elegir esos filtros sin entrenamiento adicional? El [notebook de comparación](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/RaMem_v2_01_retrieval_baseline.ipynb) evalúa recuperación. La calidad de la respuesta final queda para otro experimento.

## Reproducción

Desde la raíz del repositorio, con el entorno del proyecto activo, ejecutar `python experiments/v2/package_pilot.py`. El paquete `ramem-pilot.zip` contiene el código y los datos sintéticos congelados. Ejecutar el notebook en una sesión limpia de Google Colab con una T4. Subir el paquete a `/content` y habilitar un secreto de lectura de Hugging Face con acceso a FunctionGemma y EmbeddingGemma o proporcionar las dos carpetas de pesos de las revisiones fijadas. Al terminar, descargar `/content/ramem-results.zip` y liberar la sesión. El notebook anterior de entrenamiento es independiente.

Las pruebas locales solo requieren `uv run pytest experiments/v2/tests tests/unit/test_datasets.py` desde la raíz. Usan vectores de prueba deterministas. La inferencia y las comparaciones con modelos reales se ejecutan en Colab.

## Particiones y procedencia

La semilla 42 distribuye 840 historias de viajes ficticias. Cada historia tiene tres sesiones, 24 mensajes y una pregunta. Se combinan ciudades, importes, fechas, recomendaciones y cancelaciones. Las seis categorías tienen el mismo peso. Son posición, tiempo, autor, paráfrasis, consulta mixta y ausencia de evidencia o ambigüedad.

| Partición | Casos por categoría | Total | Uso |
|---|---:|---:|---|
| Entrenamiento, archivo `train` | 100 | 600 | Reservado para ajuste posterior |
| Desarrollo, archivo `development` | 20 | 120 | Comparación actual y análisis de errores |
| Prueba, archivo `test` | 20 | 120 | Evaluación futura con configuración congelada |

El [manifiesto](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/corpus/manifest.json) fija el orden, los identificadores y las huellas criptográficas mediante el algoritmo seguro de resumen de 256 bits (SHA-256). La semilla por sí sola no basta. Cada caso conserva origen, familia, plantilla, fecha local, historial, pregunta, identificadores de evidencia y un plan con su consulta parametrizada en lenguaje de consulta estructurado (SQL). En una búsqueda temática, la consulta devuelve candidatos y la selección por significado se hace después.

La referencia se construye a partir de la plantilla y los datos generados. No procede de anotaciones humanas. Las formulaciones cambian por partición y se repiten dentro de cada una. Los objetivos con evidencia tienen un único mensaje relevante. Por ello la recuperación completa coincide con la cobertura en este piloto. El dominio, el uso frecuente de nombres de ciudades y la poca variedad de plantillas limitan la generalización. Antes de un ajuste real, incorporar historias humanas revisadas y casos con varias evidencias.

## Auditoría de contaminación

La generación de origen y la copia final deben coincidir byte por byte. La auditoría compara cada par de particiones en ambas direcciones. Marca familias, plantillas, historiales, secuencias de dos mensajes, pregunta con evidencia y pregunta con consulta normalizada. Marca también una similitud de Jaccard de al menos 0,85 sobre secuencias de cinco palabras. El criterio semántico exige un coseno de al menos 0,92 tanto en la pregunta con su evidencia como en el historial. Se usa un codificador multilingüe con ventana de 512 unidades de texto.

La [primera auditoría](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/initial_audit.json) marcó nueve pares semánticos. Se sustituyeron solo las nueve historias de entrenamiento. La lista de exclusión queda en el generador. La auditoría final debe registrar cero alertas antes de inferir. La prioridad ante futuras coincidencias es prueba, desarrollo y después entrenamiento. Conservar la versión anterior y congelar una nueva versión tras sustituir las familias de menor prioridad.

La auditoría externa contrasta las preguntas y los fragmentos de dos mensajes con el borrador anterior en español, el conjunto de conversaciones largas LoCoMo y la evaluación de memoria prolongada LongMemEval. Solo registra conteos. El campo `semantic` de la matriz externa cuenta preguntas parecidas por sí solas. La similitud de intención entre historias independientes no implica que se haya copiado una conversación. Los conjuntos externos de evaluación nunca se proporcionan a los dos modelos de planificación.

Las cinco fuentes previstas para entrenamiento futuro están bloqueadas en el [manifiesto de datos](../../data/datasets_manifest.yaml). Tras revisar licencias y huellas, adaptar solo las particiones de entrenamiento al formato común. Agrupar las traducciones y variantes por origen antes de mezclar fuentes. Aplicar `audit.inspect` por fuente y por partición al conjunto unido, conservar ambas direcciones de cobertura y repetir sobre la versión procesada. Un candidato pendiente impide incorporar esa fuente. No se puede descartar contaminación desconocida en el preentrenamiento de terceros.

## Lectura de los resultados

Los dos modelos reciben la pregunta, la fecha y los dos últimos mensajes con la plantilla nativa de cada uno. Se comprueba una llamada única a la función de memoria. El programa valida sus argumentos y ejecuta lecturas parametrizadas en una base temporal aislada. Si hay un tema, la variante semántica ordena candidatos mediante EmbeddingGemma con 256 dimensiones y conserva similitudes de al menos 0,55. El umbral exploratorio se fija antes de medir. La variante SQL aplica solo las restricciones estructurales.

La referencia híbrida de la primera versión usa el adaptador de evaluación del proyecto. Se ordenan sus fragmentos y se conservan los primeros cinco identificadores de mensaje distintos. Esto puede recortar intercambios. Se comprueba el presupuesto de 2.048 unidades de texto con la estimación de cuatro caracteres por unidad de la primera versión. La consulta vectorial y la híbrida reciben la pregunta tal como lo hace el evaluador de recuperación. Ninguna variante genera una respuesta final.

- La cobertura mide la fracción de evidencia recuperada entre los cinco primeros mensajes. La precisión divide los aciertos por el número de mensajes entregados. Una búsqueda vacía con evidencia disponible recibe cero.
- La abstención se evalúa en los 20 casos sin evidencia. Un plan inválido falla incluso cuando no devuelve mensajes. Las filas con `fallback` miden por separado el uso de la recuperación híbrida al fallar la validación.
- Los intervalos del 95 % comparan diferencias emparejadas entre métodos con 10.000 remuestreos de familias. Los márgenes propuestos son cinco puntos de mejora estructural y hasta dos de pérdida en paráfrasis. Con solo 20 casos por categoría, una sola pregunta puede cambiar la cobertura de esa categoría en cinco puntos.
- Las dos redes usan precisión de 32 bits, lotes de ocho y hasta 128 unidades generadas sin muestreo. La latencia de cada fila suma la espera del lote completo y la búsqueda individual. El pico de memoria corresponde a la planificación. No equivale al coste de una petición individual ni incluye el índice persistente.

## Segundo piloto

El [segundo piloto](../../experiments/v2/reports/pilot-02/README.md) usa el constructor de contexto de producción para comparar V1 con consultas estructuradas. Incluye el corpus de revisión, el evaluador y el procedimiento para congelar y medir la prueba reservada.

## Comparación directa de V1 y V2 con FunctionGemma

El [informe de la prueba reservada](../../experiments/v2/reports/functiongemma-vs-v1/README.md) compara el constructor de contexto de V1 con FunctionGemma generando y ejecutando sus propios planes. La carpeta del informe contiene las mediciones y la configuración de esa ejecución.

## Índice de guiones por informe

Los guiones reproducen los informes enlazados. Cada informe indica las entradas, las salidas y los comandos de su estudio. Los análisis de arquitectura y cierre comparten carpeta porque usan las mismas funciones. Los experimentos nuevos siguen la [estructura común](../experiment_protocol.md).

| Informe | Guiones y datos que lo reproducen |
|---|---|
| [pilot-01](../../experiments/v2/reports/pilot-01/README.md) | `corpus.py`, `audit.py`, `plans.py`, `pilot.py`, `evaluate.py`, `external.py`, `package_pilot.py`, `RaMem_v2_01_retrieval_baseline.ipynb`, `initial_audit.json`, `corpus/` |
| [pilot-02](../../experiments/v2/reports/pilot-02/README.md) | `pilot2_corpus.py`, `pilot2_revision.py`, `pilot2_run.py`, `retrieval_pilot.py`, `pilot2_corpus/`, `pilot2_corpus_revised/` |
| [functiongemma-vs-v1](../../experiments/v2/reports/functiongemma-vs-v1/README.md) | `compare_functiongemma.py`, `trace_functiongemma.py`, `diagnose_functiongemma.py` |
| [functiongemma-diagnostico](../../experiments/v2/reports/functiongemma-diagnostico/README.md) | [`audit_functiongemma.py`](../../experiments/v2/reports/functiongemma-diagnostico/scripts/audit_functiongemma.py) |
| [functiongemma-entrada](../../experiments/v2/reports/functiongemma-entrada/README.md) | `input_experiment.py`, [`audit_input_experiment.py`](../../experiments/v2/reports/functiongemma-entrada/scripts/audit_input_experiment.py), [`audit_plan_capacity.py`](../../experiments/v2/reports/functiongemma-entrada/scripts/audit_plan_capacity.py), `topic_probe.py` |
| [recuerdo-tematico](../../experiments/v2/reports/recuerdo-tematico/README.md) | `topic_retrieval.py`, `analyze_topics.py`, `topic_stories.json` |
| [recuerdos-competidores](../../experiments/v2/reports/recuerdos-competidores/README.md) | `competing_memories.py`, [`analyze_competition.py`](../../experiments/v2/reports/recuerdos-competidores/scripts/analyze_competition.py) |
| [arquitectura-v2](../../experiments/v2/reports/arquitectura-v2/README.md) | `paired_architecture.py`, [`analyze_architecture.py`](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/scripts/architecture/analyze_architecture.py), `answer_pairs.py` |
| [cierre-v2](../../experiments/v2/reports/cierre-v2/README.md) | `planner_ablation.py`, [`analyze_ablation.py`](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/scripts/architecture/analyze_ablation.py) |
| [evidencia](../../experiments/v2/reports/evidencia/README.md) | `evidence_probe.py`, [`analyze_evidence.py`](../../experiments/v2/reports/evidencia/scripts/analyze_evidence.py) |
| [datos-modelos](../../experiments/v2/reports/datos-modelos/README.md) | `audit_squad.py`, [`audit_format.py`](../../experiments/v2/reports/datos-modelos/scripts/audit_format.py), `evidence_contract.py`, `evidence_cases.json` |
