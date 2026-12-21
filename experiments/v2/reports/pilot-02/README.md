# RaMem V2 · Segundo piloto de recuperación

La decisión por categoría queda pendiente de la revisión humana y la prueba reservada. El borrador contiene 120 preguntas de desarrollo y 180 de prueba reservada, con 20 y 30 preguntas respectivamente en cada categoría. Las seis categorías son posición, tiempo, autoría, paráfrasis, consultas mixtas y ausencia de evidencia o ambigüedad.

La [revisión del corpus y prueba provisional](revised/README.md) documenta las correcciones posteriores a la revisión con Claude.

## Resultados de desarrollo

La comparación se ejecutó en una GPU NVIDIA T4 de Google Colab con 120 casos históricos y 120 del nuevo borrador. Se descargaron y verificaron las 720 mediciones por pregunta y método. La sesión de Colab quedó apagada.

- La corrida histórica usó el conjunto de desarrollo del primer piloto. Para consultar sus resultados, ejecutar `git show 9652e7a:experiments/v2/reports/pilot-02/historical/README.md`.
- [Desarrollo del segundo piloto](development/README.md)
- [Auditoría exacta, léxica y semántica](audit.json)

Las 180 preguntas revisadas de la prueba reservada ya se han reutilizado en varias comparaciones. Las comparaciones sobre ellas se hacen en casos conocidos. En la categoría de ausencia o ambigüedad, el indicador de recuperación indebida excluye 8 preguntas ambiguas de desarrollo y 12 de prueba, y no mide la abstención en el texto de la respuesta.

La auditoría del borrador encontró cero coincidencias según sus umbrales al comparar ambas particiones entre sí y con el corpus histórico, en ambas direcciones.

En el nuevo desarrollo, la cobertura media por pregunta de las reglas subió del 70 % al 90 % en consultas mixtas y bajó del 80 % al 65 % en tiempo. En posición, los tres métodos recuperaron toda la evidencia de las 20 preguntas. La mediana de latencia fue de 84,4 milisegundos para V1 y de 1,8 para las reglas. En tiempo, las reglas dejaron cuatro mensajes indispensables fuera de la selección y cinco candidatos fuera del contexto final. Los planes de referencia conservaron esos cinco candidatos, que tampoco llegaron al contexto. Cada categoría incluyó cuatro familias de desarrollo con un conjunto de plantillas compartido. Las conclusiones de integración dependen de la prueba reservada.

## Corpus para revisión

- [Desarrollo](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/pilot2_corpus/development.jsonl)
- [Prueba reservada](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/pilot2_corpus/test.jsonl)
- [Manifiesto](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/pilot2_corpus/manifest.json)
- [Revisión de Claude y comprobaciones](revision-claude.md)

Cada línea de los archivos contiene una pregunta y su historia. Las sesiones se guardan desde cero y se muestran desde uno en las preguntas. `at` fija el instante de la pregunta junto con el desplazamiento horario y `zone` fija la zona para interpretar fechas locales. `evidence` lista los identificadores de los mensajes indispensables. En `need`, `evidence` indica que existen mensajes indispensables, `absence` indica que la historia carece de respuesta y `clarify` indica que la consulta necesita aclaración.

La persona que revise el corpus debe comprobar la intención, los mensajes indispensables y el plan de referencia. Debe incorporar preguntas de redacción propia en varios dominios. En el borrador, cada familia reúne cinco variantes de una historia. Si dos familias derivan de una misma plantilla, deben compartir su identificador de plantilla y pasar juntas a una partición. La persona revisora asignará `annotation_origin` con valor `human` a las anotaciones que valide o corrija y `query_origin` con valor `human` a las preguntas que redacte.

En `plan`, `null` delega la recuperación a V1. La acción `skip` indica ausencia de evidencia y `clarify` indica ambigüedad. Para buscar se pueden anotar la sesión explícita, el alcance relativo a la sesión actual, el autor, el orden, el límite y los días locales del intervalo. Si se incluye `semantic_query`, el evaluador usa la consulta completa de V1 para ordenar los mensajes que cumplen los filtros.

## Reproducción

El empaquetador del primer piloto incluye el evaluador y el borrador. En Colab se usa la revisión fijada de EmbeddingGemma para recuperación y la de MiniLM, un modelo multilingüe, para la auditoría semántica. Si se transfieren pesos desde una copia local verificada, `RAMEM_WEIGHTS` puede señalar al directorio que contiene `google/embeddinggemma-300m`.

    python experiments/v2/package_pilot.py

Desde la raíz del paquete extraído en Colab, instala las versiones de las bibliotecas de recuperación usadas durante la ejecución y deja disponibles las dependencias base del proyecto.

    python -m pip install transformers==4.57.6 sentence-transformers==5.2.3 lancedb==0.34.0 rich python-dotenv
    export PYTHONPATH=src
    python experiments/v2/pilot2_run.py historical piloto2-historico
    python experiments/v2/pilot2_run.py development piloto2-desarrollo

Para evaluar el corpus revisado, combine las 300 líneas anotadas en un archivo y vuelva a congelar las particiones. La semilla 42 y el manifiesto fijan la asignación. La auditoría cruza ambas particiones con las tres históricas y calcula el solapamiento en ambas direcciones. Resuelva las coincidencias antes de congelar la configuración y ejecutar la prueba reservada.

    python experiments/v2/pilot2_corpus.py corpus-revisado --annotations anotaciones.jsonl
    python experiments/v2/pilot2_run.py audit auditoria.json --corpus corpus-revisado
    python experiments/v2/pilot2_run.py freeze configuracion.json --corpus corpus-revisado
    python experiments/v2/pilot2_run.py test piloto2-prueba --corpus corpus-revisado \
      --audit auditoria.json --freeze configuracion.json

Cada ejecución guarda un archivo por pregunta y puede continuar en el mismo directorio con la misma configuración. El resumen incluye la mediana y el percentil 95 de latencia, diferencias emparejadas con intervalos del 95 % y ejemplos de ganancias y pérdidas. La evaluación usa la estimación de tokens del constructor de contexto de V1, con cuatro caracteres por token, una ventana reciente de 768 tokens y hasta cinco bloques con un presupuesto de 2.048 tokens de memoria.
