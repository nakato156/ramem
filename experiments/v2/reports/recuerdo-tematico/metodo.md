# Cómo reproducir el diagnóstico de recuerdo temático

## Datos y límites

Las [doce historias sintéticas](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/topic_stories.json) son familias de desarrollo independientes del piloto anterior. Cada una contiene una propuesta personal escrita por el usuario. El [ejecutor](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/topic_retrieval.py) genera cuatro versiones. En las primeras tres la propuesta está en español, traducida al inglés o expresada indirectamente en español. En el control se sustituye por un mensaje ajeno al tema. Se mantienen los otros 41 mensajes, entre ellos un distractor del usuario con vocabulario similar y una sugerencia del asistente sobre el tema. Se varía la posición con semilla 42.

Cada versión recibe cinco preguntas sobre la misma idea. Se pregunta en español literal, por paráfrasis, con erratas, mezclando español e inglés y en inglés. Hay 12 familias, no 240 observaciones independientes. El idioma de la pregunta y el del recuerdo se cruzan. Las erratas afectan a veces a varias palabras. El resto del historial comparte material de relleno entre temas. Las historias no recibieron validación humana. Este ensayo no modifica las particiones anteriores ni se utiliza como prueba independiente de integración.

## Comparación

La primera versión (V1) usa el constructor de contexto de producción con sus bloques, exclusiones y dos mensajes recientes del usuario en el texto de búsqueda. Los controles reciben el autor correcto, buscan en todas las sesiones anteriores y utilizan la pregunta completa. Se excluyen los seis mensajes de la sesión activa ya visibles en la ventana reciente. Quedan 18 candidatos del usuario. Nunca se usa el identificador de evidencia para elegir candidatos.

- La búsqueda léxica usa el índice de texto en español de LanceDB.
- La semántica ordena por producto escalar de vectores normalizados de 256 dimensiones de EmbeddingGemma. Se comparan los cinco primeros sin corte y con mínimos de 0,25, 0,35, 0,45 y 0,55.
- La híbrida usa la fusión nativa por rango recíproco de LanceDB sobre los mismos mensajes individuales.
- V1 y los controles pasan por el mismo empaquetador. Se permiten cinco bloques y 2048 unidades de texto adicionales. Un bloque de V1 puede incluir más de un mensaje. Se informan los mensajes completos visibles. Las diferencias frente a V1 mezclan la agrupación, el autor y el texto de consulta. La comparación entre controles aísla mejor el método de búsqueda.

Los controles de calibración se calculan sobre las trazas verificadas. Para cada familia se fija un corte en las once restantes que maximiza el promedio de cobertura y proporción de ausencias sin memoria. Se prueba de 0 a 1 cada 0,01 y se desempata a favor del valor más alto. Un control exige que cada resultado supere el mínimo de similitud. Su corte por mensaje se calibra considerando si el mensaje anotado entre los cinco primeros superó el corte, con la familia excluida. Otro entrega los cinco primeros solo si la diferencia entre el primero y el segundo alcanza el mínimo. Estos valores son exploratorios. La decisión de puntuar por igual los dos tipos de acierto no presupone que sus costes sean iguales en producción.

## Reproducción

Preparar el paquete con [package_pilot.py](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/package_pilot.py) y añadir `experiments/v2/topic_stories.json` al archivo comprimido en esa misma ruta. Verificar las huellas, los pesos de EmbeddingGemma y las dependencias de la [ejecución](resultados/run.json). En Google Colab, desde la raíz del paquete, ejecutar los dos controles iniciales y revisar la salida antes del lote completo.

    PYTHONPATH=src python experiments/v2/topic_retrieval.py smoke --smoke
    PYTHONPATH=src python experiments/v2/topic_retrieval.py result

Descargar los archivos de configuración y mediciones de `result` en la carpeta de resultados de este informe y guardar las mediciones de `smoke` como `smoke.jsonl`. El [análisis](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/analyze_topics.py) se regenera localmente desde la raíz del repositorio.

    PYTHONPATH=src python experiments/v2/analyze_topics.py

En el [detalle por pregunta](resultados/detalle.csv), un uno en las columnas de métodos significa que se recuperó la evidencia en los ejemplos positivos o que se añadió alguna memoria en los controles negativos. El solapamiento cuenta palabras distintas de cuatro o más caracteres compartidas con el recuerdo. Los intervalos del [resumen](resultados/resumen.json) remuestrean 12 familias completas 10 000 veces con semilla 42. Para los cortes aprendidos condicionan en las predicciones ya calculadas, sin repetir el ajuste.
