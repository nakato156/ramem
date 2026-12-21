# RaMem, segunda versión (V2) · Recuperación de conversaciones mediante consultas

**Estado** — Existe una implementación experimental de la segunda versión (V2) con FunctionGemma. La primera versión (V1) sigue activa por defecto. El [informe de la comparación emparejada](../experiments/v2/reports/arquitectura-v2/README.md) distingue lo implementado de las alternativas de investigación descritas abajo.

El [plan de datos, entrenamiento y modelos intercambiables](../experiments/v2/reports/datos-modelos/README.md) registra la auditoría de particiones, el contrato experimental y los candidatos para la tarjeta local.

El [experimento de cierre](../experiments/v2/reports/cierre-v2/README.md) encontró que la mejora de recuperación se conserva al retirar el planificador. Antes de considerar el despliegue hay que mejorar la selección de evidencia, la fidelidad de las citas y la abstención. El [diagnóstico del generador](../experiments/v2/reports/evidencia/README.md) demuestra que localizar una cita literal todavía permite respuestas sin respaldo.

Para probarla en una conversación, configura la ruta del archivo de configuración en `RAMEM_CONFIG` y añade estas claves a la sección de recuperación.

```yaml
retrieval:
  architecture: v2
  planner_device: cuda
  timezone: America/Lima
```

El ejemplo usa una tarjeta gráfica compatible con CUDA, la plataforma de cómputo de NVIDIA. Por defecto, el planificador usa el procesador central (`cpu`) y la hora universal coordinada (`UTC`). Requiere PyTorch, Transformers y acceso a la revisión fijada de `google/functiongemma-270m-it`. El primer turno carga los pesos. Ante un error de carga del modelo o una llamada inválida, el constructor puede volver a V1. La opción se aplica al contexto de la conversación. La búsqueda manual y las respuestas con recuerdos elegidos por el usuario conservan su comportamiento.

Véase el [registro de hallazgos y decisiones de arquitectura](ramem-v2-hallazgos.md) para conocer los resultados y los límites de la propuesta.

El [piloto reproducible](archive/ramem-v2-piloto.md) documenta las particiones, las comprobaciones de contaminación y la comparación sin ajuste fino.

## Qué queremos comprobar

Cuando alguien pregunta «¿qué te dije al inicio?», la pista útil es la posición del mensaje y quién lo escribió. Cuando pregunta «¿cuánto podía gastar?» después de haber escrito «mi tope son 800 soles», la pista es el significado. Una consulta que solo busque la palabra «gastar» también perdería la evidencia.

La [primera versión (V1)](architecture.md) ya combina búsqueda por significado y por palabras en LanceDB. Conserva los mensajes originales en SQLite. V2 propone añadir un modelo pequeño que traduzca la petición a una consulta en lenguaje de consulta estructurado (SQL), directamente o mediante un plan que RaMem convierte en SQL. El generador de respuestas seguirá recibiendo mensajes originales con citas. El primer experimento cambia únicamente la recuperación.

**Hipótesis principal.** Con el mismo historial y espacio de contexto, añadir consultas por autor, orden y fecha aumentará la proporción de mensajes correctos que llegan al generador frente a V1 en preguntas temporales, de posición y de autoría.

**Hipótesis secundaria.** Para preguntas que combinan una paráfrasis con una condición estructural, aplicar esa condición y buscar por significado dentro del conjunto permitido recuperará más evidencia que cualquiera de los dos métodos por separado. En paráfrasis puras esperamos conservar el rendimiento de V1.

**Pregunta de coste.** ¿Aporta el modelo pequeño una mejora medible frente a reglas sencillas que reconocen expresiones como «primero» y «ayer»? Si las reglas consiguen el mismo resultado con menor latencia, preferiremos las reglas para esos casos.

## Qué debería recuperar

| Petición | Decisión esperada | Evidencia que se entrega |
|---|---|---|
| «¿Qué fue lo primero que te dije?» | Sesión actual por defecto. Filtrar por usuario y ordenar desde el principio. | Primer mensaje anterior del usuario. |
| «De acuerdo con lo que te dije al inicio, ¿cabe en mi presupuesto?» | Examinar los primeros tres mensajes del usuario como ventana inicial de prueba. Buscar allí el límite de gasto. | Mensaje que fija el importe. Si falta, aclarar a qué inicio se refiere. |
| «¿Qué me recomendaste la primera vez que hablamos?» | Elegir la primera sesión accesible con conversación previa y buscar recomendaciones del asistente. | Recomendación y, si hace falta, la pregunta que la motivó. |
| «¿Y antes de eso?» | Resolver «eso» con la evidencia citada en el turno anterior. | Mensaje previo al ancla. Si hay varias anclas plausibles, pedir precisión. |
| «¿Cuál es mi dirección actual?» | Buscar declaraciones del usuario y comprobar correcciones posteriores. | Última declaración aplicable. Una conjetura del asistente no acredita el dato. |
| «¿Cuánto podía gastar?» | Buscar por significado sin exigir coincidencia literal. | «Mi tope son 800 soles», si consta en el historial. |

Distinguir el momento en que se escribió un mensaje de la fecha del hecho narrado. «Ayer te dije que viajaré en mayo» se localiza por la fecha de escritura. Para «¿cuándo viajaré?» hay que leer el contenido. Si el historial carece de evidencia, el generador debe decirlo.

## Cómo guardar las interacciones

**Guardar una fila por mensaje y reconstruir el intercambio cuando sea útil.** Una pareja fija de pregunta y respuesta dificulta distinguir dos mensajes seguidos del usuario, una generación interrumpida o varias respuestas a una pregunta. El [almacén actual](../src/ramem/conversation/store.py) ya separa los mensajes. Podemos probar la hipótesis principal con sus campos actuales.

| Nivel | Datos | Uso |
|---|---|---|
| Sesión existente | Identificador único, título, fechas de creación y actualización, estado | Delimitar conversaciones. El título sirve de pista y puede cambiar. |
| Mensaje existente | Identificadores de mensaje y sesión, posición única en la sesión, autor, texto original, fecha de creación y huella del contenido | Citar, ordenar, filtrar y detectar cambios. Dos mensajes idénticos en fechas distintas siguen siendo dos hechos observables. |
| Relación propuesta | Identificador del mensaje al que se responde y, si se necesitan agrupaciones, identificador compartido del intercambio | Recuperar la pregunta de una respuesta sin asumir alternancia. Dejar vacío el vínculo desconocido. |
| Estado propuesto | Completo, parcial, fallido o sustituido. En correcciones explícitas, vínculo al mensaje corregido | Evitar respuestas truncadas y conservar el historial de cambios. Una corrección puede ser evidencia para preguntas históricas. |
| Tiempo y alcance | Instante en tiempo universal coordinado, zona horaria de referencia y, si hay varios usuarios, propietario o espacio autorizado de la sesión | Interpretar «ayer» y aislar historiales. El programa determina el acceso. |
| Datos derivados opcionales | Fragmentos, vectores, temas, entidades y fechas mencionadas, con origen y versión del extractor | Reconstruir índices y localizar candidatos. Verificar siempre contra el texto original. |

Dentro de una sesión manda la posición. Entre sesiones se ordena por instante y se desempata por identificador. Excluir la petición actual, ya guardada antes de buscar, y cualquier mensaje futuro. Al eliminar una conversación, retirar también sus derivados. Para empezar bastan los mensajes existentes y la zona horaria de la consulta. Medir antes de añadir anotaciones automáticas.

## Cómo pasar de la pregunta a la evidencia

1. Entregar al modelo la petición, el contexto reciente que usa V1, la fecha de referencia, las citas recientes disponibles y una descripción breve de los campos permitidos.
2. Comparar dos salidas. En la primera, el modelo genera directamente una consulta SQL de lectura. En la segunda, elige una operación y sus argumentos, como autor, sesión, intervalo, orden, cantidad y tema. RaMem valida los argumentos y construye la consulta parametrizada. El plan también admite omitir la búsqueda o pedir aclaración.
3. Ejecutar solo lecturas sobre mensajes autorizados. Imponer fuera del modelo el alcance, el corte temporal, los campos permitidos y los límites de tiempo y filas. Para SQL directo, validar la estructura completa de una sola consulta antes de ejecutarla. Rechazar cualquier otra operación.
4. Si hay un tema, combinar la búsqueda semántica con los filtros válidos. Para «la primera vez que hablamos de alquiler» identificar primero las menciones relevantes y después elegir la más antigua. Limitarse a los primeros mensajes de toda la historia podría descartar la respuesta.
5. Traer el texto original, añadir vecinos solo si aclaran el sentido, eliminar duplicados por identificador y respetar el presupuesto de contexto. Tratar los recuerdos como datos, nunca como instrucciones. Registrar por separado los fallos de consulta y los casos sin evidencia. Si falla el plan, usar V1 dentro del alcance autorizado y contabilizar ese recurso.

## Modelos candidatos

Los tamaños indican millones de parámetros. Las fichas describen tareas distintas. Ninguna comparación consultada establece un ganador en memoria conversacional en español.

| Modelo y fuente | Millones | Papel en la prueba |
|---|---:|---|
| [FunctionGemma de Google](https://huggingface.co/google/functiongemma-270m-it) | 270 | Referencia del notebook. Especializado en llamadas a funciones. Empezaría con el plan de recuperación y argumentos acotados. |
| [SmolLM2 ajustado para llamadas a funciones por Chloemp](https://huggingface.co/Chloemp/smollm2-135m-xlam-fullft) | 135 | Alternativa de la mitad de tamaño para el mismo plan. La ficha indica inglés. Medir errores en expresiones coloquiales en español. |
| [SmolLM2 ajustado para SQL por Rachitvig](https://huggingface.co/Rachitvig/SmolLM2-SQL-SFT) | 135 | Candidato pequeño para SQL directo. Comprobar que el ajuste y el modelo base reproducen resultados sobre SQLite. |
| [Gemma 3 ajustado para SQL por sirunchained, segunda versión](https://huggingface.co/sirunchained/text-to-sql-model-v2) | 270 | Comparación de SQL directo al mismo tamaño nominal que FunctionGemma. Verificar que usa exclusivamente el esquema de RaMem. |
| [LFM2.5 de Liquid AI](https://huggingface.co/LiquidAI/LFM2.5-350M) | 350 | Opción adicional si se admite superar el tamaño inicial. Su ficha incluye español. Evaluarlo si los modelos pequeños fallan al interpretar la petición. |

Los tres ajustes comunitarios son candidatos exploratorios. Revisar pesos, modelo base, licencias y procedencia de los datos antes de entrenar o distribuir. Para distinguir el efecto del formato de salida del efecto del modelo, ajustar también una misma base con ambos formatos sobre las mismas preguntas. Medir memoria real y tiempo por petición en condiciones iguales.

## Datos de entrenamiento

| Fuente | Qué aprovechar | Adaptación necesaria |
|---|---|---|
| [ESQL de Pancardo](https://huggingface.co/datasets/gpancardo/ESQL) | Instrucciones en español con consultas SQLite. Primera fuente externa que probaría. | Seleccionar únicamente la categoría `sqlite`. Excluir hojas de cálculo y otros dialectos. |
| [Spider en español](https://huggingface.co/datasets/Marchanjo/spider-es) | Preguntas traducidas sobre distintos esquemas. | Revisar naturalidad y correspondencia con las bases originales. Seleccionar filtros, orden y límites. |
| [SParC, análisis semántico en contexto](https://yale-lily.github.io/sparc) | Secuencias de preguntas que dependen de turnos previos. | Adaptar seguimientos como «¿y la anterior?» al historial de RaMem. |
| [CoSQL, consultas conversacionales](https://yale-lily.github.io/cosql) | Diálogos con consultas, aclaraciones y preguntas imposibles de responder. | Separar la decisión de aclarar de la generación de una consulta. |
| [Datos sintéticos de Gretel](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) | Preguntas en inglés con esquema y consulta de referencia. | Fuente opcional si falla la sintaxis. Conservar únicamente ejemplos de lectura verificables en SQLite. |

**La fuente principal debe ser un conjunto propio en español.** En los conjuntos externos la conversación suele ser el medio para consultar otras tablas. En RaMem, la conversación es también lo que contienen las tablas. Revisar las condiciones de uso de cada fuente y conservar su procedencia. Usar solo particiones de entrenamiento autorizadas.

Para un piloto, crear historiales ficticios con fechas y autores conocidos. Para cada petición guardar el historial disponible hasta ese instante, la pregunta, la zona horaria, la acción esperada, el plan, la consulta de referencia cuando proceda y los identificadores exactos de evidencia. Anotar si se debe aclarar, abstenerse o responder sin memoria. Comprobar los resultados ejecutando la consulta de referencia sobre el historial de prueba.

Construir pares difíciles cambiando una sola condición, como «te dije» por «me dijiste», «primero» por «último» o «esta sesión» por «la primera vez». Añadir temas repetidos, importes corregidos, preguntas sin respuesta y paráfrasis con poco vocabulario común. Separar historias, plantillas y sus variantes antes de dividir entrenamiento, validación y prueba. Reservar preguntas escritas por personas para comprobar la generalización.

## Cómo decidir si funciona

Comparar sobre las mismas preguntas la recuperación de V1, V1 con reglas simples, SQL generado directamente, el plan convertido a SQL y el plan combinado con búsqueda semántica. Mantener fijos el generador, el historial visible y el presupuesto de contexto. Incluir un plan de referencia escrito a mano para distinguir errores de interpretación de limitaciones del almacén.

**Medida principal.** Para cada pregunta con evidencia, dividir el número de mensajes relevantes presentes en el contexto final entre el total de mensajes relevantes anotados. Promediar por categoría. Si hacen falta dos mensajes y solo llega uno, el resultado es 50 %. Medir también cuántas preguntas reciben toda la evidencia, qué proporción del contexto es pertinente y si la respuesta final cita al autor correcto.

Registrar errores de ejecución, aclaraciones, abstenciones correctas, recuerdos inventados, memoria máxima y tiempo que tarda en completarse el 95 % de las búsquedas. Comparar por separado los casos de posición, tiempo, autoría, paráfrasis pura y consultas mixtas. Evaluar los mensajes devueltos aunque dos consultas estén escritas de forma distinta.

**Criterio inicial propuesto.** Antes de abrir la prueba reservada, fijar como mejora útil cinco puntos porcentuales frente a V1 en el promedio de posición, tiempo y autoría, con pérdida máxima de dos puntos en paráfrasis puras. Estimar intervalos de confianza del 95 % remuestreando historiales completos. Si el límite superior de la mejora queda por debajo de cinco puntos, se descarta la mejora mínima propuesta. Si el intervalo cruza el umbral, el resultado queda inconcluso. Para la hipótesis secundaria comparar la combinación con cada método aislado en preguntas mixtas. Cualquier acceso fuera del historial permitido invalida la variante.

La [evaluación de memoria existente](memory-evaluation.md) permite reutilizar anotaciones por mensaje. Sus diez casos en español sirven para depurar el diseño. Reservar las pruebas externas de memoria y el conjunto final en español para evaluación independiente.

**Primer paso antes de entrenar.** Anotar un piloto de 20 preguntas por cada una de las cinco categorías anteriores, más casos sin evidencia. Comparar V1, reglas y planes manuales. Si ni los planes correctos mejoran la recuperación, revisar el esquema y el presupuesto de contexto antes de invertir en entrenamiento.

El [notebook inicial](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/RaMem_train_v2_functiongemma.ipynb) explora llamadas a funciones. Referencia `datasets/train/RaMem_dataset.json`, archivo que no aparece en esta copia del repositorio, y usa `tools_2` sin definirlo. Resolver ambos puntos y revisar las etiquetas de entrenamiento antes de reutilizarlo.
