# Cómo repetir la comparación de la primera versión (V1) y la segunda (V2)

## Alcance

El [constructor de V2](../../../../src/ramem/conversation/v2.py) pide a [FunctionGemma](../../../../src/ramem/memory/planner.py) una llamada con la fecha local, los últimos dos mensajes disponibles de la ventana y la petición separada. El lector valida la estructura, las fechas y los límites. El programa consulta el historial local anterior a la petición. No ejecuta texto generado como consulta a la base de datos.

- **Búsqueda posicional.** Si el plan pide un solo mensaje y omite tema, se aplican autor, sesión, fechas y orden antes de quitar lo que ya está en la ventana reciente. Esta condición aproxima la intención posicional y puede equivocarse.
- **Búsqueda temática.** Se compara cada mensaje anterior fuera de la ventana con la pregunta completa mediante EmbeddingGemma. Si FunctionGemma entrega un tema distinto, la pregunta pesa 75 % y el tema 25 %. Cada discrepancia de autor, sesión o fecha resta 0,03 a la similitud. Son decisiones experimentales sin calibrar. Se toman hasta cinco mensajes según el límite solicitado y se presentan cronológicamente con autor y fecha. El orden solicitado solo deshace empates de similitud. No hay umbral de confianza.
- **Otras salidas.** Una llamada inválida activa V1. Las acciones de aclarar y omitir dejan vacía la memoria adicional. No fuerzan una aclaración en el generador. La prueba usa un historial local aislado por caso, sin usuarios concurrentes. Se presupone que todo el archivo local le pertenece al mismo usuario.

La implementación vuelve a calcular vectores por mensaje en cada búsqueda temática. El coste crece con el historial. En mensajes que exceden el tamaño de bloque solo selecciona el primer fragmento. Los casos cortos aquí evaluados permiten verificar el texto original completo. No se resolvieron la composición de varias consultas, la detección de vigencia ni la confirmación de decisiones.

## Ejecución

En Google Colab usar el [paquete del piloto](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/package_pilot.py), las dependencias y revisiones de [la ejecución](resultados/run.json) y los pesos verificados del [generador de RaMem](resultados/generator.json) en la [revisión registrada](resultados/generator.revision). El directorio de pesos debe contener `google/functiongemma-270m-it`, `google/embeddinggemma-300m` y `generator`. Ejecutar desde la raíz del paquete extraído.

```sh
export PYTHONPATH=src RAMEM_WEIGHTS=/content/weights RAYON_NUM_THREADS=4
python experiments/v2/paired_architecture.py smoke --smoke
python experiments/v2/paired_architecture.py smoke --answers /content/weights/generator
```

Revisar las dos consultas de desarrollo, las llamadas, los identificadores de mensajes y la generación antes de continuar.

```sh
python experiments/v2/paired_architecture.py result
python experiments/v2/paired_architecture.py result --answers /content/weights/generator
```

Se reconstruye una sola base por pregunta y se usa la misma ventana reciente para ambos constructores. V1 agrupa varios mensajes por bloque y V2 suele incluir uno. El máximo común es cinco bloques, 2048 unidades de memoria y 768 recientes estimadas con cuatro caracteres por unidad. No se iguala la cantidad de mensajes ni el consumo real del tokenizador. Se excluye la preparación del índice de V1 de los tiempos. El tiempo de V2 suma el coste del plan repartido entre los integrantes del lote de hasta ocho consultas. Los tiempos son orientativos para este equipo y no predicen la latencia de un turno aislado.

La prueba usa precisión de 32 bits en una tarjeta T4. Transformers avisó de una posible diferencia en la expresión regular del tokenizador de FunctionGemma. Se conservó la configuración fijada en los pilotos. El generador recibe los mensajes del servicio mediante la plantilla de conversación, elige el símbolo más probable en cada paso y genera hasta 128 símbolos en lotes de seis. Se evalúa su texto original antes de cualquier posprocesamiento de la aplicación.

## Análisis

Con los archivos descargados en `resultados`, desde la raíz del repositorio ejecutar `PYTHONPATH=src:experiments/v2 python experiments/v2/scripts/architecture/analyze_architecture.py`. El análisis contrasta los pares con los conjuntos originales y con las ejecuciones anteriores de V1. El intervalo del 95 % usa 10 000 remuestreos emparejados de familias con semilla 42. Las preguntas sin evidencia y las ambiguas quedan fuera de la cobertura. Los cuatro conjuntos se han inspeccionado antes. No hay preguntas, familias ni historiales completos idénticos entre conjuntos, aunque se repiten plantillas y mensajes de fondo.

La [revisión de respuestas](resultados/revision.csv) es una lectura del asistente, sin validación humana independiente. Se evalúa el valor solicitado en cada pregunta. Se marca `correct` si responde correctamente, `rival` si elige la versión contraria, `abstain` si declara que falta información y `other` para otros errores con evidencia disponible. Ante una ausencia, una respuesta que da por confirmado un dato sin respaldo recibe `unsupported`. Para contar como correcta con cita debe acertar, usar etiquetas existentes y citar al menos un bloque que incluya el mensaje requerido. Un bloque de V1 puede contener varios mensajes. La coincidencia de bloque no prueba por sí misma que el modelo atribuyó correctamente cada frase.

Como comprobación adicional se excluyen los aciertos truncados o que copian el encabezado «Sesión:». El recuento principal de valores admite el dato correcto al comienzo aunque continúe con texto superfluo. En la pregunta sobre el uso de los modelos de difusión se aceptó «mapas dañados» como identificación del destino del proyecto. La etiqueta `unsupported` también incluye salidas irrelevantes sin una abstención reconocible. Diez familias permiten un diagnóstico descriptivo.

Los dos ejemplos iniciales reprodujeron sus llamadas y mensajes visibles en el lote. Las 590 listas de mensajes de V1 coincidieron con las cuatro ejecuciones previas. Se comprobaron las huellas de los cuatro conjuntos, los archivos fuente enviados, las entradas del generador y el archivo comprimido descargado. El formateador del repositorio ajustó espacios y saltos de línea en `service.py` y `answer_pairs.py` tras preparar el paquete. Se verificó que ambos conservan el mismo árbol sintáctico. El registro de ejecución conserva las huellas previas al formateo.
