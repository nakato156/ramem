# Método y reproducción

## Procedencia

La ficha del generador [RaMem Gemma 1B](../../../../docs/model-card.md) identifica el conjunto español de preguntas extractivas y la adaptación del modelo. El [manifiesto de pesos](../cierre-v2/resultados/generator.json) identifica la revisión de código `63fc9682840f906df89b3296a82f4d2e8c722e30`. En esa revisión, [la preparación](../../../../src/ramem/training/prepare.py) omite ejemplos sin respuesta, usa un solo contexto y añade la etiqueta D1 a la primera respuesta. El [servicio](../../../../src/ramem/conversation/service.py) usa instrucciones de chat, varios bloques con etiquetas y fechas, conversación reciente y una petición final. El formato de entrenamiento ofrece una hipótesis sobre el comportamiento. Esta prueba mantiene fijos los pesos y no permite atribuir causalmente los fallos al entrenamiento.

## Datos y condiciones

Se reutilizaron los cinco mensajes individuales de la [ejecución sin planificador](../cierre-v2/resultados/scores.jsonl). Son 50 preguntas sintéticas agrupadas en diez historias, con 30 preguntas positivas de un solo dato, diez sobre sugerencias sin confirmar y diez sobre información ausente. Los cinco mensajes contienen el dato buscado en las 30 positivas. La ventana reciente trata de una reserva y una reunión, no resuelve estas preguntas. Este diseño no evalúa consultas que necesitan referencias a turnos recientes.

La [prueba](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/evidence_probe.py) genera cuatro respuestas por pregunta y una quinta en las veinte ausencias. Los nombres de los archivos corresponden a estas condiciones.

| Condición | Cambio sobre la referencia |
|---|---|
| `neutral` | Entrada original del servicio sin preferencias del planificador |
| `rotated` | Etiquetas de los bloques desplazadas una posición, de D1 a D2 y así hasta D5 que pasa a D1. No cambia la instrucción de sistema |
| `no_recent` | Conserva los cinco mensajes y sustituye la ventana reciente por su marcador vacío |
| `plain` | Pasaje único de cinco mensajes con autor y orden, sin fechas, títulos ni ventana reciente. Formato de texto plano de la preparación, con una etiqueta D1 para todo el pasaje |
| `empty` | Ventana y memoria vacías en las veinte ausencias. Se compara con los mismos casos de memoria vacía y ventana presente del [control anotado anterior](../cierre-v2/resultados/answers.jsonl) |

El cambio de formato combina varias modificaciones. El control sin ventana permite medir ese factor por separado en la plantilla del servicio. La condición vacía es un diagnóstico que usa la anotación para definir qué casos probar. Ninguna variante propuesta conoce esas anotaciones para elegir cuándo abstenerse.

La atribución por programa elimina las etiquetas generadas, normaliza mayúsculas, espacios y puntuación exterior y busca el texto completo entre los mensajes. Solo conserva respuestas no truncadas con una única fuente literal, respetando límites de palabra. El identificador se toma del mensaje original. Los campos vacíos en [atribución](resultados/atribucion.csv) indican abstención del programa. El modelo puede citar D1 correctamente para el pasaje completo y aun así no identificar el mensaje. Por eso se evalúa la referencia al mensaje después de la atribución y no se premia la etiqueta del pasaje.

## Ejecución

En Google Colab con una tarjeta gráfica T4 preparar el [paquete del piloto](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/package_pilot.py) de la revisión `7703aa0`. Añadir al archivo comprimido las dos entradas `experiments/v2/reports/cierre-v2/resultados/scores.jsonl` y `experiments/v2/reports/cierre-v2/resultados/smoke-scores.jsonl` respetando sus rutas. Usar las versiones del [registro](resultados/run.json), instalar python-dotenv y colocar los pesos de la revisión indicada y su tokenizador en `/content/weights/generator`. Desde la raíz extraída ejecutar primero dos casos de desarrollo y verificar las ocho respuestas, las llamadas al tokenizador y la finitud de la generación.

```sh
PYTHONPATH=src python experiments/v2/evidence_probe.py smoke --smoke
PYTHONPATH=src python experiments/v2/evidence_probe.py result
```

Se usa precisión de 32 bits, decodificación voraz, lotes de seis y un máximo de 128 símbolos nuevos. El generador guarda el avance por lote. Con los archivos descargados y la revisión manual, ejecutar desde la raíz del repositorio `PYTHONPATH=src:experiments/v2 python experiments/v2/reports/evidencia/scripts/analyze_evidence.py`. El [análisis](../../reports/evidencia/scripts/analyze_evidence.py) verifica las huellas del código y las entradas, los identificadores y el mapa de citas. Los resultados son descriptivos. Las variantes de cada historia están relacionadas y no constituyen observaciones independientes.

Dos agentes revisaron las etiquetas de valor. No hubo revisión humana independiente. Se conserva el criterio de la ronda anterior para una respuesta correcta aunque copie después el mensaje que contiene el dato. Se distingue la versión rival de un dato de otra entidad. «(sin recuerdos relevantes)» se cuenta como abstención por indicar que falta memoria, aunque reproduce el marcador. «(vacía)» apareció tres veces sin conversación reciente. Se cuenta como salida sin respaldo porque describe el estado de la ventana, no la suficiencia de los cinco recuerdos presentes. Si se admitiera también, el control sin ventana alcanzaría tres abstenciones de veinte. El criterio de rotación exige una sola etiqueta distinta por respuesta, aunque se repita.

La referencia de reproducción del generador se puede verificar con el manifiesto de pesos y la revisión `0d3d176072ee5be24e9b53827033145d02a8549f`. Los archivos del entorno remoto se descargaron y comprobaron antes de liberar la sesión. No se modificaron las particiones ni se usaron respuestas anotadas para seleccionar un mensaje en el prototipo.
