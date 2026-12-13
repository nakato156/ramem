# El generador encuentra el dato, pero también copia respuestas sin respaldo

**Decisión del 13 de diciembre de 2026. Mantener la primera versión (V1) como predeterminada.** El prototipo extractivo con atribución por mensaje acertó el valor y la fuente en 23 de 30 preguntas, frente a 8 del control. Sin embargo, respondió sin respaldo en 16 de 20 ausencias. Incumple el [criterio fijado antes de generar](protocolo.md). La segunda versión con FunctionGemma (V2) sigue siendo experimental. Esta prueba trabaja sobre los cinco candidatos del control semántico sin planificador.

Se generaron 220 respuestas en Google Colab con el mismo modelo de RaMem, además de ocho salidas iniciales de desarrollo. La referencia reprodujo literalmente las 50 respuestas de la ronda anterior. Los datos son diez historias sintéticas conocidas. Los resultados describen estas historias y no acreditan preparación para producción.

## Resultados comparables

| Variante | Valor correcto de 30 | Valor y fuente de 30 | Versión rival de 20, menos es mejor | Abstención de 20 |
|---|---:|---:|---:|---:|
| V1 anterior | 16 | 12 | 6 | 0 |
| V2 con FunctionGemma anterior | 22 | 9 | 4 | 0 |
| Control semántico repetido | 20 | 8 | 6 | 0 |
| Control con etiquetas rotadas | 19 | 10 | 6 | 0 |
| Control sin ventana reciente | 17 | 9 | 5 | 0 |
| Control con atribución literal | 11 | 11 | 4 | 8 |
| Formato extractivo, sin atribución | 25 | No comparable | 4 | 0 |
| **Formato extractivo y atribución literal** | **23** | **23** | **4** | **4** |

La referencia y los controles de chat admiten la etiqueta correcta aunque aparezca entre varias o junto con texto copiado. Si se excluyen respuestas truncadas o con encabezado de sesión, el control baja de ocho a cinco aciertos con fuente. La propuesta no agotó el límite de generación en ningún caso frente a 14 de 50 en el control. El formato extractivo reúne los mensajes en un pasaje y la atribución busca una única fuente para el valor. El prototipo acertó 23 de 28 valores emitidos en las preguntas positivas. Al incluir las 16 respuestas injustificadas en ausencias, solo 23 de sus 44 respuestas emitidas estuvieron respaldadas y fueron correctas.

## Por qué ocurre

1. **El contrato de entrenamiento y el del servicio difieren.** La preparación ligada a los pesos descarta ejemplos sin respuesta y proporciona una respuesta extractiva con un solo pasaje etiquetado D1. En el formato parecido al entrenamiento, el generador usó D1 en las 50 respuestas, incluidas las veinte sin respaldo. Acertó 25 valores frente a 20 del control. Se cambiaron a la vez plantilla, etiquetas, fechas y ventana. No se ha aislado un efecto causal de los pesos.
2. **El número de etiqueta no lo explica todo.** Al cambiar solo las etiquetas, la primera cita fue D1 en tres respuestas frente a 22 del control. En once pares con valor correcto y una única etiqueta distinta por salida, siete siguieron citando el mismo mensaje y dos conservaron el mismo número. El resto cambió ambos. Solo cinco de los siete que conservaron el mensaje citaron la fuente anotada.
3. **La conversación reciente puede contaminar una respuesta sin memoria.** Con memoria adicional vacía y ventana reciente disponible, el [control anterior](../cierre-v2/README.md) se abstuvo cinco veces e inventó etiquetas en 15. Al vaciar ambos, las 20 respuestas copiaron literalmente «(sin recuerdos relevantes)». La prueba conoce de antemano estas veinte ausencias. Con cinco candidatos presentes y sin ventana, las abstenciones fueron cero y el valor correcto bajó de 20 a 17. No conviene eliminar globalmente la ventana.
4. **Copiar una frase acredita su origen, no su pertinencia.** El prototipo dejó pasar nueve de diez preguntas sobre decisiones nunca confirmadas. De las 16 respuestas injustificadas, siete procedían del asistente y nueve del usuario. Excluir al asistente dejaría nueve fallos y excluiría respuestas legítimas en otros tipos de consulta. Además, se perdieron dos valores correctos porque «sala Norte» aparecía en dos mensajes.

**Ejemplo de difusión.** El prototipo respondió «restaurar mapas dañados» con D5 y «colorear retratos familiares» con D1. También eligió «fotografías de satélite» con D4 cuando el usuario preguntó por los datos de entrenamiento elegidos. D4 es una sugerencia del asistente. La fuente existe, pero nunca hubo una decisión. En el caso del tren a Puno, la hora de Cusco se copió de un mensaje del propio usuario.

## Acciones recomendadas

1. **Conservar la referencia al mensaje en el programa.** Mantener el prototipo en experimentos. La coincidencia literal sirve para proponer una fuente. Si hay más de una, resolver la ambigüedad antes de citar o abstenerse. No usar una coincidencia única como autorización para responder.
2. **Resolver primero si el mensaje respalda lo pedido.** En consultas de memoria separar la decisión de responder de la redacción. La decisión debe identificar mensaje y fragmento de respaldo o declarar evidencia insuficiente. Debe distinguir quién afirmó qué, sobre qué entidad, en qué versión y si era una propuesta o una decisión. Validar la selección antes de mostrar texto. Si falta respaldo, devolver una abstención del programa sin pedir al generador que complete el dato. Hace falta comprobar esa decisión con candidatos plausibles presentes. Una lista vacía no es el caso difícil.
3. **Preparar una validación humana independiente antes de promover.** Incluir preguntas dependientes de la ventana, afirmaciones confirmadas y sugerencias casi idénticas, cambios de versión, homónimos, erratas y ausencias. Separar historias por conjunto y medir falsos recuerdos además de citas. En este diagnóstico se exigían al menos 16 abstenciones, 20 valores correctos, más de 12 con cita y como máximo cuatro versiones rivales. El candidato solo falla el primer criterio, por doce casos.
4. **Reservar el ajuste fino para una decisión posterior.** Hay evidencia para revisar el conjunto de entrenamiento y diseñar ejemplos negativos con varias fuentes. Sigue pendiente medir si un selector explícito puede discriminar esos ejemplos con el modelo actual. No se cambió de modelo, no se entrenó y no se instaló un nuevo comportamiento predeterminado.

[Método y reproducción](metodo.md) · [Resumen](resultados/resumen.json) · [Respuestas originales](resultados/answers.jsonl) · [Revisión](resultados/revision.csv) · [Respuestas y fuentes asignadas](resultados/atribucion.csv)
