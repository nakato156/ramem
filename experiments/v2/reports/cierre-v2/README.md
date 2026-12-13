# Cierre de la investigación sobre recuperación con FunctionGemma

**El planificador actual no justifica su coste.** En la prueba de referencia, la primera versión (V1) obtuvo 46,0 % de cobertura, la segunda versión con FunctionGemma (V2) alcanzó 61,7 % y el control que prescinde del planificador llegó a 64,0 %. El control conserva la búsqueda semántica sobre mensajes individuales y su presentación cronológica. Se puede obtener la mejora sin inferir un plan.

## Qué cambia al retirar el plan

Se repitió V1 y se reprodujeron las decisiones congeladas de FunctionGemma, incluidas las llamadas inválidas que activan V1. El control busca la pregunta original sobre el mismo historial permitido, sin tema generado ni preferencias de fecha, sesión o autor. Usa cinco bloques, los desempates predeterminados y el mismo constructor. La referencia de 180 preguntas incluye 150 con evidencia, 18 ausencias y 12 ambigüedades.

| Cobertura de evidencia | V1 | V2 con plan | Control sin plan | Aporte del plan en puntos |
|---|---:|---:|---:|---:|
| Principal, 90 preguntas | 43,9 % | 57,2 % | 60,6 % | −3,3 |
| Posición | 40,0 % | 40,0 % | 46,7 % | −6,7 |
| Tiempo | 38,3 % | 70,0 % | 70,0 % | 0,0 |
| Autoría | 53,3 % | 61,7 % | 65,0 % | −3,3 |
| Paráfrasis | 60,0 % | 56,7 % | 60,0 % | −3,3 |
| Mixtas | 38,3 % | 80,0 % | 78,3 % | +1,7 |
| Total, 150 preguntas | 46,0 % | 61,7 % | 64,0 % | −2,3 |

La cobertura es la proporción de mensajes indispensables visibles, promediada por pregunta. La métrica principal incluye posición, tiempo y autoría. El [protocolo previo](protocolo.md) exigía cinco puntos de ventaja al planificador. Su intervalo del 95 % va de −8,9 a +1,1 puntos en 18 familias. Admite un beneficio pequeño y también daño. Entre las 88 preguntas principales con plan válido, el aporte fue de −2,3 puntos, con intervalo de −7,9 a +1,7. El respaldo de V1 no explica por sí solo el resultado.

En las 180 preguntas, el plan cambió los bloques de 109. De las 150 con evidencia, mejoró la cobertura de cinco y empeoró la de ocho. El control superó a V1 en 16,7 puntos en la métrica principal, con intervalo de +4,4 a +28,3, y empató en paráfrasis. La mediana de construcción del contexto fue de 80 milisegundos para V1 y 126 para el control. El tiempo de reproducción de V2 excluye la inferencia del plan. La [ejecución anterior](../arquitectura-v2/README.md) sí la incluye.

En desarrollo, sobre 120 consultas, la cobertura global fue 57 % para V1, 75 % para V2 y 81 % para el control. En autoría, V2 cayó 22,5 puntos respecto al control. La dirección del resultado principal se repite en ambos conjuntos. La comparación no aísla el efecto individual de dividir los bloques, quitar el contexto de la consulta de búsqueda o cambiar el orden.

## Temas y errores de escritura

En las 180 preguntas temáticas con respuesta, V1 recuperó 175 mensajes, V2 recuperó 176 y el control recuperó 178. Las tres variantes añadieron memoria en las 60 ausencias. En 36 preguntas con erratas, V1 y el control acertaron 34 y V2 acertó 32. Los dos fallos adicionales de V2 proceden de «orgiami» en dos versiones de una misma historia. El control también falla ante «bosnái» y «caligarfía» con recuerdos indirectos. Los resultados no demuestran que haya resuelto las erratas en general.

## Qué pasa después de recuperar el mensaje

Las tres rutas recuperaron el dato necesario en las 30 preguntas positivas y añadieron memoria en las 20 ausencias. El control con evidencia anotada entrega al generador solo el mensaje necesario o ningún recuerdo adicional. La conversación reciente sigue disponible. Este último control requiere conocer la respuesta de antemano y sirve exclusivamente para el diagnóstico.

| Medida | V1 previa | V2 | Sin plan | Evidencia anotada |
|---|---:|---:|---:|---:|
| Valor correcto | 16/30 | 22/30 | 20/30 | 27/30 |
| Valor y cita correctos | 12/30 | 9/30 | 8/30 | 24/30 |
| Valor y cita sin truncamiento ni encabezado copiado | 11/30 | 7/30 | 5/30 | 23/30 |
| Versión contraria a la pedida | 6/20 | 4/20 | 6/20 | 0/20 |
| Abstención ante una ausencia | 0/20 | 0/20 | 0/20 | 5/20 |

**Hay una razón para conservar V2 como referencia experimental.** Frente al control sin planificador, acertó dos valores más, obtuvo un acierto adicional con cita y confundió dos versiones menos. La composición del contexto puede cambiar la respuesta aunque la cobertura sea idéntica. Con solo diez historias y 24 respuestas truncadas entre las 150 nuevas, esos recuentos no bastan para establecer una ventaja general del planificador.

**La competencia entre recuerdos y la identificación de la fuente son limitaciones importantes.** Pasar de V2 a un único mensaje correcto elevó los aciertos con cita de 9 a 24. En consultas sobre el dato vigente pasaron de 1 a 9 sobre 10. El control también hace trivial elegir la única etiqueta, D1. No se puede atribuir toda la mejora a retirar distractores. En el ejemplo de los modelos de difusión, V2 respondió «mapas dañados» y citó D1 cuando el dato estaba en D5. Al presentar únicamente el cambio, el mismo texto y la misma etiqueta pasaron a ser correctos.

**Incluso retirar toda la memoria adicional deja un problema de respuesta.** En 15 de 20 ausencias el texto original citó etiquetas inexistentes. Uno de los cinco casos de abstención también inventó una cita. Si se exige una abstención sin cita falsa quedan cuatro, una de las cuales repite el marcador de memoria vacía. En otros casos el generador repitió información reciente, como la hora de una reunión al preguntarle por la fecha de entrega de un paquete. El servicio filtra identificadores inválidos al final, pero eso deja intacta la afirmación incorrecta. La prueba localiza el problema después de la búsqueda, sin distinguir el efecto de la plantilla, el historial reciente y los pesos.

## Decisión y orden de implementación

1. **Mantener V1 por defecto.** Tampoco supera la prueba de abstención. La decisión evita introducir una regresión de citas y reconoce una deuda compartida. V2 conserva FunctionGemma como opción experimental. El control sin plan sirve como base de ingeniería y no se renombra como V2.
2. **Separar candidatos y evidencia que respalda la respuesta.** Conservar la búsqueda semántica por mensaje. Antes de responder, seleccionar el mensaje o conjunto mínimo que respalde el dato pedido, respetar autor y versión y asociar las citas a los identificadores elegidos. Si el dato solicitado carece de respaldo, responder explícitamente que no consta. Comprobar solo que el identificador existe es insuficiente. La lista de candidatos casi nunca queda vacía en estos casos.
3. **Priorizar el contrato de respuesta.** Evitar que el generador invente la fuente o use texto reciente irrelevante para rellenar un dato. Probar primero una salida con selección de evidencia o abstención explícita y construir las citas en el programa. No incorporar reglas por palabras, consultas libres ni entrenamiento como consecuencia de este resultado.
4. **Volver a considerar la adopción únicamente tras una mejora concreta.** Usar preguntas humanas nuevas, agrupadas por historia, con ausencias, sugerencias, correcciones y erratas. Mantener los criterios de recuperación del protocolo, al menos igualar las citas correctas de V1 y mejorar las abstenciones sin perjudicar las versiones. La presente decisión cierra la investigación sobre el plan actual. Los resultados no justifican reemplazar V1.

[Reproducción y límites](metodo.md) · [Resumen por conjunto](resultados/resumen.json) · [Contextos](resultados/scores.jsonl) · [Respuestas](resultados/answers.jsonl) · [Clasificación](resultados/revision.csv)
