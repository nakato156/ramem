# Revisión automatizada del borrador

Claude Code revisó el corpus desde la terminal, con una revisión de solo lectura por categoría. Las observaciones se contrastaron con los enunciados, los mensajes y el contrato del evaluador. Los archivos del corpus y sus manifiestos se conservaron como estaban.

## Hallazgos que afectan la prueba

| Categoría | Hallazgo | Cambio para la siguiente versión |
|---|---|---|
| Todas | Las historias de cada categoría comparten orden, cantidad de turnos y posiciones de evidencia. Estos patrones cruzan las particiones aunque el contenido no active los umbrales de la auditoría anterior. | Variar el número y el orden de los turnos, desplazar la evidencia y agrupar las variantes por su estructura antes de repartirlas. |
| Posición | Las preguntas `piloto2-0-*-3` dicen «al inicio de la conversación». Si se lee como el historial completo, el mensaje indispensable cambia del 22 al 0. | Especificar que se trata de la sesión actual o anotar la necesidad de aclaración. |
| Tiempo | Las cuatro preguntas de desarrollo `piloto2-1-{0..3}-1` atribuyen al usuario una nota que él solo menciona. Las cuatro `piloto2-1-{0..3}-3` piden el texto de una nota cuyo tema es lo único que consta. | Preguntar qué comentó el usuario y sobre qué era la nota. |
| Autoría | Las seis preguntas reservadas `piloto2-2-{4..9}-3` usan «cuando empezó el inventario» como ancla. El turno 7 habla de un recuento al cierre y el turno 19 repite la indicación en otra fecha. | Referirse al registro más antiguo o pedir aclaración. En desarrollo, delimitar a ubicaciones las preguntas `piloto2-2-{0..3}-4`. |
| Paráfrasis | Varias sesiones repiten el mismo dato con distinto identificador. Por ejemplo, los turnos 9 y 21 ponen la lista debajo de una carpeta. Recuperar la sesión equivocada puede aportar el mismo dato. | Cambiar los hechos entre sesiones cuando el objetivo sea distinguirlas. En las seis preguntas reservadas sobre luz artificial, preguntar qué iluminación se indicó. |
| Consultas mixtas | Las cuatro preguntas de desarrollo `piloto2-4-{0..3}-3` piden una hora de reserva y la historia solo dice «durante la mañana». Los pares anotados son siempre adyacentes dentro de una misma sesión. | Preguntar por el momento del día e incluir evidencia distribuida entre sesiones o turnos distantes. |
| Ausencia o ambigüedad | Las preguntas reservadas `piloto2-5-{4..9}-2` presuponen una confirmación que nunca aparece en la historia. Además, «ayer o anteayer» puede admitir una respuesta que enumere ambas opciones. | Separar la ausencia de confirmación de la ambigüedad y formular ejemplos en que haga falta elegir una sola referencia. |

## Comprobaciones

La verificación local confirmó que los planes de referencia seleccionan los mensajes anotados en los 300 casos. Esa comprobación verifica los filtros y los identificadores. La suficiencia de las anotaciones depende también de lo que pregunta cada enunciado.

Claude señaló que los planes de «último mensaje» omiten el orden. El contrato ya aplica orden descendente por defecto, por lo que los planes actuales sí devuelven el último mensaje. También detectó valores de `semantic_query` que contienen palabras de la respuesta. En este piloto el campo activa la búsqueda temática y la ordenación usa la pregunta completa. Esos valores merecen revisión si después se usan para entrenar un planificador.

Las diez búsquedas en la sesión 9 ejercitan el caso de una consulta estructurada válida con resultado vacío. La prueba local confirma que el evaluador conserva ese resultado.

Las cuotas de desarrollo y prueba y la categoría dedicada a ausencia o ambigüedad proceden del plan aprobado. La revisión automática ayuda a depurar el borrador y permite concentrar la participación humana en redactar preguntas y validar las anotaciones de la versión final.
