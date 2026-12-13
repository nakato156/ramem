# Comparación integral de RaMem con FunctionGemma

**La primera versión (V1) recuperó el 46,0 % de la evidencia y la segunda (V2) el 61,7 % en el conjunto de referencia.** La ganancia de 15,7 puntos porcentuales tiene un intervalo del 95 % de +6,3 a +25,0. La mejora se concentra en tiempo y consultas mixtas. Mantener V1 por defecto y conservar la nueva ruta como opción experimental.

Se repitieron los dos métodos en 590 consultas sintéticas de cuatro conjuntos. Son casos conocidos, con distintas variantes de cada historia. Se usaron los mismos historiales, ventana reciente y presupuesto máximo en cada par. La ejecución mide el cambio completo de arquitectura. Cambiaron la entrada al planificador, el lector, la unidad de recuperación, las restricciones, el orden y el respaldo ante errores. Hace falta un control semántico con los mismos mensajes para atribuir una mejora a FunctionGemma. El [control previo](../recuerdo-tematico/README.md) conocía el autor correcto.

## Prueba de referencia

De las 180 preguntas, 150 piden evidencia, 18 carecen de ella y 12 son ambiguas. La cobertura promedia la proporción de mensajes requeridos visibles por pregunta. Una pregunta completa tiene todos los mensajes necesarios. Los intervalos de la diferencia se calculan por familia. La fila principal incluye posición, tiempo y autoría. Las filas de conjunto se solapan y no deben sumarse.

| Grupo | Cobertura V1 | Cobertura V2 | Diferencia en puntos | Intervalo del 95 % | Completas V1 | Completas V2 |
|---|---:|---:|---:|---:|---:|---:|
| Principal | 43,9 % | 57,2 % | +13,3 | +2,8 a +23,3 | 35/90 | 45/90 |
| Posición | 40,0 % | 40,0 % | 0,0 | −16,7 a +13,3 | 12/30 | 12/30 |
| Tiempo | 38,3 % | 70,0 % | +31,7 | +25,0 a +38,3 | 10/30 | 19/30 |
| Autoría | 53,3 % | 61,7 % | +8,3 | −8,3 a +26,7 | 13/30 | 14/30 |
| Paráfrasis | 60,0 % | 56,7 % | −3,3 | −20,0 a +10,0 | 18/30 | 17/30 |
| Mixtas | 38,3 % | 80,0 % | +41,7 | +23,3 a +58,3 | 5/30 | 18/30 |
| Total | 46,0 % | 61,7 % | +15,7 | +6,3 a +25,0 | 58/150 | 80/150 |

V2 ganó cobertura en 49 preguntas y perdió en 21. Superó el mínimo de cinco puntos en la métrica principal. La pérdida en paráfrasis fue de una pregunta y excedió la tolerancia de dos puntos. Con 30 preguntas el intervalo incluye mejoras y retrocesos. La estimación incumple el criterio aunque el retroceso sea incierto. Ambos añadieron memoria en las 18 ausencias. El [piloto anterior](../functiongemma-vs-v1/README.md) obtuvo 25,0 % de cobertura con filtros obligatorios y sin respaldo para llamadas inválidas.

En desarrollo, sobre 120 preguntas, la cobertura global pasó de 57,0 % a 75,0 % y la principal de 65,0 % a 65,8 %. Posición bajó de 80 % a 40 % y paráfrasis subió de 50 % a 95 %. Esta variación entre conjuntos impide extrapolar el promedio de referencia a usuarios reales.

## Qué está fallando

- **Planificación.** De 180 llamadas, 175 fueron válidas y las cinco restantes usaron V1. Todas las válidas pidieron buscar, 167 eligieron al asistente y ninguna generó tema. Ninguna solicitó aclarar ante las 12 preguntas ambiguas.
- **Posición.** En los 30 casos de posición pidió diez mensajes y nunca activó la selección directa de uno. En 23 de 24 preguntas por el primero pidió orden descendente. De seis pares que solo invierten el orden anotado, tres recibieron planes idénticos. En desarrollo sucedió en tres de cuatro. Una consulta más expresiva por sí sola no resuelve esta falta de distinción.
- **Fechas.** Acertó el intervalo en cuatro consultas de tiempo. En 15 de los 19 aciertos completos, el intervalo era incorrecto. Por ejemplo, ante «Sobre apuntador, busca lo que escribió el usuario anteayer», pidió un mes y atribuyó el mensaje al asistente. El mensaje entró porque podía competir por similitud pese a esos errores.
- **Coste.** La mediana por pregunta en la prueba fue de 82 milisegundos para V1 y 567 para V2 con planificación por lotes. V1 mostró una mediana de once mensajes frente a cinco de V2. V2 usa menos texto y recalcula los vectores del historial, un coste que debe medirse antes de ampliar su uso.

## Temas abiertos y erratas

En doce historias, V2 acertó 176 de 180 y V1 acertó 175 de 180. La diferencia de +0,6 puntos tiene un intervalo del 95 % de −2,2 a +4,4. No se observa una ventaja concluyente. En las otras 60 preguntas, sin evidencia, ambas versiones añadieron recuerdos todas las veces.

| Formulación | V1 | V2 |
|---|---:|---:|
| Literal | 35/36 | 36/36 |
| Paráfrasis | 36/36 | 36/36 |
| Erratas | 34/36 | 32/36 |
| Español e inglés mezclados | 35/36 | 36/36 |
| Inglés | 35/36 | 36/36 |

Agrupando las mismas preguntas por la forma del recuerdo, V2 encontró 59 de 60 en español, 60 de 60 en inglés y 57 de 60 ideas indirectas. V1 obtuvo 60, 60 y 55 respectivamente. Los cuatro fallos de V2 se concentran en erratas de origami, bonsái y caligrafía. En origami generó el tema «el queria hacer», que omitió la palabra distintiva. La pregunta original siguió disponible. No se aisló cuánto contribuyó ese tema al fallo.

Los 240 planes temáticos eligieron al asistente como autor y 144 generaron un tema. Los 180 recuerdos correctos pertenecían al usuario. Un filtro obligatorio por el autor predicho habría eliminado los 180. La tolerancia a un plan incorrecto importa incluso con cobertura cercana al 98 %.

## Respuestas con versiones competidoras

En diez historias con cinco preguntas cada una, los dos métodos incluyeron el mensaje correcto en las 30 preguntas con respuesta, las dos versiones en las 20 preguntas sobre un cambio y la propuesta del asistente en las diez que preguntaban por una confirmación inexistente. Cuatro de las 50 llamadas de V2 recurrieron a V1. El generador fue el mismo en ambos métodos.

| Resultado | V1 | V2 |
|---|---:|---:|
| Valor pedido correcto | 16/30 | 22/30 |
| Valor correcto con cita al bloque requerido | 12/30 | 9/30 |
| Lo anterior sin truncamiento ni copia del encabezado de sesión | 11/30 | 7/30 |
| Versión contraria a la solicitada, menos es mejor | 6/20 | 4/20 |
| Abstención ante un dato sin respaldo | 0/20 | 0/20 |
| Respuestas que agotaron el límite de generación | 9/50 | 10/50 |

La ganancia de seis valores se divide entre la versión inicial (de tres a seis) y otro asunto cercano (de siete a diez). Ambas versiones acertaron seis datos vigentes. Ninguna citó identificadores inexistentes. Una cita puede existir y apuntar al mensaje equivocado. En V2 solo una de las diez respuestas sobre el dato vigente acertó con cita correcta. Dos respuestas de V2 repitieron instrucciones del sistema.

**Ejemplo de difusión.** Ante «¿Para qué te dije que voy a usar ahora los diffusion models?», ambas contestaron «mapas dañados» con la etiqueta D1. El cambio estaba en D3 para V1 y D5 para V2. Ambas recuperaron y citaron bien la idea original de colorear retratos. Cuando se preguntó qué datos había elegido el usuario, ambas dieron por elegidas fotografías de satélite que solo había propuesto el asistente. Este caso prueba una consulta bilingüe. La grafía concreta «difussion» queda sin medir.

## Decisión

El cambio no cumple el criterio de mejorar una dimensión sin deteriorar las otras. La selección semántica recupera evidencia incluso con un plan deficiente. El generador falla al vincular respuestas con fuentes y al reconocer que falta información. El orden cronológico por sí solo no basta. La unidad del bloque también cambia la dificultad de acertar la cita.

Cerrar esta ronda sin cambiar modelos, entrenar, añadir reglas por palabra ni generar consultas libres. Si se reabre, la comparación más informativa sería retirar únicamente la influencia del plan sobre los mismos candidatos, con la misma presentación, y medir cobertura, citas, abstención y coste. Si conserva los resultados, simplificar. Exigir además una evaluación independiente con preguntas humanas antes de promover cualquier variante.

Véanse el [método y sus límites](metodo.md), el [resumen reproducible](resultados/resumen.json), los [planes y contextos](resultados/scores.jsonl) y las [respuestas originales](resultados/answers.jsonl).
