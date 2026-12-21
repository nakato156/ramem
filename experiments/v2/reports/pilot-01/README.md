# Resultados del piloto de recuperación

**Las reglas con búsqueda semántica recuperaron el mensaje correcto en 89 de 100 preguntas.** La búsqueda híbrida de la primera versión acertó 64. El plan de referencia acertó 84 al combinar filtros y significado. Ninguno de los dos modelos pequeños superó al sistema actual sin entrenamiento adicional.

Se usaron 120 preguntas de desarrollo. Las 100 con evidencia tienen un solo mensaje relevante y se puntúan por su presencia entre los cinco primeros mensajes. Las otras 20 miden abstención. El conjunto de prueba sigue reservado.

| Método | Posición | Tiempo | Autor | Paráfrasis | Mixtas | Total con evidencia | Abstención |
|---|---:|---:|---:|---:|---:|---:|---:|
| Búsqueda híbrida actual | 4 | 0 | 20 | 20 | 20 | 64/100 | 0/20 |
| Reglas y significado | 16 | 20 | 14 | 20 | 19 | 89/100 | 19/20 |
| Plan de referencia, filtros | 20 | 20 | 6 | 0 | 20 | 66/100 | 10/20 |
| Plan de referencia, filtros y significado | 20 | 20 | 4 | 20 | 20 | 84/100 | 17/20 |
| FunctionGemma, filtros y significado | 4 | 3 | 3 | 0 | 0 | 10/100 | 3/20 |
| SmolLM2 de Chloemp, filtros y significado | 0 | 0 | 0 | 0 | 0 | 0/100 | 0/20 |

Cada columna temática tiene 20 casos. En las consultas mixtas el filtro por día y autor deja solo cuatro mensajes. Caben todos en cinco resultados. El 100 % del plan de referencia con filtros no demuestra comprensión del tema.

![Cobertura, precisión y abstención en desarrollo](comparison.png)

## Interpretación

- **La hipótesis estructural merece otra prueba.** Al agrupar posición, tiempo y autoría, el plan de referencia con búsqueda semántica gana 33,3 puntos porcentuales respecto al sistema actual. El intervalo emparejado del 95 % va de 10 a 55 puntos. Las reglas ganan 43,3 puntos, con un intervalo de 25 a 61,7. En paráfrasis ambas alternativas empatan con la primera versión.
- **No se observó ventaja en preguntas mixtas.** La primera versión ya obtuvo 20 aciertos. El plan de referencia tampoco es un techo de rendimiento. En autoría usa solo una ciudad como tema y el umbral semántico puede eliminar resultados útiles. Las reglas conservan la pregunta completa.
- **Los planes válidos pueden recuperar mensajes equivocados.** FunctionGemma produjo 87 planes válidos de 120. Ninguno coincidió en todos los argumentos. Entre los válidos, 85 difirieron en el límite y 82 en la fecha final. Los 33 fallos restantes incluyen 19 errores de validación, ocho de formato de llamada y seis de lectura de argumentos. Usar el sistema anterior solo ante planes inválidos lleva la cobertura al 26 %.
- **SmolLM2 falló en el formato.** Ninguna salida se pudo leer como una llamada en notación de objetos de JavaScript (JSON). Solo 32 agotaron las 128 unidades de generación. El respaldo recuperó el 64 % porque todas las consultas pasaron al sistema anterior. Este resultado describe la integración y las instrucciones evaluadas. No permite juzgar cómo ordenaría la evidencia si produjera planes válidos.

**Recomendación.** Probar primero reglas de posición y tiempo con la búsqueda actual para el resto. Esta combinación exacta aún no se midió. Antes de entrenar, ampliar historias y expresiones, incluir varios mensajes necesarios y suficientes distractores para que el filtro de día no resuelva por sí solo una pregunta temática. Si se decide ajustar un modelo, priorizar FunctionGemma y enseñar cuándo omitir fechas, cómo elegir la sesión y cuándo conservar la consulta semántica completa.

## Controles y limitaciones

La comparación se ejecutó en una Tesla T4 con los procesos del [notebook](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/RaMem_v2_01_retrieval_baseline.ipynb) llamados desde la interfaz de Colab. La prueba inicial de 16 bits produjo valores no finitos en FunctionGemma. Se descartó y se repitió la comparación completa en 32 bits con comprobación numérica, lotes de ocho y una sola generación por petición. El paquete de Transformers emitió una advertencia de expresión regular para el tokenizador local de Google. Se conservó la configuración del modelo sin aplicar el parche sugerido para otra familia.

Durante el desarrollo se corrigió el cierre de llamada nativo de FunctionGemma, se adaptó el esquema de SmolLM2 a la ficha de Chloemp y se expresó el contexto reciente en una frase común. Los resultados son exploratorios. Los formatos previos quedan excluidos de la tabla. Los historiales de viaje comparten vocabulario y los intervalos por historia no capturan toda la incertidumbre entre plantillas.

La [auditoría final](audit.json) no encontró coincidencias pendientes tras sustituir nueve familias de entrenamiento. La [matriz externa](external.json) registró 44 preguntas de entrenamiento similares a alguna pregunta de prueba por intención, sin coincidencia exacta de preguntas, fragmentos compartidos ni coincidencia semántica conjunta de historial y pregunta con evidencia. No se detectó solapamiento entre el corpus nuevo y las tres fuentes de evaluación externas bajo esos controles. Los cinco conjuntos candidatos a entrenamiento siguen excluidos y pendientes de auditoría antes de una futura mezcla.

Consultar el [resumen](summary.csv), el [detalle por categoría](categories.csv), las [diferencias emparejadas](paired.csv), los [resultados individuales](scores.jsonl), el [protocolo](protocol.json) y el [entorno](environment.json). La huella del ejecutor corresponde al archivo enviado. El cambio posterior en el código de inferencia solo reparte la frase de contexto en dos líneas equivalentes.
