# Experimento 2 · Cómo influye la entrada en FunctionGemma

La primera versión de RaMem (V1) recupera por palabras y significado. La segunda (V2) usa FunctionGemma para decidir la consulta. **Ninguna entrada alcanzó el criterio para sustituir a la original.** Separar las intervenciones ayudó en tres preguntas del mismo escenario. Retirar el contexto eliminó la repetición de llamadas, pero los filtros siguieron perdiendo evidencia.

## Método y decisión

Se usaron las 120 preguntas sintéticas de desarrollo del segundo piloto revisado. De ellas, 100 tenían evidencia, 12 carecían de respuesta y ocho requerían aclaración. La medida principal es la media de cobertura de posición, tiempo y autoría, con 20 preguntas por categoría. Cada pregunta puntúa según la fracción de sus mensajes indispensables que llega al contexto, incluida la ventana reciente. Antes de medir, se propuso conservar una variante si ganaba al menos cinco puntos porcentuales en la medida principal frente a la entrada original y perdía como máximo dos en paráfrasis. Mejorar la entrada tampoco bastaría para integrar V2 sin superar a V1 en una prueba independiente.

Se mantuvieron los pesos, el contrato, el lector estricto y el ejecutor. Cada historia se preparó una vez para todos los métodos. V1 agrupa mensajes y V2 usa mensajes individuales. Ambas tienen cinco bloques y 2048 unidades de texto de memoria adicional. El [programa de entradas](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/input_experiment.py) define las variantes.

- **Original** reproduce el [experimento 1](../functiongemma-diagnostico/README.md).
- **Sin contexto** conserva la pregunta y la fecha y retira el último mensaje de cada autor de la entrada del planificador.
- **Separado** mantiene ambos mensajes, los ordena cronológicamente, indica su autor y separa la petición actual.
- **Restricciones** añade a Separado la instrucción de omitir filtros opcionales no pedidos.
- **Única** conserva la entrada original y refuerza únicamente la orden de detenerse tras una llamada.

## Resultados

| Método | Principal | General | Posición | Tiempo | Autoría | Paráfrasis | Mixtas | Completas de 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | 65,0 % | 57,0 % | 80 % | 42,5 % | 72,5 % | 50 % | 40 % | 49 |
| Original | 21,7 % | 15,5 % | 20 % | 40 % | 5 % | 5 % | 7,5 % | 13 |
| Sin contexto | 19,2 % | 18,5 % | 20 % | 32,5 % | 5 % | 10 % | 25 % | 12 |
| Separado | 25,8 % | 22,0 % | 20 % | 47,5 % | 10 % | 20 % | 12,5 % | 18 |
| Restricciones | 25,8 % | 23,5 % | 20 % | 47,5 % | 10 % | 25 % | 15 % | 19 |
| Única | 20,8 % | 15,0 % | 20 % | 37,5 % | 5 % | 5 % | 7,5 % | 13 |

| Entrada | Válidas de 120 | Salidas con varias llamadas | Pérdidas por llamada inválida de 132 mensajes | Pérdidas por filtros | Tema en 80 consultas temáticas | Memoria indebida de 12 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 78 | 35 | 47 | 62 | 0 | 3 |
| Sin contexto | 106 | 0 | 13 | 91 | 1 | 7 |
| Separado | 96 | 17 | 22 | 76 | 0 | 3 |
| Restricciones | 102 | 12 | 16 | 79 | 0 | 5 |
| Única | 76 | 39 | 53 | 56 | 0 | 5 |

Solo las llamadas aceptadas llegan a aplicar filtros. Por eso pueden crecer las pérdidas por filtros cuando bajan los rechazos. Ninguna entrada pidió aclaración. La única consulta temática de las 400 oportunidades fue en `piloto2-4-1-4` sin contexto y no recuperó evidencia.

- **Separar el contexto** ganó 4,17 puntos en la medida principal frente a la entrada original. El intervalo exploratorio del 95 % fue de 0 a 10 puntos con 10 000 remuestreos emparejados de 12 familias, semilla 42. El umbral de cinco puntos queda dentro del intervalo. Las únicas mejoras fueron `piloto2-1-1-0`, `piloto2-1-1-4` y `piloto2-2-1-1`, todas de biblioteca. Al retirar ese escenario la diferencia se anula. Cambiaron a la vez el orden de presentación, las etiquetas y el formato.
- **Pedir menos restricciones** conservó exactamente las mismas tres ganancias. De 102 planes válidos, 99 pidieron al asistente y 99 ordenaron desde el final. La diferencia principal frente a V1 fue de −39,2 puntos con intervalo de −57,5 a −20,0.
- **Retirar el contexto** ganó validez pero perdió 2,5 puntos en la medida principal. En mixtas obtuvo la mayor cobertura de V2. En total completó una pregunta menos que la original. **Insistir en una sola llamada** tampoco resolvió la repetición.

Los [resultados detallados](resultados/resumen.json) incluyen los intervalos y la coincidencia exacta con la anotación para autor, alcance y fechas sobre 100 preguntas con evidencia y orden sobre 20 de posición. Los fallos cuentan como desaciertos. Un plan alternativo puede recuperar los mismos mensajes. El [diagnóstico por pregunta](resultados/diagnostico.csv) permite separar ambos criterios. El conjunto se ha usado para explorar variantes, las anotaciones son automáticas y los intervalos no se ajustaron por comparaciones múltiples.

## ¿Está limitando el contrato las consultas?

La [auditoría estructural](../../reports/functiongemma-entrada/scripts/audit_plan_capacity.py) tradujo las sesiones numéricas a primera, anterior y actual cuando eran equivalentes en el historial. El contrato representó 116 de 120 planes, incluidas las 100 preguntas con evidencia. En los 116 reprodujo los identificadores y el orden del selector de referencia antes de la clasificación semántica. Las cuatro excepciones pedían una sesión 9 inexistente. Los historiales tienen tres sesiones. La traducción conoce el número de sesión activa y la anotación, información que el modelo no recibe de forma explícita.

Esto mide capacidad de representación, no facilidad de generación. El lenguaje de consulta estructurado (SQL) directo podría expresar una sesión intermedia arbitraria, el penúltimo mensaje o varias condiciones alternativas. No se midió su generación. Para compararlo convendría incluir esos casos y exigir una única lectura validada sobre el historial autorizado, con corte temporal y límites controlados por el programa. Ver [resultados de capacidad](resultados/capacidad.json).

## Ejemplo aparte · Recordar una idea sobre modelos de difusión

Las 20 paráfrasis de desarrollo repiten cinco preguntas distintas. Las 50 paráfrasis entre desarrollo y prueba tienen una sesión numérica anotada. Falta una evaluación específica de recuerdo temático abierto, errores ortográficos y cambio de idioma.

Se construyó [un historial ficticio](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/topic_probe.py) de 24 mensajes con tres versiones de la evidencia del usuario en el mensaje 2 de la primera sesión. Se cruzaron con cuatro preguntas en español correcto, con erratas, con el término inglés y con «difussion». Es una sola historia con variantes, fuera del promedio y sin valor de confirmación independiente. El mensaje 8 habla de difusión de noticias.

1. La comparación literal de SQLite con `LIKE '%difusión%'` devolvió los mensajes 2 y 8 en español. En las otras versiones solo devolvió el distractor 8. `LIKE '%diffusion%'` encontró el mensaje 2 únicamente en la versión inglesa. Las grafías «difusion» y «difussion» no encontraron ninguno.
2. V1 mostró la evidencia en 12 de 12 combinaciones, con 12 o 13 mensajes adicionales visibles. Esto acredita presencia, no que el tema fuera el motivo de selección. FunctionGemma con entrada original obtuvo cero de 12. Generó tema en nueve casos, pero en los doce filtró por asistente y sesión anterior. El mensaje correcto ya estaba excluido.
3. Como control se buscaron todos los mensajes del usuario en las tres sesiones con EmbeddingGemma. Con la pregunta completa, el mensaje explícito quedó primero en las ocho combinaciones en español o inglés. Las similitudes estuvieron entre 0,418 y 0,465. Con el tema limpio «modelos de difusión» también quedó primero, con 0,472 en español y 0,428 en inglés. El [umbral del ejecutor](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/evaluate.py) de 0,55 descartó los ocho aciertos potenciales. Este control usa la pregunta o el tema limpio, no el texto generado por FunctionGemma.
4. Al describir solo la idea de quitar ruido paso a paso para restaurar fotos, el mensaje quedó undécimo de doce con las cuatro preguntas y último con el tema limpio. Bajar el umbral por sí solo no lo situaría entre los cinco primeros. Esa descripción tampoco identifica inequívocamente un modelo de difusión. Conviene distinguir evidencia relacionada de una afirmación explícita.

[Resultados completos del ejemplo](resultados/tema.json). La aplicación no cambió de umbral. Antes de modificarlo conviene medir el orden de los mensajes correctos y la recuperación indebida en preguntas sin respuesta con más historias, incluyendo términos ambiguos.

## Reproducción y decisión

Se ejecutó en Google Colab con una Tesla T4, precisión de 32 bits para FunctionGemma y lotes de ocho. Se verificaron los pesos reconstruidos y las huellas del corpus. Persistió la advertencia del tokenizador del primer experimento. Se comprobaron las [dos preguntas iniciales](https://github.com/nakato156/ramem/blob/9652e7a1ee823fd37c215bea71c7eebeb743241d/experiments/v2/reports/functiongemma-entrada/resultados/smoke.jsonl), las [720 mediciones](resultados/scores.jsonl) y la [configuración](resultados/run.json). Las 120 salidas nativas originales y los mensajes visibles de V1 y V2 coincidieron con el experimento 1.

Preparar el paquete con `experiments/v2/package_pilot.py` e incluir la auditoría de `reports/pilot-02/revised/audit.json` como `audit.json` en la raíz del paquete. Usar las revisiones y dependencias registradas, con el directorio de pesos configurado mediante `RAMEM_WEIGHTS`. Desde la raíz del paquete remoto ejecutar en orden y revisar la salida de las dos preguntas antes del lote.

    PYTHONPATH=src python experiments/v2/input_experiment.py audit.json smoke --smoke
    PYTHONPATH=src python experiments/v2/input_experiment.py audit.json development
    PYTHONPATH=src python experiments/v2/topic_probe.py

Descargar los archivos de desarrollo y el ejemplo antes de detener la sesión. Con los archivos guardados en este informe, ejecutar localmente desde la raíz del proyecto.

    PYTHONPATH=src:experiments/v2 python experiments/v2/reports/functiongemma-entrada/scripts/audit_input_experiment.py
    PYTHONPATH=src:experiments/v2 python experiments/v2/reports/functiongemma-entrada/scripts/audit_plan_capacity.py

**Decisión propuesta.** Conservar la entrada original de control. En los pares mínimos previstos incluir recuerdo temático abierto con el mismo contenido en distintos idiomas, erratas y formulaciones indirectas. Medir por separado interpretación, puesto del mensaje antes del umbral y falsos positivos. Reservar la comparación con SQL directo para preguntas que distingan su capacidad de la del contrato. No se ha entrenado ni cambiado el modelo.
