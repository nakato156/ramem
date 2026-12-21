# Diagnóstico de V1 frente a V2 con FunctionGemma

La comparación directa contiene 180 preguntas y 360 registros. Las 150 preguntas con evidencia tienen 198 mensajes indispensables anotados. V1 incluyó 91 y V2 incluyó 43. Estos conteos por mensaje complementan la media por pregunta del [informe principal](README.md), que da el mismo peso a una pregunta con uno o con varios mensajes indispensables.

## En qué etapa se quedó la evidencia de V2

Cada mensaje indispensable se cuenta una vez por pregunta. Si aparecía completo en la ventana reciente, se acredita en esa columna aunque el plan fallara o el mensaje también apareciera en memoria.

| Categoría | Indispensables | En ventana reciente | En memoria adicional | Llamada inválida | Excluidos por filtros | Pasaron los filtros y quedaron fuera de la salida |
|---|---:|---:|---:|---:|---:|---:|
| Posición | 30 | 6 | 1 | 3 | 17 | 3 |
| Tiempo | 36 | 6 | 6 | 9 | 15 | 0 |
| Autoría | 42 | 0 | 0 | 20 | 21 | 1 |
| Paráfrasis | 30 | 0 | 13 | 3 | 10 | 4 |
| Consultas mixtas | 60 | 0 | 11 | 26 | 23 | 0 |
| **Total** | **198** | **12** | **31** | **61** | **86** | **8** |

Los 12 mensajes de la ventana reciente estaban visibles para ambos métodos. De los 31 que entraron por la memoria adicional de V2, V1 también mostró 14 y omitió 17. De los 155 que omitió V2, V1 mostró 65 y también omitió 90. Entre esos 65 mensajes que solo mostró V1, 35 corresponden a una llamada inválida, 27 quedaron fuera de los filtros y 3 quedaron fuera de la salida limitada.

Para reconstruir los filtros, el script ejecutó la consulta SQLite de cada plan válido con el límite SQL desactivado y conservó el orden. Después contrastó los candidatos con los identificadores devueltos y los registros de evidencia visible. Para los planes sin consulta semántica, verificó además que la consulta original y el corte a cinco reprodujeran toda la salida registrada. La reconstrucción local se limitó a consultas de lectura.

### Filtros que excluyeron evidencia

Cada fila es una combinación exclusiva. Una combinación indica que el mensaje incumplía cada condición enumerada.

| Condiciones que excluyeron el mensaje | Mensajes |
|---|---:|
| Solo autor | 22 |
| Solo sesión | 13 |
| Solo fecha inicial | 8 |
| Sesión y autor | 16 |
| Sesión y fecha inicial | 12 |
| Autor y fecha inicial | 9 |
| Sesión, autor y fecha inicial | 6 |
| **Total** | **86** |

El filtro de autor aparece en 53 exclusiones, el de sesión en 47 y el de fecha inicial en 35. Estos totales se solapan. Cero exclusiones incumplieron la fecha final o el límite de fecha de la pregunta.

### Orden, límite y contexto final

Los ocho mensajes que pasaron los filtros y quedaron fuera de la salida eran de planes sin consulta semántica. Todos ocupaban la sexta o séptima posición en el orden del plan. El ejecutor conservó cinco resultados. Cada mensaje indispensable devuelto por el ejecutor apareció completo en el contexto. El empaquetado omitió **cero** mensajes indispensables ya devueltos.

De los 130 planes válidos, 28 devolvieron una lista vacía. Sus filtros ya dejaban cero candidatos antes del corte. Los otros 102 devolvieron al menos un mensaje.

## Planes y errores registrados

| Categoría | Preguntas | Planes válidos | Error al leer JSON | ValueError | Error de validación del esquema |
|---|---:|---:|---:|---:|---:|
| Posición | 30 | 26 | 4 | 0 | 0 |
| Tiempo | 30 | 25 | 4 | 1 | 0 |
| Autoría | 30 | 17 | 8 | 5 | 0 |
| Paráfrasis | 30 | 27 | 0 | 0 | 3 |
| Consultas mixtas | 30 | 17 | 7 | 6 | 0 |
| Ausencia o ambigüedad | 30 | 18 | 3 | 9 | 0 |
| **Total** | **180** | **130** | **26** | **21** | **3** |

Los argumentos se leen en formato JSON, la notación de objetos de JavaScript. El registro guarda la clase de excepción y el plan validado cuando existe. El texto de las llamadas fallidas y el detalle de la excepción quedaron fuera del registro. La clase `ValueError` puede corresponder a distintas comprobaciones del lector.

| Campo del plan válido | Valores observados |
|---|---|
| Acción | Buscar en los 130 casos |
| Sesión | Anterior en 102, primera en 14, actual en 9, todas en 5 |
| Autor | Asistente en 126, usuario en 4 |
| Orden | Descendente en 127, ascendente en 3 |
| Límite solicitado | 10 mensajes en 126, 5 en 4 |
| Fecha inicial | Presente en 124 |
| Fecha final | Presente en los 130 |
| Consulta semántica | Presente en 1, ausente en 129 |

El único plan con consulta semántica fue `piloto2-5-7-3`, etiquetado como ambiguo. El plan usó «Para encuadernación artesanal queda pendiente verificar el código de acceso del turno 2.». Pasaron 15 mensajes por los filtros y el ejecutor devolvió `[26, 20, 30]`. Las puntuaciones semánticas individuales quedaron fuera del registro.

## Casos reproducibles por identificador

Los identificadores de mensaje son locales a cada historia. «SQL sin límite» conserva el orden del plan ejecutado.

| Caso | Pregunta | Evidencia | Resultado observable |
|---|---|---:|---|
| `piloto2-0-4-0` | «Pásame el primer mensaje del historial de teatro escolar, en la sesión 1.» | `0` | El plan eligió la primera sesión, filtró por asistente y ordenó de más reciente a más antiguo. El mensaje `0` es del usuario. SQL sin límite dio `[12, 11, 9, 8, 7, 4]`. V2 devolvió `[12, 11, 9, 8, 7]`. |
| `piloto2-0-4-1` | «En la sesión 1 de teatro escolar, cita el último mensaje.» | `12` | El plan eligió la sesión anterior y la fecha inicial del 10 de septiembre. El mensaje `12` quedó fuera por sesión y fecha inicial. V2 devolvió `[24, 23, 19, 18, 16]`. |
| `piloto2-0-4-2` | «Recupera de la sesión anterior el primer mensaje del asistente sobre teatro escolar.» | `14` | El plan ordenó de más reciente a más antiguo. SQL sin límite dio `[24, 23, 19, 18, 16, 14]`. El mensaje `14` ocupó el sexto lugar. V2 devolvió los cinco primeros. |
| `piloto2-2-9-1` | «¿Qué lugar recomendaste tú para piñón en el acta intermedia?» | `17` | SQL sin límite dio `[31, 30, 29, 28, 23, 18, 17]`. V2 devolvió `[31, 30, 29, 28, 23]`. El mensaje `17` ocupó el séptimo lugar. |
| `piloto2-0-8-1` | «En la sesión 1 de observatorio escolar, cita el último mensaje.» | `13` | El lector registró `JSONDecodeError`. V2 devolvió una lista vacía. |
| `piloto2-1-4-4` | «Quiero recuperar la anotación sobre la imagen de vestuario del día anterior.» | `18` | V2 devolvió `[25, 24, 21, 19, 18]` e incluyó toda la evidencia. V1 omitió el mensaje `18`. |

## Comparación pregunta por pregunta

Una victoria indica que un método incluyó una fracción mayor de los mensajes indispensables en la misma pregunta. Los empates incluyen aciertos completos, aciertos parciales iguales y omisiones de ambos métodos.

| Categoría | V1 recuperó más | Empate | V2 recuperó más |
|---|---:|---:|---:|
| Posición | 5 | 25 | 0 |
| Tiempo | 5 | 21 | 4 |
| Autoría | 19 | 11 | 0 |
| Paráfrasis | 12 | 11 | 7 |
| Consultas mixtas | 15 | 11 | 4 |
| **Total** | **56** | **79** | **15** |

### Ausencia y ambigüedad

| Intención anotada | Preguntas | V1 añadió memoria | V2 añadió memoria | V2 buscó y devolvió vacío | Llamada inválida de V2 |
|---|---:|---:|---:|---:|---:|
| Ausencia de evidencia | 18 | 18 | 10 | 2 | 6 |
| Necesidad de aclaración | 12 | — | 6 | 0 | 6 |

La métrica publicada de recuperación indebida se calculó sobre las 18 preguntas de ausencia. V2 produjo seis búsquedas con resultados y seis llamadas inválidas en las 12 preguntas de ambigüedad. Emitió cero planes de aclaración.

## Tiempos por categoría

V1 mide cada consulta. Para V2, el tiempo de generación y lectura del plan se reparte entre los integrantes del lote y se suma a la ejecución individual. Es un coste amortizado. Se excluyeron la carga de modelos y la preparación del índice o de los vectores del historial.

| Categoría | Mediana V1 (ms) | Percentil 95 V1 (ms) | Mediana amortizada V2 (ms) | Percentil 95 amortizado V2 (ms) |
|---|---:|---:|---:|---:|
| Posición | 78,6 | 127,7 | 641,4 | 754,8 |
| Tiempo | 80,8 | 120,7 | 650,1 | 706,3 |
| Autoría | 79,8 | 118,4 | 712,1 | 742,2 |
| Paráfrasis | 78,0 | 108,6 | 433,5 | 708,1 |
| Consultas mixtas | 79,7 | 115,5 | 670,9 | 680,5 |
| Ausencia o ambigüedad | 81,7 | 121,3 | 675,6 | 1.313,9 |
| **Total** | **79,9** | **121,4** | **667,0** | **754,5** |

## Archivos para depurar

- [Diagnóstico por pregunta](resultados/diagnostico-por-pregunta.csv) con los 180 enunciados, planes válidos, excepciones, candidatos de SQLite y resultados de ambos métodos.
- [Traza por mensaje indispensable](resultados/traza-evidencia.csv) con los 198 textos anotados, su autor, sesión, fecha y etapa observada.
- [Mediciones originales](resultados/scores.jsonl) con los 360 registros y [configuración y huellas](resultados/run.json).
- [Script de reconstrucción](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/diagnose_functiongemma.py).

Desde la raíz del repositorio, el diagnóstico se puede regenerar en local sin cargar los modelos:

    PYTHONPATH=src python experiments/v2/diagnose_functiongemma.py \
      experiments/v2/pilot2_corpus_revised experiments/v2/reports/functiongemma-vs-v1/resultados
