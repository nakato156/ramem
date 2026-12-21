# RaMem V1 frente a V2 con FunctionGemma

**V1 recuperó el 46,0 % de la evidencia indispensable. V2 con FunctionGemma recuperó el 25,0 %.** La diferencia fue de −21,0 puntos porcentuales para V2, con un intervalo del 95 % de −31,0 a −11,7. Con la implementación y el modelo evaluados, el resultado favorece mantener V1.

## Qué se comparó

- **V1** ejecutó el constructor de contexto de producción, con su búsqueda híbrida y sus exclusiones habituales.
- **V2** generó una llamada nativa con FunctionGemma en precisión de 32 bits y ejecutó los planes válidos con los filtros de SQLite y la búsqueda semántica del piloto. El modelo usó la revisión base fijada en el repositorio, sin ajuste fino de RaMem. La recuperación de V2 se basó exclusivamente en sus propios planes, sin un enrutador de reglas ni planes anotados. Una llamada inválida dejó vacía la recuperación adicional.

Los dos métodos recibieron las mismas 180 preguntas reservadas, los mismos historiales y la misma ventana reciente, con un máximo de cinco bloques y 2.048 tokens de memoria. Se midió qué evidencia quedó visible en el contexto, incluida la ventana reciente. El corpus contiene preguntas sintéticas y anotaciones revisadas automáticamente. La prueba cubre recuperación de evidencia. La calidad de las respuestas finales queda fuera de su alcance.

Este es un informe histórico. Las 180 preguntas ya se habían reutilizado, de modo que la comparación se hizo en casos conocidos.

### Diferencia de parada con el planificador del servicio

La generación histórica de [compare_functiongemma.py](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/compare_functiongemma.py) paraba solo con el token de fin de secuencia del modelo o con 128 tokens nuevos. El [planificador del servicio](../../../../src/ramem/memory/planner.py) también para al cerrar la llamada con `<end_function_call>`. El ejecutor histórico podía recibir una segunda llamada y rechazar la secuencia completa. En la comparación de arquitectura también cambiaron la selección de candidatos y la ruta de respaldo, por lo que la contribución de cada cambio sigue sin medirse por separado.

## Resultados de recuperación

La cobertura es el promedio por pregunta de la proporción de mensajes indispensables que llegaron al contexto. Una pregunta cuenta como completa cuando incluye todos esos mensajes. Los intervalos del 95 % para la diferencia de cobertura se calcularon con 10.000 remuestreos emparejados por familia.

| Categoría | Cobertura V1 | Cobertura V2 | Diferencia de V2 en puntos porcentuales | Intervalo del 95 % | Completas V1 | Completas V2 |
|---|---:|---:|---:|---:|---:|---:|
| **Total** | **46,0 %** | **25,0 %** | **−21,0** | **[−31,0, −11,7]** | **58/150** | **32/150** |
| Posición | 40,0 % | 23,3 % | −16,7 | [−36,7, −3,3] | 12/30 | 7/30 |
| Tiempo | 38,3 % | 40,0 % | +1,7 | [−3,3, +6,7] | 10/30 | 12/30 |
| Autoría | 53,3 % | 0,0 % | −53,3 | [−71,7, −33,3] | 13/30 | 0/30 |
| Paráfrasis | 60,0 % | 43,3 % | −16,7 | [−40,0, +3,3] | 18/30 | 13/30 |
| Consultas mixtas | 38,3 % | 18,3 % | −20,0 | [−33,3, −5,0] | 5/30 | 0/30 |

FunctionGemma produjo **130 planes válidos de 180**. Todos solicitaron una búsqueda. De las 50 llamadas rechazadas, 26 fallaron al leer los argumentos en formato de objeto de JavaScript (JSON), 21 quedaron registrados como `ValueError` y 3 al validar los argumentos.

Entre las 18 preguntas sin respuesta, V1 añadió memoria en 18 y V2 en 10. De los ocho casos que V2 dejó sin memoria, seis produjeron una llamada inválida y dos ejecutaron una búsqueda sin resultados incluidos en el contexto. Hubo otras 12 preguntas etiquetadas como ambiguas, que se contabilizaron aparte.

## Tiempo de ejecución

Los dos métodos se ejecutaron en una GPU NVIDIA Tesla T4 de Google Colab. Se excluyeron la carga de modelos y la construcción de índices. V1 se midió por consulta. Para V2, la generación y lectura de planes se midió por lote de hasta ocho preguntas y se repartió entre sus integrantes antes de sumar la ejecución individual. Por ello, el tiempo de V2 representa un coste amortizado por pregunta.

| Método | Mediana (ms) | Percentil 95 (ms) |
|---|---:|---:|
| V1, por consulta | 79,9 | 121,4 |
| V2, amortizado por pregunta | 667,0 | 754,5 |

## Diagnóstico detallado

El [diagnóstico por etapas](diagnostico.md) sigue los 198 mensajes indispensables. Incluye las llamadas inválidas, los filtros que excluyeron evidencia, las posiciones de los mensajes que quedaron fuera del límite, ejemplos con sus identificadores y los tiempos por categoría.

## Código y resultados

Se verificaron las 360 mediciones descargadas antes de cerrar la sesión de Colab.

- [Evaluador de la comparación directa](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/compare_functiongemma.py)
- [Corpus reservado](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/pilot2_corpus_revised/test.jsonl) y [auditoría del corpus](../pilot-02/revised/audit.json)
- [Mediciones por pregunta](resultados/scores.jsonl)
- [Intervalos emparejados](resultados/intervalos.json)
- [Configuración y huellas de la ejecución](resultados/run.json)
