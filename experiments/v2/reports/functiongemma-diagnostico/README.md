# Experimento 1 · Diagnóstico de las llamadas de FunctionGemma

**Decisión propuesta — mantener la primera versión (V1) de RaMem y estudiar la entrada de FunctionGemma en la segunda versión (V2).** Generar más de una llamada explica 35 de 42 rechazos. Incluso si aprovecháramos la primera llamada válida de esas secuencias, la cobertura general alcanzaría como máximo el 22,5 % frente al 57 % de V1.

## Pregunta y método

¿Podría un fallo de integración explicar la pérdida de evidencia? Si así fuera, recuperar llamadas válidas de las salidas rechazadas debería cerrar buena parte de la diferencia. Se conservó el lector original y se registraron la entrada, los identificadores generados con relleno, el texto hasta la parada, la entrada exacta del lector, las excepciones y los tiempos. No se cambiaron pesos, instrucciones ni filtros.

Se usaron las 120 preguntas sintéticas de desarrollo revisadas automáticamente. De ellas, 100 exigen evidencia, 12 carecen de respuesta y ocho requieren aclaración. La [prueba anterior](../functiongemma-vs-v1/README.md) usó otras 180 preguntas. La diferencia entre ambas mediciones no demuestra que el modelo haya empeorado.

En Google Colab se verificaron las revisiones fijadas y las huellas de los archivos reconstruidos. Se utilizó una Tesla T4, FunctionGemma en 32 bits, generación determinista, máximo de 128 unidades de texto del modelo y lotes de ocho. El presupuesto de memoria adicional fue de cinco bloques y 2048 unidades de texto. La [configuración](resultados/run.json) registra las versiones y huellas. Se observó una advertencia sobre la expresión regular del tokenizador. Se conservó la configuración original y queda sin determinar si afecta al resultado.

## Qué falló

| Salida observada | Preguntas | Diagnóstico |
|---|---:|---|
| Una llamada aceptada | 78 | Las 78 buscaron en orden descendente, 75 filtraron por asistente y ninguna incluyó tema. |
| Dos llamadas completas | 24 | Ambas se leen por separado. La segunda omite la fecha final. El lector recibe ambas juntas y señala datos sobrantes. |
| Segunda llamada truncada | 11 | Diez primeras llamadas son válidas. Una contiene la fecha imposible 2026-10-001. |
| Una llamada con fecha inválida | 3 | Las tres generaron 2026-09-00. |
| Respuesta libre | 4 | El modelo se disculpa o rechaza la petición en inglés. |

El cierre nativo de inicio de respuesta de herramienta se reconoció en las 78 llamadas aceptadas. Los 24 errores de lectura terminaron exactamente en 122 unidades con dos llamadas completas. En las 11 salidas que agotaron el límite ya había terminado la primera llamada. Ampliarlo permitiría continuar la segunda, aunque el contrato exige una sola.

Se reprodujeron dos debilidades del lector con temas construidos para la prueba. Una coma seguida de una clave y dos puntos dentro del tema, o un salto de línea, pueden romper la lectura. Ninguno explica los 42 rechazos de este lote.

## Evidencia recuperada

La cobertura promedia la fracción de mensajes indispensables visibles por pregunta, incluida la ventana reciente. Cada categoría contiene 20 preguntas.

| Categoría | V1 | V2 |
|---|---:|---:|
| Posición | 80 % | 20 % |
| Tiempo | 42,5 % | 40 % |
| Autoría | 72,5 % | 5 % |
| Paráfrasis | 50 % | 5 % |
| Mixtas | 40 % | 7,5 % |
| Promedio de posición, tiempo y autoría | 65 % | 21,7 % |
| General | 57 % | 15,5 % |

La diferencia principal fue de −43,3 puntos porcentuales, con intervalo del 95 % de −60,8 a −24,2. La general fue de −41,5 puntos, con intervalo de −53 a −30. Se realizaron 10 000 remuestreos emparejados por familia con semilla 42. Hay 12 familias en el promedio principal y 20 en el general. Las plantillas compartidas limitan la generalización.

De 132 mensajes indispensables, ocho aparecieron en la ventana reciente y diez llegaron por memoria adicional. Se perdieron 47 por llamadas inválidas, 62 por filtros y cinco por el corte. Los 67 casos con evidencia y plan válido alcanzaron 18,7 % frente al 61,2 % de V1 en esas mismas preguntas.

- En `piloto2-0-0-0`, la primera sesión se interpretó correctamente. Filtrar por asistente y ordenar desde el final excluyó el mensaje inicial del usuario.
- En `piloto2-1-0-0`, la consulta sobre arcilla de ayer recuperó el mensaje 23.
- En `piloto2-1-1-0`, dos llamadas completas provocaron un rechazo aunque cada una era legible por separado.

V2 añadió memoria en tres de doce ausencias. Las otras nueve fueron llamadas inválidas. En los ocho casos ambiguos añadió memoria sin pedir aclaración. La mediana de V1 fue de 79,6 milisegundos por consulta y la de V2 de 758,8 milisegundos amortizados por pregunta, incluyendo instrumentación. El segundo tiempo no estima la espera de una petición aislada.

## Qué cambiaría la decisión

| Simulación sobre las mismas trazas | General | Promedio principal |
|---|---:|---:|
| Aceptar la primera llamada válida de las secuencias dobles | Hasta 22,5 % | Hasta 25 % |
| Usar V1 cuando falla la llamada | 28,5 % | 25,8 % |

La primera simulación ejecuta las consultas de solo lectura de las primeras llamadas y acredita todos los candidatos pertinentes, antes de empaquetarlos. Elevaría la validez técnica de 78 a 112 de 120. La segunda sustituye el contexto completo ante error y aumentaría la recuperación indebida a 12 de 12 ausencias. Ninguna política se activó en el producto.

**Siguiente decisión conjunta.** Probar si el contexto reciente induce restricciones injustificadas. Mantener el lector estricto como control y medir por separado repetición de llamadas, filtros, uso del tema y cobertura. La evidencia actual no justifica entrenar o cambiar de modelo. El efecto del contexto sigue sin demostrarse.

## Verificación y reproducción

Los [dos casos iniciales](https://github.com/nakato156/ramem/blob/9652e7a1ee823fd37c215bea71c7eebeb743241d/experiments/v2/reports/functiongemma-diagnostico/resultados/smoke.jsonl) coincidieron en texto generado y candidatos al repetirse en el lote de ocho. Se reprodujeron las 120 decisiones del lector y las 78 consultas aceptadas. Las 42 salidas rechazadas quedaron clasificadas. Se verificaron las 240 mediciones antes de apagar Colab.

Para reproducir en Colab, preparar el paquete con `experiments/v2/package_pilot.py` e incluir la [auditoría revisada](../pilot-02/revised/audit.json) como `audit.json` en la raíz del paquete. Con las dependencias y pesos indicados en la configuración, ejecutar desde la raíz primero con límite 2 en una carpeta separada y después con límite 120.

    PYTHONPATH=src python experiments/v2/compare_functiongemma.py experiments/v2/pilot2_corpus_revised audit.json development --limit 120

Las [mediciones originales](resultados/scores.jsonl), los [intervalos](resultados/intervalos.json) y la [tabla de tiempos](resultados/README.md) se descargaron de Colab. Para regenerar el [diagnóstico por pregunta](resultados/diagnostico.csv) y el [resumen de simulaciones](resultados/diagnostico.json) sin inferencia, ejecutar desde la raíz del repositorio.

    PYTHONPATH=src:experiments/v2 python experiments/v2/reports/functiongemma-diagnostico/scripts/audit_functiongemma.py
