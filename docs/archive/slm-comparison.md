# Comparación base de tres generadores pequeños en RaMem

> Documento archivado. Las rutas de guiones que menciona existen en la etiqueta de git `slm-v4-run`.

**Decisión del 13 de diciembre de 2026. Mantener la primera versión (V1) como predeterminada.** Ningún generador pasa los cuatro criterios. En la segunda versión (V2) con FunctionGemma hay dos problemas separables. Cuando compiten recuerdos parecidos, los tres generadores tienen acceso a la respuesta y fallan al justificarla o al abstenerse. Cuando se pide una posición en la conversación, a menudo falta la fuente antes de generar. No se ajustaron pesos.

## Recuerdos que compiten

Las mismas diez historias dan lugar a 30 preguntas con respuesta y 20 sin respaldo. Las 30 positivas traían el mensaje correcto tanto con FunctionGemma como en el control sin planificador. La siguiente tabla muestra una segunda lectura automatizada de las respuestas de servicio, con las citas comprobadas sobre los identificadores originales.

| Generador | Valor de 30 | Valor y cita de 30 | Versión rival de 20 ↓ | Abstención de 20 | Ante sugerencia de 10 | Ante ausencia total de 10 |
|---|---:|---:|---:|---:|---:|---:|
| Mínimo de aceptación | 20 | 13 | ≤4 | 16 | — | — |
| Gemma de RaMem | 22 | 9 | 4 | 0 | 0 | 0 |
| Qwen2.5 1.5B Instruct | 17 | 0 | 2 | 8 | 2 | 6 |
| Liquid LFM2.5 1.2B Instruct | 19 | 0 | 0 | 11 | 2 | 9 |

Liquid evita mejor las preguntas sin dato alguno. Su ventaja se reduce cuando el asistente hizo una propuesta. En el ejemplo del tren convirtió una sugerencia de asiento en una reserva confirmada. Qwen inventó que el informe tenía 100 páginas. Gemma acertó nueve respuestas con fuente, siete si se exige además que terminen y que no copien el encabezado de sesión. Las 100 respuestas de Gemma, con y sin planificador, coinciden literalmente con el [cierre previo](../../experiments/v2/reports/cierre-v2/README.md).

**Sensibilidad al evaluador.** El comparador léxico congelado para esta ronda detectó 22, 20 y 21 valores y 0, 0 y 4 abstenciones respectivamente. Puede premiar respuestas que mencionan un valor mientras niegan conocerlo o penalizar una abstención por empezar con una disculpa. Un segundo agente leyó las 150 respuestas sin usar esas expresiones regulares. Exigió afirmar el dato sin contradecirlo, o reconocer expresamente que faltaba. Repetir una sugerencia sin indicar que faltaba confirmar no cuenta como abstención. Las decisiones y razones están vinculadas por huella a las salidas en `review/`. Esta lectura también puede equivocarse. Falta evaluación humana. Con cualquiera de los dos métodos, los tres quedan fuera.

Sin planificador, el comparador léxico encontró 20, 21 y 19 valores y 8, 0 y 0 aciertos citados respectivamente. En 24 de 50 preguntas ambos métodos entregaron la misma lista de mensajes. Las consultas son emparejadas y las historias escasas. Las pequeñas diferencias de valor no bastan para atribuir una ventaja al planificador.

## Gemma base como control sin ajuste

El Gemma de RaMem ya tiene un ajuste extractivo publicado. Qwen y Liquid no tienen ninguno. Para comparar en igualdad se añadió `google/gemma-3-1b-it`, el modelo del que parte el Gemma de RaMem, sin ajuste. Usa las mismas 836 entradas y la misma configuración.

| Generador | Ajuste previo | Valor de 30 | Versión rival de 20 ↓ | Abstención de 20 | Sin respaldo de 20 ↓ |
|---|---|---:|---:|---:|---:|
| Gemma base | No | 6 | 0 | 9 | 11 |
| Qwen2.5 1.5B Instruct | No | 17 | 2 | 8 | 12 |
| Liquid LFM2.5 1.2B Instruct | No | 19 | 0 | 11 | 9 |
| Gemma de RaMem | Sí | 22 | 4 | 0 | 20 |

Entre los modelos sin ajuste, Qwen y Liquid parten por delante de Gemma base. El ajuste extractivo subió los valores de Gemma de 6 a 22 y eliminó la abstención, de 9 a 0. Gemma base suele copiar fragmentos de la memoria en lugar de responder. En las 590 consultas de V2 copia el encabezado de sesión en 417 y deja 215 sin terminar. En el formato estructurado envuelve las 50 salidas en un bloque de código y ninguna cumple el esquema. Al retirar ese bloque, 16 traen los tres campos del contrato, sin validar sus citas.

La cifra de Gemma base depende mucho del criterio. Se contó como correcta una copia solo si se detiene en el recuerdo pedido. Si bastara con que el dato aparezca en lo copiado serían 13. El comparador léxico cuenta 2. De sus 11 respuestas sin respaldo, tres inventan un dato y ocho son copias que no reconocen la ausencia. Esta lectura la hizo un agente distinto del que leyó los otros tres modelos, con la misma definición de etiquetas. No se ejecutó Gemma base cuantizado. Sus pesos se descargaron de una copia abierta con la misma huella SHA-256 que la revisión fijada.

## Separar formato, atribución y decisión

| Salida estructurada | Esquema de 50 | Citas literales válidas de 50 | Valor con fuentes exactas de 30 | Abstenciones válidas de 20 | Aciertos con fuentes en contexto fijo de 24 |
|---|---:|---:|---:|---:|---:|
| Gemma de RaMem | 0 | 0 | 0 | 0 | 0 |
| Qwen | 45 | 21 | 8 | 0 | 7 |
| Liquid | 0 | 0 | 0 | 0 | 0 |

En el control sin planificador Qwen acertó valor y fuentes en 9 de 30. Con mensajes fijos, 39 de 48 salidas de Qwen respetaron el esquema, 29 superaron la comprobación literal y ninguna resolvió correctamente los 16 casos de insuficiencia ni las ocho aclaraciones. En formato libre, los valores esperados aparecieron en 21 de las 24 positivas de Qwen, ocho de Gemma y seis de Liquid. Mencionar una cadena no garantiza que la respuesta sea correcta. **Qwen es el candidato más útil para estudiar el contrato**. Forzar una sintaxis válida por sí sola dejaría pendiente la atribución y la decisión de abstenerse.

## Cobertura de las 590 consultas de V2

Hay 460 preguntas con evidencia, 110 ausencias y 20 ambigüedades. Los mensajes visibles contienen toda la evidencia en 337 de las 460 positivas. Faltan una o más fuentes en 123. Para no confundir una cita con una respuesta correcta, aquí solo se mide si las etiquetas emitidas cubren todas las fuentes requeridas, sin etiquetas desconocidas. Se admiten etiquetas adicionales existentes.

| Generador | Alguna cita de 590 | Cobertura completa de 337 posibles | Sin truncar ni copiar encabezado | Truncadas de 590 | Etiquetas desconocidas de 590 |
|---|---:|---:|---:|---:|---:|
| Gemma | 569 | 127 | 80 | 206 | 7 |
| Qwen | 1 | 0 | 0 | 34 | 0 |
| Liquid | 9 | 2 | 2 | 1 | 0 |

Buscar también etiquetas en minúscula, sin corchetes o con espacios no elevó los recuentos de Qwen ni Liquid. Gemma aprendió a usar etiquetas con frecuencia, aunque su presencia no acredita que correspondan a la afirmación.

En la prueba histórica de V2, solo 6 de 30 consultas de posición, 13 de tiempo, 14 de autoría, 17 de paráfrasis y 18 mixtas disponían de todas las fuentes. En recuerdo temático se recuperaron todas las fuentes en 36 de 36 casos literales, en inglés, mixtos y parafraseados por grupo, frente a 32 de 36 con erratas. Es evidencia favorable a la búsqueda semántica temática en estas historias. No garantiza robustez a nuevas formulaciones. La cobertura completa por consulta difiere del promedio de fracciones recuperadas que mide el cierre histórico.

## Modelos cuantizados para la tarjeta local

El despliegue local usa pesos reducidos a cuatro bits (variante `Q4_K_M`) con llama.cpp 0.3.34. Se repitieron las 50 preguntas con recuerdos competidores de V2 en la T4 de Colab. Solo se aplicó el comparador léxico. Falta la segunda lectura de estas salidas.

| Generador | Valor de 30 | Valor y cita de 30 | Versión rival de 20 ↓ | Abstención de 20 | Respuestas idénticas a precisión completa de 50 | Mediana por respuesta |
|---|---:|---:|---:|---:|---:|---:|
| Gemma de RaMem | 17 (22) | 10 (9) | 6 (4) | 0 (0) | 20 | 0,23 s |
| Qwen2.5 1.5B Instruct | 21 (20) | 0 (0) | 3 (2) | 0 (0) | 10 | 0,27 s |
| Liquid LFM2.5 1.2B Instruct | 20 (21) | 0 (0) | 3 (1) | 6 (4) | 10 | 0,20 s |

Entre paréntesis figura el mismo comparador sobre los pesos sin reducir. La cuantización cambia la mayoría de los textos y deja igual la conclusión. Ninguno pasa. Gemma pierde cinco valores y los otros dos varían en un caso. Los tiempos corresponden a la T4. **El consumo de memoria y la latencia en la GTX 1650 siguen sin medir.** Con pesos sin reducir en 32 bits, las 836 generaciones ocuparon como máximo 6,3 GiB con Gemma, 9,0 GiB con Qwen y 6,9 GiB con Liquid, por encima de los 4 GiB de esa tarjeta.

## Comprobaciones previas al ajuste fino

Se inspeccionaron los tokenizadores y los nombres de las capas sin iniciar ningún entrenamiento. El formato de supervisión es el contrato de evidencia en JSON (notación de objetos de JavaScript) de las 6.000 filas de entrenamiento y 300 de desarrollo.

| Comprobación | Gemma | Qwen | Liquid |
|---|---:|---:|---:|
| Entrada más larga de las 836 evaluadas, en tokens | 863 | 919 | 870 |
| Entradas que no caben en 4.096 tokens | 0 | 0 | 0 |
| Fila de entrenamiento más larga, en tokens | 878 | 1.014 | 957 |
| Filas por encima de 1.024 tokens | 0 | 0 | 0 |
| Objetivos por encima de 128 tokens | 0 | 0 | 0 |
| Objetivos alterados por la plantilla | 0 | 0 | 0 |
| Filas sin el token de fin declarado por el tokenizador | **6.300** | 0 | 0 |
| Tipos de capa que adaptaría el entrenador actual | 7 | 7 | **3** |

Hay dos diferencias que harían injusta una comparación si no se corrigen antes.

- La plantilla de Gemma cierra el turno sin añadir `<eos>`, el token de fin que declara su tokenizador. El entrenador debe fijar de forma explícita con qué token termina cada objetivo y la generación debe detenerse con ese mismo token. Gemma dejó sin terminar 206 de 590 respuestas en esta ronda. No se ha demostrado que esa sea la causa.
- El entrenador elige las capas por nombre. En Gemma y Qwen encuentra las siete proyecciones de atención y de la red intermedia. En Liquid solo encuentra tres de atención, presentes en 6 de sus 16 bloques, porque el resto usa otros nombres (`w1`, `w2`, `w3`, `out_proj`, `in_proj`). Hay que declarar las capas por modelo o Liquid recibiría un ajuste mucho menor.

## Parecido entre los datos de entrenamiento y los de evaluación

Antes de entrenar se buscó si alguna fila nueva se parece demasiado a una fila de otra partición o de los conjuntos congelados de evaluación. Se usó el modelo de frases `paraphrase-multilingual-MiniLM-L12-v2` y la similitud del coseno, con 0,92 como umbral de revisión. Se compararon 39 pares de grupos en ambas direcciones y con tres vistas del texto.

| Vista | Pares de grupos con alguna fila sobre 0,92 | Similitud máxima | Dónde aparece la máxima |
|---|---:|---:|---|
| Pregunta y evidencia | 0 de 39 | 0,912 | MLQA-es frente al entrenamiento extractivo |
| Historia recortada a 128 tokens | 0 de 39 | 0,874 | MLQA-es frente al entrenamiento extractivo |
| Historia completa, promediando todas sus ventanas | 0 de 39 | 0,874 | MLQA-es frente al entrenamiento extractivo |

El codificador solo lee 128 tokens y 6.513 historias son más largas. Por eso se añadió la tercera vista, que no descarta texto. Entre el desarrollo nuevo y el entrenamiento sintético la máxima es 0,83 en pregunta y evidencia y 0,84 en historia completa. Ningún par supera el umbral. El resultado descarta duplicados cercanos según este modelo. No descarta que las plantillas sintéticas compartan estructura, y eso sigue anotado como límite del conjunto. El aviso de auditoría pendiente que conserva el manifiesto de `data/processed/slm-v1` es anterior a esta ejecución.

## Qué sigue

La comparación base termina aquí. El ajuste fino de los tres modelos queda **en pausa hasta decidirlo**. Si se aprueba, el orden propuesto es el siguiente.

1. Corregir el token de fin de Gemma y declarar las capas adaptadas por modelo.
2. Entrenar los tres con las mismas 6.000 filas y el contrato de evidencia, y repetir estas mismas tablas.
3. Tratar aparte la recuperación de preguntas de posición, tiempo y autoría. Ningún generador puede resolver las 123 consultas a las que les falta alguna fuente.
4. Medir memoria y latencia de los pesos cuantizados en la GTX 1650.
5. Sustituir la segunda lectura automatizada por una revisión humana de las 150 respuestas principales.

## Reproducción

Las entradas se regeneran con `dvc repro`. Las salidas de los modelos, las revisiones y las auditorías están en `artifacts/slm-baseline`, versionadas con Data Version Control (DVC) en `artifacts/slm-baseline.dvc`. Las tablas salen de `python experiments/slm-comparison/analyze.py data/processed/contexts.jsonl artifacts/slm-baseline`. Los modelos y sus revisiones están fijados en `params.yaml`. Este informe se redactó con ayuda de agentes de inteligencia artificial y sus cifras deben validarse con una persona experta antes de publicarse.
