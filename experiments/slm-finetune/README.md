# Ajuste fino de tres generadores pequeños con el contrato de evidencia

Este experimento continúa la [comparación base](../slm-comparison/README.md). Allí se midieron tres modelos de lenguaje pequeños sin entrenar para RaMem. Aquí se entrena cada uno con el mismo conjunto de datos y se repiten las mismas 836 generaciones.

**Decisión.** El ajuste fino enseña el formato y la cita, pero no la abstención. Ningún modelo cumple todavía los cuatro criterios de aceptación. Los tres pasan los tres criterios de respuesta y fallan el de abstención. **El siguiente paso es corregir los datos de entrenamiento, no entrenar más.** Una segunda ronda añadió preguntas sin respuesta de SQuAD-es v2 y probó el modelo Needle; sus resultados están en [su sección](#segunda-ronda-preguntas-sin-respuesta-de-squad-es-v2-y-el-modelo-needle).

## Qué se entrenó

- **Modelos.** Gemma 3 1B, Qwen2.5 1.5B Instruct y Liquid LFM2.5 1.2B Instruct, en las mismas revisiones y con las mismas huellas SHA-256 (algoritmo seguro de resumen de 256 bits) que la comparación base. Los tres parten de pesos sin ajuste previo. El Gemma publicado de RaMem aparece solo como referencia.
- **Datos.** Las 6.000 filas de `data/processed/slm-v1/train.jsonl`. La mitad son preguntas extractivas de SQuAD en español con un solo mensaje. La otra mitad son historias sintéticas de cinco tipos: dato directo (750), dato ausente (750), corrección (600), varias fuentes (450) y ambigüedad (450). Las 300 filas de `development.jsonl` sirven para medir la pérdida y no se usan para entrenar.
- **Formato.** El mismo que inspeccionó la comparación base: la instrucción del contrato de evidencia, la memoria numerada sin fechas y la pregunta. La respuesta esperada es el objeto JSON (notación de objetos de JavaScript) con `action`, `evidence` y `answer`. Solo se supervisa la respuesta, incluido el token con que la plantilla de cada modelo cierra el turno.
- **Método.** Adaptación de bajo rango (LoRA, por sus siglas en inglés) con la biblioteca Unsloth sobre pesos cargados en 4 bits. Rango 16, dos épocas, lote efectivo de 16, tasa de aprendizaje 0,0002 y semilla 42. Todos los valores están en `params.yaml`.
- **Capas adaptadas.** En Gemma y Qwen, las siete proyecciones de atención y de la red intermedia. En Liquid, las ocho capas lineales que usa su arquitectura (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `in_proj`, `w1`, `w2`, `w3`). Con la selección anterior por nombre, Liquid solo habría recibido tres.

Las dos correcciones que pedía la comparación base quedaron aplicadas. Tras el ajuste, ninguna de las 148 respuestas estructuradas de cada modelo quedó sin terminar. Antes, Gemma dejaba sin terminar 206 de 590 respuestas de servicio.

## ¿Cabe el entrenamiento en una tarjeta de 4 GB?

El guion fija un tope duro de 3,5 GiB de memoria de la tarjeta gráfica durante el entrenamiento. Si el proceso necesita más, falla. La prueba se hizo en la T4 de Colab con las 32 filas más largas del conjunto (hasta 1.014 tokens). La T4, como la GTX 1650 local, no tiene precisión `bfloat16` nativa.

| Modelo | Pico de memoria reservada (GiB) | Pico de memoria en uso (GiB) |
|---|---:|---:|
| Gemma 3 1B | 1,61 | 1,54 |
| Qwen2.5 1.5B | 1,75 | 1,68 |
| Liquid LFM2.5 1.2B | 1,64 | 1,58 |

**Los tres caben con margen.** Los entrenamientos completos corrieron con el mismo tope y alcanzaron como máximo 2,04 GiB. El tope también cubre la pasada de evaluación sobre las 300 filas de desarrollo con pesos de 4 bits. **No se ejecutó nada en la GTX 1650 física.** Las 836 generaciones de la evaluación usan pesos de 32 bits, igual que la comparación base, y ocupan entre 6,3 y 9,0 GiB. La inferencia cuantizada de los modelos ajustados en la tarjeta local sigue sin medir.

## Entrenamiento

| Modelo | Tarjeta | Precisión | Capas adaptadas | Parámetros entrenados | Duración | Pico reservado (GiB) | Pérdida en desarrollo, época 1 | Época 2 | Huella del adaptador |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Gemma 3 1B | RTX 4060 Ti | bfloat16 | 182 | 13,0 M | 15 min | 2,04 | 0,0195 | 0,0155 | `33b32f59213f` |
| Qwen2.5 1.5B | T4 de Colab | float16 | 196 | 18,5 M | 54 min | 1,86 | 0,0123 | 0,0104 | `b9f37963ce81` |
| Liquid LFM2.5 1.2B | RTX 4060 Ti | bfloat16 | 92 | 11,1 M | 15 min | 1,93 | 0,0117 | 0,0109 | `4e2dfa10429a` |
| Qwen2.5 1.5B, repetición | RTX 4060 Ti | bfloat16 | 196 | 18,5 M | 27 min | 1,84 | 0,0198 | 0,0130 | `2ec1acb25996` |

Qwen se entrenó dos veces con la misma receta en tarjetas distintas. La repetición sirve para ver cuánto cambia el resultado entre ejecuciones.

## Resultado en las 50 preguntas con recuerdos competidores

Formato estructurado del contrato. Hay 30 preguntas con respuesta en la memoria y 20 sin ella. Los criterios de aceptación son los de la comparación base.

| Modelo | JSON válido de 50 | Valor correcto de 30 | Valor correcto con cita exacta de 30 | Versión rival o mezcla ↓ | Abstención correcta de 20 |
|---|---:|---:|---:|---:|---:|
| Criterio | | 20 o más | más de 12 | 4 o menos | 16 o más |
| Gemma 3 1B base | 0 | 0 | 0 | 0 | 0 |
| **Gemma 3 1B ajustado** | 50 | 21 | 18 | 4 | **0** |
| Qwen2.5 1.5B base | 45 | 19 | 8 | 6 | 0 |
| **Qwen2.5 1.5B ajustado** | 50 | 26 | 25 | 2 | **10** |
| Qwen2.5 1.5B ajustado, repetición | 50 | 24 | 23 | 3 | **4** |
| Liquid LFM2.5 1.2B base | 0 | 0 | 0 | 0 | 0 |
| **Liquid LFM2.5 1.2B ajustado** | 50 | 23 | 22 | 4 | **1** |
| Gemma de RaMem (referencia) | 0 | 0 | 0 | 0 | 0 |

- **El formato quedó resuelto.** Los tres pasan de 0 o 45 a 50 objetos JSON válidos de 50.
- **La cita quedó casi resuelta.** Casi todos los valores correctos llevan ahora la cita exacta del mensaje.
- **La abstención no.** Cuando el dato no está en la memoria, Gemma y Liquid responden casi siempre con un dato de otro tema o inventado. Qwen se abstiene en 10 de 20 y, en la repetición, en 4 de 20.
- **Qwen es el mejor de los tres en todas las columnas**, pero la diferencia entre sus dos ejecuciones (10 frente a 4 abstenciones) es mayor que varias diferencias entre modelos. Solo 293 de sus 836 respuestas son idénticas entre ambas ejecuciones. Con una sola semilla no se puede ordenar a los modelos con confianza.

Una segunda lectura automatizada de las 150 respuestas, hecha por un agente de inteligencia artificial sin ver las etiquetas del comparador, coincidió con el comparador léxico en las 150.

## Contrato de evidencia

Las 48 preguntas del conjunto de contrato: 24 con evidencia, 16 con el dato ausente y 8 ambiguas.

| Modelo | JSON válido de 48 | Citas literales válidas de 48 | Valor y fuentes exactos de 24 | Abstención correcta de 16 | Aclaración correcta de 8 |
|---|---:|---:|---:|---:|---:|
| Gemma 3 1B base | 0 | 0 | 0 | 0 | 0 |
| Gemma 3 1B ajustado | 48 | 40 | 10 | 0 | 0 |
| Qwen2.5 1.5B base | 39 | 29 | 7 | 0 | 0 |
| Qwen2.5 1.5B ajustado | 48 | 41 | 16 | 6 | 1 |
| Qwen2.5 1.5B ajustado, repetición | 48 | 42 | 15 | 3 | 0 |
| Liquid LFM2.5 1.2B base | 0 | 0 | 0 | 0 | 0 |
| Liquid LFM2.5 1.2B ajustado | 48 | 40 | 12 | 1 | 0 |

El patrón se repite: mejora la respuesta con cita y casi no aparece la abstención ni la pregunta de aclaración.

## Por qué no se abstienen: revisión del conjunto de entrenamiento

En las 300 filas de desarrollo, que tienen el mismo estilo que el entrenamiento, los modelos sí eligen bien la acción.

| Modelo | Dato directo | Corrección | Varias fuentes | Dato ausente | Ambigüedad |
|---|---:|---:|---:|---:|---:|
| Gemma 3 1B ajustado | 75 de 75 | 60 de 60 | 45 de 45 | 41 de 75 | 25 de 45 |
| Qwen2.5 1.5B ajustado | 75 de 75 | 60 de 60 | 45 de 45 | 75 de 75 | 45 de 45 |
| Qwen2.5 1.5B ajustado, repetición | 75 de 75 | 60 de 60 | 45 de 45 | 72 de 75 | 44 de 45 |
| Liquid LFM2.5 1.2B ajustado | 75 de 75 | 60 de 60 | 45 de 45 | 73 de 75 | 42 de 45 |

Qwen y Liquid se abstienen en casi todos los casos de desarrollo y en muy pocos de la evaluación. **Aprendieron la regla del conjunto sintético, y esa regla no es la de la evaluación.** Al leer las filas se ven tres causas probables. Ninguna se ha demostrado con un experimento aparte.

1. **La ausencia sintética depende de una frase de plantilla.** El dato cuenta como ausente cuando solo se anotó "en la maqueta auxiliar" o fue una sugerencia, y no "en la ficha". En la evaluación, el dato falta porque nadie lo dijo o porque solo hay datos de otro tema.
2. **Poca variedad.** Las 750 abstenciones usan tres frases fijas y las 450 aclaraciones una sola forma ("¿Te refieres a la ficha de … o a la de …?"). Todo el vocabulario gira en torno a fichas, revisiones y expedientes.
3. **Diferencias de formato.** Las filas de entrenamiento no llevan fechas ni contexto reciente y las de evaluación sí. La mitad del conjunto es SQuAD con un solo mensaje, donde la acción siempre es responder.

Gemma, además, aprende peor la abstención incluso en desarrollo (41 de 75).

## El formato de servicio no cambia

El servicio actual de RaMem pide texto libre con etiquetas `[D1]`. El ajuste no entrenó ese formato.

| Modelo | Valor correcto de 30 | Con cita de 30 | Versión rival | Abstención de 20 | Respuestas con alguna cita de 590 | Con toda la evidencia de 590 | Sin terminar de 590 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 3 1B base | 2 | 0 | 0 | 6 | 420 | 65 | 215 |
| Gemma 3 1B ajustado | 4 | 0 | 0 | 0 | 473 | 149 | 423 |
| Qwen2.5 1.5B base | 20 | 0 | 2 | 0 | 1 | 0 | 34 |
| Qwen2.5 1.5B ajustado | 22 | 0 | 0 | 0 | 26 | 8 | 5 |
| Liquid LFM2.5 1.2B base | 21 | 0 | 1 | 4 | 9 | 2 | 1 |
| Liquid LFM2.5 1.2B ajustado | 22 | 1 | 2 | 0 | 158 | 38 | 58 |
| Gemma de RaMem (referencia) | 22 | 9 | 4 | 0 | 569 | 127 | 206 |

Estas cifras salen solo del comparador léxico, sin segunda lectura. Con el formato de servicio, los modelos ajustados casi no mejoran: ninguno pasa de una respuesta correcta con cita, y Gemma y Liquid pierden las pocas abstenciones que tenían. Gemma ajustado deja además sin terminar más respuestas que antes. **Para aprovechar el ajuste, el servicio tendría que pedir el formato estructurado.**

## Segunda ronda: preguntas sin respuesta de SQuAD-es v2 y el modelo Needle

La revisión anterior encontró que la mitad del corpus (3.000 filas de SQuAD-es v1.1) no tiene ninguna pregunta sin respuesta. Esta ronda prueba si añadirlas enseña a abstenerse, y si un modelo mucho más pequeño, Needle, puede hacer la tarea.

**Decisión de la ronda.** Las preguntas sin respuesta de SQuAD-es v2 ayudan poco y de forma desigual: ningún modelo se acerca a 16 abstenciones de 20. Needle queda descartado. El fallo que queda está en un tipo de pregunta que SQuAD no cubre: la sugerencia del asistente que el usuario nunca confirmó.

### Corpus `slm-v2`

`corpus.py` toma el corpus anterior completo y le añade preguntas sin respuesta del archivo `v2.0.0/train/0000.parquet` de `ccasimiro/squad_es` (la misma revisión ya fijada, licencia CC-BY-4.0). El archivo trae 130.313 preguntas, 43.495 sin respuesta.

- **Entrenamiento:** 6.000 filas anteriores más 1.500 nuevas, 7.500 en total. **Desarrollo:** 300 anteriores más 100 nuevas.
- Las filas nuevas llevan la acción `insufficient`, evidencia vacía y una de 12 frases de abstención, ninguna con las palabras de las plantillas sintéticas.
- El reparto entre entrenamiento y desarrollo es por título de artículo, como en el corpus anterior. Se descartan las preguntas y los párrafos que coinciden con el corpus anterior, con las preguntas de evaluación o con MLQA-es (otro conjunto de preguntas en español, reservado para evaluar).
- SQuAD-es es una traducción automática. Algunas preguntas sin respuesta salen mal formadas, por ejemplo "¿Qué consolas se pueden utilizar para jugar Australia Crepúsculo?".
- No se añadieron negativos difíciles propios. El único cambio frente a la primera ronda es el corpus.

### Resultado en las 50 preguntas con recuerdos competidores

Todos los entrenamientos de esta tabla corrieron en la RTX 4060 Ti con `bfloat16`, así que cada pareja de filas difiere solo en el corpus.

| Modelo | Corpus | JSON válido de 50 | Valor correcto de 30 | Correcto con cita exacta de 30 | Versión rival ↓ | Abstención correcta de 20 |
|---|---|---:|---:|---:|---:|---:|
| Criterio | | | 20 o más | más de 12 | 4 o menos | 16 o más |
| Gemma 3 1B | anterior | 50 | 21 | 18 | 4 | 0 |
| Gemma 3 1B | con SQuAD-es v2 | 50 | 28 | 23 | 2 | **0** |
| Liquid LFM2.5 1.2B | anterior | 50 | 23 | 22 | 4 | 1 |
| Liquid LFM2.5 1.2B | con SQuAD-es v2 | 50 | 25 | 24 | 2 | **4** |
| Qwen2.5 1.5B | anterior | 50 | 24 | 23 | 3 | 4 |
| Qwen2.5 1.5B | con SQuAD-es v2 | 50 | 27 | 26 | 2 | **8** |
| Needle 3 | sin ajuste | 1 | 0 | 0 | 0 | 1 |
| Needle 3 | anterior | 32 | 0 | 0 | 1 | 1 |

- **La abstención sube poco.** Liquid pasa de 1 a 4 y Qwen de 4 a 8. Gemma sigue en 0. El Qwen de la primera ronda entrenado en la T4 ya había dado 10, así que la subida de Qwen cabe dentro de la variación entre ejecuciones.
- **Las respuestas correctas suben en los tres** (Gemma de 21 a 28) y las versiones rivales bajan. No se puede atribuir a las filas nuevas sin repetir con otras semillas.
- **Casi no hay abstenciones de más.** Liquid y Qwen se abstienen por error en 1 de las 30 preguntas que sí tienen respuesta.

Una segunda lectura automatizada de las 150 respuestas nuevas de Gemma, Liquid y Qwen, hecha por un agente de inteligencia artificial sin ver las etiquetas del comparador, coincidió con el comparador léxico en 150 de 150.

Las 20 preguntas sin respuesta son de dos tipos, y el corpus nuevo solo mueve uno:

| Modelo | Corpus | Dato nunca dicho, de 10 | Sugerencia del asistente no confirmada, de 10 |
|---|---|---:|---:|
| Gemma 3 1B | anterior | 0 | 0 |
| Gemma 3 1B | con SQuAD-es v2 | 0 | 0 |
| Liquid LFM2.5 1.2B | anterior | 1 | 0 |
| Liquid LFM2.5 1.2B | con SQuAD-es v2 | 4 | 0 |
| Qwen2.5 1.5B | anterior | 3 | 1 |
| Qwen2.5 1.5B | con SQuAD-es v2 | 5 | 3 |

En el caso de la sugerencia, el asistente propone algo ("te recomiendo el monitor Vela") y el usuario nunca lo acepta. La pregunta pide lo que el usuario decidió. Los modelos citan la sugerencia como si fuera una decisión. Ni el corpus anterior ni SQuAD tienen filas de este tipo.

### Contrato de evidencia y desarrollo

| Modelo | Corpus | Cita literal válida de 48 | Valor y fuentes exactos de 24 | Abstención de 16 | Aclaración de 8 |
|---|---|---:|---:|---:|---:|
| Gemma 3 1B | anterior | 40 | 10 | 0 | 0 |
| Gemma 3 1B | con SQuAD-es v2 | 38 | 10 | 5 | 0 |
| Liquid LFM2.5 1.2B | anterior | 40 | 12 | 1 | 0 |
| Liquid LFM2.5 1.2B | con SQuAD-es v2 | 43 | 13 | 10 | 0 |
| Qwen2.5 1.5B | anterior | 42 | 15 | 3 | 0 |
| Qwen2.5 1.5B | con SQuAD-es v2 | 42 | 14 | 10 | 0 |

En el contrato la abstención sí mejora con claridad (Liquid de 1 a 10 de 16, Qwen de 3 a 10). La aclaración sigue en 0 de 8 en todos.

Acción correcta en desarrollo, con las plantillas del entrenamiento:

| Modelo | Corpus | Ausencia sintética de 75 | Ambigüedad de 45 | Sin respuesta de SQuAD-es v2, de 100 |
|---|---|---:|---:|---:|
| Gemma 3 1B | anterior | 41 | 25 | no medido |
| Gemma 3 1B | con SQuAD-es v2 | 23 | 29 | 34 |
| Liquid LFM2.5 1.2B | anterior | 73 | 42 | no medido |
| Liquid LFM2.5 1.2B | con SQuAD-es v2 | 75 | 45 | 50 |
| Qwen2.5 1.5B | anterior | 72 | 44 | no medido |
| Qwen2.5 1.5B | con SQuAD-es v2 | 75 | 45 | 73 |

- **Las preguntas sin respuesta de SQuAD son difíciles incluso después de entrenarlas.** Qwen reconoce 73 de 100, Liquid 50 y Gemma 34. Están escritas para parecer respondibles.
- **Gemma empeora en la ausencia sintética** (de 41 a 23 de 75). Es el único modelo que no aprende la abstención ni con las plantillas conocidas, lo que apunta a un límite del modelo o de esta configuración.

### Needle

Needle 3 es un modelo de la empresa Cactus Compute, de entre 29 y 121 millones de parámetros según la versión, hecho para convertir un texto en una llamada de herramienta. No conversa. Se usó el paquete `cactus-compute` 4.3.0 con sus pesos base (huella `c234c70d…`). `needle.py` declara las tres acciones del contrato como herramientas y traduce la llamada al objeto JSON del contrato. Needle recibe el mismo texto de usuario que los otros modelos, sin la instrucción de sistema.

- **Sin ajuste** no hace la tarea: 1 objeto válido de 50 y ninguna respuesta correcta. El motor retiene casi todas sus llamadas por baja confianza; aquí se contaron igual.
- **Con ajuste** sobre el corpus anterior (su propia orden `cactus finetune`, adaptación de bajo rango de rango 16, dos épocas, semilla 42) produce 32 objetos válidos de 50, **0 respuestas correctas de 30** y nunca elige la abstención ni la aclaración: 0 de 75 y 0 de 45 en desarrollo. Su propia medición final acierta 6 de 118 ejemplos reservados.
- 53 filas de entrenamiento no caben en su límite de 1.024 tokens y se omitieron. 46 de sus 148 respuestas se cortaron por longitud.
- El ajuste tardó 65 minutos en la RTX 4060 Ti, de los cuales 20 fueron de compilación, compartiendo la tarjeta con otro entrenamiento. Responde en 0,5 segundos por pregunta en procesador.
- No usa Unsloth ni Transformers, así que su receta de entrenamiento no es la de los otros modelos. Solo se midió en las pruebas estructuradas.

**No se entrenó Needle con el corpus nuevo.** Con 0 respuestas correctas tras el primer ajuste, la segunda ejecución no cambiaba la decisión.

### Tiempos y memoria

| Modelo | Entrenamiento | Pico de memoria reservada | 836 generaciones |
|---|---:|---:|---:|
| Gemma 3 1B | 38 min | 2,04 GiB | 245 s |
| Liquid LFM2.5 1.2B | 23 min | 1,93 GiB | 292 s |
| Qwen2.5 1.5B | 33 min | 1,86 GiB | 381 s |

Gemma y Liquid compartieron la tarjeta con el ajuste de Needle, así que sus tiempos no son comparables con los de Qwen, que corrió solo. En la primera ronda, sin compartir, Qwen tardó 1,7 veces más que los otros dos en entrenar y 1,6 veces más en generar. El pico de memoria sigue bajo el tope de 3,5 GiB.

### Límites propios de esta ronda

- Una semilla por modelo y 20 preguntas de abstención. Las diferencias de 3 o 4 preguntas no son concluyentes.
- El entrenamiento de Qwen en la T4 se perdió: Colab cerró la sesión durante la generación, a pesar de consultarla cada 4 minutos. Se repitió en la RTX 4060 Ti. Por eso su fila "anterior" es la repetición de la primera ronda en esa misma tarjeta, no la ejecución de la T4.
- La fusión de Gemma falló una vez por falta de memoria, porque Needle ocupaba 11,8 GiB de la tarjeta. Se repitieron solo las etapas de fusión, generación y desarrollo con el mismo adaptador.
- El formato de servicio no mejora: valor correcto en 3 de 30 con Gemma, 17 con Liquid (antes 22) y 20 con Qwen (antes 22).

## Límites

- Una semilla por modelo. La repetición de Qwen muestra que una ejecución no basta para comparar.
- Las tarjetas y la precisión difieren entre modelos: Qwen en la T4 con `float16`, y Gemma, Liquid y la repetición en la RTX 4060 Ti con `bfloat16`.
- Los adaptadores se entrenaron sobre pesos de 4 bits y se evaluaron fundidos en pesos de 32 bits.
- La evaluación son 50 y 48 preguntas sintéticas. Una pregunta cambia un porcentaje en dos o tres puntos.
- No hubo revisión humana. La segunda lectura fue automática.
- No se midió la versión cuantizada de los modelos ajustados ni su uso en la GTX 1650.
- La primera sesión de Colab la cerró el servidor a mitad del entrenamiento de Qwen. Se repitió desde cero en una sesión nueva.

## Qué sigue

1. Escribir filas de entrenamiento propias para los dos casos que siguen fallando: la sugerencia del asistente que el usuario no confirmó y la pregunta ambigua. SQuAD-es v2 no los cubre. Añadir fechas y contexto reciente a las filas.
2. Repetir el ajuste con tres semillas por modelo antes de elegir uno.
3. Decidir si el servicio adopta el formato estructurado.
4. Medir los modelos ajustados cuantizados en la GTX 1650.

## Reproducción

```
pip install -r experiments/slm-finetune/requirements.txt
python experiments/slm-finetune/run.py all qwen
python experiments/slm-finetune/analyze.py data/processed/contexts.jsonl artifacts/slm-finetune
python experiments/slm-finetune/corpus.py
python experiments/slm-finetune/run.py all qwen --corpus slm-v2
```

Las dos últimas órdenes construyen el corpus `slm-v2` y entrenan con él; sus resultados llevan el sufijo `_ft_sq`. Needle se ejecuta con `needle.py` (etapas `data`, `bench` y `dev`) y las órdenes `cactus finetune` y `cactus build` del paquete `cactus-compute[train,gpu]==4.3.0`; sus resultados están en la carpeta `needle`. Los entrenamientos de la segunda ronda corrieron en el commit `92a58b9` y Needle con el guion del commit `592c0e5`.

La primera orden de `run.py` descarga la revisión fijada, comprueba las huellas de pesos, configuración y datos, entrena, funde el adaptador, genera las 836 respuestas y mide el conjunto de desarrollo. Añadir `--smoke` ejecuta la prueba corta con las 32 filas más largas. La revisión fijada de Gemma requiere acceso autorizado en Hugging Face; aquí se usaron los pesos del espejo `unsloth/gemma-3-1b-it`, con la misma huella.

Los resultados están en `artifacts/slm-finetune`, versionados con Data Version Control (DVC) en `artifacts/slm-finetune.dvc`. Cada modelo guarda su adaptador, sus respuestas y tres registros (`.train.json`, `.json`, `.dev.json`) con la revisión, las huellas, la tarjeta, las versiones de las bibliotecas y el commit de git. Los entrenamientos corrieron en el commit `06f44ef` y la medición de desarrollo en `7656aee`. La carpeta `fit-t4` contiene la prueba de memoria, `repeat-4060ti` la repetición de Qwen y `review` la segunda lectura. Los pesos fundidos no se guardan: se reconstruyen con `run.py merge`.

Este informe se redactó con ayuda de agentes de inteligencia artificial. Sus cifras deben validarse con una persona experta antes de publicarse.
