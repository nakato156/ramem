# Ajuste fino de tres generadores pequeños con el contrato de evidencia

> Documento archivado. Las rutas de guiones que menciona existen en la etiqueta de git `slm-v4-run`.

Este experimento continúa la [comparación base](slm-comparison.md). Allí se midieron tres modelos de lenguaje pequeños sin entrenar para RaMem. Aquí se entrena cada uno con el mismo conjunto de datos y se repiten las mismas 836 generaciones.

**Decisión.** El ajuste fino enseña el formato y la cita, pero no la abstención. Ningún modelo cumple todavía los cuatro criterios de aceptación. Los tres pasan los tres criterios de respuesta y fallan el de abstención. **El siguiente paso es corregir los datos de entrenamiento y la evaluación, no entrenar más**; la [auditoría de los datos](#auditoría-de-los-datos-de-entrenamiento) explica por qué. Una segunda ronda añadió preguntas sin respuesta de SQuAD-es v2 y probó el modelo Needle; sus resultados están en [su sección](#segunda-ronda-preguntas-sin-respuesta-de-squad-es-v2-y-el-modelo-needle).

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

**Los tres quedan bajo el tope en esta medición.** El tope controla la memoria que reserva PyTorch, no el consumo total del proceso ni el del controlador o el escritorio, así que es un indicio favorable y no una garantía para una tarjeta de 4 GB. Los entrenamientos completos corrieron con el mismo tope y alcanzaron como máximo 2,04 GiB. El tope también cubre la pasada de evaluación sobre las 300 filas de desarrollo con pesos de 4 bits. **No se ejecutó nada en la GTX 1650 física.** Las 836 generaciones de la evaluación usan pesos de 32 bits, igual que la comparación base, y ocupan entre 6,3 y 9,0 GiB. La inferencia cuantizada de los modelos ajustados en la tarjeta local sigue sin medir.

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

| Modelo | JSON válido de 50 | Valor correcto de 30 | Valor correcto con cita exacta de 30 | Versión rival o mezcla ↓ | Acción de abstención correcta de 20 |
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

| Modelo | JSON válido de 48 | Citas literales válidas de 48 | Valor y fuentes exactos de 24 | Acción de abstención correcta de 16 | Aclaración correcta de 8 |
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

| Modelo | Corpus | JSON válido de 50 | Valor correcto de 30 | Correcto con cita exacta de 30 | Versión rival ↓ | Acción de abstención correcta de 20 |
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
- **Las respuestas correctas suben en las tres parejas** (Gemma de 21 a 28) y las versiones rivales bajan. Esto describe estas ejecuciones, no una mejora repetible. Con dos épocas, pasar de 6.000 a 7.500 filas sube las actualizaciones de 750 a 938 y cambia el calendario de la tasa de aprendizaje, así que el efecto no se puede atribuir a las filas nuevas.
- **Casi no hay abstenciones de más.** Liquid y Qwen se abstienen por error en 1 de las 30 preguntas que sí tienen respuesta.

Una segunda lectura automatizada de las 150 respuestas nuevas de Gemma, Liquid y Qwen, hecha por un agente de inteligencia artificial sin ver las etiquetas del comparador, coincidió con el comparador léxico en 150 de 150.

#### Qué mide la columna de abstención

La columna cuenta las respuestas con JSON válido, acción `insufficient` y evidencia vacía. El evaluador de la comparación base calcula además una medida más estricta, que exige que el texto de la respuesta coincida con una lista de frases prudentes escrita para el formato de servicio. Las dos medidas no coinciden:

| Modelo | Corpus | Acción correcta de 20 | Texto aceptado por el detector de 20 | Texto que sí expresa abstención, leído caso por caso |
|---|---|---:|---:|---:|
| Gemma 3 1B | anterior y nuevo | 0 | 0 | 0 |
| Liquid LFM2.5 1.2B | anterior | 1 | 0 | 1 |
| Liquid LFM2.5 1.2B | con SQuAD-es v2 | 4 | 0 | 4 |
| Qwen2.5 1.5B | anterior, T4 | 10 | 0 | 10 |
| Qwen2.5 1.5B | anterior, RTX 4060 Ti | 4 | 0 | 4 |
| Qwen2.5 1.5B | con SQuAD-es v2 | 8 | 0 | 8 |

- **El detector de texto da cero porque no conoce las frases del entrenamiento**, no porque los modelos respondan otra cosa. Rechaza "No consta un dato aprobado en esa ficha", "No tengo ese dato" y "No consta esa información en los mensajes". En el contrato pasa lo mismo: 5, 10 y 10 por acción frente a 2, 2 y 0 por texto.
- La lectura caso por caso la hizo un agente de inteligencia artificial sobre las 27 respuestas con acción `insufficient`, no una persona. Las 27 son abstenciones.
- **Las abstenciones repiten plantillas del entrenamiento.** La mayoría dice "No consta un dato aprobado en esa ficha", aunque las conversaciones de evaluación no hablan de ninguna ficha. El modelo copia la frase sintética en lugar de redactar una propia.
- En las 8 preguntas ambiguas del contrato ningún modelo de esta ronda pide aclaración. Liquid y Qwen con el corpus nuevo responden `insufficient` en 2 y 4 de ellas, que es prudente pero no es la acción esperada.

Las 20 preguntas sin respuesta son de dos tipos, y el corpus nuevo solo mueve uno:

| Modelo | Corpus | Dato nunca dicho, de 10 | Sugerencia del asistente no confirmada, de 10 |
|---|---|---:|---:|
| Gemma 3 1B | anterior | 0 | 0 |
| Gemma 3 1B | con SQuAD-es v2 | 0 | 0 |
| Liquid LFM2.5 1.2B | anterior | 1 | 0 |
| Liquid LFM2.5 1.2B | con SQuAD-es v2 | 4 | 0 |
| Qwen2.5 1.5B | anterior | 3 | 1 |
| Qwen2.5 1.5B | con SQuAD-es v2 | 5 | 3 |

En el caso de la sugerencia, el asistente propone algo ("te recomiendo el monitor Vela") y el usuario nunca lo acepta. La pregunta pide lo que el usuario decidió. Los modelos citan la sugerencia como si fuera una decisión. **El corpus anterior sí cubre este caso**: sus 750 filas de ausencia se construyen con una propuesta del asistente sin confirmar, a partir de tres plantillas de propuesta en `prepare.py`. Lo que falla es la transferencia de esas plantillas a las conversaciones de evaluación, no la falta de la clase.

### Contrato de evidencia y desarrollo

| Modelo | Corpus | Cita literal válida de 48 | Valor y fuentes exactos de 24 | Acción de abstención de 16 | Aclaración de 8 |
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

- **Las preguntas sin respuesta de SQuAD son difíciles incluso después de entrenarlas.** Qwen reconoce 73 de 100, Liquid 50 y Gemma 34. Están escritas para parecer respondibles. Además, `corpus.py` acepta la etiqueta original sin comprobar que la traducción la conserve, y hay filas donde el pasaje sí responde (por ejemplo `squad2:5a6271a6f8d794001af1bfda`). Una parte de estos fallos puede ser ruido de etiqueta; la tasa no está medida.
- **Gemma empeora en la ausencia sintética** (de 41 a 23 de 75). Es el único modelo que no aprende la abstención ni con las plantillas conocidas, La evidencia no distingue entre dilución por las filas nuevas, más actualizaciones, variación del ajuste o capacidad del modelo.

### Needle

Needle 3 es un modelo de la empresa Cactus Compute, de entre 29 y 121 millones de parámetros según la versión, hecho para convertir un texto en una llamada de herramienta. No conversa. Se usó el paquete `cactus-compute` 4.3.0 con sus pesos base (huella `c234c70d…`). `needle.py` declara las tres acciones del contrato como herramientas y traduce la llamada al objeto JSON del contrato. Needle recibe el mismo texto de usuario que los otros modelos, sin la instrucción de sistema.

- **Sin ajuste** no hace la tarea: 1 objeto válido de 50 y ninguna respuesta correcta. El motor retiene casi todas sus llamadas por baja confianza; aquí se contaron igual.
- **Con ajuste** sobre el corpus anterior (su propia orden `cactus finetune`, adaptación de bajo rango de rango 16, dos épocas, semilla 42) produce 32 objetos válidos de 50, **0 respuestas correctas de 30** y nunca elige la abstención ni la aclaración: 0 de 75 y 0 de 45 en desarrollo. Su propia medición final acierta 6 de 118 ejemplos reservados.
- 53 filas de entrenamiento no caben en su límite de 1.024 tokens y se omitieron. 46 de sus 148 respuestas se cortaron por longitud.
- El ajuste tardó 65 minutos en la RTX 4060 Ti, de los cuales 20 fueron de compilación, compartiendo la tarjeta con otro entrenamiento. Responde en 0,5 segundos por pregunta en procesador.
- No usa Unsloth ni Transformers, así que su receta de entrenamiento no es la de los otros modelos. Solo se midió en las pruebas estructuradas.

**No se entrenó Needle con el corpus nuevo.** Con 0 respuestas correctas tras el primer ajuste, la segunda ejecución no cambiaba la decisión.

La prueba deja a Needle de lado por ahora, pero no demuestra que el modelo sea incapaz. Fue desfavorable en tres puntos: las filas omitidas, las salidas cortadas y la falta de la instrucción de sistema. Además `needle.py` usa la llamada retenida por baja confianza cuando no hay llamada emitida, conserva solo la primera y no guarda la salida original; la única abstención contada sin ajuste es una llamada retenida cuyo texto es `PREGUNTA`. Sus registros guardan el commit como `pending` y el registro sin ajuste no fija la huella de los pesos.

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
- El formato de servicio no mejora: valor correcto en 3 de 30 con Gemma, 17 con Liquid (antes 22) y 20 con Qwen (antes 22). Estas cifras solo pasan por el comparador léxico; son una señal para revisar casos, no una caída confirmada.
- Las 50 preguntas de competencia son diez historias y ya se usaron varias veces para decidir cambios. Sus resultados describen esta muestra y no estiman cómo generaliza el modelo.
- La segunda lectura la hizo un agente de inteligencia artificial. No equivale a una revisión humana ni demuestra un criterio independiente.

## Límites

- Una semilla por modelo. La repetición de Qwen muestra que una ejecución no basta para comparar.
- Las tarjetas y la precisión difieren entre modelos: Qwen en la T4 con `float16`, y Gemma, Liquid y la repetición en la RTX 4060 Ti con `bfloat16`.
- Los adaptadores se entrenaron sobre pesos de 4 bits y se evaluaron fundidos en pesos de 32 bits.
- La evaluación son 50 y 48 preguntas sintéticas. Una pregunta cambia un porcentaje en dos o tres puntos.
- No hubo revisión humana. La segunda lectura fue automática.
- No se midió la versión cuantizada de los modelos ajustados ni su uso en la GTX 1650.
- La primera sesión de Colab la cerró el servidor a mitad del entrenamiento de Qwen. Se repitió desde cero en una sesión nueva.

## Auditoría de los datos de entrenamiento

Una segunda revisión, hecha por otro agente de inteligencia artificial (Codex) en modo de solo lectura, examinó `slm-v1` y `slm-v2`. Una sola lectura no mide el desacuerdo entre anotadores, así que las tasas son una alerta y no una certificación.

- **Las categorías sintéticas se delatan por sus plantillas.** `direct`, `absence` y `ambiguity` usan 3 formas de pregunta cada una; `correction` y `multi_source`, 6. Entrenamiento y desarrollo comparten 40 formas de mensaje y los mismos 44 valores. Una regla escrita tras leer los datos clasifica las cinco categorías en 3.000 de 3.000 filas de entrenamiento y 300 de 300 de desarrollo. Por eso el desarrollo sale casi perfecto y la competencia no.
- **SQuAD-es tiene etiquetas y traducciones defectuosas.** En 100 filas `extractive` al azar (semilla 42): 13 respuestas claramente incorrectas y 17 preguntas rotas. En 100 `extractive_absence`: 7 etiquetas incorrectas y 13 preguntas rotas, más 11 casos dudosos. Ejemplo comprobado: `squad2:5a62793df8d794001af1c002` pregunta cuántas refinerías tiene Shell, el pasaje dice 47 y la etiqueta es `insufficient`.
- **El número de mensajes delata el origen.** Las filas de SQuAD tienen un mensaje y las sintéticas entre cinco y ocho. En desarrollo, las 100 filas de un mensaje son todas negativas.
- **El entrenamiento no se parece a la evaluación.** Las filas sintéticas hablan de fichas y maquetas, sin fechas ni la ventana de turnos recientes que el generador recibe en competencia.
- No hay coincidencias exactas entre entrenamiento y desarrollo.

Conjuntos públicos revisados: ninguno cubre a la vez memoria conversacional en español, cita por mensaje, propuesta no confirmada, ausencia y aclaración.

| Conjunto | Idioma y origen | Sin respuesta | Utilidad aquí |
|---|---|---|---|
| [QAConv](https://github.com/salesforce/QAConv) | Inglés, 34.204 preguntas sobre 10.259 conversaciones | Sí | El más cercano a la tarea. Hay que alinear la respuesta a un mensaje, traducir y revisar la licencia por origen |
| [SQAC](https://huggingface.co/datasets/PlanTL-GOB-ES/SQAC) | Español, 18.817 preguntas anotadas por hablantes nativos | No | Sustituir las positivas traducidas de SQuAD-es. Su ficha declara dos licencias distintas |
| [QuAC](https://quac.ai/) | Inglés, unas 100.000 preguntas en diálogo | Sí | La evidencia está en un documento, no en mensajes previos |
| [CKGC](https://github.com/sunnweiwei/ckgc) | Diálogos en español, 950 | No | Sin licencia explícita |
| [ClariQ](https://github.com/aliannejadi/ClariQ) | Inglés, preguntas de aclaración | No aplica | Tarea relacionada; licencia no verificada |

## Qué sigue

1. Construir una evaluación nueva e independiente, con propuestas, correcciones, ambigüedad y paráfrasis, y con historias y formas de redacción que no aparezcan en el entrenamiento. Las 50 preguntas actuales ya no sirven para decidir.
2. Corregir los datos antes de entrenar: retirar las filas defectuosas de SQuAD-es, separar el desarrollo por forma de historia además de por proyecto y añadir positivas de un solo mensaje al desarrollo.
3. Piloto de unas 1.200 filas nuevas o revisadas: 400 de SQAC como positivas en español, 400 de QAConv traducidas y revisadas, y 400 casos propios con variantes contrastadas (propuesta confirmada y no confirmada, dato ausente, corrección, ambigüedad) con fechas y turnos recientes. Es un tamaño de piloto, no una proporción demostrada.
4. Solo con la evaluación nueva fijada, repetir el ajuste con varias semillas.
5. Decidir si el servicio adopta el formato estructurado y medir los modelos cuantizados en la GTX 1650.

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

Los resultados están en `artifacts/slm-finetune`, versionados con Data Version Control (DVC) en `artifacts/slm-finetune.dvc`. El corpus `slm-v2` es la salida de la etapa `corpus` de `dvc.yaml` y el archivo de SQuAD-es v2 está fijado en `sources.dvc`. Cada modelo guarda su adaptador, sus respuestas y tres registros (`.train.json`, `.json`, `.dev.json`) con la revisión, las huellas, la tarjeta, las versiones de las bibliotecas y el commit de git. Los entrenamientos corrieron en el commit `06f44ef` y la medición de desarrollo en `7656aee`. La carpeta `fit-t4` contiene la prueba de memoria, `repeat-4060ti` la repetición de Qwen y `review` la segunda lectura. Los pesos fundidos no se guardan: se reconstruyen con `run.py merge`.

Este informe se redactó con ayuda de agentes de inteligencia artificial. Sus cifras deben validarse con una persona experta antes de publicarse.

## Preparación de la línea temporal para slm-v3

Desde la raíz del repositorio se puede reconstruir la evaluación cronológica sin reemplazar la histórica.

```sh
python experiments/slm-comparison/contexts.py --timeline data/processed/contexts-timeline.jsonl
```

La reconstrucción conserva el conjunto de mensajes congelado. Al combinar memoria y
turnos recientes se corrigieron 17 contextos desordenados entre 688 y se eliminaron
17 repeticiones en 11 contextos. Los cuatro casos de competencia afectados fueron
`tren/ausente`, `presupuesto/vigente`, `difusion/ausente` y `vivero/ausente`.
Se comprobaron los identificadores y textos originales, el orden temporal y la
correspondencia de citas. Los 48 casos de contrato usan la secuencia sintética
del diagnóstico. En los otros 640 se verificó la fecha de corte de la pregunta.

El servicio usa una sola secuencia y asigna D1, D2 y siguientes después de seleccionar
los mensajes. Para adaptadores entrenados con el contrato estructurado se activa
`generation.structured_output`. El servicio espera a validar la respuesta completa
antes de emitir el texto. Los modelos anteriores conservan la salida de texto libre.
El experimento mide la preparación de entradas. Queda pendiente medir el efecto
en la recuperación y las respuestas de los modelos.

## Piloto slm-v3 de investigación — 15 de diciembre de 2026

**Estado: en cuarentena.** Usar únicamente para auditar la preparación. Las
5.000 asignaciones reservan identificadores, no son filas de entrenamiento aprobadas.

| Fuente | SFT | Reserva DPO | Desarrollo | Prueba | Piloto SFT | Con alertas |
|---|---:|---:|---:|---:|---:|---:|
| QAConv V1.1 | 1200 | 150 | 150 | 200 | 40 | 18 |
| Trust-Align, DPO train | 600 | 250 | 100 | 100 | 20 | 10 |
| Historias originales | 1200 | 350 | 250 | 450 | 40 | 6 |

Los punteros DVC de las dos fuentes están en data/raw. El derivado completo
data/interim/slm-v3 se considera restringido. Su provenance.yaml fija revisiones,
huellas, límites de uso y etapas. Los originales de QAConv y Trust se mantienen
separados. No redistribuir las adaptaciones. Las 100 filas son de familias SFT.
El manifiesto agrupa por hilo o título, pregunta y fragmentos largos normalizados.
No certifica ausencia de paráfrasis entre particiones ni identidad de usuarios
entre hilos. Las historias originales son reservas por identificador. Antes de
escalar habrá que congelar también sus descripciones y verificar la similitud.

Desde el entorno de desarrollo, restaurar y reproducir sin llamar a modelos.

```sh
dvc pull data/raw/qaconv.dvc data/raw/trust-align.dvc data/interim/slm-v3.dvc
python experiments/slm-finetune/distill.py audit
```

La orden `partition` del mismo script reconstruye la selección previa a traducir
a partir de las fuentes, los corpus históricos y la semilla 42. Los archivos
intermedios conservan las instrucciones, las respuestas originales de los
modelos y las revisiones. Los alias de Claude no fijan una versión inmutable.
El diagnóstico estadístico utiliza scikit-learn 1.9.0.

Haiku convirtió extractos en diálogos sintéticos o escribió historias nuevas.
EmbeddingGemma recuperó hasta cinco mensajes con el plan neutro de V2 en nakato.
Opus recibió solo pregunta y mensajes visibles. Otra llamada a Opus revisó cada
fila contra el extracto y el diálogo. Es una estimación del mismo modelo, sin
validación humana independiente. Se revisaron además casos concretos manualmente.

En 100 filas hubo 56 respuestas, 35 abstenciones sin citas y 9 aclaraciones.
Las 100 salidas pasaron la validación estructural. Las 34 alertas únicas agrupan
15 alteraciones de hechos, 15 confusiones de redacción o autor, 7 discrepancias
con la acción prevista, 4 decisiones cuestionadas y 3 formulaciones rotas.
Las categorías se solapan. Una discrepancia con la cuota no implica error del profesor.
De 15 aclaraciones previstas solo 9 conservaron esa acción.

En qaconv:trn-96 la adaptación añadió el pasaporte de una esposa ausente del
fragmento fuente. En original:1014 se invirtió quién hizo la sugerencia.
En original:1010 ambos perros necesitaban vacunarse y el profesor pidió aclarar.
En original:1024 ninguno de los dos servidores tenía una dirección IP conocida.

Un árbol superficial obtuvo 45 % en cinco particiones frente al 56 % de la
clase mayoritaria. La muestra es pequeña y 88 diálogos tienen cuatro mensajes.
Solo dos superaban cinco turnos. Este piloto no permite medir recuperación difícil.
No escalar hasta separar traducción fiel de creación sintética y verificar autoría
y suficiencia de las dos alternativas en las aclaraciones.

## Segundo piloto de slm-v3 — traducción y cobertura de evidencia

Los mismos 100 identificadores del primer piloto conservan su partición, idioma
y acción prevista. Cambiaron las preguntas, los contextos y el procedimiento.
La comparación mide dos recetas completas. No permite atribuir el cambio global
a un único componente. Las 40 historias originales se regeneraron sobre los
mismos temas. QAConv conserva sus hablantes y Trust-Align sus documentos.
Se tradujeron por separado las intervenciones, las preguntas y las referencias.
La GPU de nakato ejecutó TranslateGemma y EmbeddingGemma. La configuración
exacta y las instrucciones están en el artefacto restringido del segundo piloto.

| Fuente | Alertas previas | Alertas actuales |
|---|---:|---:|
| QAConv | 18/40 | 25/40 |
| Trust-Align | 10/20 | 11/20 |
| Originales | 6/40 | 2/40 |
| Total | 34/100 | 38/100 |

Se corrigieron 17 alertas y aparecieron 21. La segunda lectura con Opus marcó
cambios de sentido en 28 de 30 contextos externos traducidos íntegramente.
Es una alerta por contexto, incluso si el dato alterado era un distractor.
Se confirmó directamente el error de escala de trust:8602 y la pérdida de
DrRacket en qaconv:trn-19555. El preferido de trust:14100 ya hablaba de papel
de aluminio en la fuente original ante una pregunta sobre dolor abdominal.
No se debe usar ese par en optimización de preferencias.

66 historias superan cinco turnos o documentos. El control de las 40 originales
usa el mismo profesor y las mismas preguntas con el historial completo. En 6 de
22 respuestas faltó al menos un mensaje citado al recuperar cinco. Dos pasaron a
abstención y tres perdieron información (1004, 1014, 1017). La falta de una cita
de control no implica por sí sola pérdida del dato. El corte de qaconv:trn-6390
corresponde al tamaño del fragmento. Las historias externas representan al
hablante como prefijo de texto en el recuperador. No entrenar con estos derivados
sin revisar la atribución, la traducción y la suficiencia de evidencia.

Para reproducir las métricas con los lotes congelados se necesita scikit-learn
1.9.0 y el proyecto instalado. Ninguna de estas órdenes llama al profesor.

```sh
dvc pull data/interim/slm-v3.dvc data/interim/pilot2.dvc
python experiments/slm-finetune/distill.py audit2
```

## Selección de evidencia y preparación del primer lote propio

Se compararon 40 historias propias del segundo piloto y 50 de competencia.
Se usaron EmbeddingGemma de 256 dimensiones en nakato y el plan neutro, sin
FunctionGemma. Se mantuvo la conversación reciente separada del conjunto
de candidatos y se reconstruyó el orden cronológico al final. Los topes fueron
2.048 tokens de memoria y 768 recientes, estimados a cuatro caracteres por
token. Ningún método agotó el presupuesto. El coste de memoria excluye el
bloque reciente y es aproximado.

| Método | Citas completas propias | Competencia | Tokens propios / competencia |
|---|---:|---:|---:|
| Cinco mensajes | 16/22 | 30/30 | 129 / 143 |
| Diez mensajes | 22/22 | 30/30 | 206 / 267 |
| Cinco con vecinos inmediatos de la misma sesión, hasta diez | 22/22 | 30/30 | 187 / 259 |
| Intercambios completos, hasta diez mensajes | 22/22 | 30/30 | 206 / 260 |

Las referencias propias proceden del control de Opus con la historia completa.
En las otras 30 preguntas positivas se usaron las anotaciones de competencia.
La métrica comprueba la presencia de todos los mensajes citados. No mide la
exactitud de las respuestas. Opus se abstuvo en los 12 negativos propios y los
20 históricos con cada método. Los 128 pares método-caso se redujeron a 106
entradas distintas al compartir resultados idénticos. Las seis aclaraciones
propias se evaluaron con vecinos. Los dos métodos de 206 tokens incluyeron
la conversación completa en las 40 historias cortas. Vecinos la incluyó en 21.
El resultado es exploratorio y no prueba superioridad en historiales largos.

La opción retrieval.expand_neighbors se activa expresamente y solo afecta
a V2 con más de un ancla. El presupuesto prioriza los mensajes recuperados
antes de los vecinos. El límite semántico puede expandirse hasta el doble.
Los pesos de producción y los valores por defecto no cambiaron.

La primera selección de datos propios contiene 38 candidatas de entrenamiento
supervisado. La revisión con otra ejecución de Opus señaló 1014 y 1019.
No hay preguntas de competencia en sft-candidates.jsonl. El conjunto completo
de artefactos de evaluación no debe usarse como corpus de entrenamiento.

Para reproducir la auditoría y la selección desde los lotes congelados:

```sh
dvc pull data/interim/slm-v3.dvc data/interim/retrieval-v3.dvc
python experiments/slm-finetune/retrieval.py report
python experiments/slm-finetune/retrieval.py stage
```

Para repetir la recuperación, preparar con la orden prepare en la raíz del proyecto.
Ejecutar rank en una GPU desde una carpeta aislada con input.json y RaMem instalado.
Conservar las salidas históricas y regenerar las evaluaciones si cambian los mensajes.

## Validación con el planificador real

La etapa live del diagnóstico ejecutó FunctionGemma en precisión de 32 bits
y EmbeddingGemma en nakato con expansión de vecinos. Se conservó el tokenizador
predeterminado pese al aviso de Transformers sobre su expresión regular.
El índice híbrido se pobló bajo demanda cuando falló la llamada. Se reusaron
las mismas historias y preguntas. El generador solo recibió los mensajes visibles.

| Grupo | Búsqueda | Respaldo | Filtro de autor incompatible con alguna cita | Cobertura |
|---|---:|---:|---:|---:|
| Propias | 37 | 3 | 21/22 | 22/22 |
| Competencia | 46 | 4 | 29/30 | 30/30 |

82 de 83 llamadas válidas eligieron assistant. El campo de autor contradijo al
menos una cita en 50 de 52 preguntas positivas. En las búsquedas semánticas se
penalizan los desacuerdos en lugar de excluir candidatos. El orden y la expansión
permitieron conservar cobertura en este lote. No generalizar a historiales largos
ni usar estos planes como etiquetas para entrenar al planificador.

Los mensajes visibles cambiaron respecto al control con vecinos en 5 de 40
historias propias y 30 de 50 casos de competencia. Se repitió la destilación de
las 40 propias y una revisión con el mismo modelo en llamadas separadas. Las 40
acciones coincidieron con las previstas. Se excluyeron las dos historias con
alertas previas. Los 38 ejemplos son candidatos, sin casos de competencia.
No se evaluó todavía el generador pequeño ni se entrenaron adaptadores.

Para reproducir la auditoría local sin inferencia se requieren también las
particiones iniciales y los resultados del diagnóstico anterior.

```sh
dvc pull data/interim/slm-v3.dvc data/interim/retrieval-v3.dvc data/interim/live-v3.dvc
python experiments/slm-finetune/retrieval.py inspect
python experiments/slm-finetune/retrieval.py stage-live
```

## Needle 3 frente a FunctionGemma como planificador

Se comparó la llamada a la herramienta memory, sin generar la respuesta final.
Se usaron los mismos 90 casos de retrieval-v3, texto, esquema, validador,
EmbeddingGemma y recuperador. En nakato se alternó el orden de ejecución,
con un calentamiento y un límite de 128 tokens por modelo. El tiempo suma
planificación y construcción del contexto con el índice preparado. Incluye la
comunicación con el proceso de Cactus. Transformers en CUDA y Cactus 4.3.0
son motores distintos. La velocidad corresponde a esas integraciones.

FunctionGemma produjo 83 planes válidos. Cactus entregó cero llamadas
aceptadas de Needle 3. En 89 casos se pudo validar una propuesta retenida
en suppressed_calls. La causa de la retención queda sin verificar. Para
aislar el efecto de los planes, se reprodujeron esas propuestas solo en el
experimento. Quedaron 82 casos válidos comunes, 50 con evidencia conocida.
Se excluyó el respaldo híbrido en esta comparación emparejada.

| Plan y expansión | Evidencia completa | Mediana en ms | Percentil 95 en ms | Tokens medios estimados |
|---|---:|---:|---:|---:|
| FunctionGemma sin vecinos | 44/50 | 775 | 904 | 189 |
| FunctionGemma con vecinos | 50/50 | 774 | 904 | 318 |
| Needle sin vecinos | 43/50 | 181 | 296 | 188 |
| Needle con vecinos | 49/50 | 182 | 297 | 315 |

Los seis fallos comunes sin vecinos desaparecen con expansión. Needle
sigue fallando en original:1039. Se conserva FunctionGemma y la expansión
para la preparación del corpus. El coste de generar con unos 128 tokens
adicionales queda pendiente. No inferir precisión de respuesta ni calidad
de abstención a partir de esta cobertura. La primera medición en perf
usaba límites distintos y queda sustituida por equal128.

Para recalcular desde la raíz, restaurar con
`dvc pull data/interim/needle-v3.dvc data/interim/retrieval-v3.dvc`
y ejecutar `python data/interim/needle-v3/an.py`. El último bloque de la
salida es la comparación emparejada. Se conserva equal128.py junto con
los tiempos y los índices recuperados por pregunta.

## Consolidación de candidatos de investigación para V3

La partición precede a la adaptación y la destilación. Se mantienen las
5.000 reservas originales. El ajuste supervisado (SFT) tiene 3.000 plazas,
la optimización directa de preferencias (DPO) tiene 750, desarrollo tiene
500 y prueba tiene 750. La asignación por idioma en cada partición es
50 % español, 30 % inglés y 20 % mixto. La proporción aceptada varía al filtrar.

Los datos están restringidos a investigación. Los archivos de origen se
conservan por separado. El conjunto derivado hereda la restricción de uso.
No se habilita slm-v3 en params.yaml mientras haya una decisión pendiente
sobre la mezcla. No se han usado preguntas de competencia como entrenamiento.

- `data/interim/v3-build.dvc` contiene la asignación complementaria, temas,
  extractos, instrucciones, respuestas y revisiones del profesor, entradas
  y salidas del recuperador y procedencia. Los 100 identificadores del piloto
  se consultan en slm-v3. Se conservan 38 historias de live-v3. Las otras
  62 siguen en cuarentena.
- `data/processed/slm-v3-candidates.dvc` contiene el inventario de las 5.000
  reservas con estado individual. Su manifest.json cuenta casos por etapa,
  idioma, acción y fuente, identifica descartes y guarda longitudes y huellas.
  Los archivos train, development y test usan target. Cada fila de dpo guarda
  chosen y rejected para la misma pregunta y evidencia visible.
- Los pares son sintéticos de Opus y pasaron otra lectura de la misma familia
  de modelos. Antes de usar DPO conviene contrastarlos con errores observados
  después del SFT. El resultado de una segunda llamada no equivale a validación
  humana independiente.

Se ejecutó FunctionGemma con expansión y respaldo híbrido sobre 198 entradas
nuevas. Hubo 172 búsquedas y 26 respaldos. El profesor recibió solo la
pregunta, los mensajes visibles con autor y la indicación de si debía proponer
un par. La revisión externa también vio la fuente y la adaptación. Se rechazó
toda discrepancia con la acción prevista en vez de forzar una etiqueta.
Se validaron ambas opciones de cada par, incluyendo citas literales,
abstenciones y aclaraciones sin citas, orden temporal y longitud de la
plantilla completa para los dos modelos.

Para reconstruir a partir de respuestas congeladas, usar el entorno del
proyecto con Transformers 4.57.6 y los archivos de los tokenizadores de gemma
y liquid en RAMEM_WEIGHTS. Las huellas se verifican contra params.yaml.

```sh
dvc pull data/interim/{slm-v3,retrieval-v3,live-v3,v3-build}.dvc
python experiments/slm-finetune/consolidate.py
dvc status data/processed/slm-v3-candidates.dvc
```

Para obtener directamente los derivados usar
`dvc pull data/processed/slm-v3-candidates.dvc`. El respaldo predeterminado
es local y está fuera del repositorio.

### Resultado del primer corte de consolidación

De 236 filas inspeccionadas quedaron 174 candidatas. Se conservaron las 38
propias del piloto, 129 de 180 propias nuevas, 6 de 10 de QAConv y 1 de 8
de Trust-Align. Hay 62 descartes nuevos, 62 del piloto en cuarentena, 550
reservas filtradas en origen, dos retenidas por tema y 4.150 pendientes. Los
filtros preventivos incluyen posibles datos de contacto y longitud. Los 550
casos no han recibido un diagnóstico individual de calidad.

| Etapa | Propias | QAConv | Trust | Español | Inglés | Mixto | Respuesta | Abstención | Aclaración |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 107 | 3 | 1 | 54 | 36 | 21 | 58 | 38 | 15 |
| DPO, opción elegida | 25 | 1 | 0 | 13 | 8 | 5 | 16 | 7 | 3 |
| Desarrollo | 14 | 0 | 0 | 10 | 2 | 2 | 9 | 1 | 4 |
| Prueba | 21 | 2 | 0 | 12 | 3 | 8 | 11 | 7 | 5 |

El máximo fue de 651 tokens en Gemma y 752 en Liquid. Hay 75 ejemplos con
varias sesiones y 41 con mensajes recientes. Un árbol de profundidad tres
con los mismos indicadores superficiales del piloto obtuvo 47,7 % mediante
validación cruzada en cinco partes sobre SFT, frente a 52,3 % de la clase
mayoritaria. El tamaño impide descartar otros atajos.

La acción prevista coincidió con la destilada en 175/180 historias propias
nuevas, 9/10 de QAConv y 3/8 de Trust. Una coincidencia no acredita la calidad
del diálogo. Se aceptaron 77/100 propias del primer lote y 52/80 del segundo
con una instrucción distinta. Cambian también los temas y las longitudes.
No atribuir la diferencia a la instrucción. En total hubo 24 alertas de
incoherencia narrativa. En trust:13987 la traducción confundió reinicios
de franquicia con secuelas y la abstención exageró la ausencia de datos.

No aprobar entrenamiento aún. En desarrollo solo hay una abstención y
7/14 casos tratan de artes escénicas, frente a 9/111 en SFT, 8/26 en
preferencias y 8/23 en prueba. Ampliar sin reasignar historias entre
particiones. Decidir si se mantiene la cuota externa antes de producir en
masa. Las muestras de QAConv y Trust son pequeñas y los resultados miden
esta adaptación. No permiten juzgar las fuentes completas.

La restauración desde el respaldo externo a un directorio vacío y la
reconstrucción de los seis archivos dieron resultados idénticos byte a byte.

### Mezcla aprobada y comprobación de naturalidad

La mezcla objetivo para las 3.000 filas SFT aceptadas es **70 % propias,
20 % QAConv y 10 % Trust-Align** (2.100, 600 y 300). Sustituye las cuotas
iniciales para el siguiente corte. Las historias y familias ya asignadas
conservan su partición. Las cuotas de idioma siguen en 50/30/20. QAConv y
Trust-Align aportan variedad de evidencia y citas. En Trust-Align conviene
seleccionar primero pasajes que sustentan la respuesta y verificar que
sobreviven a la recuperación. La cuota se cuenta después de la revisión.

[NeMo Data Designer](https://docs.nvidia.com/nemo/datadesigner/concepts/columns)
permite sembrar filas y combinar muestreo, generación estructurada y
validación. Puede servir para gestionar la cobertura del corpus a escala.
[SDialog](https://sdialog.readthedocs.io/en/latest/sdialog/) permite simular
conversaciones con roles, objetivos y contexto, y medir rasgos del diálogo.
Es el primer candidato para un piloto de coherencia y naturalidad. Ambas
capacidades se verificaron en la documentación.

En las 107 preguntas propias de SFT, 54 empiezan por «¿Qué», «What» o
«Which». Hay 36 ámbitos planificados representados entre las filas nuevas,
aunque 7 de 14 casos de desarrollo siguen concentrados en artes escénicas.
Se encontraron «tambien» en original:1000 y «Existng» en original:1268.
Estos ejemplos verifican presencia de erratas y dejan abierta su frecuencia.

Comparar SDialog con el generador actual sobre los mismos 24 escenarios
sintéticos de desarrollo. Mantener constantes el modelo, la acción prevista,
el recuperador y el revisor. Evaluar a ciegas la coherencia, la atribución,
la acción y las citas visibles. Registrar la variedad por idioma, acción,
ámbito y estructura de pregunta. Usar variantes emparejadas y preservar la
familia al probar tildes omitidas, erratas leves, paráfrasis y mensajes
telegráficos. Comprobar que la intención se conserva y que las citas siguen
siendo literales tras volver a recuperar. Incluir casos limpios y distribuir
las variantes entre las tres acciones. Adoptar SDialog si reduce los
descartes por incoherencia sin deteriorar la acción ni las citas, y reportar
el coste por caso aceptado. El piloto queda pendiente de ejecución.

### Piloto emparejado de SDialog con Liquid

Claude Code alcanzó su límite de cinco horas antes de generar el primer
lote. La alternativa ejecutó Liquid LFM2.5 1.2B en nakato con decodificación
sin muestreo para ambos brazos. Se comparó la generación directa con
DialogGenerator de SDialog 0.8.3. Se conservó su instrucción de diálogo y
se adaptó el esquema de salida para compartir el parser. Este experimento
mide la plantilla de generación de SDialog con Liquid. La simulación con
dos agentes y la comparación con Haiku quedan pendientes.

Se usaron los mismos 24 escenarios sintéticos, ocho por acción, y se alternó
el orden. Para cada pregunta se generó una variante con una transposición
interna. La historia y la sesión fueron idénticas dentro de cada par.

| Métrica | Directo | SDialog |
|---|---:|---:|
| Diálogos con JSON legible | 24/24 | 24/24 |
| Diálogos de 6 a 10 turnos | 24/24 | 23/24 |
| Casos esperados en inglés o mixtos escritos en español | 12/12 | 12/12 |
| Aperturas exactas distintas | 24 | 6 |
| Pares con los mismos mensajes visibles tras la errata | 24/24 | 22/24 |
| Tiempo acumulado de generación | 60,2 s | 66,1 s |

Los dos cambios de contexto con SDialog ocurrieron con «atneción» y
«bacros». Las erratas conservaron la ruta de búsqueda o respaldo en
48/48 pares. Los historiales cortos suelen caber casi completos, por lo
que esta comprobación mide estabilidad de mensajes visibles.

En una lectura exploratoria de tres pares limpios, el escenario del
huerto escolar se volvió una pregunta genérica de impacto comunitario
en el brazo directo. SDialog incluyó un sistema de turnos que podría
citarse, aunque la pregunta pide un alcance mayor. En el caso de riego
ningún brazo construyó los dos referentes necesarios para aclarar.

Se detuvo la revisión automática local tras cuatro salidas de prueba
de Gemma, todas incompatibles con el contrato. Se guardan como diagnóstico.
No hay una tasa fiable de coherencia, acción ni citas de este piloto.
La alternativa local falló el requisito de idioma en ambos brazos y la
plantilla SDialog concentró 20 de 24 inicios en dos saludos exactos. La
adopción de SDialog queda pendiente de probarlo con el generador habitual
y una revisión ciega que produzca salidas válidas.

Los 96 intentos de recuperación, las salidas y el código de medición
están en data/interim/sdialog-v3.dvc. Para recalcular las métricas de
recuperación desde la raíz, ejecutar
`python data/interim/sdialog-v3/scripts/sdreport.py`.

### Repetición con Codex Terra

Dos agentes Codex Terra del mismo modelo generaron los mismos 24 escenarios
por brazo. Uno recibió la instrucción directa y el otro recibió además la
plantilla de DialogGenerator de SDialog. Se probó el efecto de la
instrucción. El software de SDialog y su simulación multiagente quedaron
fuera de esta repetición. Las diferencias también pueden reflejar la
variación entre dos ejecuciones independientes.

Cada brazo produjo 24 aperturas distintas. Los dos escogieron seis turnos
para las 24 historias, así que el lote sigue concentrado en una longitud.
FunctionGemma y EmbeddingGemma recuperaron los seis mensajes en cada uno de
los 48 casos limpios. La búsqueda usó respaldo en 4 casos del flujo directo
y en 2 de la plantilla SDialog.

Hubo 21 y 22 pares con una errata leve en el flujo directo y la plantilla
SDialog, respectivamente. Las 43 variantes conservaron los mismos mensajes
visibles en el mismo orden. La ruta cambió en dos y un caso, respectivamente.
En cinco preguntas el generador de erratas no encontró una palabra que
cumpliera su criterio de longitud. Los resultados corresponden a historiales
cortos que caben completos y dejan abierta la evaluación con distractores
en historiales largos.

Un tercer agente revisó a ciegas las preguntas limpias y el contexto
visible. Ambos brazos cumplieron el idioma en 24/24 y la acción prevista
en 24/24, con ocho casos por acción. Las 16 respuestas positivas tenían
citas literales de mensajes visibles. El flujo directo obtuvo 24/24
diálogos coherentes y la plantilla SDialog 23/24. El caso 15 de SDialog
introdujo «by the fictional band» en un turno cotidiano.

Con Terra desapareció el fallo de idioma observado con Liquid y el flujo
directo alcanzó el mismo rendimiento en acción y citas que la plantilla
SDialog. En este lote conviene usar Terra con la instrucción directa. Para
el corpus, variar explícitamente longitud, sesiones y tipos de preguntas.
La revisión automática a ciegas no acredita generalización fuera del lote.

Los datos, planes, dictámenes e instrucciones están en
data/interim/sdialog-terra.dvc. Desde la raíz se recalculan las métricas
con `python data/interim/sdialog-terra/scripts/report.py`.

### Prueba rápida con historias de 16 turnos

Terra generó nueve historias sintéticas de 16 turnos en tres sesiones,
con tres casos por acción. Se ejecutó el recuperador en nakato con
FunctionGemma, EmbeddingGemma y vecinos. Para cada historia se probó la
pregunta limpia y una variante con una errata. Los seis casos con evidencia
anotada conservaron todos los mensajes necesarios en ambas variantes.
El conjunto ordenado de mensajes fue idéntico en 4/9 pares y la ruta de
búsqueda o respaldo en 7/9. Las 18 entradas dejaron visibles 15 o 16
mensajes, así que sigue pendiente la comparación con historiales que
obliguen al recuperador a descartar más información. La prueba midió
recuperación. La generación y la exactitud de abstención quedan pendientes.

Recalcular con `python data/interim/terra-long/report.py` después de
restaurar data/interim/terra-long.dvc.

### Decisión para el primer ajuste supervisado de V3

El piloto de ajuste supervisado usa las 111 filas revisadas del corte
`slm-v3-candidates` con Gemma 3 1B y Liquid LFM2.5 1.2B. Las 14 filas de
desarrollo sirven para seguir la pérdida. Las 23 de prueba quedan como
referencia secundaria. La mezcla 70/20/10 sigue como objetivo para el
corpus ampliado. Los nueve casos de 16 turnos conservan su función de
diagnóstico y los pares de preferencias quedan reservados para una etapa
posterior.

`run.py` usa el corte fijado en `params.yaml` al elegir `--corpus slm-v3`.
`RAMEM_DATA` permite indicar otra ubicación del mismo corte. `--out` permite
aislar los resultados de cada modelo y las ejecuciones de verificación. Para
el lote pareado, `RAMEM_EVAL` indica la evaluación congelada y
`RAMEM_EVAL_SHA256` fija su huella. La etapa `paired` genera con los pesos
base y ajustados sobre las mismas entradas cronológicas. Ejecutar
`analyze.py paired <evaluación> <salidas>` para comprobar identificadores,
formato, acción y evidencia y preparar la revisión ciega.

El piloto conserva los hiperparámetros configurados. El criterio de
continuidad es ganar al menos tres abstenciones netas sobre veinte,
alcanzar dieciséis correctas sin citas y conservar el número de
respuestas fundamentadas con cita y de aclaraciones correctas. La
competencia histórica queda como referencia de diagnóstico.

Una vez restaurados el corte y `data/interim/v3-sft-eval.dvc`, el piloto
puede ejecutarse desde la raíz en el entorno fijado de nakato.

```sh
export RAMEM_EVAL=data/interim/v3-sft-eval/evaluation.jsonl
export RAMEM_EVAL_SHA256=$(sha256sum "$RAMEM_EVAL" | cut -d' ' -f1)
for model in gemma liquid; do
  python experiments/slm-finetune/run.py train "$model" --corpus slm-v3 --smoke \
    --out artifacts/slm-finetune/v3-smoke-42 || break
done
```

Tras comprobar las dos pruebas cortas, ejecutar `all` para cada modelo
con `--out artifacts/slm-finetune/v3-pilot-42`. Usar un directorio de
pesos por ejecución con enlaces a los pesos base verificados. El runner
guardará allí los pesos fusionados como derivados regenerables. El
informe pareado admite el argumento final `test` para la prueba secundaria.

#### Resultados del piloto en nakato

Ambos modelos completaron dos épocas y guardaron adaptadores. El
recuperador conservó toda la evidencia anotada en los 20 casos respondibles
y en las 20 aclaraciones. La prueba independiente contiene también 20
negativas y 24 historiales de más de diez mensajes en varias sesiones.

| Modelo | Objetos JSON | Contrato completo | Respuesta fundamentada con citas | Abstención correcta | Aclaración correcta |
|---|---:|---:|---:|---:|---:|
| Gemma base | 0/60 | 0/60 | 0/20 | 0/20 | 0/20 |
| Gemma SFT | 47/60 | 4/60 | 0/20 | 0/20 | 0/20 |
| Liquid base | 54/60 | 0/60 | 0/20 | 0/20 | 0/20 |
| Liquid SFT | 60/60 | 55/60 | 0/20 | 6/20 | 0/20 |

Las cifras de corrección incluyen revisión ciega por agentes de las 59
salidas que pasaron el contrato. El criterio exige que la abstención
conteste la pregunta y distinga una propuesta pendiente de un detalle
ausente cuando esa diferencia consta en el historial. Liquid ajustado
declaró `insufficient` en 56 de 60 casos. Dieciséis negativos coincidieron
en acción y contrato, y seis también pasaron la revisión semántica. Siete
de las dieciséis repitieron la pregunta. Gemma ajustado emitió a veces
`evidence` como cadena con una referencia, en vez de una lista con
mensaje y cita literal. Los ceros de los modelos base corresponden al
contrato de servicio. Algunos textos base eran semánticamente útiles,
pero no podían pasar el validador.

En la prueba secundaria de 23 filas, Gemma ajustado logró 5 salidas
válidas y ninguna con la acción correcta. Liquid ajustado logró 20
válidas y 6 con la acción correcta, todas abstenciones. Esta prueba
secundaria se puntuó automáticamente. Ningún modelo supera el criterio
del piloto. La siguiente comparación debe separar el seguimiento del
esquema de la elección de acción y medir específicamente la abstención
excesiva de Liquid. Estos resultados no aíslan la contribución del corpus,
del tamaño del modelo y de la configuración de ajuste.

La evaluación está respaldada en `data/interim/v3-sft-eval.dvc`. Los
adaptadores, respuestas y dictámenes están en
`artifacts/slm-finetune/v3-pilot-42.dvc`. El informe principal de esa
ejecución es `metrics-reviewed.json`.

### Ajuste con el corpus histórico completo y baseline congelado

El corte `slm-v3-full` usa las 7.500 filas de entrenamiento del corpus
histórico acumulado `slm-v2` y las 111 revisadas de V3. Conserva 414 filas
de desarrollo y las 23 de prueba de V3. Los 60 casos independientes, sus
contextos recuperados y las 26 preferencias quedan fuera del entrenamiento.
El corpus de 6.000 filas ya está incluido en el acumulado. Se conserva
cada etiqueta histórica y se renderiza con la misma línea temporal que
las filas V3. Las longitudes máximas de entrenamiento son 868 tokens
para Gemma y 941 para Liquid. Las 7.611 filas se conservan completas.

La auditoría del manifiesto comprueba cruces entre las cuatro particiones
por identificador, familia cuando existe, pregunta y contexto completo
normalizados. Los cruces exactos son cero. Los casos nuevos no traen
identificador de familia y se generaron como escenarios independientes.
Este control no mide similitud semántica ni solapamiento con datos de
preentrenamiento. La proporción 70/20/10 corresponde al futuro corpus V3.
Este ajuste combina explícitamente el histórico y el corte revisado.

`artifacts/slm-finetune/v2-baseline.dvc` identifica las respuestas
congeladas de Gemma base, Liquid base y el Gemma publicado de RaMem
(`Percep3/ramem-gemma-1b`). Los tres reciben el contexto cronológico
recuperado por V2, con la misma instrucción estructurada y decodificación
determinista de 128 tokens. Se reutilizan las salidas base del piloto
anterior con entradas idénticas y se genera la referencia de RaMem
original sobre esos mismos casos. Su comparación mide el contrato
estructurado de V2. Las métricas históricas con texto libre siguen
siendo una referencia aparte.

El manifiesto del baseline fija revisiones, huellas de pesos, entradas,
plantilla, decodificador y respuestas. Para futuras pruebas, restaurar
el baseline con DVC y ejecutar solo el brazo ajustado. Regenerar los
brazos de referencia si cambian el contexto, la pregunta, el contrato,
la revisión de pesos o la configuración de generación. Se puede cambiar
el criterio de puntuación y volver a analizar las respuestas guardadas.

```sh
dvc pull data/processed/slm-v3-full.dvc data/interim/v3-sft-eval.dvc \
  artifacts/slm-finetune/v2-baseline.dvc
python experiments/slm-finetune/analyze.py paired \
  data/interim/v3-sft-eval/evaluation.jsonl \
  artifacts/slm-finetune/v3-full-42 primary artifacts/slm-finetune/v2-baseline
```

En la evaluación independiente, el Gemma publicado produjo 0/60
respuestas bajo el contrato estructurado y 19 salidas truncadas. En una
lectura diagnóstica de las 20 preguntas respondibles, 14 salidas no
truncadas contenían el dato esperado en texto libre. En 11 de esas 14,
al menos una referencia apuntaba a un mensaje anotado como evidencia.
Esta lectura usa las salidas de la propia prueba estructurada. Sirve
para distinguir la recuperación del dato del cumplimiento del esquema.

La referencia congelada también contiene una pasada del Gemma original
con la instrucción de texto libre que usa el servicio V2 por defecto.
En las 60 preguntas principales obtuvo 15/20 respuestas correctas
completas, 12/20 con una referencia que apunta a la evidencia anotada,
1/20 abstenciones correctas sin citas y 0/20 aclaraciones. Cuatro
abstenciones más comunicaron correctamente la falta de información pero
incluyeron referencias. Hubo 20 salidas truncadas. El archivo
`ramem-native-review.json` conserva los identificadores revisados. Estos
resultados de texto libre se reportan por separado del contrato JSON.

Gemma 3 1B completó el ajuste de 952 pasos con el corpus completo en
nakato. En la evaluación independiente produjo 60/60 objetos JSON,
49/60 salidas que pasan el contrato y cero truncamientos. Acierta el
dato con cita a un mensaje anotado en 18/20 preguntas respondibles.
Tres de esos 18 datos aparecen en inglés ante una pregunta en español.
En abstención acertó la acción y el formato en 8/20. Algunas respuestas
conservan expresiones de las fichas sintéticas, como «No consta un dato
aprobado en esa ficha». Las aclaraciones correctas fueron 0/20.

#### Resultado completo sobre 7.611 filas

Ambos ajustes completaron 952 pasos. El error de disco ocurrió después
de guardar el adaptador de Liquid. Se repitieron la fusión y la evaluación
en un directorio temporal con espacio. El entrenamiento se conservó.

| Modelo, contrato estructurado V2 | Contrato válido /60 | Acción answer /20 | Acción insufficient /20 | Acción clarify /20 |
|---|---:|---:|---:|---:|
| Gemma RaMem original | 0 | 0 | 0 | 0 |
| Gemma 3 1B base | 0 | 0 | 0 | 0 |
| Liquid base | 0 | 0 | 0 | 0 |
| Gemma 3 1B ajustado | 49 | 18 | 8 | 0 |
| Liquid ajustado | 49 | 20 | 14 | 6 |

Las tres columnas de acción requieren que la salida también cumpla el
contrato. En revisión de contenido, los 18 aciertos de respuesta de Gemma
contienen el dato correcto y remiten a evidencia anotada. En Liquid,
19 de los 20 casos cumplen ese criterio. En el otro caso, Liquid combina
«junto a la ventana», el destino correcto, con «en el pasillo», la
ubicación anterior. Los dos modelos también responden en inglés en
parte de los casos con contexto inglés y pregunta en español. Entre las
abstenciones válidas quedan respuestas genéricas heredadas de las fichas.
El conteo de 14 es un máximo para la puntuación semántica de Liquid bajo
el contrato y queda por debajo del objetivo de 16.

En la prueba secundaria de 23 casos, Gemma produjo 17 salidas válidas
con 11 acciones correctas y Liquid produjo 23 válidas con 17 acciones
correctas. Fueron conteos automáticos. La pérdida final del desarrollo
mixto fue 0,0696 para Gemma y 0,0577 para Liquid.

Liquid es el candidato que mejor resuelve el conjunto estructurado,
aunque ninguno alcanza el criterio de abstención. La pasada de texto
libre del Gemma original sigue como referencia del formato de servicio
por defecto. Los dos formatos se reportan por separado.

Resultados por caso, adaptadores y configuración en
`artifacts/slm-finetune/v3-full-42.dvc`.

#### Ajuste con ponderación por acción

`python experiments/slm-finetune/consolidate.py weighted` reconstruye el
corte a partir de `slm-v3-full` y comprueba las huellas de origen. Con la
semilla 42 fija 7.611 filas por época, con 4.186 respuestas, 2.283
abstenciones y 1.142 aclaraciones. Dentro de cada acción se usan copias
completas cuando la cuota supera el grupo y una muestra sin reemplazo
para el resto. El corte fijo contiene 6.934 filas únicas. Se reutiliza
en las dos épocas. Cada copia conserva su identificador y su familia.

El muestreo opera exclusivamente sobre entrenamiento. Las 414 filas de
desarrollo y las 23 de prueba secundaria son idénticas byte a byte al
corte completo. Las 60 preguntas independientes, sus contextos visibles
y las preferencias permanecen fuera del ajuste. El manifiesto hereda
la auditoría de cruces del corte padre. Como se selecciona un subconjunto
de sus filas, el remuestreo no puede introducir una familia nueva en
entrenamiento. Las pruebas congeladas ya se usaron para tomar decisiones
del piloto. Para una decisión final de adopción hará falta una prueba
nueva que no intervenga en la elección de las cuotas.

Se ajustan Gemma y Liquid desde los mismos pesos base, con los mismos
hiperparámetros y 952 pasos por modelo. Se usa un directorio temporal
para los pesos fusionados y se conservan los adaptadores y las salidas.
El analizador comprueba las huellas de la evaluación, la plantilla, el
decodificador y las salidas congeladas antes de reutilizar el baseline
de V2. La comparación principal es cada ajuste ponderado frente a su
ajuste anterior sobre las mismas 60 preguntas. El baseline del Gemma
original conserva su pasada estructurada y su diagnóstico en texto libre.

- Datos y auditoría en `data/processed/slm-v3-weighted.dvc`.
- Ejecución en `artifacts/slm-finetune/v3-weighted-42/`.
- Usar `--corpus slm-v3-weighted` y un directorio de pesos exclusivo
  para esta ejecución. El nombre interno del adaptador es el mismo que
  en el corte completo para reutilizar el analizador.

##### Resultados de la ponderación 55/30/15

Ambos ajustes terminaron los 952 pasos sobre las mismas 7.611 muestras
por época. La tabla cuenta la acción esperada solo cuando la respuesta
también pasa el contrato. La evaluación principal conserva 20 casos
por acción y los contextos de la ejecución anterior.

| Modelo | Contrato /60 | Responder /20 | Abstenerse /20 | Aclarar /20 |
|---|---:|---:|---:|---:|
| Gemma, corte completo | 49 | 18 | 8 | 0 |
| Gemma, ponderado | 40 | 16 | 7 | 1 |
| Liquid, corte completo | 49 | 20 | 14 | 6 |
| Liquid, ponderado | 55 | 18 | 13 | 6 |

Liquid mejoró seis contratos válidos y perdió tres acciones correctas
netas. Sus aclaraciones ganaron tres casos y perdieron otros tres.
La única aclaración válida de Gemma pregunta por números de sesión
en lugar de distinguir la charla del taller. En una respuesta con una
cita válida, Liquid ponderado añadió que la ventana estaba abierta.
Ese detalle no consta. Los conteos de acción no validan por sí solos
el contenido ni el idioma. En la prueba secundaria, las acciones
correctas bajaron de 11 a 10 para Gemma y de 17 a 15 para Liquid.

El corte remuestreado dedica 1.107 de sus 1.142 aclaraciones por época
a historias sintéticas históricas. Repetirlas más no elevó su acierto
neto en Liquid. Mantener el ajuste sin ponderar como referencia y
dirigir los siguientes datos a aclaraciones conversacionales y
abstenciones ante propuestas pendientes de confirmación. El resultado
describe una semilla y una regla concreta de muestreo.

Salidas, adaptadores y registro en
`artifacts/slm-finetune/v3-weighted-42.dvc`.

## Corpus V4: historias con etiqueta por construcción — piloto del 16 de diciembre de 2026

El corpus `slm-v3-full` no se parece a una conversación real. El 59 % es
SQuAD traducido en un solo mensaje y el 39 % son plantillas con 201
palabras distintas. Sobre conversaciones reales reservadas para
evaluación, los dos modelos ajustados cumplieron el contrato en 43 % a
52 % de 421 casos, inventaron entre 23 % y 34 % de las citas y casi nunca
se abstuvieron. Este piloto prueba otra forma de construir los datos.

`stories.py` genera cada historia con una instrucción directa a Claude
Opus, por la interfaz de línea de comandos de Claude Code. `spec-v4.yaml`
fija las cuotas por situación, idioma, forma de escribir, número de
sesiones y longitud. La etiqueta sale de la construcción:

- El generador marca el mensaje de evidencia, la cita y el dato. El
  código comprueba que la cita sea literal, que el dato esté en la cita y
  que no aparezca en ningún otro mensaje.
- De cada historia salen hasta tres filas con la misma pregunta. La fila
  de respuesta conserva la evidencia. La fila de abstención la retira. La
  fila de aclaración añade un mensaje con un segundo referente posible.
- Las tres filas tienen el mismo número de mensajes y el mismo reparto
  de autores, para que la forma no delate la acción.
- La respuesta debe contener el dato citado. En idioma mixto no se exige,
  porque el dato puede estar traducido.

```bash
python experiments/slm-finetune/stories.py plan pilot 150
python experiments/slm-finetune/stories.py generate pilot
python experiments/slm-finetune/stories.py rows pilot
python experiments/slm-finetune/stories.py report pilot
```

### Resultado del piloto

Las 150 historias pasaron las comprobaciones. Cuatro se retiraron
después porque la respuesta no contenía el dato citado. Quedan 146
historias y 374 filas en `data/interim/v4/pilot`.

| Medida | `slm-v3-full` | Piloto V4 |
|---|---:|---:|
| Filas | 7.611 | 374 |
| Palabras distintas | 201 en las plantillas | 12.593 |
| Mensajes por fila (mediana) | 1 | 10 |
| Caracteres por mensaje (mediana) | 80 | 299 |
| Historias con más de una sesión | 38 filas | 93 de 146 |
| Mensajes con fecha | 0 | todos |
| Historias con un mensaje de más de 500 caracteres | solo párrafos de Wikipedia | 75 de 146 |
| Historias con listas, código o enlaces | 0 | 64 de 146 |
| Cita (mediana de caracteres) | 10 | 48 |
| Abstenciones o aclaraciones con texto repetido | 6 frases cubren 1.200 filas | ninguna |

Acciones: 146 respuestas, 146 abstenciones y 82 aclaraciones. Idiomas:
63 historias en español, 45 en inglés y 38 mixtas. Un árbol de decisión
que solo ve la forma de la fila (número de mensajes, autores, caracteres,
sesiones y mensajes recientes) acierta la acción en 37,2 % de los casos,
por debajo del 39,0 % de elegir siempre la acción más frecuente. La
pregunta es la misma en las filas de una historia, así que sola no puede
predecir la acción. No hay preguntas ni mensajes repetidos respecto de
`slm-v3-full` ni de `v3-sft-eval`.

### Límites y pendientes

- **Longitud.** Con una estimación de 3,2 caracteres por token, solo 83
  de 374 filas caben en los 1.024 tokens de `training.max_length`. Con
  2.048 caben 350. Hay que medirlo con los tokenizadores reales y
  comprobar la memoria antes de entrenar.
- **Revisión.** Ninguna persona ha revisado las filas. El generador y el
  autor de las comprobaciones son de la misma familia de modelos. Las
  aclaraciones son la etiqueta más frágil: dependen de que el segundo
  referente vuelva ambigua la pregunta.
- **Contexto.** Los mensajes visibles se eligen al azar entre los de
  relleno. Falta pasar las historias por el recuperador real
  (`retrieval.py live`).
- **Particiones.** Faltan los conjuntos nuevos de desarrollo y prueba, la
  mezcla final y su etapa en `dvc.yaml`.
- **Sesiones propias.** `stories.py harvest` extrae mensajes escritos por
  el usuario en sus sesiones de Codex y Claude Code, retira los que
  contienen algo con forma de clave y sustituye correos, enlaces,
  direcciones, carpetas y números. No se ha ejecutado: `sessions.allow`
  está vacía hasta que el usuario apruebe las carpetas.
- Las cifras de este piloto son de una sola semilla.

### Revisión independiente y segundo piloto

Codex, con el modelo `gpt-6.1-terra` en esfuerzo medio, revisó las filas
del piloto sin herramientas: recibió las historias dentro de la
instrucción, en seis partes. Es el juicio de un modelo de otra familia,
no una medición validada contra etiquetas humanas.

En el primer piloto marcó 14 errores y 18 dudas en 374 filas. Diez
errores tenían la misma causa: la abstención o la aclaración mencionaba
un nombre que solo estaba en un mensaje de relleno retirado al igualar
el tamaño de las filas. El generador se corrigió así:

- `grounded` comprueba que cada nombre propio y cada cifra del texto
  esperado consten en lo que la fila muestra. Si un reparto de relleno
  deja un nombre sin respaldo, se prueban hasta 20 repartos; si ninguno
  sirve, la historia se rechaza y se pide otra.
- En las filas de respuesta, toda cifra debe estar en la cita, en la
  pregunta o en la fecha del mensaje citado. Los totales de las
  historias de conteo quedan exentos.
- La instrucción prohíbe añadir en la respuesta lo que la cita no dice
  y prohíbe en la pregunta marcas que ya elijan un referente.
- Cada historia recibe una forma de preguntar y una forma de abstenerse
  sorteadas entre las de `spec-v4.yaml`.

El segundo piloto (`data/interim/v4/pilot2`, semilla 1) aceptó 144 de 150
historias. Cinco se perdieron por cortes del filtro de seguridad del
proveedor y una por la comprobación nueva. Otra se retiró al construir
las filas. Quedan 143 historias y 373 filas.

| Errores según Codex | Primer piloto | Segundo piloto |
|---|---:|---:|
| Responder | 3 de 146 | 0 de 143 |
| Abstenerse | 4 de 146 | 0 de 143 |
| Aclarar | 7 de 82 | 3 de 87 |
| Dudas, todas las acciones | 18 | 18 |

Los tres errores restantes son aclaraciones donde la pregunta ya señala
un referente. Nueve dudas son de naturalidad y seis de ambigüedad. La
comprobación de nombres no detecta sustantivos comunes sin respaldo,
como «tu esposa». En el segundo piloto, el árbol de decisión que solo ve
la forma acierta 39,4 % frente a 38,3 % de la acción más frecuente.
