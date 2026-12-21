# Datos, método y portabilidad de RaMem

Revisión del 13 de diciembre de 2026. **La prioridad es corregir la evaluación antes de comparar generadores.** La partición por pregunta permite que un mismo pasaje aparezca a ambos lados. Ningún cambio de modelo resuelve ese problema. El [estudio de modelos pequeños](modelos.md) constituye una tarea paralela.

## Qué se comprobó

La inspección usó la partición de entrenamiento española de Stanford Question Answering Dataset (SQuAD-es), revisión `34064cfd5fee6b9ca77aceb4fe6a99ae10e50b78`, y las 500 filas de desarrollo local de Multilingual Question Answering (MLQA-es). Se verificaron las huellas de origen con el algoritmo de resumen seguro de 256 bits (SHA-256). Se conservaron intactos los datos originales y las reservas finales.

| Comparación | Filas de entrenamiento | Filas de validación | Validación con pasaje repetido | Validación con pregunta normalizada repetida |
|---|---:|---:|---:|---:|
| Por identificador de pregunta, método original | 83.238 | 4.357 | 4.341 | 43 |
| Simulación de los límites de la configuración | 30.000 | 256 | 197 | 2 |
| Por título normalizado | 83.870 | 3.725 | 0 | 5 |
| Por título y con exclusiones | 83.864 | 3.725 | 0 | 0 |
| Fuente íntegra frente a MLQA-es | 87.595 | 500 | 0 | 1 |

La comparación completa también detectó los 438 títulos de validación en entrenamiento. La simulación usa una permutación por partición con semilla 42. No recuperamos el listado de ejemplos efectivamente vistos por el adaptador anterior. Por tanto, el 99,63 % de pasajes compartidos en la partición íntegra y el 76,95 % simulado no demuestran memorización de los pesos publicados. La evidencia limita la interpretación de la validación interna como prueba de generalización a documentos nuevos.

La [propuesta reproducible](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/audit_squad.py) aplica el mismo reparto determinista del 5 % sobre títulos normalizados. Las familias tienen distintos tamaños. Se excluyen del entrenamiento cinco preguntas duplicadas con validación y una fila cuya primera respuesta no coincide con la posición anotada. Los [resultados](squad.json) incluyen cruces en ambas direcciones y huellas de los identificadores. MLQA-es carece de título en esta copia, por lo que esa columna no se puede comparar. La pregunta repetida tiene otro contexto. Según la política actual no bloquea la evaluación externa y conviene revisar su efecto por separado. Los cruces exactos no descartan paráfrasis.

El manifiesto histórico de la prueba externa indicaba como origen de entrenamiento una ruta inexistente. El [comprobador](../../../../src/ramem/evaluation/prepare.py) ahora falla si se declara un origen ausente o vacío y distingue explícitamente una comprobación omitida de cero coincidencias. El [manifiesto de gobernanza](../../../../data/datasets_manifest.yaml) todavía no fija la huella de SQuAD-es. El conjunto procesado configurado tampoco está materializado en esta máquina. Esta auditoría no habilita entrenamiento ni modifica el reparto histórico.

## Contrato independiente del generador

El [contrato experimental](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/evidence_contract.py) recibe una lista ordenada de mensajes y una decisión. Cada referencia incluye el número local de mensaje desde uno y la cita textual. El programa valida los límites, la ausencia de referencias duplicadas y la presencia exacta del texto en el mensaje. Los identificadores persistentes y las citas mostradas se resuelven fuera del modelo.

| Acción | Evidencia | Comportamiento propuesto |
|---|---|---|
| `answer` | Uno o varios fragmentos | Responder solo tras comprobar que los fragmentos justifican el dato, el autor y la versión |
| `insufficient` | Lista vacía | Expresar que el dato no consta |
| `clarify` | Lista vacía | Pedir la distinción que falta cuando hay varias interpretaciones |

La validación estructural no demuestra pertinencia. El [prototipo extractivo](../evidencia/README.md) daba respuestas sin respaldo en 16 de 20 ausencias, aunque el texto estuviera presente. Debe conservarse como control. El nuevo contrato aún no toma decisiones en el servicio.

Se añadieron [48 preguntas sintéticas en ocho historias](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/evidence_cases.json), solo para evaluación. Desarrollo y validación tienen cada uno cuatro familias, doce consultas con respuesta, ocho ausencias y cuatro ambigüedades. Cuatro de las doce positivas por partición requieren dos fuentes. Se cubren cambios, errores de escritura, español e inglés, sugerencias y decisiones confirmadas. Se verificaron citas y posiciones, separación de mensajes e historias y ausencia de preguntas iguales a las 380 redacciones distintas de la ronda anterior. [Recuentos y huella](contract.json). Cada partición contiene solo una cita del asistente entre 16 anotadas. El orden de categorías es regular. No usar esos índices como entrada ni entrenar con estas historias. Hace falta ampliar autoría, conversación reciente y variabilidad humana.

## Método de entrenamiento y decisiones

La [preparación anterior](../../../../src/ramem/training/prepare.py) produce una sola fuente por pregunta con la etiqueta D1. La copia completa no contiene preguntas sin respuesta y una sola fila tiene una posición inicial incorrecta. El [entrenador](../../../../src/ramem/training/train.py) ajusta adaptadores de bajo rango sobre pesos cuantizados a cuatro bits. La [configuración T4](../../../../configs/training/gemma_1b_t4_qlora.yaml) usa rango 16, dos épocas y longitud máxima de 1.024 tokens. El [control de longitud](../../reports/datos-modelos/scripts/audit_format.py) reconstruyó el formato con el tokenizador verificado, sin cargar el modelo. Cuenta dos símbolos adicionales para inicio y fin. De 256 ejemplos de entrenamiento y 256 de validación simulados, uno por grupo superó 512 y ninguno superó 1.024. Los máximos fueron 616 y 535. Es una [inspección de muestra](format.json), no una prueba completa del empaquetado ni de la función de pérdida.

### Trabajo pendiente, en orden

1. **Separar antes de entrenar.** Congelar la partición por documento y el listado de exclusiones antes de materializar los datos. Revisar la pregunta común con MLQA-es. Repetir el cruce exacto y semántico después de incorporar cualquier nueva fuente. Verificar licencias y huellas en el manifiesto. No reutilizar para entrenamiento la validación externa ni las pruebas reservadas.
2. **Preparar datos nuevos de entrenamiento con decisiones contrastadas.** Para la misma pregunta variar únicamente si el usuario confirmó el dato. Incluir propuestas del asistente, cambios de versión, entidades cercanas, múltiples fuentes y casos donde ninguna sirve. Aleatorizar posición y etiquetas de fuentes, mantener todas las variantes en una sola familia y usar ejemplos humanos independientes para aceptación. Separar datos de entrenamiento de los 48 casos de diagnóstico.
3. **Verificar el método en Colab antes de ajustar pesos.** Fijar revisión base, versión del tokenizador, plantilla y dependencias. Inspeccionar en ejemplos positivos, negativos y ambiguos el texto renderizado, el final de la secuencia y los tokens que contribuyen a la pérdida. Comprobar que el objetivo no se corta y que las instrucciones no cuentan como respuesta. Verificar los módulos de adaptación disponibles en cada arquitectura. La reanudación actual elige el paso mayor y la [exportación](../../../../src/ramem/training/export.py) resuelve la base de nuevo. Exigir la misma huella de partición, revisión y configuración antes de reanudar o fusionar. Probar primero dos casos de desarrollo y comparar el modelo sin ajustar. El ajuste fino queda condicionado a una limitación persistente.
4. **Conservar las validaciones existentes.** Mantener las 50 preguntas del [diagnóstico](../evidencia/protocolo.md) con más de 12 respuestas correctamente citadas, al menos 20 valores correctos, como máximo cuatro versiones rivales y al menos 16 abstenciones. Medir rechazos indebidos y exactitud de los conjuntos de fuentes también en las 48 nuevas. Si cambia la recuperación, repetir los 590 casos y sus intervalos por familia. Separar los resultados con mensajes fijos de la comparación integral. Exigir preguntas humanas nuevas antes de promoción.
5. **Evaluar el reemplazo pequeño en paralelo.** Seguir la [tarea de compatibilidad](modelos.md). Cambiar solo el generador, mantener las entradas semánticas y comparar fuentes y abstención antes de invertir en entrenamiento.

## Reproducir la inspección

Desde la raíz del repositorio con los mismos archivos locales, PyArrow, NumPy y Tokenizers, los tres comandos escriben el informe en la salida estándar sin generar pesos ni descargar datos.

```sh
PYTHONPATH=src python experiments/v2/audit_squad.py
PYTHONPATH=src:experiments/v2 python experiments/v2/reports/datos-modelos/scripts/audit_format.py
PYTHONPATH=src python experiments/v2/evidence_contract.py
```
