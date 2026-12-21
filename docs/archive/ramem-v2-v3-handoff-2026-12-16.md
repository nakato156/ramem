# Handoff de RaMem V2 y del corpus V3

> Documento archivado. Las rutas de guiones que menciona existen en la etiqueta de git `slm-v4-run`.

Actualizado el 16 de diciembre de 2026. Rama `experiment/slm-finetune`.

## Punto de partida para el siguiente agente

- El ajuste de Liquid sobre **7.611 filas sin reponderar** es la mejor referencia estructurada del último experimento. Dio 49/60 salidas válidas, 19/20 datos correctos respaldados por una cita, 14/20 abstenciones en acción y formato y 6/20 aclaraciones en acción y formato. Las abstenciones semánticamente correctas pueden ser menos. El objetivo sigue en 16/20 abstenciones correctas sin citas.
- La reponderación 55/30/15 ya se probó en Gemma y Liquid. Empeoró el total de acciones correctas en ambos. Mantenerla como evidencia de una prueba controlada de una sola semilla.
- Gemma original de RaMem sigue siendo una referencia útil en texto libre. FunctionGemma es el planificador de recuperación. Gemma 3 1B y Liquid LFM2.5 1.2B son los generadores que se ajustaron. Mantener esos papeles separados al leer métricas.
- El siguiente incremento razonable es un lote acotado de negativas conversacionales y ambigüedades, con una comparación controlada y una evaluación nueva. DPO y el despliegue quedan pendientes de los resultados. Qwen se dejó en reserva.
- El árbol de trabajo contiene cambios y punteros DVC sin commit, incluidos cambios previos a este documento. Revisar `git status` y `AGENTS.md` antes de editar. Conservar los scripts que reproducen evidencia. Usar nakato o Colab para cómputo pesado según las instrucciones del proyecto.

## Arquitectura y recuperación

El [diseño de V2](../ramem-v2.md) define a FunctionGemma. Las reglas manuales que aparecieron en experimentos previos no definen V2. FunctionGemma genera una llamada a `memory`. RaMem valida el plan, recupera con EmbeddingGemma y tiene respaldo híbrido. El generador recibe una línea temporal ordenada con sesión, autor y marca de reciente. La opción de vecinos se activó expresamente en los pilotos de datos. Comprobar la configuración de servicio al reproducir.

En el piloto emparejado de **Needle 3**, Cactus es el motor de inferencia. Retuvo todas las llamadas en la interfaz por defecto. Se validaron propuestas retenidas y se reprodujeron experimentalmente con el mismo recuperador. En los 50 positivos comunes, FunctionGemma pasó de 44/50 sin vecinos a 50/50 con vecinos. Needle pasó de 43/50 a 49/50. La mediana con vecinos fue 774 ms y 182 ms respectivamente para planificación y recuperación. Incluye integraciones distintas y excluye la generación final. Conservar FunctionGemma. Quedó pendiente explicar la retención de Cactus y medir el coste final de los aproximadamente 128 tokens adicionales de vecinos. [Informe de Needle](slm-finetune-informe-v1-v3.md#needle-3-frente-a-functiongemma-como-planificador).

## Evolución del corpus

| Corte | Entrenamiento | Uso |
|---|---:|---|
| `slm-v1` | 6.000 | Mitad SQuAD-es extractivo, mitad historias sintéticas. |
| `slm-v2` | 7.500 | Incluye las 6.000 anteriores y añade 1.500 negativas de SQuAD-es v2. |
| `slm-v3-candidates` | 111 | Corte revisado con 107 historias propias, 3 QAConv y 1 Trust-Align. Incluye aparte 14 de desarrollo, 23 de prueba y 26 pares candidatos de preferencias. |
| `slm-v3-full` | 7.611 | Une el histórico acumulado y las 111 candidatas bajo el contrato cronológico. Tiene 414 de desarrollo y 23 de prueba. |
| `slm-v3-weighted` | 7.611 muestras | 6.934 únicas, corte fijo con semilla 42. 4.186 respuestas, 2.283 abstenciones y 1.142 aclaraciones por época. Solo se remuestreó entrenamiento. |

La meta de V3 ampliado es **3.000 filas aceptadas de SFT**, con 70 % de historias propias, 20 % QAConv y 10 % Trust-Align. El objetivo lingüístico es 50 % español, 30 % inglés y 20 % mixto. Las 5.000 asignaciones del manifiesto inicial incluían otras particiones y eran reservas. El corte histórico combinado y el ponderado tienen una mezcla distinta de la cuota V3.

El protocolo conserva familias antes de traducir o destilar, responde en el idioma de la pregunta salvo petición explícita, y exige abstención y aclaración sin citas. El piloto es de investigación. QAConv y Trust-Align tienen restricciones de procedencia documentadas en los manifiestos. Conservar ambas fuentes por separado y seguir el alcance acordado para sus derivados.

La auditoría histórica detectó atajos por plantillas, escasez de propuestas sin confirmar y dudas de traducción y etiquetas. Los dos pilotos externos encontraron pérdida de detalle y atribución. En el último lote pasaron 6/10 QAConv y 1/8 Trust-Align. Son muestras pequeñas de esa adaptación. En Trust-Align, elegir pasajes que sustentan el dato antes de adaptar y comprobar qué queda visible tras recuperar.

**Generación de historias propias.** Con Liquid pequeño, la prueba de SDialog falló en inglés y mezcla y repitió saludos. El ensayo posterior con Terra comparó su instrucción directa y la plantilla de SDialog, con 24 escenarios por brazo y revisión ciega. Ambos lograron 24/24 en idioma y acción y 8/8 citas literales positivas. La simulación de dos interlocutores de SDialog sigue sin probarse. Terra directo es el flujo recomendado con la evidencia disponible. NeMo Data Designer se revisó como opción para gestionar cuotas y validadores. Todavía no se integró. En nueve historias de 16 turnos y tres sesiones, la evidencia anotada se conservó aun con erratas, aunque el recuperador mostró 15–16 turnos por historia. Queda por probar con suficiente contexto competidor.

## Resultados comparables

Las 60 historias de evaluación principal tienen 20 casos por acción, y se congeló su contexto recuperado con V2. La comparación estructurada exige JSON, validación de citas y acción esperada. Los conteos de acción no certifican por sí solos contenido ni idioma.

| Ajuste | Contrato /60 | Responder /20 | Abstenerse /20 | Aclarar /20 |
|---|---:|---:|---:|---:|
| Gemma con 111 filas | 4 | 0 | 0 | 1 |
| Liquid con 111 filas | 55 | 0 | 16 | 0 |
| Gemma con 7.611 filas | 49 | 18 | 8 | 0 |
| Liquid con 7.611 filas | 49 | 20 | 14 | 6 |
| Gemma ponderado | 40 | 16 | 7 | 1 |
| Liquid ponderado | 55 | 18 | 13 | 6 |

- En el piloto de 111 filas se hicieron 14 pasos. Liquid eligió `insufficient` 56/60 veces y solo 6 negativas pasaron además la revisión semántica. La aclaración de Gemma tampoco pasó revisión semántica.
- En el ajuste completo, Gemma acertó el dato con cita en 18/20 y Liquid en 19/20. Hay errores de idioma en casos mixtos y arrastre de textos de plantilla como «no consta en esa ficha». En el corte ponderado, 1.107 de las 1.142 aclaraciones por época siguen siendo sintéticas históricas. El aumento de exposición no aumentó el acierto neto de Liquid y bajó su número de acciones correctas de 40 a 37.
- **Baseline de Gemma original en V2.** Obtuvo 0/60 bajo el contrato JSON. Con el formato libre por defecto y el mismo contexto, obtuvo 15/20 datos correctos completos, 12/20 referencias a evidencia, 1/20 abstenciones sin citas y 0/20 aclaraciones. Los dos formatos se reportan por separado.
- En la evaluación estructurada histórica de 50 preguntas, los Gemma ajustados con 6.000 y 7.500 filas obtuvieron 21/30 y 28/30 datos correctos y ambos 0/20 abstenciones. Las evaluaciones, formatos y presupuestos de ajuste difieren del piloto de 111. Usar las tablas históricas para diagnóstico, preservando denominadores y condiciones.

## Cómo continuar y reproducir

- Leer el [informe acumulado](slm-finetune-informe-v1-v3.md). Contiene metodología, diferencias de protocolo, tablas por etapa y órdenes. Mantener la estructura existente de `experiments/slm-finetune/`. `consolidate.py` materializa los cortes, `run.py` entrena y genera, `analyze.py` compara y `params.yaml` fija datos y pesos.
- Recuperar `data/interim/v3-sft-eval.dvc` y `artifacts/slm-finetune/v2-baseline.dvc` para reutilizar la referencia. El manifiesto del baseline fija entradas, plantilla, decodificador, pesos y respuestas. Recalcular métricas a partir de las salidas guardadas. Si cambia el contexto, el contrato o el decodificador, versionar otro baseline.
- Corpus en `data/processed/slm-v3-{candidates,full,weighted}.dvc`. Adaptadores y salidas en `artifacts/slm-finetune/v3-{pilot,full,weighted}-42.dvc`. Los pilotos anteriores viven en `data/interim/` con su propio puntero DVC. El remoto `local-backup` está fuera del repositorio en esta máquina. No presume disponibilidad en otra.
- En nakato, usar los modelos secuencialmente y un directorio exclusivo para pesos fusionados. Liquid agotó espacio en una fusión. El adaptador estaba guardado y se recuperó sin repetir el ajuste moviendo la fusión a almacenamiento temporal. Guardar el adaptador antes de fusionar. Los pesos fusionados son regenerables.
- La auditoría de particiones comprueba cero cruces exactos por identificador, familia disponible, pregunta, contexto completo y mensajes largos normalizados. La reponderación usa exclusivamente filas de train y conserva desarrollo y prueba byte a byte. Las 60 preguntas ya informaron decisiones. Preparar una evaluación independiente para cualquier decisión de adopción.

## Dudas que debe revisar el siguiente agente

1. **Abstención real.** ¿Cuántas negativas de train son propuestas del asistente sin confirmación y cuántas son ausencias extractivas? Auditar etiquetas y texto de respuesta por separado. Revisar ejemplos donde se pregunta por un compromiso pero la evidencia solo contiene una sugerencia. El 14/20 reportado para Liquid completo es un techo de corrección semántica.
2. **Aclaración.** ¿El déficit viene de las formas repetidas de las fichas sintéticas, de citas y roles mal representados o de la dificultad de distinguir referentes? El remuestreo recién probado aumentó principalmente la exposición a las mismas plantillas. Comparar familias naturales nuevas con las existentes a pasos y tamaño comparables.
3. **Recuperación difícil.** ¿Se mantiene la evidencia en historias que de verdad superen el presupuesto visible, con distractores del mismo tema y evidencia repartida en sesiones? Etiquetar tanto el historial completo como el contexto visible para separar fallos del recuperador y del generador.
4. **Formato y utilidad.** ¿Cuánta ventaja de los ajustados permanece con una rúbrica semántica común al texto libre y al JSON? Validar argumento, cita, idioma y truncamiento de forma separada. La revisión ciega por agentes sigue siendo automatizada. Revisar manualmente los desacuerdos y las abstenciones ambiguas.
5. **Fugas y generalización.** La auditoría exacta no descarta paráfrasis ni parentesco semántico. Varias fuentes carecen de identificadores de familia. Evaluar similitud y familias al crear el próximo test. Las propuestas de datos y sus variantes deben permanecer juntas.
6. **SDialog y fuentes externas.** Probar un lote emparejado de simulación real de dos interlocutores frente a Terra directo solo si aporta escenarios faltantes. Medir casos aceptados tras recuperación y revisión, naturalidad y coste. No adjudicarle el resultado de la plantilla ensayada. Medir también si la adaptación de QAConv y Trust-Align conserva los pasajes citables.
7. **DPO.** Los 26 pares existentes son sintéticos. Antes de usarlos, revisar validez y usar errores reales de los generadores sobre familias reservadas, como citar una sugerencia como confirmación, contestar con un valor antiguo o abstenerse cuando sí hay evidencia. Mantener fija la prueba independiente al comparar SFT frente a SFT más DPO.
