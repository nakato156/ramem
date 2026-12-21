# Recuerdos competidores y preguntas sin respuesta

**Decisión.** Conservar la primera versión (V1) en producción. Cerrar la búsqueda de un umbral universal con estos datos. No hay evidencia para entrenar o cambiar el modelo. Una nueva comparación integral solo tiene sentido cuando haya un cambio concreto que ayude a escoger la versión solicitada sin perjudicar el recuerdo temático abierto.

## Una prueba para dos problemas

Se reutilizó el [ejecutor de recuerdo temático](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/topic_retrieval.py) sobre [diez historias sintéticas nuevas](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/competing_memories.py). Cada historia tiene 42 mensajes e incluye una afirmación inicial del usuario, una corrección, un dato cercano y una sugerencia del asistente. Las cinco preguntas por historia se evalúan por separado. Tres piden la versión vigente, la inicial y el dato cercano. Dos piden información que el usuario nunca dio, una de ellas sobre la sugerencia sin confirmar. Los identificadores, nombres de archivo e importes aparecen dentro de esos casos.

Treinta preguntas tienen evidencia. Veinte carecen de ella. La cobertura acredita el mensaje solicitado aunque se incluya también la versión rival. La recuperación indebida cuenta consultas sin evidencia donde se añadió alguna memoria. Incluir ambas versiones puede ayudar a interpretar el cambio si se preserva el orden. No se midió la respuesta del generador.

| Método | Evidencia de 30 | Ambas versiones de 20 | Solo versión equivocada de 20 | Memoria indebida de 20 | Mensajes medios en positivos |
|---|---:|---:|---:|---:|---:|
| V1 | 30 | 20 | 0 | 20 | 13,60 |
| Palabras | 30 | 19 | 0 | 20 | 3,93 |
| Híbrido individual | 30 | 19 | 0 | 20 | 5,00 |
| Semántico sin corte | 30 | 20 | 0 | 20 | 5,00 |
| Semántico 0,45 | 30 | 20 | 0 | 15 | 2,37 |
| Semántico 0,50 | 28 | 17 | 2 | 14 | 2,17 |
| Semántico 0,55 | 25 | 15 | 2 | 10 | 1,83 |

Los controles conocen el autor y usan la pregunta completa sobre 18 mensajes del usuario. V1 usa el constructor habitual, que puede incluir varios mensajes por bloque. Se conservaron los puntos de corte del [diagnóstico anterior](../recuerdo-tematico/README.md). El de 0,50 se reconstruyó sobre las puntuaciones de los cinco mensajes ya visibles sin corte. No se recalibraron con estas preguntas. No se ejecutó FunctionGemma.

## Qué cambia la decisión

- **La similitud localiza el tema, pero falla al elegir la versión.** El orden semántico puso la versión pedida en primer lugar en cinco de diez preguntas sobre el dato vigente y cinco de diez sobre el inicial. En las otras diez puso primero la versión rival. En las diez sobre otro dato cercano acertó la primera posición. La combinación híbrida obtuvo los mismos recuentos.
- **Ejemplo del presupuesto.** El usuario bajó de 900 a 750 soles su límite para un monitor. Al preguntar por el tope vigente el mensaje antiguo puntuó 0,640 y el nuevo 0,638. Al pedir el inicial la corrección obtuvo 0,618 y el original 0,615. Para el coste de envío, nunca indicado, ambos mensajes superaron 0,55.
- **Un corte puede dejar solo la respuesta errónea.** Al pedir el código original de los libros y el nombre inicial del informe anual, 0,50 y 0,55 descartaron el mensaje inicial y conservaron la corrección.
- **La abstención depende de los distractores.** Con 0,55 hubo memoria indebida en 10 de 20 ausencias frente a una de 60 en el ensayo anterior. Con 0,50 fueron 14 de 20 frente a siete de 60. Son conjuntos diferentes, no una estimación de frecuencia en producción. V1 mostró la sugerencia del asistente en las diez preguntas sobre decisiones nunca confirmadas.
- **El corte 0,45 parece útil solo en este lote.** Conservó 30 aciertos y redujo las recuperaciones indebidas respecto a V1. En el ensayo anterior recuperó 140 de 180, frente a 175 de V1. No cumple el criterio de mantener la cobertura y reducir ruido en ambos escenarios. El mismo problema afecta a los otros cortes. El semántico sin umbral mantiene cobertura, pero devuelve memoria en todas las ausencias.

La comparación es descriptiva, con diez familias y anotaciones sintéticas, sin validación humana. Se reutilizó el fondo del ensayo anterior. No combinar los porcentajes de ambos ensayos ni presentar los 50 casos como historias independientes.

## Verificación

En Google Colab se verificó EmbeddingGemma y se reutilizó la configuración anterior. [Dos casos iniciales](https://github.com/nakato156/ramem/blob/9652e7a1ee823fd37c215bea71c7eebeb743241d/experiments/v2/reports/recuerdos-competidores/resultados/smoke.jsonl) reprodujeron sus mensajes visibles en el lote. Desde el paquete de [preparación](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/package_pilot.py), con las dependencias y pesos de la [ejecución](resultados/run.json), usar estos comandos en Colab.

    PYTHONPATH=src python experiments/v2/topic_retrieval.py smoke --competition --smoke
    PYTHONPATH=src python experiments/v2/topic_retrieval.py result --competition

Con las [mediciones descargadas](resultados/scores.jsonl), reproducir el [resumen](resultados/resumen.json) y el [detalle por consulta](resultados/detalle.csv) desde la raíz del repositorio.

    PYTHONPATH=src:experiments/v2 python experiments/v2/reports/recuerdos-competidores/scripts/analyze_competition.py

El detalle registra el puesto semántico antes de aplicar cortes. Las listas visibles están ordenadas por identificador. Para consultar el orden de cada buscador usar el campo `ranks` de las mediciones.
