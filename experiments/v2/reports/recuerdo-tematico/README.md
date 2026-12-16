# Diagnóstico de recuerdo temático abierto

**El buscador semántico encontró el mensaje entre los cinco primeros en 178 de 180 preguntas. El corte de 0,55 eliminó 102 de esos aciertos.** Devolver siempre los cinco primeros también entregó memoria en las 60 preguntas sin respuesta. La decisión de cuándo hay suficiente evidencia sigue abierta.

El ensayo aísla la recuperación con el autor correcto y la pregunta completa, sin FunctionGemma. La primera versión de RaMem (V1) se ejecutó con su constructor habitual. Se usaron doce historias sintéticas, cinco formulaciones por tema y cuatro versiones del recuerdo. Véanse el [método y la reproducción](metodo.md) y el [registro de arquitectura](../../../../docs/ramem-v2-hallazgos.md).

## Cobertura y ruido

Cada positivo exige un solo mensaje. Una memoria indebida significa que se añadió al menos un mensaje en un caso sin evidencia. No se generaron respuestas. La última columna cuenta mensajes completos de memoria adicional por pregunta positiva.

| Método | Aciertos de 180 | Cobertura | Memoria indebida de 60 | Mensajes medios |
|---|---:|---:|---:|---:|
| V1 | 175 | 97,2 % | 60 | 13,04 |
| Palabras | 78 | 43,3 % | 58 | 3,59 |
| Híbrido sobre mensajes | 152 | 84,4 % | 60 | 5,00 |
| Semántico sin corte | 178 | 98,9 % | 60 | 5,00 |
| Semántico con 0,25 | 178 | 98,9 % | 60 | 5,00 |
| Semántico con 0,35 | 173 | 96,1 % | 53 | 3,75 |
| Semántico con 0,45 | 140 | 77,8 % | 31 | 1,43 |
| Semántico con 0,55 | 76 | 42,2 % | 1 | 0,44 |
| Similitud calibrada por familia | 105 | 58,3 % | 7 | 0,70 |
| Diferencia calibrada entre primero y segundo | 106 | 58,9 % | 12 | 2,94 |

La mejora semántica sin corte frente a V1 fue de 1,7 puntos porcentuales, con intervalo del 95 % de −1,1 a +5,6 puntos. Cuatro preguntas ganaron evidencia y una la perdió. El ensayo no demuestra superioridad sobre V1 ni mide V2 de extremo a extremo. V1 puede beneficiarse de los vecinos. Los controles saben quién habló y el ámbito de búsqueda correcto.

## ¿Qué falla?

1. **Selección por puntuación.** Con 0,55 fallaron 104 consultas positivas. Solo dos tenían el mensaje fuera de los cinco primeros. En las otras 102 lo eliminó el corte, en 73 de ellas pese a ocupar el primer lugar. En `ceramica/es/paraphrase` la respuesta estaba primera con 0,414. En su historia sin respuesta el mejor candidato obtuvo 0,327.
2. **Clasificación de ideas indirectas.** La semántica puso primero el recuerdo explícito en español en 58 de 60 preguntas, en inglés en 55 de 60 y la descripción indirecta en 36 de 60. Las únicas pérdidas entre los cinco primeros combinaron erratas con recuerdos indirectos. Fueron bonsái en sexto lugar y caligrafía en noveno. En las 36 preguntas con erratas el corte de 0,55 dejó siete aciertos, frente a 34 sin corte.
3. **Coincidencia de palabras.** En 90 pares de pregunta y recuerdo no había palabras idénticas de cuatro o más caracteres tras pasar a minúsculas. La búsqueda léxica acertó en cuatro, la semántica sin corte en 89 y con 0,55 en 18. Esta medida de solapamiento no elimina palabras comunes ni agrupa raíces.
4. **Combinación de resultados.** La fusión híbrida incorporó un acierto que faltaba en la semántica sin corte y perdió 27. Puso primero el mensaje correcto 77 veces frente a 149. En recuerdos ingleses recuperó 43 de 60 frente a 60 de 60. Esto describe la fusión ensayada sobre mensajes individuales. No descarta que los términos literales ayuden con nombres, códigos o referencias precisas.
5. **Abstención.** Al dar el mismo peso a positivos y negativos y excluir cada familia de su calibración, diez particiones eligieron 0,50 y las de fotografía y senderismo eligieron 0,52. Frente a 0,55 se recuperaron 29 ideas adicionales a cambio de seis ausencias más con memoria. La diferencia entre las dos primeras puntuaciones obtuvo 106 aciertos y 12 ausencias con memoria, un acierto más y cinco recuperaciones indebidas más que la similitud por familia. El criterio de coste se eligió para explorar y necesita validación independiente.

## Decisión propuesta

Conservar la búsqueda por significado como fuente de candidatos para temas abiertos. Preservar los primeros resultados antes de decidir si aportan evidencia. Evitar que una coincidencia literal débil desplace automáticamente una coincidencia semántica fuerte. Separar la selección de candidatos de la decisión de usarlos, pedir aclaración o abstenerse.

Antes de cambiar el umbral en producción, comprobar en historias nuevas si el primer candidato realmente respalda la petición con más de una idea por tema, propuestas del asistente, correcciones, negaciones, nombres y códigos. Incluir consultas humanas y casos donde sea correcto devolver varias evidencias. Medir cobertura, memoria indebida y precisión con el mismo número de mensajes. La alta cobertura aquí puede depender de que hay una sola respuesta entre 18 candidatos, mucho material de relleno compartido y solo doce temas. No hay evidencia para entrenar o sustituir FunctionGemma a partir de este ensayo.

[Mediciones originales](resultados/scores.jsonl) · [Resumen](resultados/resumen.json) · [Detalle por pregunta](resultados/detalle.csv) · [Configuración](resultados/run.json) · [Prueba inicial](https://github.com/nakato156/ramem/blob/9652e7a1ee823fd37c215bea71c7eebeb743241d/experiments/v2/reports/recuerdo-tematico/resultados/smoke.jsonl)
