# RaMem · Hallazgos y arquitectura propuesta para la segunda versión

Actualización del 13 de diciembre de 2026. Este documento continúa el [diseño original](ramem-v2.md). La primera versión (V1) construye contexto con búsqueda por palabras y significado. La segunda versión (V2) usa FunctionGemma para interpretar la petición. Las reglas manuales y los planes anotados sirven como controles. La investigación mide mensajes originales visibles en contexto. La comparación integral incluye respuestas del generador en diez historias con recuerdos que compiten.

## Estado de las decisiones

Mantener V1 en producción. Conservar la entrada original de FunctionGemma como control. No entrenar ni sustituir el modelo mientras quede por aislar el efecto de la recuperación y de la forma de expresar el plan. El usuario pidió detenerse después de cada informe para decidir juntos. Se completaron los diagnósticos de recuerdo temático y versiones competidoras. La prioridad acordada es reducir experimentos y evitar complejidad innecesaria.

La métrica principal promedia la fracción de evidencia visible por pregunta en posición, tiempo y autoría. El criterio inicial exige ganar cinco puntos porcentuales sobre V1 y perder como máximo dos en paráfrasis. Se requieren intervalos emparejados por familia y una nueva prueba independiente con redacciones humanas para decidir la integración. Cualquier acceso a mensajes ajenos, futuros o a la petición actual invalida la variante.

## Resultados que conviene recordar

- [Comparación inicial](../experiments/v2/reports/functiongemma-vs-v1/README.md). Sobre 150 preguntas con evidencia de las 180 reservadas, V1 obtuvo 46 % y FunctionGemma 25 %. La entrada de prueba ya se ha inspeccionado. No usarla para confirmar mejoras elegidas después. Los [planes anotados](../experiments/v2/reports/pilot-02/revised/resultados.md) permitieron el paso de los 198 mensajes indispensables y solo 122 llegaron al contexto. En mixtas faltaron 34 de 60. El ejecutor de referencia usa búsqueda híbrida y difiere del de FunctionGemma.
- [Experimento 1, integración](../experiments/v2/reports/functiongemma-diagnostico/README.md). En 120 preguntas de desarrollo, 78 llamadas válidas y 42 rechazos. En 35 rechazos hubo una segunda llamada, 24 completas y 11 truncadas. Conservar la primera válida elevaría la cobertura general del 15,5 % al 22,5 % como máximo. El respaldo de V1 ante error daría 28,5 % y memoria indebida en las doce ausencias. V1 sola obtuvo 57 %. Los filtros excluyeron 62 de los 132 mensajes indispensables. Ningún plan aceptado usó tema.
- [Experimento 2, entrada](../experiments/v2/reports/functiongemma-entrada/README.md). El original reprodujo las 120 salidas. Quitar el contexto eliminó las 35 repeticiones pero redujo la métrica principal del 21,7 % al 19,2 %. Separar contexto y pedir restricciones justificadas alcanzó 25,8 % en la principal y 23,5 % general. Las tres ganancias principales se concentraron en biblioteca. V1 alcanzó 65 % en la principal. Ninguna variante alcanzó el umbral provisional. Los resultados del primer y segundo experimentos comparten desarrollo, no son dos replicaciones independientes.
- [Capacidad del contrato](../experiments/v2/reports/functiongemma-entrada/resultados/capacidad.json). Se pudieron expresar las 100 preguntas con evidencia, traduciendo sesiones numéricas con conocimiento del historial. Las cuatro excepciones entre 120 preguntas pedían una sesión inexistente. Solo había tres sesiones. Generar directamente lenguaje de consulta estructurado (SQL) queda como hipótesis para sesiones arbitrarias, penúltimos mensajes y condiciones alternativas. La generación directa no se ha evaluado. Exigir lectura validada y límites externos si se compara.
- [Ejemplo de difusión](../experiments/v2/reports/functiongemma-entrada/resultados/tema.json). Una historia ficticia y doce combinaciones. V1 incluyó la evidencia en doce, con 12 o 13 mensajes adicionales. V2 la perdió en todas por elegir asistente y sesión anterior. En un control con autor correcto, los ocho recuerdos explícitos en español o inglés quedaron primeros pero por debajo de 0,55. La descripción indirecta quedó undécima de doce. La coincidencia literal de SQLite confundió difusión de noticias con modelos de difusión y fue sensible al idioma y a las tildes. Las 50 paráfrasis de desarrollo y prueba del piloto anterior acotan sesión, así que no miden bien el recuerdo temático abierto.

## Arquitectura que proponemos investigar

1. **Entrada.** Separar la petición actual del contexto reciente, con autor y orden reales. Proporcionar fecha local, sesiones disponibles y anclas cuando sean pertinentes. Mantener una vía de control sin contexto para consultas autosuficientes.
2. **Interpretación.** FunctionGemma elige buscar, aclarar u omitir memoria. Identifica autor, alcance, referencia temporal, orden y tema. El programa calcula fechas y límites. Diferenciar una condición explícita de una inferencia incierta. Una condición incierta puede priorizar resultados sin excluir definitivamente el resto. Probar esta distinción antes de adoptarla.
3. **Autorización y estructura.** El programa impone el historial autorizado y el instante de corte. Aplica los filtros inequívocos mediante consultas parametrizadas. Para una petición puramente posicional puede resolver directamente el orden. Para «la primera vez que hablamos de alquiler», localizar primero las menciones y después elegir la más antigua.
4. **Recuerdo temático.** Conservar la pregunta original aunque falte el campo de tema. Comparar búsqueda léxica, semántica y combinación de posiciones sobre los mismos mensajes permitidos. Medir por separado si el mensaje existe entre candidatos, su posición y si supera el criterio de selección. Evaluar erratas, idiomas, homónimos, ideas sin el término y ausencias. Para varias necesidades de información, investigar consultas por parte bajo un presupuesto compartido.
5. **Selección y entrega.** Calibrar cuándo devolver resultados, aclarar o abstenerse. No asumir que 0,55 ni que devolver siempre los cinco primeros es adecuado. Eliminar duplicados por identificador, conservar mensajes originales y añadir vecinos solo si aportan contexto. Registrar recuperación, posición, descarte, visibilidad y citas. Mantener separados el error de lectura, el resultado vacío y la ausencia real. Un respaldo de V1 debe respetar las mismas autorizaciones.

El piloto inicial exigía filtros obligatorios y una similitud de 0,55 cuando recibía tema. La [implementación opcional](../src/ramem/conversation/v2.py) ensaya una parte de esta propuesta. La sección final indica qué se midió.

## Cómo continuar

Usar Google Colab para inferencias y comparaciones, validar huellas, ejecutar primero dos casos y descargar resultados antes de cerrar la sesión propia. Usar localmente solo inspección y pruebas ligeras. No subir credenciales. Las revisiones fijadas están en [pilot.py](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/pilot.py). El tokenizador emitió una advertencia en ambos experimentos. Se preservó su configuración y no se ha aislado su efecto.

## Diagnóstico temático completado

[Historias](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/topic_stories.json) y [ejecutor](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/topic_retrieval.py). Doce familias sintéticas, cinco preguntas por familia y cuatro versiones del historial. Se mantienen juntos los idiomas, erratas, paráfrasis y controles negativos de una misma familia. Comprobar la cobertura de las 180 preguntas con evidencia y la recuperación indebida de las 60 ausencias. Los controles conocen el autor y usan la pregunta completa. V1 usa su constructor de contexto habitual.

Para calibración exploratoria, dejar fuera una familia completa por turno y maximizar en las otras once la media de cobertura y proporción de ausencias sin memoria adicional. Evaluar tanto el valor máximo de similitud como la diferencia entre los dos candidatos mejor posicionados. Marcarlo como análisis de desarrollo. La comparación no mide respuestas finales ni autoriza promover un umbral a producción.

### Qué cambió después de medir

[Informe de recuerdo temático](../experiments/v2/reports/recuerdo-tematico/README.md). En los 180 positivos, V1 recuperó 175 con 13,04 mensajes adicionales de media. El control semántico recuperó 178 con cinco mensajes, el híbrido sobre mensajes 152 y el léxico 78. El intervalo de la diferencia entre el semántico y V1 incluye cero. Ambos agregaron recuerdos en las 60 ausencias. Estos controles conocen el autor correcto. No se ha demostrado una mejora de V2.

El corte de 0,55 del piloto redujo los aciertos semánticos de 178 a 76 y la memoria indebida de 60 a una. Descartó 73 mensajes correctos que estaban primeros. Al dejar cada tema fuera de su calibración, diez particiones eligieron 0,50 y las de fotografía y senderismo 0,52. Se consiguieron 105 aciertos de 180 (58,3 %) y siete ausencias con memoria. La diferencia entre las dos primeras puntuaciones obtuvo 106 aciertos y 12 ausencias con memoria. Es exploratorio. No sustituir el umbral sin confirmar los costes y generalización.

**Revisión de la arquitectura.** Para temas abiertos, priorizar la recuperación semántica de candidatos antes del corte. La fusión híbrida ensayada desplazó 27 aciertos semánticos y añadió uno. Probar el aporte léxico por separado en nombres, cifras y códigos. Tratar la decisión de si hay respaldo suficiente como una etapa medible. Una idea indirecta y una pregunta con erratas pueden requerir mejorar el orden además del corte.

## Recuerdos competidores y plan reducido

El [ensayo conjunto de versiones y ausencias](../experiments/v2/reports/recuerdos-competidores/README.md) probó 50 preguntas agrupadas en diez historias nuevas. V1 y la búsqueda semántica sin corte recuperaron los 30 mensajes correctos. Ambas incluyeron las dos versiones en las 20 consultas sobre cambios y devolvieron memoria en las 20 ausencias. El orden semántico priorizó la versión equivocada diez veces. Con 0,55 hubo 25 aciertos, diez recuperaciones indebidas y dos consultas históricas donde quedó solo la corrección. Con 0,45 se conservaron los 30 aciertos pero en el conjunto anterior se perdían 35 frente a V1. El umbral no distingue la vigencia ni acredita que el texto conteste la pregunta.

**Decisión técnica.** Preservar el orden, el autor y el texto original de los candidatos. Si se pregunta por el valor vigente o inicial, seleccionar según la secuencia dentro del asunto pertinente. La presencia de una sugerencia del asistente no prueba una decisión del usuario. Antes de añadir una etapa de verificación, averiguar si el generador actual resuelve ambos casos con los mensajes que ya recibe.

## Cierre de la comparación integral

Se implementó una [ruta opcional](ramem-v2.md) y se repitieron ambas versiones en 590 casos de cuatro conjuntos, más 100 respuestas sobre las 50 preguntas de versiones competidoras. Los [resultados completos](../experiments/v2/reports/arquitectura-v2/README.md) y sus archivos se descargaron y verificaron antes de cerrar Google Colab.

En la prueba original, la cobertura pasó de 46,0 % a 61,7 %. La métrica principal ganó 13,3 puntos y paráfrasis perdió 3,3, por encima de la tolerancia de dos. La selección posicional directa nunca se activó en las 30 preguntas de posición. En las 240 consultas temáticas FunctionGemma eligió siempre al asistente. La búsqueda conservó la pregunta y trató los filtros como preferencias, lo que permitió recuperar 176 de 180 recuerdos del usuario. Los cuatro fallos tenían erratas.

Con evidencia correcta disponible en las 30 preguntas positivas, V2 acertó 22 valores frente a 16 de V1, pero solo nueve con cita correcta frente a doce. Ninguna se abstuvo en las 20 ausencias. Mantener V1 como opción predeterminada. Se cierra la ronda sin entrenamiento ni cambio de modelo. La siguiente sección documenta el contraste final.

## Decisión final sobre el planificador

El [experimento de cierre](../experiments/v2/reports/cierre-v2/README.md) reprodujo 590 pares y generó 150 respuestas. El control sin planificador alcanzó 64,0 % de cobertura global frente a 61,7 % con FunctionGemma y 46,0 % con V1. El aporte del plan en la métrica principal fue de −3,3 puntos, con intervalo del 95 % entre −8,9 y +1,1. No alcanza la ventaja mínima de cinco puntos. Conservar V2 como variante experimental y usar la búsqueda semántica por mensaje sin preferencias como referencia de ingeniería.

El control sin planificador acertó con cita en 8 de 30 respuestas, V2 en 9 y V1 en 12. Al aislar el único mensaje correcto se llegó a 24 de 30. Al retirar la memoria adicional en las 20 ausencias, el generador solo se abstuvo cinco veces y emitió citas inexistentes en 15. Esto limita la adopción incluso con una búsqueda ideal. La prioridad es seleccionar evidencia suficiente, vincular la cita al mensaje y permitir abstención explícita cuando falte respaldo. No se justifica un cambio de modelo ni entrenamiento con estos resultados. Mantener V1 por defecto hasta demostrar mejoras en respuestas y recuperación sobre preguntas humanas nuevas. Investigación cerrada y sesión de Colab liberada.

## Selección y atribución de evidencia

El [diagnóstico del generador](../experiments/v2/reports/evidencia/README.md) repitió 50 preguntas y produjo 220 respuestas. Un formato extractivo con atribución literal por programa elevó los aciertos con fuente de 8 a 23 de 30 frente al control sin planificador. Solo se abstuvo 4 de 20 veces. De las 16 respuestas sin respaldo que pasaron la comprobación, siete citaban al asistente y nueve al usuario. Una cita auténtica no garantiza que el mensaje responda la pregunta.

La preparación de entrenamiento ligada a los pesos descarta ejemplos sin respuesta y usa una sola fuente. El modelo no se limita a copiar el número de la primera etiqueta. La rotación de identificadores cambió las citas. La prioridad es una decisión explícita sobre suficiencia de la evidencia antes de redactar, con posibilidad de rechazar todos los candidatos. Mantener el prototipo fuera de producción. No se ha validado con historias humanas independientes ni se ha hecho entrenamiento adicional.

## Datos y portabilidad

La [auditoría de SQuAD-es](../experiments/v2/reports/datos-modelos/README.md) encontró que 4.341 de 4.357 preguntas de validación compartían contexto con el conjunto completo de entrenamiento. El reparto propuesto por documento y con exclusiones elimina los cruces exactos medidos. Es una propuesta reproducida sobre el origen local. El entrenamiento existente conserva su configuración. Se añadieron 48 preguntas sintéticas de evaluación y un contrato experimental con citas, abstención y aclaración. La [tarea de modelos pequeños](../experiments/v2/reports/datos-modelos/modelos.md) incluye dos candidatos para la tarjeta de cuatro gigabytes. La memoria real y la calidad comparativa todavía están pendientes.
