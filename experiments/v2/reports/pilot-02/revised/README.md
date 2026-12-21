# RaMem V2 · Corpus corregido tras la revisión automatizada

Esta versión incorpora las correcciones de la [revisión con Claude](../revision-claude.md). Se mantuvieron 120 preguntas de desarrollo y 180 reservadas, equilibradas por categoría, con el borrador inicial y sus resultados archivados por separado.

Se cambió la longitud y el orden de los historiales por familia, se reasignaron los identificadores de evidencia y se corrigieron preguntas que presuponían hechos ausentes o no delimitaban la sesión. También se variaron las ubicaciones y se cambiaron algunos hechos repetidos entre sesiones de paráfrasis. Los casos de sesión inexistente conservan una búsqueda válida con resultado vacío.

Las 180 preguntas reservadas revisadas ya se han reutilizado en varias comparaciones, así que cualquier comparación sobre ellas se hace en casos conocidos y no sirve como prueba reservada nueva. En la categoría de ausencia o ambigüedad, el indicador de recuperación indebida excluye las 12 preguntas ambiguas de la prueba (y las 8 de desarrollo). Tampoco mide la abstención en el texto de la respuesta.

La procedencia del corpus sigue siendo sintética. La revisión automatizada permite una comparación provisional del comportamiento del evaluador. El criterio de integración del plan aprobado requiere que una persona aporte preguntas originales y valide las anotaciones.

- [Desarrollo revisado](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/pilot2_corpus_revised/development.jsonl)
- [Prueba reservada revisada](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/pilot2_corpus_revised/test.jsonl)
- [Manifiesto revisado](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/pilot2_corpus_revised/manifest.json)

## Resultados del experimento de reglas y planes anotados

Esta ejecución usó un enrutador de reglas y planes de referencia anotados. La [comparación directa con FunctionGemma](../../functiongemma-vs-v1/README.md) usa planes generados a partir de la pregunta.

La ejecución en una NVIDIA T4 de Google Colab completó 180 preguntas y tres métodos. Se verificaron las 540 mediciones contra el manifiesto y la configuración congelada. La auditoría detectó cero coincidencias bajo sus umbrales y la sesión de Colab quedó apagada.

- [Resultados por categoría, intervalos y ejemplos](resultados.md)
- [Auditoría semántica](audit.json)
- [Configuración congelada](freeze.json)
- [Mediciones por pregunta y método](scores.jsonl)

Las reglas de V2 superaron el umbral provisional en posición. La cobertura pasó de 40 % a 90 %, con una diferencia de 50 puntos porcentuales y un intervalo del 95 % de 33,3 a 63,3 puntos. La latencia mediana bajó de 76,2 a 1,6 milisegundos. Las tres omisiones de las reglas fueron preguntas que empezaban con «¿Cómo empezó la primera sesión…?». Las reglas reconocieron la sesión, pero tomaron la frase como una búsqueda temática en vez de ordenar desde el inicio.

En tiempo, la diferencia fue de 8,3 puntos porcentuales y el intervalo abarcó de −1,7 a 18,3. En autoría, los planes de referencia ganaron 26,7 puntos respecto a las reglas. Sus nueve ganancias ocurrieron en preguntas que las reglas delegaron a V1, así que la brecha observada combina la decisión de ruta y la aplicación de filtros. En consultas mixtas, los planes de referencia seleccionaron todos los mensajes indispensables como candidatos, pero 34 quedaron fuera del contexto final. La recuperación completa fue del 16,7 % con los tres métodos.

## Reproducción

El borrador revisado puede regenerarse desde el repositorio. La auditoría debe completarse antes de ejecutar la prueba reservada. El comando de congelación registra las huellas de los archivos y los valores de la configuración.

    export PYTHONPATH=src
    python experiments/v2/pilot2_revision.py corpus-revisado
    python experiments/v2/pilot2_run.py audit auditoria.json --corpus corpus-revisado
    python experiments/v2/pilot2_run.py freeze configuracion.json --corpus corpus-revisado --automated-review
    python experiments/v2/pilot2_run.py test piloto2-prueba --corpus corpus-revisado \
      --audit auditoria.json --freeze configuracion.json --automated-review
