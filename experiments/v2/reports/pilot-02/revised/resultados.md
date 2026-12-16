# RaMem V2 · Recuperación de evidencia

Prueba reservada del segundo piloto.

**Resultado provisional con preguntas generadas y anotaciones revisadas automáticamente.**

La latencia excluye la construcción de los índices. La cobertura cuenta evidencia visible en la ventana reciente o en los bloques de memoria. La recuperación indebida mide si se añadió algún bloque de memoria a una pregunta sin evidencia. Solo cuenta las preguntas sin respuesta. Las 12 preguntas ambiguas de la prueba reservada quedan fuera de este indicador (18 de las 30 de la categoría están incluidas). El indicador no mide si el sistema se abstiene en el texto de la respuesta.

Las 180 preguntas reservadas revisadas ya se reutilizaron en varias comparaciones. Los resultados describen casos conocidos, no una prueba nueva. En las 12 ambigüedades, el plan de referencia tomó la ruta de aclaración las 12 veces. V1 y las reglas no tomaron esa ruta y añadieron memoria en las 12.

| Categoría | Método | Evidencia indispensable | Preguntas completas | Recuperación indebida | Mediana (ms) | Percentil 95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| posición | V1 | 40.0% (12/30) | 40.0% (12/30) | — | 76.2 | 119.6 |
| posición | V2 reglas | 90.0% (27/30) | 90.0% (27/30) | — | 1.6 | 87.6 |
| posición | V2 referencia | 100.0% (30/30) | 100.0% (30/30) | — | 1.5 | 1.9 |
| tiempo | V1 | 38.3% (11.5/30) | 33.3% (10/30) | — | 77.3 | 123.9 |
| tiempo | V2 reglas | 46.7% (14/30) | 40.0% (12/30) | — | 76.0 | 106.4 |
| tiempo | V2 referencia | 46.7% (14/30) | 40.0% (12/30) | — | 72.2 | 106.9 |
| autor | V1 | 53.3% (16/30) | 43.3% (13/30) | — | 78.2 | 110.8 |
| autor | V2 reglas | 58.3% (17.5/30) | 53.3% (16/30) | — | 77.8 | 112.9 |
| autor | V2 referencia | 85.0% (25.5/30) | 80.0% (24/30) | — | 73.4 | 111.6 |
| paráfrasis | V1 | 60.0% (18/30) | 60.0% (18/30) | — | 79.7 | 111.8 |
| paráfrasis | V2 reglas | 60.0% (18/30) | 60.0% (18/30) | — | 79.7 | 111.9 |
| paráfrasis | V2 referencia | 50.0% (15/30) | 50.0% (15/30) | — | 77.1 | 111.1 |
| mixta | V1 | 38.3% (11.5/30) | 16.7% (5/30) | — | 77.6 | 118.6 |
| mixta | V2 reglas | 43.3% (13/30) | 16.7% (5/30) | — | 74.7 | 105.6 |
| mixta | V2 referencia | 43.3% (13/30) | 16.7% (5/30) | — | 72.7 | 110.8 |
| ausencia o ambigüedad | V1 | — | — | 100.0% (18/18) | 77.4 | 109.2 |
| ausencia o ambigüedad | V2 reglas | — | — | 66.7% (12/18) | 75.8 | 104.1 |
| ausencia o ambigüedad | V2 referencia | — | — | 0.0% (0/18) | 0.8 | 1.1 |

## Diferencias emparejadas

Intervalos del 95 % con 10.000 remuestreos por familia. Las diferencias se expresan en puntos porcentuales.

| Categoría | Comparación | Métrica | Diferencia | Intervalo del 95 % | Familias |
|---|---|---|---:|---:|---:|
| posición | reglas vs V1 | Evidencia indispensable | +50.0 | [+33.3, +63.3] | 6 |
| posición | reglas vs V1 | Evidencia completa | +50.0 | [+33.3, +66.7] | 6 |
| posición | referencia vs V1 | Evidencia indispensable | +60.0 | [+43.3, +73.3] | 6 |
| posición | referencia vs V1 | Evidencia completa | +60.0 | [+43.3, +73.3] | 6 |
| posición | referencia vs reglas | Evidencia indispensable | +10.0 | [+3.3, +16.7] | 6 |
| posición | referencia vs reglas | Evidencia completa | +10.0 | [+3.3, +16.7] | 6 |
| tiempo | reglas vs V1 | Evidencia indispensable | +8.3 | [-1.7, +18.3] | 6 |
| tiempo | reglas vs V1 | Evidencia completa | +6.7 | [-6.7, +16.7] | 6 |
| tiempo | referencia vs V1 | Evidencia indispensable | +8.3 | [+0.0, +16.7] | 6 |
| tiempo | referencia vs V1 | Evidencia completa | +6.7 | [+0.0, +13.3] | 6 |
| tiempo | referencia vs reglas | Evidencia indispensable | +0.0 | [-10.0, +10.0] | 6 |
| tiempo | referencia vs reglas | Evidencia completa | +0.0 | [-10.0, +10.0] | 6 |
| autor | reglas vs V1 | Evidencia indispensable | +5.0 | [-3.3, +13.3] | 6 |
| autor | reglas vs V1 | Evidencia completa | +10.0 | [-6.7, +26.7] | 6 |
| autor | referencia vs V1 | Evidencia indispensable | +31.7 | [+11.7, +50.0] | 6 |
| autor | referencia vs V1 | Evidencia completa | +36.7 | [+10.0, +60.0] | 6 |
| autor | referencia vs reglas | Evidencia indispensable | +26.7 | [+10.0, +43.3] | 6 |
| autor | referencia vs reglas | Evidencia completa | +26.7 | [+10.0, +43.3] | 6 |
| paráfrasis | reglas vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 6 |
| paráfrasis | reglas vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 6 |
| paráfrasis | referencia vs V1 | Evidencia indispensable | -10.0 | [-33.3, +6.7] | 6 |
| paráfrasis | referencia vs V1 | Evidencia completa | -10.0 | [-33.3, +6.7] | 6 |
| paráfrasis | referencia vs reglas | Evidencia indispensable | -10.0 | [-33.3, +6.7] | 6 |
| paráfrasis | referencia vs reglas | Evidencia completa | -10.0 | [-33.3, +6.7] | 6 |
| mixta | reglas vs V1 | Evidencia indispensable | +5.0 | [-10.0, +21.7] | 6 |
| mixta | reglas vs V1 | Evidencia completa | +0.0 | [-13.3, +13.3] | 6 |
| mixta | referencia vs V1 | Evidencia indispensable | +5.0 | [-10.0, +21.7] | 6 |
| mixta | referencia vs V1 | Evidencia completa | +0.0 | [-13.3, +13.3] | 6 |
| mixta | referencia vs reglas | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 6 |
| mixta | referencia vs reglas | Evidencia completa | +0.0 | [+0.0, +0.0] | 6 |
| ausencia o ambigüedad | reglas vs V1 | Recuperación indebida | -33.3 | [-33.3, -33.3] | 6 |
| ausencia o ambigüedad | referencia vs V1 | Recuperación indebida | -100.0 | [-100.0, -100.0] | 6 |
| ausencia o ambigüedad | referencia vs reglas | Recuperación indebida | -66.7 | [-66.7, -66.7] | 6 |

## Decisión por categoría

| Categoría | Decisión provisional |
|---|---|
| posición | Proponer las reglas V2 |
| tiempo | Inconcluso |
| autor | Inconcluso |
| paráfrasis | Inconcluso |
| mixta | Inconcluso |
| ausencia o ambigüedad | Inconcluso |

En posición, revisar las decisiones de ruta y ordenamiento para explicar la ventaja de los planes de referencia.

En tiempo, los planes de referencia dejaron 0 mensajes indispensables fuera de la selección de SQLite y 20 candidatos fuera del contexto final. La ruta delegada a V1 omitió 0.

En autor, revisar las decisiones de ruta y ordenamiento para explicar la ventaja de los planes de referencia.

En autor, los planes de referencia dejaron 0 mensajes indispensables fuera de la selección de SQLite y 7 candidatos fuera del contexto final. La ruta delegada a V1 omitió 0.

En paráfrasis, los planes de referencia dejaron 0 mensajes indispensables fuera de la selección de SQLite y 15 candidatos fuera del contexto final. La ruta delegada a V1 omitió 0.

En mixta, los planes de referencia dejaron 0 mensajes indispensables fuera de la selección de SQLite y 34 candidatos fuera del contexto final. La ruta delegada a V1 omitió 0.

## Ejemplos de diferencias

- piloto2-0-4-0 · posición · Pásame el primer mensaje del historial de teatro escolar, en la sesión 1. V2 reglas (100%) frente a V1 (0%).
- piloto2-0-4-0 · posición · Pásame el primer mensaje del historial de teatro escolar, en la sesión 1. V2 referencia (100%) frente a V1 (0%).
- piloto2-0-5-4 · posición · ¿Cómo empezó la primera sesión de trabajo de panadería cooperativa? V2 referencia (100%) frente a V2 reglas (0%).
- piloto2-1-5-1 · tiempo · Sobre bandeja, busca lo que escribió el usuario anteayer. V1 (100%) frente a V2 reglas (0%).
- piloto2-1-4-1 · tiempo · Sobre apuntador, busca lo que escribió el usuario anteayer. V2 reglas (100%) frente a V1 (0%).
- piloto2-1-6-4 · tiempo · Quiero recuperar la anotación sobre la imagen de bote del día anterior. V1 (100%) frente a V2 referencia (0%).
- piloto2-1-4-1 · tiempo · Sobre apuntador, busca lo que escribió el usuario anteayer. V2 referencia (100%) frente a V1 (0%).
- piloto2-1-6-4 · tiempo · Quiero recuperar la anotación sobre la imagen de bote del día anterior. V2 reglas (100%) frente a V2 referencia (0%).
- piloto2-1-5-1 · tiempo · Sobre bandeja, busca lo que escribió el usuario anteayer. V2 referencia (100%) frente a V2 reglas (0%).
- piloto2-2-5-4 · autor · Para amasadora, identifica las dos ubicaciones y quién dijo cada una en la sesión 2. V1 (100%) frente a V2 reglas (50%).
- piloto2-2-4-2 · autor · En la sesión 1, compara mi indicación y la tuya acerca de dónde poner telón. V2 reglas (100%) frente a V1 (50%).
- piloto2-2-4-3 · autor · En el acta más antigua, ¿qué recuento relacionado con apuntador propusiste? V1 (100%) frente a V2 referencia (0%).
- piloto2-2-4-1 · autor · ¿Qué lugar recomendaste tú para telón en el acta intermedia? V2 referencia (100%) frente a V1 (0%).
- piloto2-2-4-3 · autor · En el acta más antigua, ¿qué recuento relacionado con apuntador propusiste? V2 reglas (100%) frente a V2 referencia (0%).
- piloto2-2-4-1 · autor · ¿Qué lugar recomendaste tú para telón en el acta intermedia? V2 referencia (100%) frente a V2 reglas (0%).
- piloto2-3-4-4 · paráfrasis · ¿Con qué medio quedó constancia del estado del equipo en el segundo parte de teatro escolar? V1 (100%) frente a V2 referencia (0%).
- piloto2-3-4-1 · paráfrasis · ¿Qué objeto de papel apareció junto a la entrada en el parte más antiguo de teatro escolar? V2 referencia (100%) frente a V1 (0%).
- piloto2-3-4-4 · paráfrasis · ¿Con qué medio quedó constancia del estado del equipo en el segundo parte de teatro escolar? V2 reglas (100%) frente a V2 referencia (0%).
- piloto2-3-4-1 · paráfrasis · ¿Qué objeto de papel apareció junto a la entrada en el parte más antiguo de teatro escolar? V2 referencia (100%) frente a V2 reglas (0%).
- piloto2-4-4-2 · mixta · Para vestuario, busca en la sesión anterior el objeto del cotejo y el sitio de la lista. V1 (100%) frente a V2 reglas (50%).
- piloto2-4-4-0 · mixta · Compara los dos lugares que se mencionaron para guardar telón en la sesión 1. V2 reglas (100%) frente a V1 (50%).
- piloto2-4-4-2 · mixta · Para vestuario, busca en la sesión anterior el objeto del cotejo y el sitio de la lista. V1 (100%) frente a V2 referencia (50%).
- piloto2-4-4-0 · mixta · Compara los dos lugares que se mencionaron para guardar telón en la sesión 1. V2 referencia (100%) frente a V1 (50%).
- piloto2-5-4-4 · ausencia o ambigüedad · Busca referencias a vestuario dentro de la sesión 9. V2 reglas (0%) frente a V1 (100%).
- piloto2-5-4-0 · ausencia o ambigüedad · ¿Cuánto costaba telón según los mensajes de ayer? V2 referencia (0%) frente a V1 (100%).
- piloto2-5-4-0 · ausencia o ambigüedad · ¿Cuánto costaba telón según los mensajes de ayer? V2 referencia (0%) frente a V2 reglas (100%).
