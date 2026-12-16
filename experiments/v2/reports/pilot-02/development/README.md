# RaMem V2 · Recuperación de evidencia

Desarrollo del segundo piloto.

La latencia excluye la construcción de los índices. La cobertura cuenta evidencia visible en la ventana reciente o en los bloques de memoria. La recuperación indebida mide si se añadió algún bloque de memoria a una pregunta sin evidencia. Solo cuenta las preguntas sin respuesta. Las 8 preguntas ambiguas de desarrollo quedan fuera de este indicador (12 de las 20 de la categoría están incluidas). El indicador no mide si el sistema se abstiene en el texto de la respuesta. En las ocho ambigüedades, el plan de referencia tomó la ruta de aclaración las ocho veces. V1 y las reglas añadieron memoria en las ocho.

| Categoría | Método | Evidencia indispensable | Preguntas completas | Recuperación indebida | Mediana (ms) | Percentil 95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| posición | V1 | 100.0% (20/20) | 100.0% (20/20) | — | 84.4 | 128.5 |
| posición | V2 reglas | 100.0% (20/20) | 100.0% (20/20) | — | 1.8 | 89.0 |
| posición | V2 referencia | 100.0% (20/20) | 100.0% (20/20) | — | 1.6 | 2.3 |
| tiempo | V1 | 80.0% (16/20) | 80.0% (16/20) | — | 84.8 | 110.4 |
| tiempo | V2 reglas | 65.0% (13/20) | 55.0% (11/20) | — | 85.5 | 111.2 |
| tiempo | V2 referencia | 85.0% (17/20) | 75.0% (15/20) | — | 80.4 | 118.7 |
| autor | V1 | 95.0% (19/20) | 95.0% (19/20) | — | 84.1 | 137.0 |
| autor | V2 reglas | 95.0% (19/20) | 95.0% (19/20) | — | 85.2 | 137.0 |
| autor | V2 referencia | 100.0% (20/20) | 100.0% (20/20) | — | 87.1 | 148.2 |
| paráfrasis | V1 | 65.0% (13/20) | 65.0% (13/20) | — | 83.4 | 118.7 |
| paráfrasis | V2 reglas | 65.0% (13/20) | 65.0% (13/20) | — | 83.4 | 118.8 |
| paráfrasis | V2 referencia | 80.0% (16/20) | 80.0% (16/20) | — | 84.4 | 118.8 |
| mixta | V1 | 70.0% (14/20) | 70.0% (14/20) | — | 86.2 | 126.6 |
| mixta | V2 reglas | 90.0% (18/20) | 80.0% (16/20) | — | 86.4 | 129.9 |
| mixta | V2 referencia | 90.0% (18/20) | 80.0% (16/20) | — | 86.3 | 142.4 |
| ausencia o ambigüedad | V1 | — | — | 100.0% (12/12) | 87.1 | 125.8 |
| ausencia o ambigüedad | V2 reglas | — | — | 66.7% (8/12) | 83.8 | 105.7 |
| ausencia o ambigüedad | V2 referencia | — | — | 0.0% (0/12) | 0.9 | 1.4 |

## Diferencias emparejadas

Intervalos del 95 % con 10.000 remuestreos por familia. Las diferencias se expresan en puntos porcentuales.

| Categoría | Comparación | Métrica | Diferencia | Intervalo del 95 % | Familias |
|---|---|---|---:|---:|---:|
| posición | reglas vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 4 |
| posición | reglas vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 4 |
| posición | referencia vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 4 |
| posición | referencia vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 4 |
| posición | referencia vs reglas | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 4 |
| posición | referencia vs reglas | Evidencia completa | +0.0 | [+0.0, +0.0] | 4 |
| tiempo | reglas vs V1 | Evidencia indispensable | -15.0 | [-25.0, -10.0] | 4 |
| tiempo | reglas vs V1 | Evidencia completa | -25.0 | [-35.0, -20.0] | 4 |
| tiempo | referencia vs V1 | Evidencia indispensable | +5.0 | [-5.0, +10.0] | 4 |
| tiempo | referencia vs V1 | Evidencia completa | -5.0 | [-15.0, +0.0] | 4 |
| tiempo | referencia vs reglas | Evidencia indispensable | +20.0 | [+20.0, +20.0] | 4 |
| tiempo | referencia vs reglas | Evidencia completa | +20.0 | [+20.0, +20.0] | 4 |
| autor | reglas vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 4 |
| autor | reglas vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 4 |
| autor | referencia vs V1 | Evidencia indispensable | +5.0 | [+0.0, +15.0] | 4 |
| autor | referencia vs V1 | Evidencia completa | +5.0 | [+0.0, +15.0] | 4 |
| autor | referencia vs reglas | Evidencia indispensable | +5.0 | [+0.0, +15.0] | 4 |
| autor | referencia vs reglas | Evidencia completa | +5.0 | [+0.0, +15.0] | 4 |
| paráfrasis | reglas vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 4 |
| paráfrasis | reglas vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 4 |
| paráfrasis | referencia vs V1 | Evidencia indispensable | +15.0 | [+0.0, +45.0] | 4 |
| paráfrasis | referencia vs V1 | Evidencia completa | +15.0 | [+0.0, +45.0] | 4 |
| paráfrasis | referencia vs reglas | Evidencia indispensable | +15.0 | [+0.0, +45.0] | 4 |
| paráfrasis | referencia vs reglas | Evidencia completa | +15.0 | [+0.0, +45.0] | 4 |
| mixta | reglas vs V1 | Evidencia indispensable | +20.0 | [+12.5, +27.5] | 4 |
| mixta | reglas vs V1 | Evidencia completa | +10.0 | [+0.0, +20.0] | 4 |
| mixta | referencia vs V1 | Evidencia indispensable | +20.0 | [+12.5, +27.5] | 4 |
| mixta | referencia vs V1 | Evidencia completa | +10.0 | [+0.0, +20.0] | 4 |
| mixta | referencia vs reglas | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 4 |
| mixta | referencia vs reglas | Evidencia completa | +0.0 | [+0.0, +0.0] | 4 |
| ausencia o ambigüedad | reglas vs V1 | Recuperación indebida | -33.3 | [-33.3, -33.3] | 4 |
| ausencia o ambigüedad | referencia vs V1 | Recuperación indebida | -100.0 | [-100.0, -100.0] | 4 |
| ausencia o ambigüedad | referencia vs reglas | Recuperación indebida | -66.7 | [-66.7, -66.7] | 4 |

## Decisión por categoría

La recomendación por categoría queda pendiente de la prueba reservada.

## Ejemplos de diferencias

- piloto2-1-0-0 · tiempo · ¿Qué se dijo de arcilla ayer? V1 (100%) frente a V2 reglas (50%).
- piloto2-1-1-1 · tiempo · ¿Qué nota dejó el usuario sobre estantería anteayer? V2 reglas (100%) frente a V1 (0%).
- piloto2-1-0-0 · tiempo · ¿Qué se dijo de arcilla ayer? V1 (100%) frente a V2 referencia (50%).
- piloto2-1-0-4 · tiempo · ¿Qué se anotó sobre la foto de esmalte el día previo al de hoy? V2 referencia (100%) frente a V1 (0%).
- piloto2-1-0-4 · tiempo · ¿Qué se anotó sobre la foto de esmalte el día previo al de hoy? V2 referencia (100%) frente a V2 reglas (0%).
- piloto2-2-1-3 · autor · ¿Qué tarea de inventario propusiste para estantería antes del acta del 21/09? V2 referencia (100%) frente a V1 (0%).
- piloto2-2-1-3 · autor · ¿Qué tarea de inventario propusiste para estantería antes del acta del 21/09? V2 referencia (100%) frente a V2 reglas (0%).
- piloto2-3-2-2 · paráfrasis · ¿Cómo quedó autenticado el cierre del acta más antigua? V1 (100%) frente a V2 referencia (0%).
- piloto2-3-1-0 · paráfrasis · ¿Debajo de qué objeto quedó la lista en el acta entre las otras dos? V2 referencia (100%) frente a V1 (0%).
- piloto2-3-2-2 · paráfrasis · ¿Cómo quedó autenticado el cierre del acta más antigua? V2 reglas (100%) frente a V2 referencia (0%).
- piloto2-3-1-0 · paráfrasis · ¿Debajo de qué objeto quedó la lista en el acta entre las otras dos? V2 referencia (100%) frente a V2 reglas (0%).
- piloto2-4-0-1 · mixta · ¿Qué se anotó ayer sobre cono pirométrico cerca de la puerta y qué queda por contar? V1 (100%) frente a V2 reglas (50%).
- piloto2-4-0-2 · mixta · En la sesión anterior, ¿con qué se coteja la ficha de esmalte y dónde quedó la lista? V2 reglas (100%) frente a V1 (0%).
- piloto2-4-0-1 · mixta · ¿Qué se anotó ayer sobre cono pirométrico cerca de la puerta y qué queda por contar? V1 (100%) frente a V2 referencia (50%).
- piloto2-4-0-2 · mixta · En la sesión anterior, ¿con qué se coteja la ficha de esmalte y dónde quedó la lista? V2 referencia (100%) frente a V1 (0%).
- piloto2-5-0-4 · ausencia o ambigüedad · ¿Qué mensajes hay sobre esmalte en la sesión 9? V2 reglas (0%) frente a V1 (100%).
- piloto2-5-0-0 · ausencia o ambigüedad · ¿Qué precio se pactó ayer para horno? V2 referencia (0%) frente a V1 (100%).
- piloto2-5-0-0 · ausencia o ambigüedad · ¿Qué precio se pactó ayer para horno? V2 referencia (0%) frente a V2 reglas (100%).
