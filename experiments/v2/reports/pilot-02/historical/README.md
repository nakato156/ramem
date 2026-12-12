# RaMem V2 · Recuperación de evidencia

Integración con el desarrollo del primer piloto.

La latencia excluye la construcción de los índices. La cobertura cuenta evidencia visible en la ventana reciente o en los bloques de memoria. La recuperación indebida mide si se añadió algún bloque de memoria a una pregunta sin evidencia.

| Categoría | Método | Evidencia indispensable | Preguntas completas | Recuperación indebida | Mediana (ms) | Percentil 95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| autor | V1 | 95.0% (19/20) | 95.0% (19/20) | — | 82.9 | 102.8 |
| autor | V2 reglas | 95.0% (19/20) | 95.0% (19/20) | — | 83.2 | 102.9 |
| autor | V2 referencia | 100.0% (20/20) | 100.0% (20/20) | — | 85.6 | 110.9 |
| mixta | V1 | 100.0% (20/20) | 100.0% (20/20) | — | 83.6 | 101.2 |
| mixta | V2 reglas | 100.0% (20/20) | 100.0% (20/20) | — | 85.9 | 97.8 |
| mixta | V2 referencia | 100.0% (20/20) | 100.0% (20/20) | — | 79.0 | 88.6 |
| tiempo | V1 | 85.0% (17/20) | 85.0% (17/20) | — | 86.2 | 110.0 |
| tiempo | V2 reglas | 75.0% (15/20) | 75.0% (15/20) | — | 82.1 | 100.5 |
| tiempo | V2 referencia | 100.0% (20/20) | 100.0% (20/20) | — | 1.8 | 2.5 |
| ausencia | V1 | — | — | 100.0% (10/10) | 91.3 | 116.5 |
| ausencia | V2 reglas | — | — | 100.0% (10/10) | 91.3 | 116.5 |
| ausencia | V2 referencia | — | — | 100.0% (10/10) | 42.3 | 122.1 |
| paráfrasis | V1 | 100.0% (20/20) | 100.0% (20/20) | — | 85.2 | 147.5 |
| paráfrasis | V2 reglas | 100.0% (20/20) | 100.0% (20/20) | — | 85.3 | 147.6 |
| paráfrasis | V2 referencia | 100.0% (20/20) | 100.0% (20/20) | — | 88.1 | 128.3 |
| posición | V1 | 80.0% (16/20) | 80.0% (16/20) | — | 83.1 | 117.4 |
| posición | V2 reglas | 85.0% (17/20) | 85.0% (17/20) | — | 82.9 | 118.2 |
| posición | V2 referencia | 100.0% (20/20) | 100.0% (20/20) | — | 1.8 | 2.6 |

## Diferencias emparejadas

Intervalos del 95 % con 10.000 remuestreos por familia. Las diferencias se expresan en puntos porcentuales.

| Categoría | Comparación | Métrica | Diferencia | Intervalo del 95 % | Familias |
|---|---|---|---:|---:|---:|
| autor | reglas vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 20 |
| autor | reglas vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 20 |
| autor | referencia vs V1 | Evidencia indispensable | +5.0 | [+0.0, +15.0] | 20 |
| autor | referencia vs V1 | Evidencia completa | +5.0 | [+0.0, +15.0] | 20 |
| autor | referencia vs reglas | Evidencia indispensable | +5.0 | [+0.0, +15.0] | 20 |
| autor | referencia vs reglas | Evidencia completa | +5.0 | [+0.0, +15.0] | 20 |
| mixta | reglas vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 20 |
| mixta | reglas vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 20 |
| mixta | referencia vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 20 |
| mixta | referencia vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 20 |
| mixta | referencia vs reglas | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 20 |
| mixta | referencia vs reglas | Evidencia completa | +0.0 | [+0.0, +0.0] | 20 |
| tiempo | reglas vs V1 | Evidencia indispensable | -10.0 | [-35.0, +15.0] | 20 |
| tiempo | reglas vs V1 | Evidencia completa | -10.0 | [-35.0, +15.0] | 20 |
| tiempo | referencia vs V1 | Evidencia indispensable | +15.0 | [+0.0, +30.0] | 20 |
| tiempo | referencia vs V1 | Evidencia completa | +15.0 | [+0.0, +30.0] | 20 |
| tiempo | referencia vs reglas | Evidencia indispensable | +25.0 | [+10.0, +45.0] | 20 |
| tiempo | referencia vs reglas | Evidencia completa | +25.0 | [+10.0, +45.0] | 20 |
| ausencia | reglas vs V1 | Recuperación indebida | +0.0 | [+0.0, +0.0] | 10 |
| ausencia | referencia vs V1 | Recuperación indebida | +0.0 | [+0.0, +0.0] | 10 |
| ausencia | referencia vs reglas | Recuperación indebida | +0.0 | [+0.0, +0.0] | 10 |
| paráfrasis | reglas vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 20 |
| paráfrasis | reglas vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 20 |
| paráfrasis | referencia vs V1 | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 20 |
| paráfrasis | referencia vs V1 | Evidencia completa | +0.0 | [+0.0, +0.0] | 20 |
| paráfrasis | referencia vs reglas | Evidencia indispensable | +0.0 | [+0.0, +0.0] | 20 |
| paráfrasis | referencia vs reglas | Evidencia completa | +0.0 | [+0.0, +0.0] | 20 |
| posición | reglas vs V1 | Evidencia indispensable | +5.0 | [-10.0, +20.0] | 20 |
| posición | reglas vs V1 | Evidencia completa | +5.0 | [-10.0, +20.0] | 20 |
| posición | referencia vs V1 | Evidencia indispensable | +20.0 | [+5.0, +40.0] | 20 |
| posición | referencia vs V1 | Evidencia completa | +20.0 | [+5.0, +40.0] | 20 |
| posición | referencia vs reglas | Evidencia indispensable | +15.0 | [+0.0, +30.0] | 20 |
| posición | referencia vs reglas | Evidencia completa | +15.0 | [+0.0, +30.0] | 20 |

## Decisión por categoría

La recomendación por categoría queda pendiente de la prueba reservada.

## Ejemplos de diferencias

- viaje-306352552364 · autor · Una cosa. Sobre Moquegua, ¿qué te dije? V2 referencia (100%) frente a V1 (0%).
- viaje-306352552364 · autor · Una cosa. Sobre Moquegua, ¿qué te dije? V2 referencia (100%) frente a V2 reglas (0%).
- viaje-85569774204 · tiempo · anteayer ¿con qué cerraste nuestra charla? V1 (100%) frente a V2 reglas (0%).
- viaje-958850617535 · tiempo · Una cosa. ayer ¿cómo empecé a hablarte? V2 reglas (100%) frente a V1 (0%).
- viaje-958850617535 · tiempo · Una cosa. ayer ¿cómo empecé a hablarte? V2 referencia (100%) frente a V1 (0%).
- viaje-85569774204 · tiempo · anteayer ¿con qué cerraste nuestra charla? V2 referencia (100%) frente a V2 reglas (0%).
- viaje-841629821539 · posición · Una cosa. ¿Con qué respuesta cerraste la sesión anterior? V1 (100%) frente a V2 reglas (0%).
- viaje-505645347792 · posición · A ver, ¿Cómo abrí la sesión anterior? V2 reglas (100%) frente a V1 (0%).
- viaje-505645347792 · posición · A ver, ¿Cómo abrí la sesión anterior? V2 referencia (100%) frente a V1 (0%).
- viaje-135447068293 · posición · A ver, ¿Con qué respuesta cerraste nuestra primera conversación? V2 referencia (100%) frente a V2 reglas (0%).
