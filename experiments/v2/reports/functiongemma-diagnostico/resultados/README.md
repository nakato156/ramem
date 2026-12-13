# V1 frente a FunctionGemma con planes

Comprobación de integración.

V1 usa el constructor de contexto de producción. V2 genera una llamada nativa con FunctionGemma en 32 bits, valida el plan y ejecuta SQLite y la búsqueda semántica del primer piloto. Una llamada inválida se registra con recuperación vacía.

La cobertura incluye la ventana reciente. Los tiempos excluyen la construcción de índices y la carga de modelos. V1 mide cada consulta. En V2, el tiempo de generación y lectura del plan se reparte entre hasta ocho preguntas del lote y se suma a la ejecución individual. El tiempo de V2 por pregunta se interpreta como coste amortizado.

| Categoría | Método | Cobertura | Preguntas completas | Recuperación indebida | Mediana (ms) | P95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| Total | V1 | 57.0% | 49.0% | 100.0% | 79.6 | 101.0 |
| Total | V2 FunctionGemma | 15.5% | 13.0% | 25.0% | 758.8 | 768.7 |
| posición | V1 | 80.0% | 80.0% | — | 80.8 | 125.6 |
| posición | V2 FunctionGemma | 20.0% | 20.0% | — | 427.0 | 681.5 |
| tiempo | V1 | 42.5% | 40.0% | — | 79.8 | 93.4 |
| tiempo | V2 FunctionGemma | 40.0% | 35.0% | — | 476.6 | 759.1 |
| autor | V1 | 72.5% | 60.0% | — | 77.6 | 89.5 |
| autor | V2 FunctionGemma | 5.0% | 5.0% | — | 736.5 | 763.6 |
| paráfrasis | V1 | 50.0% | 50.0% | — | 78.6 | 82.2 |
| paráfrasis | V2 FunctionGemma | 5.0% | 5.0% | — | 766.6 | 771.2 |
| mixta | V1 | 40.0% | 15.0% | — | 80.2 | 83.7 |
| mixta | V2 FunctionGemma | 7.5% | 0.0% | — | 765.2 | 766.7 |
| ausencia o ambigüedad | V1 | — | — | 100.0% | 81.5 | 94.5 |
| ausencia o ambigüedad | V2 FunctionGemma | — | — | 25.0% | 763.5 | 767.1 |

## Diferencias emparejadas

Intervalos del 95 % con 10.000 remuestreos por familia.

| Categoría | Métrica | Diferencia en puntos | Intervalo |
|---|---|---:|---:|
| Total | Cobertura | -41.5 | [-53.0, -30.0] |
| Total | Evidencia completa | -36.0 | [-48.0, -25.0] |
| Total | Indebida | -75.0 | [-91.7, -66.7] |
| posición | Cobertura | -60.0 | [-75.0, -45.0] |
| posición | Evidencia completa | -60.0 | [-75.0, -45.0] |
| tiempo | Cobertura | -2.5 | [-20.0, +10.0] |
| tiempo | Evidencia completa | -5.0 | [-15.0, +0.0] |
| autor | Cobertura | -67.5 | [-80.0, -50.0] |
| autor | Evidencia completa | -55.0 | [-75.0, -30.0] |
| paráfrasis | Cobertura | -45.0 | [-55.0, -40.0] |
| paráfrasis | Evidencia completa | -45.0 | [-55.0, -40.0] |
| mixta | Cobertura | -32.5 | [-37.5, -30.0] |
| mixta | Evidencia completa | -15.0 | [-20.0, -5.0] |
| ausencia o ambigüedad | Indebida | -75.0 | [-91.7, -66.7] |

FunctionGemma produjo 78 planes válidos en 120 preguntas.

El corpus contiene preguntas generadas y anotaciones revisadas automáticamente.
