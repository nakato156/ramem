# Tareas pendientes de evaluación de RAMEM V1

Estas tareas de desarrollo son independientes del
[benchmark ya ejecutado de LoCoMo y LongMemEval](../../reports/benchmarking/locomo-longmemeval-2026-12-11/README.md).
Los ajustes se seleccionan con datos de desarrollo y el holdout se reserva para el candidato congelado.

## Validar evaluadores

1. Ampliar RaMem-Memory-ES más allá de los 10 casos smoke.
2. Revisar de forma independiente consultas, respuestas, evidencia exacta y categoría.
3. Incluir extracción, cruce entre sesiones, actualización, temporalidad, abstención, ruido e
   instrucciones maliciosas dentro de memoria.
4. Verificar métricas deterministas con casos de control conocidos.
5. Medir el generador de forma aislada cuando estén revisados los datos de desarrollo.

## Comparar la recuperación documental

Retomar la comparación sobre MIRACL a partir del
[piloto histórico](../archive/retrieval_evaluation.md).

## Dimensiones de EmbeddingGemma

Calcular embeddings 768 una vez, truncar a 256/128 y renormalizar. Comparar Recall@1/5/10/20,
precision@k, nDCG@10, MRR@10, p50/p95, RAM e índice sobre el mismo corpus y orden.

Regla precomprometida: conservar 256 si la pérdida relativa de nDCG@10 frente a 768 es como máximo
dos puntos y todos los mínimos de recall por categoría se mantienen. En caso contrario, usar 768.

## Chunking conversacional

Comparar 128, 256 y 512 tokens preservando intercambios, IDs, roles y offsets. Usar un mensaje
adyacente de solapamiento; si un mensaje excede el límite, dividirlo sin perder procedencia. Probar
variantes de solapamiento solo sobre el tamaño ganador. No aplicar splitters documentales que corten
fronteras conversacionales.

## Top-k y presupuesto

En development:

- `top-k`: 3, 5 y 8;
- memoria: 1K, 2K y 4K tokens;
- ventana reciente fija salvo experimento separado.

Elegir la configuración más pequeña en la frontera calidad/latencia. Registrar resultados
recuperados, incluidos y descartados; `top-k` de recuperación y número de chunks empaquetados no son
necesariamente iguales.

## Ampliar la comparación de punta a punta

Ejecutar con el mismo generador y casos:

- solo ventana reciente;
- historial truncado;
- contexto oráculo;
- memoria recuperada;
- Transformers BF16;
- GGUF Q4_K_M.

Medir exactitud oficial, Token F1 cuando aplique, recall/precision de evidencia, citas, fidelidad
revisada, tokens de contexto, latencia, RAM/VRAM, primer token y tokens/s.

## Piloto Ragas

1. Instalar Ragas en entorno aislado.
2. Validar precision/recall por IDs del runner RAMEM contra cálculos manuales.
3. Etiquetar 20–50 casos españoles estratificados.
4. Comparar Faithfulness, NoiseSensitivity y FactualCorrectness contra humanos.
5. Congelar juez y prompts solo si el acuerdo es suficiente.

La generación sintética puede proponer casos de development después del piloto de Ragas, pero todos se revisan y
ninguno se incorpora al holdout observado. Véase
[`ragas-evaluation.md`](../ragas-evaluation.md).

## Escala y durabilidad

Con 100.000 mensajes en la máquina local de referencia:

- medir p50/p95 de recuperación y empaquetado;
- reiniciar con trabajos `running` y confirmar su retorno a `pending`;
- cancelar generación y simular fallo del backend;
- reconstruir LanceDB desde SQLite;
- borrar sesiones y verificar ausencia en SQLite, FTS y LanceDB;
- registrar disco, RAM, CPU y duración del rebuild.

Cada ejecución conserva configuración resuelta, commit, entorno, semilla, hashes de datos, metadatos
del índice, predicciones y timings. El test final se ejecuta una sola vez tras congelar todo lo
anterior.

## Seguimiento en GitHub

El [YAML de planificación](ramem-v1-evaluation-backlog.yaml) identifica tareas
independientes. Una tarea consolidada lleva el número de su issue. El seguimiento
operativo y las decisiones posteriores se registran en GitHub.

```sh
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
uv run python scripts/evaluate/evaluation_backlog.py publish compare-embedding-dimensions
```

Revisa el contenido que se muestra antes de confirmar su publicación en el
repositorio público. El comando requiere una sesión de `gh` con acceso a Issues.
Si el issue se crea pero falla la escritura local, añade a la tarea el número
mostrado en `issue` y cambia `status` a `consolidated`. El hook valida el YAML
del commit enviado y CI repite la validación.
