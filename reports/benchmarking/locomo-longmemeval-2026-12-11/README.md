# Benchmark de LoCoMo y LongMemEval · 11 de diciembre de 2026

La corrida E06 del registro de experimentos terminó a las 19:46 (UTC−05:00) con código de salida 0. Incluye
recuperación para las 1.986 preguntas de LoCoMo y las 500 de LongMemEval S
cleaned, y generación para las 1.986 preguntas de LoCoMo en cinco condiciones.
La generación usó `Percep3/ramem-gemma-1b` en GGUF Q4_K_M con 27 de 27 capas
cargadas en CUDA.

- [Métricas de LoCoMo](locomo-scored.json) y [métricas de LongMemEval](longmemeval-retrieval-scored.json).
  Los JSON conservan métricas agregadas, tamaños de muestra y hashes de entrada.
- Los archivos `*.jsonl.gz` contienen un registro por pregunta y modo o condición.
  Incluyen las respuestas de LoCoMo, los rankings y las repeticiones híbridas.
- Los archivos `*.log.gz` conservan los registros de ejecución, incluidos los
  intentos previos, las pruebas de CUDA y el cierre de la corrida en `status.log.gz`.
- [frozen.yaml](frozen.yaml) conserva la configuración de recuperación de LoCoMo.
  [batch8.yaml](batch8.yaml) conserva la de recuperación de LongMemEval y la de
  generación de LoCoMo. [run.sh](run.sh) es el lanzador archivado, con las rutas
  de trabajo originales.

Desde esta carpeta se puede comprobar la integridad y leer los JSONL sin
descomprimirlos en disco.

```sh
sha256sum -c SHA256SUMS
gzip -cd locomo-retrieval.jsonl.gz
```

[Protocolo y tabla comparativa](../../../docs/memory-evaluation.md#resultados-de-locomo-y-longmemeval-en-gpu)
