# Benchmark de LoCoMo y LongMemEval · 11 de diciembre de 2026

La corrida de RAMEM V1 terminó a las 19:46 (UTC−05:00) con código de salida 0. Incluye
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

Los JSON archivados conservan las métricas históricas, con F1 sobre 1.986 preguntas
que incluyen 446 adversariales. Una revisión posterior calculó el F1 sobre las 1.540
respondibles: BM25 17,11 %, denso 18,83 %, híbrido 18,70 %, sin contexto 0,36 % y
referencia 27,57 %. Con el detector textual histórico, cada condición obtuvo 0 en las
446 adversariales, lo que no permite inferir la calidad real de abstención. Además,
1.899 de las 1.986 respuestas sin contexto repiten marcadores. Los 9.944 registros de
recuperación y repetición recalculados coinciden con los archivados. Hay 9 casos de
LoCoMo con turnos sin resolver y 32 de LongMemEval con sesiones relevantes sin turnos
marcados.

Desde esta carpeta se puede comprobar la integridad y leer los JSONL sin
descomprimirlos en disco. El evaluador actual acepta los archivos comprimidos.
Para recalcular esta corrida desde la raíz del repositorio, pasar su resumen
original a `score --legacy`. El modo histórico contrasta las huellas del
contenido descomprimido. La huella de cada repetición consta en
`SHA256SUMS`. Las ejecuciones nuevas guardan un manifiesto directamente en
cada fila de recuperación.

```sh
sha256sum -c SHA256SUMS
gzip -cd locomo-retrieval.jsonl.gz
```

[Protocolo y tabla comparativa](../../../docs/memory-evaluation.md#resultados-de-locomo-y-longmemeval-en-gpu)
