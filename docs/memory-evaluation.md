# Evaluación de memoria

RAMEM separa tres niveles: recuperación, respuesta y gates de sistema. No reemplaza con métricas
propias los evaluadores oficiales de benchmarks externos.

Estado actual: el runner, los adaptadores y los gates están implementados. El único dataset incluido
es una muestra smoke de 10 casos; la revisión humana, el holdout y las ejecuciones completas siguen
pendientes.

## RaMem-Memory-ES

El esquema JSONL está implementado en `ramem.evaluation.memory`. Cada caso declara categoría,
sesiones, consulta y frases de evidencia. El comando `ramem benchmark --dataset ...` crea un
almacenamiento temporal, ingiere las conversaciones, mide Recall@k global/por categoría y latencia,
y destruye el índice aislado al terminar.

`data/benchmarks/ramem-memory-es-dev.jsonl` es un borrador para desarrollo. Antes del release se
requieren:

1. revisión independiente de conversaciones y evidencia exacta;
2. suficientes casos por extracción, cross-session, actualización, temporalidad y abstención;
3. separación de development y holdout;
4. hashes y umbrales congelados;
5. `RAMEM_RELEASE_CANDIDATE_FROZEN=yes` para abrir el holdout.

## LongMemEval y LoCoMo

Se usan las distribuciones y scripts oficiales:

- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) para extracción, razonamiento
  multi-sesión, actualización, temporalidad y abstención.
- [LoCoMo](https://github.com/snap-research/locomo) como segunda prueba de conversaciones largas.
- [memory-benchmarks](https://github.com/mem0ai/memory-benchmarks) como runner comparativo
  mantenido para ambos datasets.

Los repositorios se clonan fuera de RAMEM y se fijan a los commits de
`data/datasets_manifest.yaml`. Sus datos no se incorporan al wheel ni al repositorio. RAMEM debe
exportar hipótesis con el formato oficial y el evaluador oficial calcula la exactitud; para
recuperación se conservan IDs de sesión/evidencia originales. LongMemEval está bajo MIT y LoCoMo
bajo CC-BY-NC-4.0, por lo que LoCoMo solo se usa en evaluación no comercial.

Para medir recuperación con exactamente el pipeline RAMEM, adaptar primero los archivos oficiales:

```bash
ramem-adapt-memory-benchmark longmemeval longmemeval_s_cleaned.json longmem.jsonl
ramem-adapt-memory-benchmark locomo locomo10.json locomo.jsonl
ramem benchmark --dataset longmem.jsonl --output longmem-retrieval.json
```

El adaptador conserva IDs oficiales de sesión/evidencia. La exactitud de respuestas sigue
calculándose con los scripts oficiales; RAMEM no replica ni altera el judge.

## Comparaciones congeladas

Con el mismo dataset, prompt, semilla y generador:

- solo ventana reciente;
- historial truncado;
- contexto oráculo;
- memoria recuperada;
- Transformers BF16;
- GGUF Q4_K_M.

`ramem-release-gates` consume un JSON de métricas y falla con código distinto de cero si cualquier
umbral del plan V1 no se cumple. No se rellenan valores faltantes con estimaciones.

## Capa opcional Ragas

Ragas complementará esta evaluación con `Faithfulness`, `NoiseSensitivity` y
`FactualCorrectness` sobre una muestra española revisada y con un juez congelado y calibrado.

Precision y recall por IDs oficiales deben calcularse en el runner RAMEM. Ragas documenta
`IDBasedContextRecall` e `IDBasedContextPrecision`, pero en 0.4.3 permanecen en la API legacy; no
conviene convertir una dependencia deprecada en la base de un gate que puede expresarse de forma
determinista.

No valida de forma equivalente las citas `[D#]`; esa comprobación continúa siendo determinista en
RAMEM. Tampoco reemplaza la exactitud oficial de LongMemEval/LoCoMo. El contrato, las fases y las
condiciones para convertir una métrica en gate se detallan en
[`ragas-evaluation.md`](ragas-evaluation.md).

## Interpretación de reportes

- `ramem-memory-es-dev-smoke.json`: prueba de funcionamiento del runner sobre 10 casos.
- métricas de MLQA/SQuAD-es: calidad histórica del generador, no calidad de memoria.
- reporte oficial LongMemEval/LoCoMo: calidad de respuesta en ese benchmark.
- reporte Ragas: diagnóstico complementario; no es gate hasta estar calibrado.
- reporte `ramem-release-gates`: agregador final; solo es válido si cada entrada proviene de una
  evidencia congelada y trazable.

## Protocolo LoCoMo y LongMemEval S cleaned

E06 usa un índice temporal por conversación de LoCoMo y por pregunta de
LongMemEval. Las tres condiciones de recuperación comparten los chunks de cada
corpus. El Recall y MRR omiten abstenciones y casos sin evidencia utilizable.
La salida distingue evidencia parcial de LoCoMo y sesiones gold de LongMemEval
sin mensajes marcados. Las fechas fuente se interpretan como UTC cuando el
dataset no informa el huso horario.

Desde un checkout limpio, verifica el archivo fijado en el manifiesto y genera
el JSONL adaptado. Pasa los conjuntos de desarrollo a `--against` para comprobar
la superposición de 13-gramas.

```sh
uv run python scripts/evaluate/memory_benchmark.py check locomo \
  data/raw/locomo/raw/locomo10.json --output data/interim/locomo/cases.jsonl
RAMEM_RELEASE_CANDIDATE_FROZEN=yes uv run ramem benchmark \
  --config configs/evaluation/memory_locomo.yaml \
  --dataset data/interim/locomo/cases.jsonl --all-modes \
  --output reports/metrics/locomo-retrieval.json \
  --predictions reports/metrics/locomo-retrieval.jsonl
```

Para LongMemEval usa el formato `longmemeval` y el archivo
`longmemeval_s_cleaned.json`, con rutas independientes de salida. Para LoCoMo,
ejecuta `memory_benchmark.py answer` con `--condition` igual a `none`, `bm25`,
`dense`, `hybrid` u `oracle`, una salida JSONL por condición y la misma
configuración. Coloca primero el GGUF local en la ruta indicada por `ramem doctor`
o configura `generation.gguf_path`. La generación usa cinco chunks como máximo antes del
empaquetado y carece de efectos sobre la memoria persistida.

```sh
uv run --with nltk==3.9.1 python scripts/evaluate/memory_benchmark.py score \
  --cases data/interim/locomo/cases.jsonl \
  --retrieval reports/metrics/locomo-retrieval.jsonl \
  --answers reports/metrics/locomo-answers-*.jsonl \
  --output reports/results/locomo.json
```

Para comprobar la estabilidad, repite la recuperación híbrida con `--mode hybrid`
y pasa el segundo JSONL a `score --repeat-retrieval`. El resumen exige una
coincidencia de al menos el 99 % en el top-10, comparado mediante IDs fuente.
El piloto con el embedder de hashing solo comprueba el protocolo.

## Resultados de LoCoMo y LongMemEval en GPU

- **BM25** es búsqueda léxica. Ordena los fragmentos por coincidencia de términos
  con la pregunta y pondera la frecuencia y rareza de esas palabras.
- **Denso** es búsqueda semántica. EmbeddingGemma convierte la pregunta y cada
  fragmento en vectores. La búsqueda ordena por cercanía vectorial y puede recuperar
  paráfrasis con vocabulario distinto.
- **Híbrido** combina las posiciones de la búsqueda léxica y densa mediante
  fusión de rangos recíprocos (RRF). RAMEM elimina fragmentos casi duplicados y
  aplica relevancia marginal máxima (MMR) para diversificar los resultados.

| Conjunto y métrica | Preguntas puntuadas | BM25 | Denso | Híbrido |
| --- | ---: | ---: | ---: | ---: |
| LoCoMo · Recall@10 por sesión | 1.527 | 84,8 % | 89,5 % | **91,3 %** |
| LoCoMo · Recall@10 por turno | 1.527 | 73,8 % | 81,7 % | **82,6 %** |
| LongMemEval · Recall@10 por sesión | 470 | 89,2 % | 93,4 % | **96,0 %** |
| LongMemEval · Recall@10 por turno | 470 | **77,6 %** | 72,7 % | 72,8 % |
| LoCoMo · F1 de respuesta | 1.986 | 13,3 % | **14,6 %** | 14,5 % |

Recall@10 mide qué proporción de la evidencia anotada aparece entre los diez
primeros fragmentos recuperados. Por sesión, basta con que aparezca un fragmento
de la sesión de referencia. Por turno, el fragmento debe contener el turno
anotado. El F1 promedia el solapamiento de tokens entre las respuestas generadas
y las de referencia. En LoCoMo fue de 0,3 % sin contexto y de 21,4 % con evidencia
de referencia. El intervalo de confianza del 95 % para la diferencia de F1 entre
híbrido y denso abarca de −0,79 a +0,66 puntos porcentuales.

La repetición híbrida coincidió en el top 10 en el 100 % de las preguntas de
ambos conjuntos. LongMemEval se evaluó solo en recuperación. La corrida del
11 de diciembre de 2026 terminó con código de salida 0 y usó
`Percep3/ramem-gemma-1b` para la generación de LoCoMo.

El [archivo de la corrida](../reports/benchmarking/locomo-longmemeval-2026-12-11/README.md) reúne
los reportes JSON completos, los resultados por pregunta en JSONL comprimido,
los registros de ejecución, las configuraciones y las sumas SHA-256.
