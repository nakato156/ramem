# RAMEM V1

RAMEM es un chat de terminal local con memoria conversacional RAG. Conserva los intercambios en
SQLite, recupera evidencia relevante de conversaciones anteriores y responde con el Gemma
finetuneado mostrando citas `[D1]`, `[D2]`, etc. No ejecuta comandos, no inspecciona repositorios y
no modifica archivos.

## Cómo funciona

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/ramem-v1-flow-dark.svg">
  <img src="docs/img/ramem-v1-flow.svg" alt="Flujo de un turno en RAMEM V1: 1) el usuario escribe en el REPL ramem; 2) el mensaje se guarda en SQLite antes de inferir; 3) se arma la consulta con el mensaje y los dos anteriores; 4) LanceDB busca en modo híbrido (EmbeddingGemma, FTS y RRF); 5) se deduplica, se aplica MMR y se ajusta al presupuesto de tokens; 6) se construye el prompt con la memoria como datos no confiables; 7) llama.cpp (GGUF Q4_K_M) o Transformers generan con ramem-gemma-1b descargado de Hugging Face; 8) se eliminan las citas [D#] inválidas; 9) la respuesta se guarda en SQLite; 10) el IndexWorker trocea el intercambio y actualiza LanceDB.">
</picture>

Cada paso numerado del diagrama corresponde a una etapa de `ConversationService.ask`. SQLite es la
única fuente de verdad y el índice de LanceDB se puede reconstruir desde ella. El detalle está en
[`docs/architecture.md`](docs/architecture.md).

## Estado del proyecto

La implementación funcional de V1 está completa en la rama de desarrollo. El código incluye
almacenamiento conversacional, recuperación híbrida, REPL, backends de generación, administración,
adaptadores de benchmark y gates automatizados. **Esto no equivale a una release publicada**:
RaMem-Memory-ES sigue siendo un borrador de 10 casos, faltan el holdout revisado, las mediciones con
100.000 mensajes, la comparación GGUF/BF16 y la publicación en PyPI. Los pesos ya están en Hugging
Face como versión preliminar.

Para ver RAMEM funcionando con conversaciones públicas e inventadas, y qué hace bien y qué no,
mira [la demo](docs/demo.md).

El estado verificable, los pendientes y la relación entre documentos están en
[`docs/README.md`](docs/README.md). No se deben interpretar métricas smoke como evidencia de
release.

## Instalación

RAMEM requiere Python 3.12. **Todavía no está publicado en PyPI**: `pip install ramem-cli` no
funciona por ahora, y `ramem` en PyPI pertenece a otro proyecto. Instálalo desde GitHub; el
ejecutable se llama `ramem`.

```bash
# Runtime recomendado: GGUF/llama.cpp
uv tool install "ramem-cli[llama] @ git+https://github.com/nakato156/ramem"

# Alternativa de referencia para GPU
uv tool install "ramem-cli[transformers] @ git+https://github.com/nakato156/ramem"
```

Desde una copia local (desarrollo):

```bash
git clone https://github.com/nakato156/ramem.git
cd ramem
uv sync --extra dev --locked
uv run ramem doctor
uv run pytest
```

> **Pesos del generador:** `ramem model pull` descarga
> [`Percep3/ramem-gemma-1b`](https://huggingface.co/Percep3/ramem-gemma-1b) (público, versión
> preliminar) y verifica el SHA-256 de cada archivo contra su manifiesto.

El embedder oficial, EmbeddingGemma, forma parte de la instalación base. Los pesos del generador
se distribuyen por separado bajo los términos de Gemma.

## Primer uso

```bash
export HF_TOKEN=hf_...              # EmbeddingGemma es gated: acepta sus términos en HF
ramem setup
ramem model pull
ramem model verify
ramem doctor
ramem --new
```

`ramem` reanuda la última conversación; `ramem --new` crea otra. Para scripts:

```bash
ramem ask --new "Mi café favorito es el de Villa Rica"
ramem ask "¿Qué café prefiero?"
```

En el REPL, `Enter` agrega una línea y `Esc+Enter` envía. `Ctrl+C` cancela únicamente la
generación activa; una segunda interrupción sale. `/help` enumera `/new`, `/sessions`, `/resume`,
`/rename`, `/context`, `/sources`, `/memory`, `/forget`, `/model`, `/status` y `/exit`.

## Administración y recuperación

```bash
ramem session list
ramem session show UUID
ramem session delete UUID --yes
ramem memory search "viaje a Cusco"
ramem memory stats
ramem memory rebuild
```

SQLite es la fuente canónica. LanceDB es un índice descartable: si queda inconsistente, ejecutar
`ramem memory rebuild`. Los trabajos interrumpidos vuelven a `pending` al iniciar y se reintentan
hasta cinco veces. Un fallo del modelo conserva el mensaje de usuario ya confirmado.

Los datos se guardan en el directorio de aplicación del sistema (`platformdirs`), nunca en el
repositorio. Se puede fijar una ubicación para copias o pruebas:

```bash
export RAMEM_DATA_DIR=/ruta/privada/ramem
export RAMEM_CONFIG=/ruta/config.yaml
```

Consultar [formato de almacenamiento](docs/storage-format.md) para respaldos, restauración y
borrado verificable.

## Configuración

[`configs/default.yaml`](configs/default.yaml) usa:

- LanceDB híbrido nativo (vector + FTS + RRF) y MMR para diversidad;
- `google/embeddinggemma-300m` truncado a 256 dimensiones Matryoshka;
- GGUF Q4_K_M mediante llama.cpp por defecto;
- presupuestos 256 instrucciones + 768 reciente + 2.048 memoria + 1.024 respuesta = 4.096 tokens.

Transformers solo se activa explícitamente con `generation.provider: transformers`. Para pruebas
sin descargar modelos se admite `retrieval.embedding_provider: hashing`; no es una configuración
de release.

La precedencia, las rutas y todas las claves están documentadas en
[`docs/configuration.md`](docs/configuration.md).

## Evaluación

```bash
ramem benchmark \
  --dataset data/benchmarks/ramem-memory-es-dev.jsonl \
  --output reports/metrics/ramem-memory-es-dev.json

ramem-release-gates reports/metrics/release-metrics.json \
  --output reports/metrics/release-gates.json
```

El dataset incluido es un borrador de desarrollo. El benchmark del
11 de diciembre de 2026 evaluó **RAMEM V1** en GPU. Midió recuperación en
LoCoMo y LongMemEval S cleaned, y generación de respuestas y citas en LoCoMo
con `Percep3/ramem-gemma-1b`. El notebook de FunctionGemma corresponde a la
línea experimental de V2 y quedó fuera de esta corrida.

### Resultados de LoCoMo y LongMemEval en GPU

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
| LoCoMo · F1 histórico con preguntas adversariales | 1.986 | 13,3 % | **14,6 %** | 14,5 % |
| LoCoMo · F1 de las preguntas respondibles | 1.540 | 17,11 % | **18,83 %** | 18,70 % |

Recall@10 mide la proporción de evidencia anotada entre los diez primeros fragmentos
recuperados. El F1 de respuesta mide el solapamiento de tokens con la referencia. La
fila histórica incluye 446 preguntas adversariales, donde cada condición obtuvo 0 con
el detector textual histórico. Ese valor no permite inferir la calidad real de la
abstención. Sin contexto, el F1 de las respondibles fue de 0,36 % y con la evidencia de
referencia de 27,57 %. Hay 9 casos de LoCoMo con turnos sin resolver y 32 de LongMemEval
con sesiones relevantes sin turnos marcados.

- [Protocolo y tabla de resultados](docs/memory-evaluation.md#resultados-de-locomo-y-longmemeval-en-gpu)
- [Resultados por pregunta, métricas y registros](reports/benchmarking/locomo-longmemeval-2026-12-11/README.md)
- [Tareas pendientes de evaluación de RAMEM V1](docs/planning/ramem-v1-evaluation-backlog.md)
- [Notebook de entrenamiento de RAMEM V2](https://github.com/nakato156/ramem/blob/slm-v4-run/experiments/v2/RaMem_train_v2_functiongemma.ipynb)

Ragas se adoptará únicamente como dependencia opcional de evaluación semántica. Precision y recall
por IDs seguirán en el runner determinista de RAMEM porque las variantes ID-based de Ragas aún
pertenecen a su API legacy. Las métricas con juez LLM solo podrán convertirse en gates después de
calibrarlas contra revisión humana en español. La decisión y el plan de integración están en
[evaluación con Ragas](docs/ragas-evaluation.md) y
[ADR-0005](docs/adr/0005-ragas-evaluation.md).

## Desarrollo

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv build
```

La selección tecnológica y su matriz ponderada están en
[ADR-0004](docs/adr/0004-rag-framework-selection.md). RAMEM reutiliza LanceDB,
SentenceTransformers, llama.cpp/Transformers, prompt-toolkit y Rich; el código propio se limita a
las reglas conversacionales específicas del producto.

Las herramientas históricas de entrenamiento, exportación y QA permanecen disponibles para
mantener el generador, pero no forman parte del camino principal del chat. Véanse
[arquitectura](docs/architecture.md) y [checklist de release](docs/release.md).
