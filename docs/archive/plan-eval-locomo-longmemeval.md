# Plan: evaluar RAMEM con datos reales de Hugging Face (LoCoMo y LongMemEval)

> Protocolo operativo y comandos actualizados en [Evaluación de memoria](../memory-evaluation.md#protocolo-locomo-y-longmemeval-s-cleaned). Las instrucciones de ejecución de este borrador son históricas.

> Esto es un plan, no ejecuté nada. Lo escribí con ayuda de IA (Claude), así que conviene que alguien que conozca el tema revise las cifras, los hashes y las licencias antes de usarlo. LoCoMo (CC-BY-NC-4.0) y LongMemEval (MIT) son propiedad intelectual de terceros. Si trabajas con esos datos en sesiones de IA, no des feedback de pulgar arriba/abajo, porque ese feedback puede usarse para entrenamiento. Los dos datasets son sintéticos y no deberían tener PII real, pero si algún día se mezclan con conversaciones reales, comparte el mínimo de datos posible. Ojo también con los sesgos: los datos están solo en inglés, las personas son ficticias y tienen un contexto cultural mayoritariamente estadounidense.

## 0. Resumen

| | Recomendación |
|---|---|
| **Dataset principal** | **LoCoMo**, el archivo `raw/locomo10.json` del espejo HF `Percena/locomo-mc10`. Comprobé que es idéntico byte a byte al oficial `snap-research/locomo@3eb6f2c`. Son **1.986 preguntas** (QA) sobre 10 conversaciones. |
| **Dataset secundario** | **LongMemEval_S cleaned** (`xiaowu0162/longmemeval-cleaned`, oficial, MIT). Son 500 preguntas. |
| **Filas usadas** | 1.986 (LoCoMo) + 500 (LongMemEval) = 2.486 preguntas. Las preguntas no se submuestrean. |
| **Hardware local** | GTX 1650 de 4 GB y 15 GB de RAM (verificado con `nvidia-smi` y `free`). |
| **Configuración** | La de `configs/default.yaml` se congela antes de descargar los datos. No se ajusta ningún parámetro sobre los datos de test. |

## 1. Qué hay hoy en el repo

- **`ramem benchmark --dataset`** (`src/ramem/cli/app.py`, en `src/ramem/evaluation/memory.py`). Crea un almacenamiento temporal, ingiere los casos con `ingest_cases` y mide Recall@k a nivel de sesión por categoría, además de la latencia. **No mide MRR, recall por turno ni citas.**
- **`ramem-adapt-memory-benchmark`** (`src/ramem/evaluation/benchmark_adapters.py`). Ya convierte LongMemEval, LoCoMo y SOC al esquema `MemoryBenchmarkCase`.
- **`scripts/demo/soc_demo.py`** tiene dos cosas reutilizables:
  - `overlap`, una comprobación genérica de mensajes exactos y 13-gramas contra SQuAD-es train, que son los datos del fine-tune;
  - `run`, que usa el patrón `ask` + `delete_session` para medir citas sin contaminar la memoria.
- **`data/datasets_manifest.yaml`** ya autoriza LoCoMo y LongMemEval como `test_only`, pero sin `sha256`. Con `authorize_dataset` en `src/ramem/evaluation/datasets.py`, eso los deja bloqueados en la práctica.
- **`reports/metrics/*` está en `.gitignore`.** Hoy no se versiona ninguna métrica. Las tablas solo aparecen en `docs/demo.md`.
- **Generador:** `Percep3/ramem-gemma-1b`, que es `google/gemma-3-1b-it` con fine-tune solo sobre SQuAD-es train (según `docs/model-card.md`). Usa un prompt de sistema en español.
- **Embedder:** `google/embeddinggemma-300m` truncado a 256 dimensiones. La búsqueda léxica de LanceDB usa `FTS(language="Spanish")`.

### Problemas encontrados que invalidarían una evaluación si no se corrigen

1. **Los corpus no están aislados.** `evaluate_memory_retrieval` ingiere todos los casos en un único store.
   - En LongMemEval cada pregunta tiene su propio haystack. Si se mezclan los 500, conviven hechos contradictorios sobre "el usuario" y sesiones de relleno duplicadas.
   - En LoCoMo se mezclarían las 10 conversaciones.
   - Hace falta un store limpio por `corpus_id`.
2. **La categoría 5 de LoCoMo (adversarial, sin respuesta) está mal mapeada.** El adaptador mapea `1→extraction, 2→cross_session, 3→temporal, 4→abstention` y deja la 5 en el valor por defecto, `cross_session`.
   - Según el código oficial y los conteos de `mteb/LoCoMo`, el mapeo real es: 1 = multi-hop (282), 2 = temporal (321), 3 = open-domain (96), 4 = single-hop (841), 5 = adversarial (446).
3. **Se pierden turnos y nombres de hablante en LoCoMo.**
   - `_paired_turns` descarta los mensajes huérfanos, por ejemplo cuando la sesión empieza con `speaker_b`, o cuando hay dos mensajes seguidos del mismo hablante. Algunos de esos mensajes son evidencia.
   - Además se reemplaza el nombre ("Caroline") por "Usuario"/"Asistente", pero las preguntas nombran a las personas.
   - Se ignora `blip_caption`, aunque el evaluador oficial la incluye en el texto.
4. **Se filtra la etiqueta en LongMemEval.** El título de sesión es `"{source_id} · {date}"` y se muestra al generador como `[D1] Sesión: …`.
   - En las versiones públicas, los IDs de las sesiones de evidencia llevan el prefijo `answer_`. Hay que confirmarlo con un comando tras la descarga (paso 3.2).
   - Sea como sea, hay que anonimizar los IDs con un hash.
5. **La abstención infla el Recall.** Los casos sin evidencia reciben recall = 1,0 y entran en el promedio.
6. **Los baselines no son puros.** El modo `lexical`/`dense` del retriever sigue pasando por `_mmr`, que reordena con embeddings densos. Para baselines limpios hay que llamar directamente a `store.lexical_search` (BM25 de SQLite FTS5) y a `index.dense_search`.
7. **`ConversationService.ask` guarda la pregunta y la respuesta y las indexa.** Si no se borra la sesión, la pregunta N podría recuperar la pregunta N−1 junto con la respuesta generada.

## 2. Selección de datasets (verificado en HF el 2026-12-10)

| Dataset | Ubicación en HF | Licencia | Tamaño | Preguntas | Formato | Encaje con RAMEM |
|---|---|---|---|---|---|---|
| **LoCoMo** | `Percena/locomo-mc10` rev `7d59a0463d83f97b042684310c0b3d17553004cd`, archivo `raw/locomo10.json`. También `KimmoZZZ/locomo`. El repo oficial `adymaharana/locomo` está vacío (solo README). | CC-BY-NC-4.0 | 2.805.274 B, sha256 `79fa87e9…8ff4` | 1.986 (1.540 con respuesta + 446 adversariales) | 10 conversaciones de unas 19–35 sesiones cada una, con evidencia a nivel de turno (`dia_id`) | Bueno. Es memoria multisesión con evidencia fina, pero son dos personas hablando entre sí, no usuario y asistente. |
| **LongMemEval_S cleaned** | `xiaowu0162/longmemeval-cleaned` rev `98d7416c24c778c2fee6e6f3006e7a073259d48f` | MIT | 277.383.467 B, sha256 `d6f21ea9…a3c442` | 500 (30 de abstención) | Unas 40–50 sesiones y ~115k tokens por pregunta, con `answer_session_ids` y `has_answer` por turno | Muy bueno. Es usuario-asistente y sus categorías coinciden con las de RAMEM, pero no llega a 1.000. |
| `mteb/LoCoMo` (LMEB, 2026) | HF | CC-BY-NC-4.0 | 5.882 documentos y 1.964 consultas | — | Solo recuperación a nivel de turno, sin sesiones | Útil para cruzar resultados, no como benchmark de memoria de punta a punta. |
| MSC (Multi-Session Chat) | Varios espejos | — | — | No tiene QA | La tarea es generar la siguiente respuesta | Descartado: no hay preguntas con evidencia. |

**Por qué LoCoMo es el principal:**

1. Es el único que cumple las ≥1.000 preguntas reales con evidencia anotada.
2. La evidencia por turno permite medir Recall/MRR finos y si las citas son correctas a nivel de mensaje.
3. Es barato: unos 6k turnos en total, así que la ingesta tarda minutos en la GTX 1650.
4. La integridad es verificable contra el commit oficial ya fijado en el manifiesto.

**Por qué LongMemEval_S es el secundario:**

- Es más difícil y más realista para RAMEM (usuario-asistente, actualización de conocimiento, abstención).
- Está publicado en HF por sus autores.
- Su postura frente a contaminación es mejor (ver §4.4).
- Solo tiene 500 preguntas. LongMemEval_M (2,7 GB, unas 500 sesiones por pregunta) queda fuera de alcance: costaría unas 10 veces más.

## 3. Pasos de implementación

### 3.1 Congelar la configuración antes de ver los datos

- Trabajar en una rama nueva dentro del repo actual: `git switch -c eval/locomo-longmemeval`.
- Crear `configs/evaluation/memory_locomo.yaml`, una copia de `default.yaml` con estos cambios de evaluación declarados:
  - `generation.provider: llama`, `gpu_layers: -1`;
  - `max_new_tokens: 128` (las respuestas de LoCoMo son cortas, y así se acotan los bucles de repetición observados en la demo);
  - `temperature: 0.0`, `seed: 42`.
- Todo lo de `retrieval:` se queda **idéntico al producto** (hybrid, `final_k: 5`, MMR 0,75, 256 dimensiones).
- Hacer commit de esta configuración antes de descargar. El hash del commit queda como "configuración congelada".

**No se ajusta nada.** Si más adelante se quieren ablaciones (véase [tareas pendientes de evaluación](../planning/ramem-v1-evaluation-backlog.md)), deben correr sobre un dev separado por conversación con IDs fijos, no aleatorios: por ejemplo `conv-26` y `conv-30` como dev y las 8 restantes como test, que siguen siendo unas 1.590 preguntas. Las cifras finales solo se reportan sobre esas 8. Mientras no haya ablaciones, no se crea este split.

### 3.2 Gobernanza de datos: `data/datasets_manifest.yaml`

- **Entrada LoCoMo:**
  - `url: https://huggingface.co/datasets/Percena/locomo-mc10`
  - `version: 7d59a0463d83f97b042684310c0b3d17553004cd`
  - `sha256: 79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
  - En `notes`: procedencia oficial `snap-research/locomo@3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`, blob git `d95b872480b413d935821fdc3c84f8a8f5f29e73`. Usar solo `raw/locomo10.json` y nunca `locomo_mc10.json`, que incluye resúmenes de sesión. Solo para uso no comercial.
- **Entrada LongMemEval:** `sha256: d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` y en `notes`: archivo `longmemeval_s_cleaned.json`.

### 3.3 Adaptadores: `src/ramem/evaluation/benchmark_adapters.py`

**LoCoMo:**
- Corregir el mapeo de categorías: `{1: cross_session, 2: temporal, 3: extraction, 4: extraction, 5: abstention}`, y guardar la etiqueta oficial en un campo nuevo, `source_category` (`multi_hop`, `temporal`, `open_domain`, `single_hop`, `adversarial`).
- Contenido de cada mensaje: `f"{speaker}: {text}"`, más `f" [shared a photo: {blip_caption}]"` cuando exista, igual que el formato del evaluador oficial.
- Emparejar con `_soc_turns`, que ya conserva los huérfanos, en lugar de `_paired_turns`.
- Guardar el `dia_id` de cada mensaje como ID de turno y poner `relevant_turn_ids` a partir de `qa["evidence"]`.
- Contar y reportar las evidencias que no se resuelven.
- Leer **solo** `sample["conversation"]`. Nunca leer `observation`, `session_summary` ni `event_summary`: son anotaciones derivadas que contienen las respuestas.
- Guardar `answer` (o `adversarial_answer`) en el caso, solo para puntuar.

**LongMemEval:**
- `source_id` anonimizado con `sha1(source_id)[:12]`, tanto en el título como en el mapeo de evidencia.
- Turnos con `has_answer: true` como `relevant_turn_ids` (formato `f"{sid}#{i}"`).
- `source_category = question_type`, `answer = row["answer"]`, y emparejar con `_soc_turns`.

### 3.4 Runner: `src/ramem/evaluation/memory.py`

- **Modelo de datos:**
  - `BenchmarkTurn`: campos opcionales `user_source_id` y `assistant_source_id`.
  - `MemoryBenchmarkCase`: `relevant_turn_ids`, `source_category` y `answer`, todos opcionales para no romper el JSONL actual.
- **`ingest_cases`:** devuelve además un mapa `(corpus, turn_id) → message_id`.
- **Aislamiento:** agrupar los casos por `corpus_id`. Por cada grupo: ingerir, evaluar y luego `service.delete_all()`, que ya existe y verifica que SQLite y Lance quedan vacíos. Así se reutiliza el mismo embedder cargado.
- **Parámetro `mode`:**
  - `hybrid`: `service.search`, el pipeline real (RRF de LanceDB + dedup + MMR);
  - `bm25`: `service.store.lexical_search`, BM25 de SQLite FTS5 sin parámetros aprendidos;
  - `dense`: `service.index.dense_search`.
- **Métricas por pregunta:**
  - Recall@{1,5,10} a nivel de sesión y de turno (un chunk acierta si `chunk.message_ids` contiene un mensaje de evidencia);
  - MRR@10 a nivel de turno;
  - latencia.
- **Abstención:** los casos de abstención se **excluyen** de Recall/MRR y se cuentan aparte.
- **Agregados** por `category` y por `source_category`, y escritura de las predicciones por pregunta a JSONL (IDs, rangos, no texto).
- **CLI** (`src/ramem/cli/app.py`, comando `benchmark`): añadir `--mode [hybrid|bm25|dense]` y `--predictions PATH`.

### 3.5 Script nuevo: `scripts/evaluate/memory_benchmark.py`

Sigue el patrón de `soc_demo.py`, con tres subcomandos.

**`check`** sale con código distinto de cero si falla cualquiera de estas condiciones:
- Hay preguntas duplicadas (hash normalizado, reutilizando `_normalized_hash`). Se reportan; no hace falta abortar.
- Hay 13-gramas compartidos entre el benchmark (sesiones, preguntas y respuestas) y cualquier dato de desarrollo (`data/benchmarks/ramem-memory-es-dev.jsonl`, `data/interim/demo/soc-es.jsonl`).
- Tras la ingesta, algún mensaje guardado no pertenece a los turnos de las sesiones, o algún mensaje guardado es igual a una pregunta. En otras palabras: el conjunto guardado tiene que ser exactamente el de los turnos.
- El árbol git está sucio (`git status --porcelain`).

**`answer --condition none|bm25|dense|hybrid|oracle`:**
- Por pregunta: abre una sesión nueva, sustituye `service.retriever.retrieve` según la condición, llama a `service.ask` y luego a `service.delete_session`.
  - `none` devuelve `()`, es decir, sin memoria (libro cerrado);
  - `bm25` y `dense` devuelven filas puras convertidas con `ConversationalRetriever._chunk`;
  - `oracle` devuelve los chunks que contienen la evidencia, como cota superior;
  - `hybrid` usa el pipeline real.
- Después de cada pregunta, **`assert`** que `store.stats()` (mensajes y chunks) es igual al valor base del corpus.
- Así se mantienen idénticos el prompt, el empaquetado y el generador entre condiciones.
- Es reanudable: se salta los `case_id` que ya estén en el JSONL de salida, porque son corridas de varias horas.

**`score`:**
- F1 oficial de LoCoMo, reimplementado del `task_eval/evaluation.py` en el commit fijado: normalización, F1 con stemmer de Porter para las categorías 2/3/4, F1 multirespuesta para la 1 y comprobación de "not mentioned / no information available" para la 5. Lleva un autotest con `assert` en `__main__`.
- Métricas de citas.
- IC del 95 % con bootstrap (10.000 remuestreos, `random.Random(2026)`) y prueba de McNemar pareada, de hybrid contra cada baseline.
- Escribe el resumen en `reports/results/`.

### 3.6 Tests mínimos

- **`tests/unit/test_benchmark_adapters.py`:** categoría 5 → abstention; el nombre del hablante y la `blip_caption` aparecen en el contenido; un huérfano no se pierde; IDs de LongMemEval anonimizados sin `answer_`; `observation` no se ingiere.
- **`tests/unit/test_memory_benchmark.py`** (con `embedding_provider: hashing` para que no descargue modelos):
  - dos corpus, A y B: con B ingerido no se recupera nunca un chunk de A;
  - MRR y Recall por turno calculados a mano en un caso de juguete;
  - la abstención queda excluida del promedio;
  - ninguna pregunta acaba guardada.

### 3.7 Documentación y registro

- [Archivo de la corrida](../../reports/benchmarking/locomo-longmemeval-2026-12-11/README.md) con la configuración y los resultados.
- `docs/memory-evaluation.md`: protocolo de esta evaluación, tabla de resultados y limitaciones.
- `reports/results/`: carpeta nueva **versionada** (no está ignorada), con JSON de resumen pequeños (agregados, IC, hashes y commit). Las predicciones por pregunta se quedan en `reports/metrics/` (ignorado), porque contienen texto derivado de datos CC-BY-NC. Solo se versiona su sha256.

## 4. Cómo se evita la fuga de datos

### 4.1 Ingesta frente a consulta

- **Solo se ingieren** los turnos de `conversation` (LoCoMo) o de `haystack_sessions` (LongMemEval), usando `append_message` dentro de `ingest_cases`.
- **Las preguntas nunca pasan por `ingest_cases`:**
  - en la evaluación de recuperación se usa `service.search`, que no escribe nada;
  - en la de punta a punta, `ask` guarda la pregunta y la respuesta, pero `delete_session` las borra justo después y un `assert` comprueba que las estadísticas no cambiaron.
- **Las respuestas de referencia** solo las lee `score`.
- **Ningún anotador derivado** (`observation`, `session_summary`, `event_summary` ni los resúmenes de `locomo_mc10.json`) entra a la memoria.
- **Aislamiento por corpus:** cada conversación de LoCoMo y cada pregunta de LongMemEval se evalúa en un store vacío. `delete_all` verifica que SQLite y Lance quedan a cero.
- **Los títulos de sesión** que ve el generador no contienen pistas: los IDs se anonimizan y en LoCoMo son neutros (`session_N`).

### 4.2 Dev y test

- **No hay ajuste de parámetros.** La configuración del producto queda congelada en un commit anterior a la descarga.
- Los únicos datos de desarrollo existentes (RaMem-Memory-ES dev y la demo SOC) se comprueban con 13-gramas contra los dos benchmarks. Lo esperado es 0 coincidencias, y si aparece alguna se aborta.
- Si se hacen ablaciones: split por conversación, fijo y declarado en el YAML, sin preguntas compartidas.

### 4.3 Deduplicación

- Preguntas duplicadas, exactas o normalizadas: se reportan.
- Evidencia que no se resuelve: se reporta y se excluye del Recall. El tamaño final de N queda escrito en el resumen.
- Mensajes guardados igual a turnos fuente: igualdad exacta de conjuntos.
- Superposición con SQuAD-es train, los datos del fine-tune: `soc_demo.py overlap`, que ya es genérico sobre cualquier JSONL de casos. Hay que decirlo con honestidad: como el benchmark está en inglés y SQuAD-es en español, esta comprobación es casi trivial. El riesgo real está en el preentrenamiento (§4.4).

### 4.4 ¿Algún modelo pudo ver el test?

| Modelo | Datos conocidos | LoCoMo (feb 2024) | LongMemEval (oct 2024; cleaned sep 2025) |
|---|---|---|---|
| Fine-tune de `ramem-gemma-1b` | Solo SQuAD-es train (model card) | No | No |
| `gemma-3-1b-it` base | Corte de conocimiento en agosto de 2024, datos no públicos | **Riesgo posible**: el JSON está en GitHub desde 2024 | Las sesiones de evidencia son posteriores al corte. El relleno (ShareGPT/UltraChat, 2023) probablemente sí lo vio, pero solo actúa como distractor. |
| EmbeddingGemma-300m | ~320B tokens de web, código y sintéticos; sin fecha de corte publicada; salió en septiembre de 2025 | No se puede descartar. `mteb/LoCoMo` (LMEB, 2026) es posterior al modelo | No se puede descartar |

No se conoce ningún fine-tune sobre estos datos, pero tampoco se puede probar que no existan. Por eso se añaden sondas:

1. **Libro cerrado (`--condition none`):** en LoCoMo, las preguntas de categorías 1, 2 y 4 son sobre personas ficticias, así que su F1 debería ser cercano a 0. Si sale claramente por encima de 0, se marca como posible contaminación.
2. **BM25 como referencia sin parámetros aprendidos:** si la búsqueda densa supera a BM25 de forma anómala solo en LoCoMo y no en LongMemEval, se revisa.
3. *(Opcional)* **Renombrar entidades:** cambiar los nombres de los hablantes de forma consistente en el corpus y en las preguntas. Una caída fuerte indicaría memorización.

### 4.5 Semillas y determinismo

- Generación: `seed: 42`, `temperature: 0`. Bootstrap: `Random(2026)`. Las preguntas no se submuestrean y su orden se conserva.
- Los `chunk_id` son UUID4, así que los empates pueden variar entre corridas. Por eso hay que repetir la recuperación hybrid dos veces y exigir el mismo top-10 en al menos el 99 % de las preguntas, y reportar ese porcentaje.

## 5. Métricas y baselines

**Recuperación** (LoCoMo, unas 1.540 preguntas con respuesta; LongMemEval, 470):
- Recall@1/5/10 a nivel de turno y de sesión, MRR@10 por turno, y latencia media y p95.
- Desglose por categoría oficial.
- Baselines: **BM25 puro** (SQLite FTS5) frente a **dense puro** (EmbeddingGemma 256d) frente a **hybrid** (el pipeline del producto).

**De punta a punta** (solo LoCoMo, las 1.986 preguntas):

| Condición | Qué es |
|---|---|
| none | sin memoria |
| bm25 | memoria recuperada con BM25 |
| dense | memoria recuperada con búsqueda densa |
| hybrid | memoria recuperada con el pipeline del producto |
| oracle | cota superior con la evidencia correcta |

- **F1 oficial de LoCoMo** por categoría.
- **Abstención** (categoría 5): se reporta la métrica oficial (frases en inglés) y además una métrica RAMEM aparte: la respuesta no tiene citas y coincide con `no (lo )?recuerd|not mentioned|no information`. Las dos no se mezclan.
- **Citas:**
  - tasa de citas inválidas (`invalid_citation_ids`);
  - precisión de cita: proporción de `[D#]` citados cuyo chunk contiene un mensaje de evidencia;
  - acierto de cita: al menos un `[D#]` con evidencia;
  - en las adversariales, lo correcto es no citar nada.
- **Idioma de respuesta:** % de respuestas en inglés.

**Limitaciones que hay que declarar:**
- El generador es un 1B ajustado en español con prompt en español, y el benchmark está en inglés. Es de esperar un F1 bajo, y eso mide el producto tal como es.
- El FTS de LanceDB usa stemmer español sobre texto en inglés, lo que perjudica a hybrid. Es una variable de confusión que se puede ablacionar después, no corregir ahora.
- Los mensajes llevan como fecha la de ingesta. La fecha real solo aparece en el título de sesión, lo que afecta a la categoría temporal.
- **LongMemEval de punta a punta queda fuera:** su evaluador oficial usa GPT-4o como juez, que es una API externa. Si se hace, iría como serie separada, con datos públicos según `docs/data_governance.md`.

## 6. Comandos

```bash
cd /home/chris/Escritorio/ai/research/projects/ramem
git switch -c eval/locomo-longmemeval
CMAKE_ARGS="-DGGML_CUDA=on" uv sync --extra dev --extra retrieval --extra llama \
  --reinstall-package llama-cpp-python
export HF_TOKEN=hf_...   # EmbeddingGemma es gated
uv run ruff check . && uv run mypy && uv run pytest   # antes de cualquier corrida

# Datos (inmutables, en data/raw, que está ignorado)
uvx hf download Percena/locomo-mc10 raw/locomo10.json --repo-type dataset \
  --revision 7d59a0463d83f97b042684310c0b3d17553004cd --local-dir data/raw/locomo
echo "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  data/raw/locomo/raw/locomo10.json" | sha256sum -c
test "$(git hash-object data/raw/locomo/raw/locomo10.json)" = d95b872480b413d935821fdc3c84f8a8f5f29e73  # = blob oficial @3eb6f2c
uvx hf download xiaowu0162/longmemeval-cleaned longmemeval_s_cleaned.json --repo-type dataset \
  --revision 98d7416c24c778c2fee6e6f3006e7a073259d48f --local-dir data/raw/longmemeval
echo "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442  data/raw/longmemeval/longmemeval_s_cleaned.json" | sha256sum -c
# Confirmar el prefijo answer_ en los IDs de evidencia (y luego verificar que el adaptador lo elimina)
uv run python -c "import json;d=json.load(open('data/raw/longmemeval/longmemeval_s_cleaned.json'));print(d[0]['answer_session_ids'])"

# Adaptar y comprobar
uv run ramem-adapt-memory-benchmark locomo data/raw/locomo/raw/locomo10.json data/interim/locomo/cases.jsonl
uv run ramem-adapt-memory-benchmark longmemeval data/raw/longmemeval/longmemeval_s_cleaned.json data/interim/longmemeval/cases.jsonl
uv run python scripts/demo/soc_demo.py overlap data/interim/locomo/cases.jsonl data/raw/squad-es-parquet/v1.1.0/train/0000.parquet
uv run python scripts/evaluate/memory_benchmark.py check data/interim/locomo/cases.jsonl \
  --against data/benchmarks/ramem-memory-es-dev.jsonl data/interim/demo/soc-es.jsonl
# (mismo par de comandos para longmemeval)

# Recuperación
for ds in locomo longmemeval; do for mode in bm25 dense hybrid; do
  uv run ramem benchmark --config configs/evaluation/memory_locomo.yaml \
    --dataset data/interim/$ds/cases.jsonl --mode $mode --k 10 \
    --output reports/metrics/$ds-retrieval-$mode.json \
    --predictions reports/metrics/$ds-retrieval-$mode.jsonl
done; done

# De punta a punta (LoCoMo)
for cond in none bm25 dense hybrid oracle; do
  uv run python scripts/evaluate/memory_benchmark.py answer data/interim/locomo/cases.jsonl \
    --config configs/evaluation/memory_locomo.yaml --condition $cond \
    --output reports/metrics/locomo-answers-$cond.jsonl
done

# Puntuación y resumen versionable
uv run --with nltk==3.9.1 python scripts/evaluate/memory_benchmark.py score \
  --cases data/interim/locomo/cases.jsonl \
  --retrieval reports/metrics/locomo-retrieval-*.jsonl \
  --answers reports/metrics/locomo-answers-*.jsonl \
  --output reports/results/locomo-$(git rev-parse --short HEAD).json
```

Antes de lanzar las corridas largas, mide primero con 20 preguntas de LongMemEval (por ejemplo `head -20` del JSONL a un archivo temporal) y extrapola el tiempo.

## 7. Presupuesto de cómputo (GTX 1650 de 4 GB; **estimaciones que hay que medir**)

| Etapa | Volumen | Estimación |
|---|---|---|
| Ingesta y embeddings de LoCoMo | ~6k turnos, ~3–4k chunks | ~5–10 min |
| Recuperación LoCoMo ×3 modos | 1.986 × 3 consultas | ~20–30 min |
| Ingesta de LongMemEval_S | ~500 × ~250 chunks ≈ 125k embeddings de ≤512 tokens | ~2–4 h (EmbeddingGemma pesa ~1,2 GB de VRAM) |
| Recuperación LongMemEval ×3 | 1.500 consultas | ~10 min (la ingesta se hace una vez por pregunta y modo, o se reutiliza si se itera por modo dentro de cada corpus) |
| LoCoMo de punta a punta ×5 | ~9.900 generaciones, Q4_K_M con `gpu_layers -1` y 128 tokens | ~3–6 s cada una → **~8–14 h** (de 2 a 4 veces más en CPU) |
| Disco | — | ~0,3 GB de datos más los índices temporales |

Conviene que el runner itere por modo dentro de cada corpus, para no re-ingerir LongMemEval tres veces. Así el coste queda en una sola ingesta.

Dejé fuera una caché de embeddings por `content_hash` para las sesiones de relleno repetidas en LongMemEval. Solo vale la pena añadirla si la ingesta medida pasa de unas 4 horas.

## 8. Versionado de resultados

1. **La corrida exige un árbol limpio.** El JSON de resumen guarda:
   - `git_commit` del código y de la configuración congelada;
   - el YAML resuelto;
   - las revisiones de HF y el sha256 de los datos;
   - el sha256 de cada JSONL de predicciones;
   - N por categoría, semillas, versiones de paquetes (`uv.lock` hash), GPU y tiempos.
   Se puede reutilizar `ramem.telemetry.manifest.write_run_manifest` pasándole `dataset_hashes`.
2. **Tabla en `docs/memory-evaluation.md`:**

| Dataset (N) | Modo | R@1 turno | R@5 turno | R@10 turno | R@5 sesión | MRR@10 | F1 e2e | Cita OK | p95 ms | Commit |
|---|---|---|---|---|---|---|---|---|---|---|
| LoCoMo (1.540 / 1.986) | bm25 / dense / hybrid / none / oracle | … ± IC95 | | | | | | | | `abc1234` |
| LongMemEval_S (470) | bm25 / dense / hybrid | … | | | | | — | — | | `abc1234` |

3. **Commit y tag** (solo cuando lo pidas): un commit con `reports/results/*.json` y la tabla, cuyo mensaje cite el commit del código, y luego un tag anotado `eval-locomo-v1` con N, el commit del código y el sha256 de los datos. Cada nueva versión del juez, del modelo o de la configuración se convierte en una serie nueva (`eval-locomo-v2`), sin mezclar cifras, como pide `docs/experiment_protocol.md`.

## 9. Orden y dependencias

1. Congelar la configuración (§3.1).
2. Actualizar el manifiesto (§3.2).
3. Corregir los adaptadores (§3.3) y el runner (§3.4), con sus tests (§3.6), hasta que pasen ruff, mypy y pytest.
4. Escribir el script (§3.5).
5. Descargar, verificar hashes y correr `check`.
6. Recuperación, primero con LoCoMo y luego con LongMemEval.
7. De punta a punta con LoCoMo, por la noche.
8. `score`, tabla y commit/tag.

Si `check` falla, se para todo; no se continúa con advertencias.

## 10. Dudas abiertas

- ¿Se acepta un generador ajustado en español respondiendo a preguntas en inglés como medida del producto tal cual? La alternativa sería añadir "responde en el idioma de la pregunta" solo en la evaluación, pero eso cambia el prompt del producto, así que no lo recomiendo sin decidirlo antes.
- La licencia NC de LoCoMo limita el uso a evaluación no comercial, y eso debe quedar en el reporte.
- Las cifras de cómputo hay que medirlas en el primer lote antes de comprometer horas de GPU.

### Fuentes
- [LongMemEval cleaned en HF (API)](https://huggingface.co/api/datasets/xiaowu0162/longmemeval-cleaned) · [repo LongMemEval](https://github.com/xiaowu0162/LongMemEval)
- [Percena/locomo-mc10 (árbol de archivos)](https://huggingface.co/api/datasets/Percena/locomo-mc10/tree/main?recursive=true) · [KimmoZZZ/locomo](https://huggingface.co/api/datasets/KimmoZZZ/locomo/tree/main?recursive=true) · [adymaharana/locomo](https://huggingface.co/api/datasets/adymaharana/locomo) · [blob oficial locomo10.json @3eb6f2c](https://api.github.com/repos/snap-research/locomo/contents/data/locomo10.json?ref=3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376)
- [Evaluador oficial de LoCoMo](https://raw.githubusercontent.com/snap-research/locomo/main/task_eval/evaluation.py) · [mteb/LoCoMo](https://huggingface.co/datasets/mteb/LoCoMo) · [arXiv 2511.21726 (mapeo de categorías)](https://arxiv.org/pdf/2511.21726) · [HiMGA, documentación de LoCoMo](https://colehank.github.io/HiMGA/datasets/locomo.html)
- [Model card de EmbeddingGemma](https://ai.google.dev/gemma/docs/embeddinggemma/model_card?hl=en)

### Archivos clave para la implementación
- `/home/chris/Escritorio/ai/research/projects/ramem/src/ramem/evaluation/benchmark_adapters.py`
- `/home/chris/Escritorio/ai/research/projects/ramem/src/ramem/evaluation/memory.py`
- `/home/chris/Escritorio/ai/research/projects/ramem/src/ramem/cli/app.py`
- `/home/chris/Escritorio/ai/research/projects/ramem/scripts/demo/soc_demo.py` (patrón y `overlap` reutilizables) → nuevo `/home/chris/Escritorio/ai/research/projects/ramem/scripts/evaluate/memory_benchmark.py`
- `/home/chris/Escritorio/ai/research/projects/ramem/data/datasets_manifest.yaml`