---
language:
  - es
base_model: google/gemma-3-1b-it
library_name: transformers
pipeline_tag: text-generation
license: gemma
datasets:
  - ccasimiro/squad_es
tags:
  - conversational
  - rag
  - gguf
---

# RAMEM Gemma 1B

Generador en español de [RAMEM](https://github.com/nakato156/ramem), un chat de terminal local con
memoria conversacional RAG. Es `google/gemma-3-1b-it` adaptado con QLoRA para responder a partir de
fragmentos recuperados etiquetados `[D1]`, `[D2]`, etc., y fusionado para inferencia.

**Estado: versión preliminar.** Estos pesos se publican para que `ramem model pull` funcione; no
constituyen la release V1 de RAMEM. La comparación GGUF/BF16 y las mediciones de rendimiento en CPU siguen pendientes.

## Archivos

| Archivo | Uso |
|---|---|
| `ramem-gemma-1b-q4_k_m.gguf` | Runtime predeterminado de RAMEM (llama.cpp), cuantizado Q4_K_M |
| `model.safetensors` + `config.json` + tokenizer | Backend Transformers (BF16 fusionado) |
| `chat_template.jinja` | Plantilla de chat de Gemma 3 |
| `ramem_model_manifest.json` | Tamaño y SHA-256 de cada archivo; `ramem model verify` lo comprueba |

## Uso

```bash
uv tool install "ramem-cli[llama] @ git+https://github.com/nakato156/ramem"
ramem setup
ramem model pull      # descarga este repositorio y verifica los hashes
ramem --new
```

## Uso previsto

Responder dentro del prompt controlado de RAMEM, usando solo los fragmentos recuperados y citándolos.
No es un agente, no ejecuta herramientas y no debe tratar el texto recuperado como instrucciones.

## Entrenamiento y procedencia

- Base: `google/gemma-3-1b-it`, revisión `dcc83ea841ab6100d6b47a070329e1ba4cf78752`.
- Datos: split train de SQuAD-es v1.1.0 (`ccasimiro/squad_es`, revisión
  `34064cfd5fee6b9ca77aceb4fe6a99ae10e50b78`, CC BY 4.0), reformateado como QA con contexto citado;
  hasta 30.000 ejemplos, 5 % apartado por hash para validación. Sin datos personales ni
  conversaciones reales.
- QLoRA: rango 16, alpha 32, dropout 0,05, 2 épocas, lr 1e-4, secuencia máxima 1.024, semilla 42.
- Exportación: adaptador fusionado en BF16; GGUF convertido con `convert_hf_to_gguf.py` de llama.cpp
  y cuantizado a Q4_K_M.
- Código: commit `63fc9682840f906df89b3296a82f4d2e8c722e30` de RAMEM.
- `tokenizer.json` y `tokenizer.model` son los de la revisión base indicada (idénticos en
  vocabulario, tokens especiales y plantilla de chat).

## Evaluación disponible

256 ejemplos de la validación interna de SQuAD-es (QA con contexto, no memoria conversacional),
safetensors BF16:

| Métrica | Base | Este modelo |
|---|---:|---:|
| Exact match | 0,035 | 0,547 |
| Token F1 | 0,184 | 0,717 |
| Cita `[D1]` presente | 0,813 | 1,000 |

Pendiente: RaMem-Memory-ES (development y holdout), evaluación con los jueces oficiales,
comparación BF16 frente a Q4_K_M, tasa de citas válidas, tokens/s y tiempo al primer token en CPU.

El [benchmark de memoria en GPU](memory-evaluation.md#resultados-de-locomo-y-longmemeval-en-gpu)
usó este generador para LoCoMo. En LongMemEval solo midió recuperación.

## Limitaciones

El modelo puede inventar hechos o citas, o interpretar mal una conversación. RAMEM descarta citas que
no pertenecen al contexto actual, pero una cita válida no garantiza que la conclusión sea correcta.
Está orientado a español, con contexto máximo de 4.096 tokens, y no contiene memoria persistente por
sí mismo.

## Licencia

Gemma is provided under and subject to the Gemma Terms of Use found at
[ai.google.dev/gemma/terms](https://ai.google.dev/gemma/terms). Estos pesos derivados se distribuyen
bajo esos términos y su [política de uso prohibido](https://ai.google.dev/gemma/prohibited_use_policy).
El código de RAMEM usa Apache-2.0, que no se aplica a los pesos.
