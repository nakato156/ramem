# Ajuste de un generador pequeño para RaMem

Un modelo de cerca de mil millones de parámetros recibe una pregunta y los mensajes recuperados de la
memoria. Devuelve un objeto JSON (formato de texto estructurado) con una de tres acciones: responder con
una cita literal (`answer`), abstenerse porque el dato no consta (`insufficient`) o pedir una aclaración
(`clarify`).

**Decisión actual:** Liquid LFM2.5 1.2B ajustado con el corpus `slm-v4` es el mejor candidato.

## Archivos

| Archivo | Función |
|---|---|
| `generate.py` | Genera las historias sintéticas según `spec-v4.yaml` |
| `prepare.py` | Deriva las filas, las somete a jueces automáticos y arma el corpus |
| `train.py` | Ajusta el modelo y funde el adaptador en sus pesos |
| `benchmark.py` | Genera respuestas con cualquier modelo y las puntúa |
| `params.yaml` | Modelos, huellas de datos e hiperparámetros |

## Uso

Desde la raíz del repositorio, con `PYTHONPATH=src`. Un corte (`full`, `dev`, `test`) es una carpeta de
`data/interim/v4`. DVC (Data Version Control) versiona los datos.

```sh
# Datos existentes
dvc pull data/processed/slm-v4.dvc data/interim/v3-sft-eval.dvc

# Generar un corte nuevo. Consume cuota de los modelos generadores y jueces.
python experiments/slm-finetune/generate.py plan <corte> 300
python experiments/slm-finetune/generate.py generate <corte> mix
python experiments/slm-finetune/prepare.py rows <corte>
python experiments/slm-finetune/prepare.py judge <corte>

# Rearmar data/processed/slm-v4 con los cortes full, dev y test
dvc pull data/interim/v4.dvc data/processed/slm-v3-full.dvc
python experiments/slm-finetune/prepare.py build

# Entrenar y evaluar, en una máquina con tarjeta gráfica y las versiones de requirements.txt
python experiments/slm-finetune/train.py liquid --out results
python experiments/slm-finetune/benchmark.py generate independent weights/liquid_ft_v4 results/independent
python experiments/slm-finetune/benchmark.py generate test weights/liquid_ft_v4 results/test 4
python experiments/slm-finetune/benchmark.py score test results/test --out results/informe
```

El último argumento de `generate` es el lote. Con `test` y `development`, un lote de 20 no cabe en 16 GB.

## Corpus `slm-v4`

| Partición | Filas | Responder | Abstenerse | Aclarar |
|---|---:|---:|---:|---:|
| Entrenamiento | 4.705 | 2.201 | 1.689 | 815 |
| Desarrollo | 256 | 117 | 97 | 42 |
| Prueba | 266 | 114 | 103 | 49 |

- **Etiqueta por construcción.** El generador marca el mensaje y la cita. El código comprueba que la cita
  sea literal y deriva las variantes de una misma historia quitando o añadiendo turnos completos.
- **Origen.** 4.094 filas de entrenamiento vienen de historias nuevas (2.249 de GPT-6.1 Terra y 1.845 de
  Claude Opus) y 611 del corpus anterior. Desarrollo y prueba usan historias de Claude Opus y DeepSeek.
- **Jueces.** Cada fila la revisa un modelo de otra familia y se descarta ante cualquier duda. Cada autor
  tuvo un juez distinto, así que las tasas de rechazo no permiten comparar generadores.
- **Fugas.** No hay textos idénticos entre particiones ni con los 60 casos independientes. Este control
  no detecta paráfrasis.

## Resultados

Cada celda de acción cuenta las salidas que cumplen el contrato y además eligen la acción esperada.

**60 casos independientes**, con las mismas entradas, decodificación y lote para todos los ajustes:

| Modelo | Contrato válido /60 | Responder /20 | Abstenerse /20 | Aclarar /20 |
|---|---:|---:|---:|---:|
| Gemma 3 1B, corpus V3 | 49 | 18 | 8 | 0 |
| Gemma 3 1B, corpus V4 | 49 | 16 | 14 | 1 |
| Liquid, corpus V3 | 49 | 20 | 14 | 6 |
| **Liquid, corpus V4** | **59** | 19 | **20** | **18** |

**Prueba de `slm-v4`**, con conversaciones más largas. Favorece a estos ajustes porque comparte
distribución con su entrenamiento, y no hay una medición de V3 sobre ella:

| Modelo | Contrato válido /266 | Responder /114 | Abstenerse /103 | Aclarar /49 |
|---|---:|---:|---:|---:|
| Gemma 3 1B, corpus V4 | 195 | 79 | 43 | 10 |
| Liquid, corpus V4 | 253 | 83 | 88 | 40 |

El ajuste tardó 21 minutos con Liquid y 27 con Gemma en una RTX 4060 Ti de 16 GB, con picos de 6,2 y
6,9 GiB. Es una sola semilla (42). El ajuste de Liquid no es determinista: repetirlo da un adaptador
ligeramente distinto. En una prueba corta de cuatro pasos, el de Gemma salió idéntico.

## Límites

- Los conteos miden formato y acción, no si el contenido es correcto. Falta una revisión humana.
- Modelos de inteligencia artificial generaron el corpus, lo juzgaron y ayudaron a escribir este informe.
- Los 60 casos ya guiaron decisiones. Adoptar un modelo exige una evaluación nueva.
- Liquid se abstiene de más en 16 de las 114 preguntas respondibles de la prueba. En contextos de más de
  6.000 caracteres acierta la acción en 13 de 23 filas.
- Con contexto en inglés y pregunta en español, Liquid a veces traduce mal o responde en inglés.

## Historial

El [informe anterior](../../docs/archive/slm-finetune-informe-v1-v3.md) cubre los corpus V1 a V3, Needle y
los pilotos de V4. Su código está en las etiquetas de git `slm-v3-run` y `slm-v4-run`. Los resultados
están en `artifacts/slm-finetune/*.dvc`.
