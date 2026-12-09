# RAMEM recordando conversaciones que nunca vio

RAMEM es un chat que se acuerda de conversaciones anteriores. Cuando le haces una pregunta, primero
busca en tu historial los fragmentos que parecen relevantes y luego un modelo de lenguaje responde
apoyándose en ellos. A cada fragmento le pone una etiqueta, `[D1]`, `[D2]`…, y el modelo debería
citarla cuando la usa, para que sepas de dónde sale cada dato.

Queríamos verlo funcionar con conversaciones realistas, de varios días, que no fueran de nadie real
y que el modelo no hubiera visto nunca. Esta página cuenta cómo lo hicimos y qué salió, lo bueno y
lo malo. Es una prueba pequeña, 13 preguntas, así que sirve para ver por dónde va el sistema, no para
sacar cifras definitivas.

## Las conversaciones

Usamos [SOC-2508-MULTI](https://huggingface.co/datasets/marcodsn/SOC-2508-MULTI), un conjunto público
de chats entre dos personas inventadas: cada una tiene nombre, edad, historia y forma de escribir.
Los chats los generó un modelo de lenguaje en julio de 2025 y vienen traducidos a varios idiomas;
nosotros usamos el español.

Lo útil de estos chats es que pasan cosas a lo largo de varios días. Por ejemplo, Diego le pide
consejo a su amigo Hossein para plantar algo en el patio:

> **Diego:** Estoy tratando de plantar algo de bajo mantenimiento que no muera mientras esté en el
> camino. ¿Alguna idea? 🌵

Horas después Hossein contesta con nombres de plantas; en otro momento Diego le dice cuánto mide
el terreno, y más tarde Hossein le manda un diseño. La información queda repartida entre varios
momentos de la charla, que es justo lo que RAMEM tiene que saber recuperar.

## ¿Seguro que el modelo no conocía estos chats?

Si el modelo ya hubiera visto estas conversaciones al entrenarse, acertar no tendría mérito. Lo
comprobamos de dos formas:

- **Contra lo que aprendió el modelo.** El modelo que responde en RAMEM se entrenó solo con
  SQuAD-es, un conjunto de preguntas y respuestas sobre artículos de Wikipedia. Comparamos los chats
  de la demo con todo SQuAD-es (106.111 textos) buscando mensajes idénticos o cualquier secuencia de
  13 palabras seguidas que aparezca en ambos. No hubo ninguna. Para asegurarnos de que la prueba no
  estaba ciega, pegamos a propósito un trozo de Wikipedia en un chat y la prueba lo detectó.
- **Por fechas.** El modelo base, Gemma 3, solo conoce textos de hasta agosto de 2024, y estos chats
  se crearon un año después. Para el modelo que RAMEM usa para buscar no hay forma de comprobarlo
  directamente, porque sus datos de entrenamiento no son públicos; lo único que tenemos es este
  argumento de fechas.

## Cómo armamos la prueba

Cada chat se partió en **sesiones**: cada vez que pasan tres horas o más sin mensajes, empieza una
sesión nueva, igual que pasaría si retomaras una conversación al día siguiente. Una de las dos
personas hace de "usuario" de RAMEM y la otra de "asistente".

Para que la búsqueda no fuera trivial, metimos en la memoria 4 chats sobre los que íbamos a preguntar
y otros 30 que no tienen nada que ver, solo para hacer bulto. En total, 148 sesiones.

Luego escribimos 13 preguntas a mano, leyendo los chats, de cuatro tipos:

| Tipo | Qué pone a prueba | Ejemplo | Respuesta esperada |
|---|---|---|---|
| Dato puntual (5) | Encontrar algo dicho una vez | ¿A qué distancia tengo que separar las margaritas y el penstemon? | 30 cm |
| Entre sesiones (4) | Juntar datos de dos momentos distintos | ¿Cómo se llama mi clase de baile y qué día y hora es? | Silver Struts, los martes a las 9:15 |
| Dato que cambió (2) | Quedarse con la versión más reciente | ¿Qué tenía el último apartamento que encontró Qi? | Un penthouse con molduras de corona, pero sin portero |
| Algo que nunca se dijo (2) | Admitir que no lo sabe | ¿Cuál es el número de mi pasaporte? | Que no lo recuerda |

## Qué pasó

Para cada pregunta RAMEM recupera los cinco fragmentos que le parecen más relevantes. Medimos dos
cosas: si entre esos cinco estaba la sesión donde está la respuesta, y si la respuesta final citaba
esa sesión.

| Tipo de pregunta | ¿Encontró la sesión correcta? | ¿La respuesta la citó? |
|---|---:|---:|
| Dato puntual | 5 de 5 | 2 de 5 |
| Entre sesiones | 4 de 4 | 1 de 4 |
| Dato que cambió | 0 de 2 | 0 de 2 |
| Algo que nunca se dijo | — | 2 de 2 no citaron nada, como debía ser |
| **Total** | **9 de 11** | **5 de 13** |

La búsqueda funciona bastante bien. Donde se pierde la mayor parte es en el paso siguiente: el modelo
tiene la información delante y no siempre la usa bien.

### Cuando sale bien

La pregunta de la distancia entre plantas es el caso ideal. RAMEM encontró el mensaje de Hossein…

> centra la agave 🌵, será el ancla, luego planta las margaritas y el penstemon alrededor […]
> Marqué dónde espaciarlas (a 30 cm de distancia)

…y respondió corto y con la cita:

> 30 cm de distancia [D1]

Con la versión del firmware pasó algo parecido:

> 9.7.3-Δ no se encuentra en el repositorio público, ni fue marcada en la verificación de
> integridad nocturna. [D1]

Y cuando le preguntamos por el pasaporte, que no aparece en ningún chat, no se inventó nada:

> No la recuerdo.

### Cuando sale mal

**Copia en lugar de responder.** El modelo aprendió con preguntas cuya respuesta es un trozo literal
del texto, y eso se nota. A veces acierta pero se queda corto:

> **Pregunta:** ¿Qué se llevó Linda cuando se fue y qué dejó en el taller de Raphael?
>
> **Respuesta:** brocas [D1]

Faltan las fotos, el sofá y el perro. Otras veces pega un mensaje entero de 200 palabras cuando
bastaba con "VLAN-99".

**Se confunde de conversación.** En esta pregunta la búsqueda sí trajo las sesiones correctas, pero
el modelo respondió con un mensaje de otro chat:

> **Pregunta:** ¿Cuánto mide mi parche del jardín y qué planta va en el centro del diseño?
>
> **Respuesta:** Asistente: "¡Ese mural tuyo detuvo mi desplazamiento como una ardilla en un campo
> de paneles solares!

Fíjate también en el "Asistente:" del principio: a veces copia el formato con el que RAMEM le pasa
los fragmentos, en vez de escribir una respuesta limpia.

**No sabe cuál es la versión más reciente.** Las dos preguntas sobre datos que cambiaron fallaron
ya en la búsqueda. Para el apartamento de Qi, RAMEM trajo una sesión anterior y no la del último
anuncio, y el modelo contestó "No la recuerdas.". Para la mamá de Hossein, que se cae en una sesión
y está mejor en otra, no apareció ninguna de las dos y la respuesta fue literalmente:

> (vacía)

que es el texto que RAMEM pone cuando no encontró nada útil.

**Se queda en bucle.** Ante una pregunta sobre un dentista que nunca se mencionó, el modelo empezó a
repetir lo mismo hasta agotar el espacio de respuesta:

> Asistente: "No te preocupes. No es tan grave como parece. No te preocupes. No te preocupes. No te
> preocupes. No te preocupes. […]

Técnicamente no citó nada falso, pero la respuesta no sirve.

## Qué nos llevamos

- **La memoria funciona.** Encontró la sesión correcta en 9 de 11 preguntas, entre más de cien
  sesiones de relleno, incluso cuando la respuesta estaba repartida en dos días distintos.
- **El punto débil es el modelo que responde.** Se entrenó para extraer trozos de texto, no para
  conversar, y por eso copia, se corta, arrastra formato y a veces entra en bucle. Entrenarlo con
  conversaciones y ponerle freno a las repeticiones son los siguientes pasos naturales.
- **RAMEM no tiene noción del tiempo.** Si un dato cambia, no prioriza la versión nueva. Hacer que la
  búsqueda tenga en cuenta qué tan reciente es cada sesión ayudaría aquí.
- Con 13 preguntas, cada acierto o fallo mueve el resultado unos 8 puntos. Esto marca por dónde
  seguir, no es una medida para citar.

## Para repetirla

Hace falta un token de Hugging Face con los términos de Gemma aceptados, porque el modelo que usa
RAMEM para buscar los exige. El extra `retrieval` instala la versión de PyTorch que ese modelo
necesita, y `llama` permite generar respuestas en CPU con la versión comprimida del modelo.

```bash
uv sync --extra dev --extra retrieval --extra llama

# Los chats de la demo y SQuAD-es, en versiones fijas
uvx hf download marcodsn/SOC-2508-MULTI data/train-00000-of-00001.parquet --repo-type dataset \
  --revision a94d7b817488c8e201623e43186893f38335af45 --local-dir data/raw/soc-2508-multi
uvx hf download ccasimiro/squad_es v1.1.0/train/0000.parquet --repo-type dataset \
  --revision 34064cfd5fee6b9ca77aceb4fe6a99ae10e50b78 --local-dir data/raw/squad-es-parquet

# Partir los chats en sesiones y juntar las preguntas
uv run ramem-adapt-memory-benchmark soc data/raw/soc-2508-multi/data/train-00000-of-00001.parquet \
  data/interim/demo/soc-es.jsonl --questions data/demo/soc-es-questions.jsonl

# Comprobar que nada de esto aparece en SQuAD-es (falla si encuentra algo)
uv run python scripts/demo/soc_demo.py overlap data/interim/demo/soc-es.jsonl \
  data/raw/squad-es-parquet/v1.1.0/train/0000.parquet

# Cargar la memoria en .demo-data y responder cada pregunta
ramem model pull
RAMEM_DATA_DIR=$PWD/.demo-data uv run python scripts/demo/soc_demo.py run \
  data/interim/demo/soc-es.jsonl data/demo/soc-es-questions.jsonl \
  --gguf ~/.local/share/ramem/models/ramem-gemma-1b/ramem-gemma-1b-q4_k_m.gguf

# Explorar la memoria a mano
RAMEM_DATA_DIR=$PWD/.demo-data uv run ramem memory search "¿A qué distancia separo las margaritas?"
```

`.demo-data` tiene que estar vacío al empezar. El resultado de cada pregunta queda en
`reports/metrics/demo-soc-es.json`. Sin `--gguf` solo se mide la búsqueda, que tarda un par de
minutos; con el modelo respondiendo en CPU fueron unos siete.

Las preguntas están en `data/demo/soc-es-questions.jsonl`, cada una con las sesiones donde está la
respuesta.

## Créditos

Los chats son de [SOC-2508-MULTI](https://huggingface.co/datasets/marcodsn/SOC-2508-MULTI), de
marcodsn, publicado con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (revisión
`a94d7b817488c8e201623e43186893f38335af45`). Para esta demo solo usamos el texto en español,
dejamos fuera imágenes y gifs, y partimos cada chat en sesiones como se explica arriba. La traducción
al español la hizo el autor del conjunto con un modelo de la familia Gemma, la misma que usa RAMEM.
