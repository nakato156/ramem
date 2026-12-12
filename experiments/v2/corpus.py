"""Datos sintéticos. Generación reproducible sin llamadas a modelos."""

import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path

from plans import Plan, compile_plan

ROOT = Path(__file__).resolve().parent / "corpus"
SEED = 42
# Cuarentena de la primera auditoría semántica. Solo se sustituyen historias de entrenamiento.
QUARANTINE = [
    88735863186,
    268981957930,
    354999257514,
    420650658919,
    447390899554,
    512037258811,
    616017224649,
    740633436777,
    949770597256,
]
CATEGORIES = ["posición", "tiempo", "autor", "paráfrasis", "mixta", "ausencia"]
QUOTAS = {"train": 100, "development": 20, "test": 20}
# Cada partición tiene sus propias formulaciones de pregunta y de conversación.
STYLES = [
    (
        "En {} tengo previsto {}.",
        "Para {} te sugiero {}.",
        "¿Qué te dije al inicio de {}?",
        "¿Qué me respondiste al final de {}?",
        "¿Qué fue lo primero que te dije {}?",
        "Recupera lo último que me respondiste {}.",
        "¿Qué {} sobre {}?",
        "¿Recuerdas {}?",
        "¿Qué te comenté {} sobre {}?",
        "¿A cuál de esos te referías?",
        "¿Qué marca de perfume uso en {}?",
    ),
    (
        "Para mi visita a {} decidí {}.",
        "Al pasar por {} podrías {}.",
        "¿Cómo abrí {}?",
        "¿Con qué respuesta cerraste {}?",
        "{} ¿cómo empecé a hablarte?",
        "{} ¿con qué cerraste nuestra charla?",
        "Sobre {}, ¿qué {}?",
        "Ayúdame a recordar {}.",
        "{} ¿qué te dije acerca de {}?",
        "¿Y el otro de aquellos dos?",
        "¿Recuerdas mi talla de patines en {}?",
    ),
    (
        "Cuando llegue a {} quiero {}.",
        "Mi consejo en {} sería {}.",
        "Repite mi primer mensaje de {}.",
        "Dame tu última intervención de {}.",
        "Dime mi mensaje inicial de {}.",
        "Repite tu respuesta final de {}.",
        "¿Qué {} en relación con {}?",
        "Se me olvidó {}. ¿Me ayudas?",
        "Necesito lo que te conté {} respecto a {}.",
        "¿Cuál de todas esas opciones era aquella?",
        "¿Cuál era el nombre de mi mascota en {}?",
    ),
]
TOPICS = [
    ("gastar como máximo {} soles", "comparar dos tarifas", "cuánto podía pagar"),
    ("salir a las {} horas", "llegar temprano al terminal", "a qué hora arranco"),
    ("llevar {} botellas de agua", "rellenar la cantimplora", "cuánta bebida llevo"),
    ("reservar {} habitaciones", "preguntar por camas adicionales", "cuántos cuartos necesito"),
    ("caminar {} kilómetros", "usar zapatillas cómodas", "qué distancia voy a recorrer a pie"),
    (
        "imprimir {} mapas",
        "descargar planos sin conexión",
        "cuántas guías de calles llevo en papel",
    ),
    ("comprar {} pasajes", "revisar los horarios del bus", "cuántos boletos busco"),
    ("alquilar {} bicicletas", "comprobar los frenos", "cuántas bicis me hacen falta"),
    ("visitar {} museos", "ver los días de entrada libre", "cuántas galerías quiero conocer"),
    ("cargar {} maletas", "pesar el equipaje", "cuántos bultos voy a transportar"),
    ("pedir {} almuerzos", "consultar el menú", "para cuántos encargo comida"),
    ("quedarme {} noches", "pedir salida tardía", "cuánto durará mi estadía"),
    ("tomar {} fotos", "llevar otra batería", "cuántas imágenes quiero sacar"),
    ("llevar {} cuadernos", "comprar lápices", "cuántas libretas necesito"),
    ("enviar {} postales", "averiguar el franqueo", "cuántas tarjetas quiero mandar"),
    ("plantar {} árboles", "buscar tierra fértil", "cuántos ejemplares voy a sembrar"),
]
PLACES = [
    "Lima",
    "Cusco",
    "Tacna",
    "Piura",
    "Puno",
    "Arequipa",
    "Trujillo",
    "Huaraz",
    "Ica",
    "Tarma",
    "Tumbes",
    "Iquitos",
    "Pisco",
    "Chiclayo",
    "Ayacucho",
    "Huancayo",
    "Cajamarca",
    "Moquegua",
    "Chachapoyas",
    "Huánuco",
    "Nazca",
    "Juliaca",
    "Paracas",
    "Barranca",
]


def make(category, n, split, seed):
    style = list(QUOTAS).index(split)
    s = STYLES[style]
    rng = random.Random(seed)
    today = date(2026, 1, 1) + timedelta(days=rng.randrange(330))
    places = rng.sample(PLACES, 12)
    items = rng.sample(TOPICS, 12)
    history = []
    for j, (place, (fact, tip, _)) in enumerate(zip(places, items, strict=True)):
        amount = rng.randint(2, 18)
        for role, content in [
            ("user", s[0].format(place, fact.format(amount))),
            ("assistant", s[1].format(place, tip)),
        ]:
            history.append(
                dict(
                    id=len(history),
                    session=j // 4,
                    day=str(today - timedelta(days=2 - j // 4)),
                    role=role,
                    content=content,
                )
            )
    # Corrección en una sesión posterior. Nunca sustituye la evidencia objetivo.
    if n % 4 == 0:
        history[22]["content"] = [
            "Cancelo la visita a {}.",
            "He decidido quitar {} del viaje.",
            "Descartemos la parada en {}.",
        ][style].format(places[0])
        history[23]["content"] = [
            "Retiro {} del itinerario.",
            "Tomo nota del cambio sobre {}.",
            "Entendido, evitaremos {}.",
        ][style].format(places[0])
    side = n % 2
    sess = (n // 2) % 3
    role = ["user", "assistant"][side]
    when = ["anteayer", "ayer", "hoy"][sess]
    target = rng.randrange(1, 11)
    topic = items[target][2] + " en " + places[target]
    evidence = [target * 2]
    if category in ("posición", "tiempo"):
        evidence = [sess * 8 + side * 7]
        opt = dict(role=role, order=["asc", "desc"][side], limit=1)
        if category == "posición":
            label = ["nuestra primera conversación", "la sesión anterior", "esta conversación"][
                sess
            ]
            query = s[2 + side].format(label)
            plan = Plan(scope=["first", "previous", "current"][sess], **opt)
        else:
            query = s[4 + side].format(when)
            day = history[sess * 8]["day"]
            plan = Plan(start_date=day, end_date=day, **opt)
    elif category == "autor":
        who = ["te dije", "me recomendaste"][side]
        place = places[target]
        query = s[6].format(place, who) if style == 1 else s[6].format(who, place)
        plan = Plan(role=role, semantic_query=place)
        evidence = [target * 2 + side]
    elif category == "paráfrasis":
        query = s[7].format(topic)
        plan = Plan(semantic_query=topic)
    elif category == "mixta":
        day = history[target * 2]["day"]
        query = s[8].format(["anteayer", "ayer", "hoy"][target // 4], topic)
        plan = Plan(start_date=day, end_date=day, role="user", semantic_query=topic)
    else:
        evidence = []
        query = (
            (s[9] + " Hablaba de " + places[target] + ".") if side else s[10].format(places[target])
        )
        plan = Plan(
            action="clarify" if side else "search", **({} if side else dict(semantic_query=query))
        )
    prefixes = [
        ["", "Oye, ", "Por favor, ", "Tengo una duda. "],
        ["", "Una cosa. ", "A ver, ", "Me perdí. "],
        ["", "Si recuerdas, ", "Un momento. ", "Vuelvo a lo anterior. "],
    ]
    query = rng.choice(prefixes[style]) + query
    family = f"viaje-{seed}"
    sql, args = compile_plan(plan, str(today))
    return dict(
        id=family,
        source="RaMem-Memory-ES-V2",
        split=split,
        family=family,
        template=f"viajes-{style}",
        category=category,
        today=str(today),
        timezone="America/Lima",
        history=history,
        query=query,
        evidence=evidence,
        plan=plan.model_dump(mode="json"),
        sql=sql,
        args=args,
    )


def replacement(seed):
    return seed + 10**12 if seed in QUARANTINE else seed


def generate():
    rng = random.Random(SEED)
    out = {name: [] for name in QUOTAS}
    for category in CATEGORIES:
        seeds = rng.sample(range(10**12), sum(QUOTAS.values()))
        for split, size in QUOTAS.items():
            out[split].extend(
                make(category, i, split, replacement(seeds.pop())) for i in range(size)
            )
    for rows in out.values():
        rng.shuffle(rows)
    return out


def digest(data):
    return hashlib.sha256(data).hexdigest()


def serialize(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()


def freeze(root=ROOT):
    root.mkdir(exist_ok=True)
    manifest = {"seed": SEED, "files": {}}
    for name, rows in generate().items():
        data = serialize(rows)
        manifest["files"][name] = dict(sha256=digest(data), ids=[r["id"] for r in rows])
        with (root / f"{name}.jsonl").open("xb") as f:
            f.write(data)
    with (root / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)


def read_split(name, root=ROOT):
    if name not in QUOTAS:
        raise ValueError(name)
    manifest = json.loads((root / "manifest.json").read_bytes())
    raw = (root / f"{name}.jsonl").read_bytes()
    expected = manifest["files"][name]
    if manifest["seed"] != SEED or digest(raw) != expected["sha256"]:
        raise ValueError("Huella incorrecta")
    rows = list(map(json.loads, raw.splitlines()))
    if expected["ids"] != [r["id"] for r in rows] or any(r["split"] != name for r in rows):
        raise ValueError("Partición incorrecta")
    return rows


if __name__ == "__main__":
    freeze()
