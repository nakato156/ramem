"""Congela las historias y valida el origen de sus anotaciones."""

# ruff: noqa: E501
import argparse
import json
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from random import Random
from zoneinfo import ZoneInfo

from audit import inspect
from corpus import QUOTAS, SEED, digest, read_split, serialize
from retrieval_pilot import ReferencePlan, before_query

ROOT = Path(__file__).with_name("pilot2_corpus")
CATEGORIES = ("posición", "tiempo", "autor", "paráfrasis", "mixta", "ausencia o ambigüedad")
DOMAINS = [
    ("taller de cerámica", "esmalte", "horno", "arcilla", "cono pirométrico"),
    ("biblioteca barrial", "catálogo", "préstamo", "archivo", "estantería"),
    ("huerto comunitario", "riego", "bancal", "semillero", "compost"),
    ("radio vecinal", "micrófono", "mezclador", "antena", "grabadora"),
    ("teatro escolar", "vestuario", "telón", "utilería", "apuntador"),
    ("panadería cooperativa", "fermento", "amasadora", "harina", "bandeja"),
    ("equipo de remo", "bote", "chaleco", "timón", "embarcadero"),
    ("encuadernación artesanal", "lomo", "prensa", "cartón", "plegadera"),
    ("observatorio escolar", "telescopio", "trípode", "ocular", "bitácora"),
    ("mantenimiento de bicicletas", "cadena", "piñón", "freno", "lubricante"),
]
LOCATIONS = ("armario", "cajón", "estante", "casillero", "depósito", "gabinete")


def draft():
    for c, category in enumerate(CATEGORIES):
        for f, (domain, topic, tool, material, spare) in enumerate(DOMAINS):
            family = f"piloto2-{c}-{f}"
            zone = ("America/Lima", "Europe/Madrid", "Pacific/Auckland")[f % 3]
            today = date(2026, 9, 7) + timedelta(days=7 * c + f)
            local = ZoneInfo(zone)
            days = [today - timedelta(days=d) for d in (2, 1, 0)]

            def stamp(day, hour, minute=0, zone_info=local):
                return datetime.combine(day, time(hour, minute), zone_info).isoformat()

            history = []
            sizes = (12, 10, 2)
            for s, count in enumerate(sizes):
                notes = [
                    f"En {domain}, para {topic} dejo {tool} en {LOCATIONS[(f + s) % 6]} {10 + c}.",
                    f"Para {topic} registro otra indicación: {tool} debe ir en"
                    f" {LOCATIONS[(f + s + 2) % 6]} {20 + c}.",
                    f"Quedó pendiente revisar {material} antes de usar {tool}.",
                    f"La revisión de {material} se hará con luz natural en {domain}.",
                    f"Para {topic} reservé la mesa de trabajo durante la mañana.",
                    f"El registro de {topic} incluye una foto del equipo seco.",
                    f"En {domain} alguien dejó una nota sobre {spare} junto a la puerta.",
                    f"El recambio de {spare} se contará al cerrar el inventario.",
                    f"Hay que cotejar la ficha de {topic} con el inventario de {domain}.",
                    f"La lista de {topic} quedó doblada debajo de la carpeta.",
                    f"Vi el {tool} limpio al final de la jornada de {domain}.",
                    f"Marqué el cierre de la sesión de {domain} con la firma de turno.",
                ]
                for i, text in enumerate(notes[:count]):
                    history.append(
                        dict(
                            id=len(history),
                            role=("user", "assistant")[i % 2],
                            session=s,
                            at=stamp(days[s], 8 + c, i),
                            day=days[s].isoformat(),
                            content=f"{text} El acta corresponde a {days[s]:%d/%m} y a {domain}.",
                        )
                    )

            last = sizes[0] - 1
            day = days[1].isoformat()
            specs = [
                [
                    (
                        "¿Cuál fue el primer mensaje de la sesión 1?",
                        [0],
                        dict(session=0, order="asc", limit=1),
                    ),
                    (
                        "¿Qué decía el último mensaje de la sesión 1?",
                        [last],
                        dict(session=0, limit=1),
                    ),
                    (
                        "¿Cuál fue el primer mensaje del asistente en la sesión anterior?",
                        [13],
                        dict(scope="previous", order="asc", role="assistant", limit=1),
                    ),
                    (
                        "¿Qué quedó anotado al inicio de la conversación?",
                        [22],
                        dict(scope="current", order="asc", limit=1),
                    ),
                    (
                        "¿Con qué intervención abrimos la primera sesión?",
                        [0],
                        dict(scope="first", order="asc", limit=1),
                    ),
                ],
                [
                    (
                        f"¿Qué se dijo de {material} ayer?",
                        [14, 15],
                        dict(start_date=day, end_date=day, semantic_query=material),
                    ),
                    (
                        f"¿Qué nota dejó el usuario sobre {spare} anteayer?",
                        [6],
                        dict(
                            start_date=str(days[0]),
                            end_date=str(days[0]),
                            role="user",
                            semantic_query=spare,
                        ),
                    ),
                    (
                        f"¿Qué indicación relacionada con {tool} dejó el asistente hoy?",
                        [23],
                        dict(
                            start_date=str(today),
                            end_date=str(today),
                            role="assistant",
                            semantic_query=tool,
                        ),
                    ),
                    (
                        f"¿Qué decía la nota de la puerta fechada {day}?",
                        [18],
                        dict(start_date=day, end_date=day, semantic_query=spare),
                    ),
                    (
                        f"¿Qué se anotó sobre la foto de {topic} el día previo al de hoy?",
                        [17],
                        dict(start_date=day, end_date=day, semantic_query=topic),
                    ),
                ],
                [
                    (
                        f"En el acta del {days[0]:%d/%m}, ¿dónde dije yo que guardaría {tool}?",
                        [0],
                        dict(session=0, role="user", semantic_query=tool),
                    ),
                    (
                        f"Según tu indicación del {days[1]:%d/%m}, ¿dónde debía ir {tool}?",
                        [13],
                        dict(session=1, role="assistant", semantic_query=tool),
                    ),
                    (
                        f"¿En qué discreparon nuestras instrucciones de guardado de {tool} en la sesión 1?",
                        [0, 1],
                        dict(session=0, semantic_query=tool),
                    ),
                    (
                        f"¿Qué tarea de inventario propusiste para {spare} antes del acta del {days[1]:%d/%m}?",
                        [7],
                        dict(session=0, role="assistant", semantic_query=spare),
                    ),
                    (
                        f"Al hablar de {tool} en la sesión 2, ¿qué registré yo y qué registraste tú?",
                        [12, 13],
                        dict(session=1, semantic_query=tool),
                    ),
                ],
                [
                    (
                        "¿Debajo de qué objeto quedó la lista en el acta entre las otras dos?",
                        [21],
                        dict(session=1, semantic_query=topic),
                    ),
                    (
                        "En el acta más antigua, ¿qué quedó al lado del acceso?",
                        [6],
                        dict(session=0, semantic_query=spare),
                    ),
                    (
                        "¿Cómo quedó autenticado el cierre del acta más antigua?",
                        [11],
                        dict(session=0, semantic_query="firma"),
                    ),
                    (
                        "¿Qué se usaría para iluminar la inspección que figura en el "
                        "acta intermedia?",
                        [15],
                        dict(session=1, semantic_query=material),
                    ),
                    (
                        "¿Hubo un registro visual del equipo en el acta intermedia?",
                        [17],
                        dict(session=1, semantic_query=topic),
                    ),
                ],
                [
                    (
                        f"De la sesión 1, ¿dónde quedaron anotados los dos sitios de guardado de {tool}?",
                        [0, 1],
                        dict(session=0, semantic_query=tool),
                    ),
                    (
                        f"¿Qué se anotó ayer sobre {spare} cerca de la puerta y qué queda por contar?",
                        [18, 19],
                        dict(start_date=day, end_date=day, semantic_query=spare),
                    ),
                    (
                        f"En la sesión anterior, ¿con qué se coteja la ficha de {topic} y dónde quedó la lista?",
                        [20, 21],
                        dict(scope="previous", semantic_query=topic),
                    ),
                    (
                        f"En la sesión 1, ¿a qué hora se reservó la mesa para {topic} y cómo quedó documentado el estado del equipo?",
                        [4, 5],
                        dict(session=0, semantic_query=topic),
                    ),
                    (
                        f"El {day}, ¿qué quedó por revisar antes de usar {tool} y con qué iluminación?",
                        [14, 15],
                        dict(start_date=day, end_date=day, semantic_query=material),
                    ),
                ],
                [
                    (f"¿Qué precio se pactó ayer para {tool}?", [], dict(action="skip")),
                    (
                        f"¿Cuál era el nombre de la compañía de seguros de {domain}?",
                        [],
                        dict(action="skip"),
                    ),
                    (f"¿Dónde se guardó {tool}?", [], dict(action="clarify")),
                    (f"¿Dónde quedó {tool} ayer o anteayer?", [], dict(action="clarify")),
                    (
                        f"¿Qué mensajes hay sobre {topic} en la sesión 9?",
                        [],
                        dict(session=8, semantic_query=topic),
                    ),
                ],
            ][c]
            alternatives = [
                [
                    f"Pásame el primer mensaje del historial de {domain}, en la sesión 1.",
                    f"En la sesión 1 de {domain}, cita el último mensaje.",
                    f"Recupera de la sesión anterior el primer mensaje del asistente sobre {domain}.",
                    f"En lo de {domain}, ¿qué anotamos al inicio de la conversación?",
                    f"¿Cómo empezó la primera sesión de trabajo de {domain}?",
                ],
                [
                    f"Ayer quedaron dos apuntes de {material}. ¿Cuáles eran?",
                    f"Sobre {spare}, busca lo que escribió el usuario anteayer.",
                    f"Hoy el asistente anotó una ubicación para {tool}. ¿Cuál?",
                    f"Revisa el registro {day} y dime qué se dejó junto al acceso.",
                    f"Quiero recuperar la anotación sobre la imagen de {topic} del día anterior.",
                ],
                [
                    f"En el registro más antiguo, ¿qué sitio propuse yo para {tool}?",
                    f"¿Qué lugar recomendaste tú para {tool} en el acta intermedia?",
                    f"En la sesión 1, compara mi indicación y la tuya acerca de dónde poner {tool}.",
                    f"Cuando empezó el inventario, ¿qué recuento de {spare} sugeriste?",
                    f"Para {tool}, identifica las dos ubicaciones y quién dijo cada una en la sesión 2.",
                ],
                [
                    f"En el parte intermedio de {domain}, ¿qué había por encima de la relación doblada?",
                    f"¿Qué objeto de papel apareció junto a la entrada en el parte más antiguo de {domain}?",
                    f"¿Qué comprobante dejó la persona que clausuró el primer registro de {domain}?",
                    f"Según el parte intermedio de {domain}, ¿la inspección requería luz artificial?",
                    f"¿Con qué medio quedó constancia del estado del equipo en el segundo parte de {domain}?",
                ],
                [
                    f"Compara los dos lugares que se mencionaron para guardar {tool} en la sesión 1.",
                    f"De ayer, recupera la observación de la entrada y la tarea de recuento sobre {spare}.",
                    f"Para {topic}, busca en la sesión anterior el objeto del cotejo y el sitio de la lista.",
                    f"En la sesión 1, busca cuándo se usaría la mesa y dónde quedó constancia visual de {topic}.",
                    f"En los apuntes de {day}, identifica qué se inspeccionaría y bajo qué clase de luz.",
                ],
                [
                    f"¿Cuánto costaba {tool} según los mensajes de ayer?",
                    f"Recupera el nombre de la aseguradora encargada de {domain}.",
                    f"¿Qué ubicación confirmamos como definitiva para {tool}?",
                    f"¿Qué ubicación de {tool} se sugirió anteayer o ayer? No recuerdo qué día.",
                    f"Busca referencias a {topic} dentro de la sesión 9.",
                ],
            ][c]
            bank = "inicial" if f < 4 else "alternativa"
            for i, (query, evidence, plan) in enumerate(specs):
                if bank == "alternativa":
                    query = alternatives[i]
                yield dict(
                    id=f"{family}-{i}",
                    family=family,
                    template=f"piloto2-{c}-{bank}-{i}",
                    category=category,
                    query=query,
                    history=history,
                    evidence=evidence,
                    need="evidence"
                    if evidence
                    else "clarify"
                    if plan.get("action") == "clarify"
                    else "absence",
                    plan=plan,
                    sql="",
                    session=2,
                    at=stamp(today, 19),
                    zone=zone,
                    query_origin="draft",
                    annotation_origin="draft",
                )


def grouped(rows):
    # Una plantilla compartida une familias de forma transitiva.
    by_key = defaultdict(set)
    for i, row in enumerate(rows):
        history = digest(serialize(row["history"]))
        for key in (("family", row["family"]), ("template", row["template"]), ("history", history)):
            by_key[key].add(i)
    links = defaultdict(set)
    for indices in by_key.values():
        for i in indices:
            links[i].update(indices)
    seen = set()
    for start in range(len(rows)):
        if start in seen:
            continue
        group, pending = set(), {start}
        while pending:
            i = pending.pop()
            group.add(i)
            pending.update(links[i] - group)
        seen.update(group)
        yield [rows[i] for i in sorted(group)]


def freeze(rows, root):
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Identificadores repetidos")
    for row in rows:
        eligible = {m["id"] for m in before_query(row)}
        if (
            not set(row["evidence"]) <= eligible
            or bool(row["evidence"]) != (row["need"] == "evidence")
            or row["need"] not in {"evidence", "clarify", "absence"}
        ):
            raise ValueError(f"Evidencia o intención inválida en {row['id']}")
        if row["plan"] is not None:
            ReferencePlan.model_validate(row["plan"])

    families = defaultdict(list)
    for group in grouped(rows):
        categories = {row["category"] for row in group}
        if len(categories) != 1:
            raise ValueError("Un grupo cruza categorías")
        families[categories.pop()].append(group)
    splits = defaultdict(list)
    random = Random(SEED)
    for category in CATEGORIES:
        groups = families[category]
        random.shuffle(groups)
        # Selecciona grupos completos aun cuando sus tamaños difieren.
        assignments = {0: ()}
        for i, group in enumerate(groups):
            for count, selected in tuple(assignments.items()):
                if count + len(group) <= 20:
                    assignments.setdefault(count + len(group), (*selected, i))
        if 20 not in assignments or sum(map(len, groups)) != 50:
            raise ValueError(f"No se puede respetar la cuota de {category}")
        for i, group in enumerate(groups):
            name = "development" if i in assignments[20] else "test"
            splits[name].extend(dict(row, split=name) for row in group)

    root.mkdir(parents=True, exist_ok=False)
    manifest = {"seed": SEED, "files": {}}
    for name, items in splits.items():
        data = serialize(items)
        (root / f"{name}.jsonl").write_bytes(data)
        manifest["files"][name] = {"sha256": digest(data), "ids": [item["id"] for item in items]}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))


def load(root, name):
    manifest = json.loads((root / "manifest.json").read_text())
    entry = manifest["files"][name]
    raw = (root / f"{name}.jsonl").read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    if (
        manifest["seed"] != SEED
        or digest(raw) != entry["sha256"]
        or [row["id"] for row in rows] != entry["ids"]
        or Counter(row["category"] for row in rows)
        != dict.fromkeys(CATEGORIES, 20 if name == "development" else 30)
    ):
        raise ValueError(f"Partición inválida: {name}")
    return rows


def audit(root, encoder=None):
    groups = {f"anterior/{name}": read_split(name) for name in QUOTAS}
    groups.update({name: load(root, name) for name in ("development", "test")})
    report = inspect(groups, encoder)
    report["manifest"] = digest((root / "manifest.json").read_bytes())
    report["blocking"] = [
        flag for flag in report["flags"] if {flag[0], flag[2]} & {"development", "test"}
    ]
    return report


def historical():
    for row in read_split("development"):
        history = [dict(m, at=f"{m['day']}T12:{m['id']:02}:00-05:00") for m in row["history"]]
        yield dict(
            row,
            history=history,
            at=f"{row['today']}T19:00:00-05:00",
            zone="America/Lima",
            session=max(m["session"] for m in history),
            need="evidence"
            if row["evidence"]
            else "clarify"
            if row["plan"]["action"] == "clarify"
            else "absence",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    rows = (
        list(map(json.loads, args.annotations.read_text().splitlines()))
        if args.annotations
        else list(draft())
    )
    freeze(rows, args.output)
