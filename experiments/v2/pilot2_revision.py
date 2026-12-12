"""Prepara el corpus revisado automáticamente y conserva el borrador inicial."""

import argparse
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from random import Random

from corpus import SEED
from pilot2_corpus import DOMAINS, draft, freeze


def revise_history(rows, category, family, domain):
    rng = Random(SEED + 31 * category + family)
    by_session = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(dict(row))
    current, ids = [], {}
    for session, items in by_session.items():
        for row in items:
            row["content"] = row["content"].split(" El acta corresponde a")[0]
            row["content"] = re.sub(
                r"Vi el (.+) limpio al final", r"Revisé el estado de \1 al final", row["content"]
            )
            row["content"] = row["content"].replace("El recambio de", "El material vinculado a")
            if row["id"] in (0, 1, 12, 13, 22, 23):
                row["content"] = re.sub(
                    r"(?<= )\d+(?=\.$)", str(rng.randrange(10, 95)), row["content"]
                )
            if category == 3 and row["id"] in (3, 5, 9, 18):
                distractors = {
                    3: f"En {domain} se comprobó la iluminación con una linterna.",
                    5: f"En {domain} quedó constancia del estado en un dibujo a lápiz.",
                    9: f"La relación anterior de {domain} quedó encima de una caja.",
                    18: f"En {domain} quedó un aviso verbal para el turno siguiente.",
                }
                row["content"] = distractors[row["id"]]
        head, tail = [], []
        if category == 0:
            if session == 0:
                head, items, tail = items[:1], items[1:-1], items[-1:]
            if session == 1:
                head, items = items[:2], items[2:]
            if session == 2:
                head, items = items[:1], items[1:]
        rng.shuffle(items)
        for n in range(rng.randint(1, 5)):
            filler = (
                f"En {domain} se reservó el turno {n + 1} para comprobar el cierre del local."
                if n % 2
                else f"Para {domain} queda pendiente verificar el código de acceso "
                f"del turno {n + 2}."
            )
            model = (head or items or tail)[0]
            items.insert(
                rng.randrange(len(items) + 1),
                dict(
                    model,
                    id=None,
                    role=("user", "assistant")[n % 2],
                    content=filler,
                ),
            )
        session_rows = head + items + tail
        origin = min(datetime.fromisoformat(row["at"]) for row in session_rows)
        for n, row in enumerate(session_rows):
            if row["id"] is not None:
                ids[row["id"]] = len(current)
            current.append(
                dict(row, id=len(current), at=(origin + timedelta(minutes=n)).isoformat())
            )
    return current, ids


def revise():
    families = {}
    for row in draft():
        _, category, family, number = row["id"].split("-")
        category, family, number = map(int, (category, family, number))
        domain, _, tool, _, spare = DOMAINS[family]
        if row["family"] not in families:
            families[row["family"]] = revise_history(row["history"], category, family, domain)
        history, ids = families[row["family"]]
        query, plan = row["query"], dict(row["plan"])
        if category == 0 and number == 3:
            query = query.replace("al inicio de la conversación", "al inicio de esta sesión")
        if category == 0 and number == 1:
            plan["order"] = "desc"
        if category == 1 and number == 1 and family < 4:
            query = f"¿Qué comentó el usuario anteayer acerca de {spare}?"
        if category == 1 and number == 3:
            day = plan["start_date"]
            query = (
                f"Según el registro del {day}, ¿sobre qué era la nota de la puerta?"
                if family < 4
                else f"En el registro {day}, recupera el tema del aviso junto al acceso."
            )
            plan["semantic_query"] = "nota junto a la puerta"
        if category == 2 and number == 3 and family >= 4:
            query = f"En el acta más antigua, ¿qué recuento relacionado con {spare} propusiste?"
        if category == 2 and number == 4 and family < 4:
            query = f"En la sesión 2, ¿qué lugar anoté para {tool} y cuál recomendaste tú?"
        if category == 3 and number == 2 and family >= 4:
            query = f"¿Con qué se marcó el cierre del primer registro de {domain}?"
        if category == 3 and number == 3 and family >= 4:
            query = f"Según el parte intermedio de {domain}, ¿con qué luz se haría la inspección?"
        if category == 4 and number == 3 and family < 4:
            query = query.replace("a qué hora", "en qué momento del día")
        if category == 4 and number == 4:
            plan["semantic_query"] = "revisión e iluminación"
        if category == 5 and number == 2:
            query = (
                f"¿Qué ubicación debería comunicar como única para {tool}? No sé qué registro usar."
                if family >= 4
                else f"¿Dónde debo indicar que va {tool} si me piden una sola ubicación "
                "y no sé la sesión?"
            )
        if category == 5 and number == 3:
            query = (
                f"¿Qué ubicación sugirió el asistente para {tool} en el día que busco, "
                "ayer o anteayer? Necesito elegir uno de los dos días."
                if family < 4
                else f"Recupera solo la recomendación de guardado de {tool} del día correcto. "
                "Tengo dos fechas posibles, ayer y anteayer, y no sé cuál usaron."
            )
        yield dict(
            row,
            history=history,
            evidence=[ids[key] for key in row["evidence"]],
            query=query,
            plan=plan,
            annotation_origin="automated-review",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    freeze(list(revise()), parser.parse_args().output)
