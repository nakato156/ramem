"""Genera las historias sintéticas de RaMem, con etiqueta por construcción.

Uso, desde la raíz del repositorio:
    python experiments/slm-finetune/generate.py plan <corte> <historias> [semilla]
    python experiments/slm-finetune/generate.py generate <corte> [modelo]   # opus, gpt-…, deepseek-… o mix

La cita se comprueba por código contra el mensaje que la contiene. Las variantes de una misma
historia (responder, abstenerse, aclarar) se derivan quitando o añadiendo mensajes.
"""

# ruff: noqa: E501 (las instrucciones al generador son texto largo)
import json
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

SPEC = yaml.safe_load(Path(__file__).with_name("spec-v4.yaml").read_text())
ROOT = Path("data/interim/v4")
GAPS = (1, 1, 2, 3, 5, 7, 14, 30, 60)  # días entre sesiones


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


def pick(rng, weights):
    return rng.choices(list(weights), list(weights.values()))[0]


def allocate(weights, n):
    """Reparto proporcional exacto, para que un piloto pequeño cubra todos los fenómenos."""
    total = sum(weights.values())
    exact = {k: n * w / total for k, w in weights.items()}
    counts = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: counts[k] - exact[k])[: n - sum(counts.values())]:
        counts[k] += 1
    return [k for k, c in counts.items() for _ in range(c)]


def plan(split, n, seed=0):
    rng = random.Random(f"{SPEC['seed']}:{split}:{seed}")
    names = allocate({k: v["rows"] for k, v in SPEC["phenomena"].items()}, n)
    rng.shuffle(names)
    specs = []
    for i, name in enumerate(names):
        ph = SPEC["phenomena"][name]
        evidence = rng.randint(*ph["evidence"])
        rival = ph.get("absent", True) and rng.random() < SPEC["clarify_share"]
        low, high = SPEC["visible"]
        # Se quita y se añade por turnos (persona + asistente): hacen falta turnos de relleno de sobra.
        visible = max(
            int(rng.triangular(low, high + 1, low + 3)) // 2 * 2, 2 * (evidence + rival + 1)
        )
        start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(
            days=rng.randrange(300), hours=rng.randrange(7, 23), minutes=rng.randrange(60)
        )
        sessions = [start]
        for _ in range(rng.randint(*ph["sessions"]) - 1):
            sessions.append(
                sessions[-1] + timedelta(days=rng.choice(GAPS), minutes=rng.randrange(-240, 240))
            )
        spec = dict(
            id=f"{split}-{seed}-{i:04d}",
            phenomenon=name,
            language=pick(rng, SPEC["languages"]),
            occupation=rng.choice(SPEC["occupations"]),
            region=rng.choice(SPEC["regions"]),
            style=pick(rng, SPEC["styles"]),
            topic=rng.choice(SPEC["topics"]),
            messages=visible + 2 * evidence,
            sessions=[s.isoformat() for s in sessions],
            evidence=evidence,
            role=ph.get("role", "user"),
            position=rng.choice(["al principio", "hacia la mitad", "cerca del final"]),
            long=ph.get("long", False) or rng.random() < SPEC["long_share"],
            rival=rival,
            recent=ph.get("recent", False) or rng.random() < SPEC["recent_share"],
            asking=rng.choice(SPEC["asking"]),
            abstention=rng.choice(SPEC["abstention"]),
        )
        specs.append(spec)
    write(ROOT / split / "specs.jsonl", specs)
    print(len(specs), Counter(s["phenomenon"] for s in specs))


LANGUAGE = dict(
    es="Todo en español.",
    en="Everything in English (conversation, question and answers).",
    mixed=(
        "Mezcla de idiomas: la persona alterna español e inglés a lo largo de toda la conversación, a veces dentro "
        "del mismo mensaje, como alguien bilingüe. La pregunta final va en uno de los dos, sin que sea un cambio "
        "brusco respecto a cómo venía escribiendo. answer, absent_answer y clarify_answer van en el idioma de la pregunta."
    ),
)
FORMAT = (
    '{"messages":[{"session":1,"role":"user","content":"..."}],"question":"...","answer":"...",'
    '"evidence":[{"message":3,"quote":"...","value":"..."}],"absent_answer":"...",'
    '"rival":{"after":4,"content":"...","reply":"..."},"clarify_answer":"..."}'
)


def task(spec):
    brief = SPEC["phenomena"][spec["phenomenon"]]["brief"]
    author = "el asistente" if spec["role"] == "assistant" else "la persona"
    parts = [
        "Escribe una conversación ficticia entre una persona y su asistente de inteligencia artificial. "
        "Servirá para entrenar un sistema de memoria conversacional. Devuelve solo un objeto JSON, sin texto alrededor.",
        f"PERSONA: {spec['occupation']}, de {spec['region']}. Forma de escribir: {spec['style']}.",
        f"TEMA PRINCIPAL: {spec['topic']}. Puede mezclar otros asuntos de su vida.",
        f"IDIOMA: {LANGUAGE[spec['language']]}",
        f"SESIONES: {len(spec['sessions'])}, que empiezan en estas fechas (UTC): {', '.join(spec['sessions'])}. "
        "La pregunta final se hace después del último mensaje. Usa todas las sesiones, en orden.",
        f"MENSAJES: exactamente {spec['messages']} en total, numerados desde 1. Alternan siempre persona y asistente: "
        "cada sesión empieza con un mensaje de la persona y termina con una respuesta del asistente. Cada respuesta "
        "contesta solo al mensaje inmediatamente anterior.",
        f"SITUACIÓN: {brief}",
        f"EVIDENCIA: exactamente {spec['evidence']} mensaje(s) de evidencia, escrito(s) por {author}, "
        f"situado(s) {spec['position']} de la conversación.",
    ]
    if spec["long"]:
        parts.append(
            "LARGO: al menos un mensaje supera los 500 caracteres y los demás varían mucho de tamaño."
        )
    parts.append(
        "REGLAS:\n"
        "- Suena a conversación real: la persona pide ayuda, cuenta cosas, cambia de tema. Nada de fichas ni frases de plantilla.\n"
        "- La persona escribe como en un chat. En español NUNCA abre con «¿» ni «¡» (solo cierra: «es mucho?», a veces "
        "exagera: «en serio????»), usa pocas comas (algunas sí) y no cuida la puntuación. Esto vale también para question. "
        "El asistente sí escribe con ortografía completa.\n"
        "- Longitud realista y variada: la persona mezcla mensajes de una línea con otros de 3 a 6 frases donde cuenta "
        "contexto; el asistente responde con detalle útil (3 a 8 frases, a veces una lista). Nada de respuestas de una sola frase seguidas.\n"
        "- El dato que responde la pregunta aparece SOLO en los mensajes de evidencia. Nadie lo repite ni lo insinúa "
        "en otro mensaje. Si se quitan esos mensajes, la pregunta no se puede responder con el resto.\n"
        "- Los demás mensajes tratan el mismo asunto y asuntos vecinos, con datos parecidos pero distintos "
        "(otro objeto, otra fecha, otra persona) que sirven de distractores.\n"
        f"- question: como la haría esa persona tiempo después, con sus palabras y su forma de escribir. Forma: {spec.get('asking', 'directa')}. Sin copiar "
        "la frase original y sin mencionar números de mensaje.\n"
        "- answer: frase breve y natural en el idioma de la pregunta, que contiene el dato. No añade nada que la "
        "cita no diga: ni horas, ni cifras, ni que algo ya ocurrió si el mensaje solo lo anuncia.\n"
        "- evidence: por cada mensaje de evidencia, su número, quote (fragmento copiado carácter por carácter de ese "
        "mensaje: la cláusula que respalda TODO lo que afirma answer, incluidas fechas y horas; no una palabra suelta) y value (el dato exacto más "
        "corto, que aparece literal dentro de quote).\n"
        "- absent_answer: lo que diría el asistente si NO existieran los mensajes de evidencia. Dice qué dato "
        "concreto no consta. No usa nada que solo aparezca en los mensajes de evidencia (ni nombres), no afirma "
        "hechos que el resto no diga, no inventa ni sugiere un valor. Además, parte del resto de mensajes puede "
        f"faltar: no dependas de nombres o cifras de un único mensaje. Forma: {spec.get('abstention', 'breve y directa')}.\n"
        + (
            "- rival: un mensaje extra de la persona que introduce un segundo referente al que la MISMA pregunta podría "
            "aludir (otra mascota, otro proyecto, otra cita del mismo tipo, con su propio dato). after es el número del "
            "mensaje del asistente tras el que se inserta, y reply es la respuesta breve del asistente a ese mensaje. Con rival presente, la pregunta es ambigua; sin él, no lo es.\n"
            "La pregunta no lleva ninguna marca que ya elija uno (nombre propio, «la primera vez», «el de mi casa»).\n"
            "- clarify_answer: pregunta breve del asistente que nombra los dos referentes posibles usando solo "
            "palabras de la pregunta, de los mensajes de evidencia y del rival."
            if spec["rival"]
            else "- rival y clarify_answer: null."
        )
    )
    parts.append(f"FORMATO:\n{FORMAT}")
    return "\n\n".join(parts)


def say(text, model):
    """Texto de respuesta de un modelo: Claude por su CLI, DeepSeek por su API (clave en .env)."""
    if model.startswith("gpt"):
        return codex(text, model)
    if model.startswith("deepseek"):
        from urllib.request import Request, urlopen

        key = (
            re.search(r"^DEEPSEEK_API_KEY=(\S+)", Path(".env").read_text(), re.M)
            .group(1)
            .strip("\"'")
        )
        body = dict(model=model, messages=[dict(role="user", content=text)])
        request = Request(
            "https://api.deepseek.com/chat/completions",
            json.dumps(body).encode(),
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urlopen(request, timeout=900) as reply:
            return json.load(reply)["choices"][0]["message"]["content"] or ""
    result = subprocess.run(
        ["claude", "-p", "--model", model, "--no-session-persistence", "--tools", ""],
        input=text, text=True, capture_output=True, cwd="/tmp", timeout=900,
    )  # fmt: skip
    return result.stdout or result.stderr


def codex(text, model="gpt-6.1-terra"):
    import tempfile

    with tempfile.NamedTemporaryFile("r", suffix=".txt") as out:
        subprocess.run(
            ["codex", "exec", "-m", model, "-c", "model_reasoning_effort=medium", "-s", "read-only",
             "--skip-git-repo-check", "-o", out.name, "-"],
            input=text, text=True, capture_output=True, cwd="/tmp", timeout=1800,
        )  # fmt: skip
        return out.read()


def ask(text, model):
    out = say(text, model)
    if "{" not in out:
        raise ValueError(f"Sin JSON: {out.strip()[:200]}")
    return json.loads(out[out.index("{") : out.rindex("}") + 1])


def check(spec, story):
    """Comprueba la etiqueta por construcción. Devuelve la historia normalizada o lanza ValueError."""
    messages = story["messages"]
    if len(messages) != spec["messages"]:
        raise ValueError(f"mensajes: {len(messages)} en vez de {spec['messages']}")
    order = [m["session"] for m in messages]
    if order != sorted(order) or set(order) != set(range(1, len(spec["sessions"]) + 1)):
        raise ValueError("sesiones fuera de orden o sin usar")
    if any(m["role"] not in ("user", "assistant") or not m["content"].strip() for m in messages):
        raise ValueError("rol o contenido inválido")
    turns = [
        (a["role"], b["role"], a["session"] == b["session"])
        for a, b in zip(messages[::2], messages[1::2], strict=False)
    ]
    if len(messages) % 2 or set(turns) != {("user", "assistant", True)}:
        raise ValueError("los mensajes no alternan persona y asistente dentro de cada sesión")
    typed = [m["content"] for m in messages if m["role"] == "user"] + [story.get("question") or ""]
    if any("¿" in x or "¡" in x for x in typed):
        raise ValueError("la persona usa signos de apertura (¿ ¡), que nadie escribe en un chat")
    if spec["long"] and max(len(m["content"]) for m in messages) <= 500:
        raise ValueError("falta el mensaje largo")
    evidence = sorted(story["evidence"], key=lambda e: e["message"])
    numbers = [e["message"] for e in evidence]
    if len(set(numbers)) != spec["evidence"] or len(numbers) != spec["evidence"]:
        raise ValueError("número de evidencias distinto del pedido")
    for e in evidence:
        text = messages[e["message"] - 1]
        if text["role"] != spec["role"]:
            raise ValueError("evidencia escrita por el autor equivocado")
        if not e["quote"].strip() or e["quote"] not in text["content"]:
            raise ValueError("cita no literal")
        if e["value"].casefold() not in e["quote"].casefold():
            raise ValueError("el dato no está en la cita")
        value = norm(e["value"])
        if any(value in norm(m["content"]) for i, m in enumerate(messages, 1) if i not in numbers):
            raise ValueError("el dato aparece fuera de la evidencia")
    for key in ("question", "answer", "absent_answer"):
        if not isinstance(story[key], str) or not story[key].strip():
            raise ValueError(f"falta {key}")
    rival = story.get("rival") if spec["rival"] else None
    if spec["rival"]:
        if (
            not rival
            or not rival["content"].strip()
            or not (rival.get("reply") or "").strip()
            or not (story.get("clarify_answer") or "").strip()
        ):
            raise ValueError("falta el rival o la aclaración")
        if not 1 <= rival["after"] <= len(messages):
            raise ValueError("posición del rival inválida")
    story = dict(story, evidence=evidence, rival=rival)
    variants(spec, story)
    return story


def norm(text):
    return " " + re.sub(r"\W+", " ", text.casefold()).strip() + " "


def supported(story, language):
    """La respuesta contiene cada dato citado. En idioma mixto el dato puede estar traducido: no se exige."""
    return language == "mixed" or all(
        norm(e["value"]) in norm(story["answer"]) for e in story["evidence"]
    )


def generate(split, model="opus"):
    done = ROOT / split / "stories"
    failed = ROOT / split / "rejected"
    done.mkdir(parents=True, exist_ok=True)
    failed.mkdir(exist_ok=True)

    def one(spec):
        if (done / f"{spec['id']}.json").exists():
            return
        # «mix» alterna dos generadores de familias distintas según el número de la historia.
        writer = ("opus", "gpt-6.1-terra")[int(spec["id"][-4:]) % 2] if model == "mix" else model
        error = ""
        for _ in range(2):  # un reintento con el motivo del rechazo
            try:
                story = check(spec, ask(task(spec) + error, writer))
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                OSError,
                subprocess.TimeoutExpired,
            ) as e:
                error = f"\n\nEl intento anterior se rechazó por: {e}. Corrígelo."
                continue
            story["writer"] = writer
            (done / f"{spec['id']}.json").write_text(json.dumps(story, ensure_ascii=False))
            print(spec["id"], "ok", flush=True)
            return
        (failed / f"{spec['id']}.txt").write_text(error)
        print(spec["id"], "RECHAZADA", error.strip(), flush=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, lines(ROOT / split / "specs.jsonl")))


CALENDAR = {
    x[:3]
    for x in [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
}


def plain(text):
    """Como norm, sin tildes: la gente escribe «hernan» y el asistente «Hernán»."""
    import unicodedata

    return norm(
        "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    )


def specifics(text):
    """Cifras y nombres propios de un texto: lo que debe constar en lo que la fila muestra."""
    names = set()
    for sentence in re.split(r"[.!?¿¡:;]+\s*", text):
        names.update(w for w in re.findall(r"\w+", sentence)[1:] if w[0].isupper() and len(w) > 2)
    # Los días y meses en inglés llevan mayúscula y pueden salir de la fecha del mensaje.
    names = {plain(n).strip() for n in names if n[:3].casefold() not in CALENDAR}
    return set(re.findall(r"\d+", text)), names


def grounded(row):
    """El texto esperado no usa cifras ni nombres que la fila no muestra."""
    target = row["target"]
    numbers, names = specifics(target["answer"])
    messages = row["messages"]
    shown = plain(" ".join([row["question"], *(m["content"] + " " + m["at"] for m in messages)]))
    if row["language"] != "mixed" and any(f" {n} " not in shown for n in names):
        return False  # en idioma mixto un nombre puede estar traducido
    if target["action"] == "answer":
        if row["phenomenon"] == "aggregate":
            return True  # un total o un conteo no aparece literal en las citas
        # Toda cifra de la respuesta está en la cita, en la pregunta o en la fecha del mensaje citado.
        cited = [e["quote"] + " " + messages[e["message"] - 1]["at"] for e in target["evidence"]]
        shown = plain(" ".join([row["question"], *cited]))
    return all(f" {int(n)} " in re.sub(r"\b0+(\d)", r"\1", shown) for n in numbers)


def variants(spec, story):
    """Tres filas de la misma historia con el mismo número de mensajes visibles.

    Retirar relleno puede dejar sin respaldo un nombre que el texto esperado menciona. Se prueban
    varios repartos y se usa el primero en el que las tres filas quedan respaldadas.
    """
    for attempt in range(20):
        found = list(_variants(spec, story, random.Random(f"{spec['id']}:{attempt}")))
        if all(map(grounded, found)):
            return found
    raise ValueError(
        "answer, absent_answer o clarify_answer usan cifras o nombres que la fila no muestra: "
        + "; ".join(r["category"] for r in found if not grounded(r))
    )


def _variants(spec, story, rng):
    messages = [dict(m, id=str(i)) for i, m in enumerate(story["messages"], 1)]
    cited = {str(e["message"]): e["quote"] for e in story["evidence"]}
    # Se quita y se añade por turnos completos (persona + asistente): así no queda ninguna respuesta
    # a un mensaje que la fila no muestra, y el reparto de autores es igual en las tres variantes.
    turns = [messages[i : i + 2] for i in range(0, len(messages), 2)]
    evidence = {(int(i) - 1) // 2 for i in cited}
    fillers = [i for i in range(len(turns)) if i not in evidence]
    rng.shuffle(fillers)
    size = len(messages) - 2 * len(evidence)
    starts = [datetime.fromisoformat(s) for s in spec["sessions"]]
    plans = [
        ("answer", story["answer"], cited, set(fillers[: len(evidence)])),
        ("insufficient", story["absent_answer"], {}, evidence),
    ][: 1 + SPEC["phenomena"][spec["phenomenon"]].get("absent", True)]
    rival = story["rival"]
    if rival:
        session = messages[rival["after"] - 1]["session"]
        extra = [
            dict(id="r", session=session, role="user", content=rival["content"]),
            dict(id="s", session=session, role="assistant", content=rival["reply"]),
        ]
        plans.append(("clarify", story["clarify_answer"], {}, set(fillers[: len(evidence) + 1])))
    for action, answer, quotes, dropped in plans:
        kept = [m for i, turn in enumerate(turns) if i not in dropped for m in turn]
        if action == "clarify":
            end = (rival["after"] + 1) // 2 * 2  # último mensaje del turno que contiene «after»
            at = next((i for i, m in enumerate(kept) if int(m["id"]) > end), len(kept))
            kept[at:at] = extra
        assert len(kept) == size, (spec["id"], action)
        position = Counter()
        rows = []
        for sequence, m in enumerate(kept, 1):
            position[m["session"]] += 1
            rows.append(
                dict(
                    id=m["id"],
                    session=str(m["session"]),
                    sequence=sequence,
                    role=m["role"],
                    content=m["content"],
                    recent=spec["recent"] and m["session"] == len(starts),
                    at=(
                        starts[m["session"] - 1] + timedelta(minutes=2 * position[m["session"]])
                    ).isoformat(),
                )
            )
        yield dict(
            id=f"v4:{spec['id']}:{action}",
            source="v4-story",
            language=spec["language"],
            family=f"v4:{spec['id']}",
            phenomenon=spec["phenomenon"],
            question=story["question"],
            category=action,
            messages=rows,
            target=dict(
                action=action,
                answer=answer,
                evidence=[
                    dict(message=i, quote=quotes[m["id"]])
                    for i, m in enumerate(rows, 1)
                    if m["id"] in quotes
                ],
            ),
        )


if __name__ == "__main__":
    command, split, *args = sys.argv[1:]
    if command == "plan":
        plan(split, *map(int, args))
    else:
        dict(generate=generate)[command](split, *args)
