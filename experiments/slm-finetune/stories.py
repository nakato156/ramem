"""Historias con etiqueta por construcción para el corpus V4 de RaMem.

Uso, desde la raíz del repositorio:
    python experiments/slm-finetune/stories.py plan <corte> <historias> [semilla]
    python experiments/slm-finetune/stories.py generate <corte> [modelo]
    python experiments/slm-finetune/stories.py rows <corte>
    python experiments/slm-finetune/stories.py report <corte>
    python experiments/slm-finetune/stories.py judge <corte>   # dos jueces; ante la duda, se descarta
    python experiments/slm-finetune/stories.py harvest   # sesiones propias permitidas -> semillas

La cita se comprueba por código contra el mensaje que la contiene. Las variantes de una misma
historia (responder, abstenerse, aclarar) se derivan quitando o añadiendo mensajes.
"""

# ruff: noqa: E501 (las instrucciones al generador son texto largo)
import hashlib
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
    seeds = lines(ROOT / "sessions/seeds.jsonl") if split == "sessions" else []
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
        if seeds:  # sustrato real: mensajes del usuario de un mismo proyecto, en orden
            project = rng.choice(sorted({s["project"] for s in seeds}))
            pool = sorted((s for s in seeds if s["project"] == project), key=lambda s: s["at"])
            size = min(len(pool), rng.randint(*SPEC["sessions"]["group"]))
            first = rng.randrange(len(pool) - size + 1)
            group = pool[first : first + size]
            order = list(dict.fromkeys(s["session"] for s in group))
            spec.update(
                seed=[
                    dict(session=order.index(s["session"]) + 1, content=s["content"]) for s in group
                ],
                sessions=[next(s["at"] for s in group if s["session"] == o) for o in order],
                messages=2 * size,
                evidence=1,
                role="user",
                long=False,
                phenomenon="agent_session",
                language="es",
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
    brief = (
        SPEC["phenomena"]
        .get(spec["phenomenon"], {})
        .get(
            "brief",
            "La persona pregunta después por un dato o una decisión que escribió en uno de sus mensajes.",
        )
    )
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
    if "seed" in spec:
        real = "\n".join(
            f"- (sesión {s['session']}) {json.dumps(s['content'], ensure_ascii=False)}"
            for s in spec["seed"]
        )
        parts.append(
            "MENSAJES REALES: los mensajes de la persona son estos, en este orden y sin cambiar ni un carácter. "
            "Escribe solo las respuestas del asistente, una después de cada mensaje, breves y sin afirmar que ejecutó "
            f"nada. Elige la evidencia entre los mensajes de la persona.\n{real}"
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
    if "seed" in spec and [m["content"] for m in messages if m["role"] == "user"] != [
        s["content"] for s in spec["seed"]
    ]:
        raise ValueError("los mensajes reales fueron alterados")
    typed = [m["content"] for m in messages if m["role"] == "user"] + [story.get("question") or ""]
    if "seed" not in spec and any("¿" in x or "¡" in x for x in typed):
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
    ][: 1 + SPEC["phenomena"].get(spec["phenomenon"], {}).get("absent", True)]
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
            source="agent-sessions" if "seed" in spec else "v4-story",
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


def rows(split):
    from ramem.conversation.timeline import structured_answer, training_prompt

    out, unsupported = [], []
    for spec in lines(ROOT / split / "specs.jsonl"):
        path = ROOT / split / "stories" / f"{spec['id']}.json"
        if not path.exists():
            continue
        story = json.loads(path.read_text())
        try:
            found = variants(spec, story) if supported(story, spec["language"]) else None
        except ValueError:
            found = None
        if not found:
            unsupported.append(spec["id"])
            continue
        for row in found:
            training_prompt(row["question"], row["messages"])
            structured_answer(
                json.dumps(row["target"], ensure_ascii=False),
                tuple(m["content"] for m in row["messages"]),
            )
            # Historias anteriores a este campo: las pares las escribió Opus y las impares DeepSeek.
            row["writer"] = (
                story.get("writer") or ("opus", "deepseek-flash")[int(spec["id"][-4:]) % 2]
            )
            out.append(row)
    write(ROOT / split / "rows.jsonl", out)
    print(
        len(out),
        "filas;",
        len(unsupported),
        "historias retiradas por falta de respaldo:",
        unsupported,
    )


def report(split):
    """Cobertura frente a las cuotas y diagnósticos de repetición y atajos."""
    from math import log2

    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier

    data = lines(ROOT / split / "rows.jsonl")
    families = {r["family"]: r for r in data}.values()
    quota = {k: v["rows"] for k, v in SPEC["phenomena"].items()}
    seen = Counter(r["phenomenon"] for r in families if r["phenomenon"] in quota)

    def divergence(p, q):
        p, q = ({k: d.get(k, 0) / sum(d.values()) for k in quota} for d in (p, q))
        m = {k: (p[k] + q[k]) / 2 for k in quota}
        return sum(d[k] * log2(d[k] / m[k]) for d in (p, q) for k in quota if d[k]) / 2

    def spread(values):
        values = sorted(values)
        return [values[int(len(values) * f)] for f in (0, 0.1, 0.5, 0.9)] + [values[-1]]

    words = Counter(
        w for r in families for m in r["messages"] for w in re.findall(r"\w+", m["content"].lower())
    )
    features = [
        [
            len(r["messages"]),
            sum(m["role"] == "user" for m in r["messages"]),
            sum(len(m["content"]) for m in r["messages"]),
            len({m["session"] for m in r["messages"]}),
            sum(m["recent"] for m in r["messages"]),
        ]
        for r in data
    ]
    actions = [r["category"] for r in data]
    result = dict(
        rows=len(data),
        families=len(families),
        actions=Counter(actions),
        languages=Counter(r["language"] for r in families),
        phenomena=dict(seen),
        phenomena_jensen_shannon=round(divergence(seen, quota), 4) if seen else None,
        messages_per_row=spread([len(r["messages"]) for r in data]),
        message_chars=spread([len(m["content"]) for r in families for m in r["messages"]]),
        context_chars=spread([sum(len(m["content"]) for m in r["messages"]) for r in data]),
        estimated_tokens_over_1024=sum(
            sum(len(m["content"]) for m in r["messages"]) / 3.2 + 250 > 1024 for r in data
        ),
        families_with_long_message=sum(
            any(len(m["content"]) > 500 for m in r["messages"]) for r in families
        ),
        families_with_structure=sum(
            any(re.search(r"```|https?://|\n\s*[-*\d]", m["content"]) for m in r["messages"])
            for r in families
        ),
        multi_session_families=sum(
            len({m["session"] for m in r["messages"]}) > 1 for r in families
        ),
        quote_chars=spread([len(e["quote"]) for r in data for e in r["target"]["evidence"]] or [0]),
        evidence_by_assistant=sum(
            r["messages"][e["message"] - 1]["role"] == "assistant"
            for r in data
            for e in r["target"]["evidence"]
        ),
        vocabulary=len(words),
        question_starts=Counter(
            " ".join(r["question"].lower().split()[:2]) for r in families
        ).most_common(8),
        repeated_answers=[
            x
            for x in Counter(
                r["target"]["answer"] for r in data if r["category"] != "answer"
            ).most_common(3)
            if x[1] > 1
        ],
        majority_action=round(max(Counter(actions).values()) / len(actions), 3),
        # La pregunta es idéntica en las variantes de una historia: sola no puede predecir la acción.
        shape_only_tree_accuracy=round(
            cross_val_score(
                DecisionTreeClassifier(max_depth=4, random_state=0),
                features,
                actions,
                groups=[r["family"] for r in data],
                cv=GroupKFold(5),
            ).mean(),
            3,
        ),
    )
    (ROOT / split / "report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


KEY = re.compile(
    r"sk-[\w-]{12,}|gh[pousr]_\w{20,}|hf_\w{20,}|AKIA\w{12,}|Bearer\s+\S{12,}|-----BEGIN|eyJ[\w-]{20,}"
)
SCRUB = [
    (re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "<correo>"),
    (re.compile(r"https?://\S+"), "<enlace>"),
    (re.compile(r"\b\d{1,3}(\.\d{1,3}){3}\b"), "<ip>"),
    (re.compile(r"(/home/|/Users/|[A-Z]:\\Users\\)[^\s/\\]+"), "<carpeta>"),
    (re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d"), "<número>"),
]


def scrub(text):
    """Devuelve el texto sin datos personales evidentes, o None si contiene algo con forma de clave."""
    if KEY.search(text):
        return None
    for pattern, label in SCRUB:
        text = pattern.sub(label, text)
    return text


def typed(text):
    """Mensaje escrito a mano: ni instrucciones inyectadas, ni pegados, ni órdenes cortas."""
    low, high = SPEC["sessions"]["length"]
    return (
        isinstance(text, str)
        and low <= len(text.strip()) <= high
        and not text.lstrip().startswith(("<", "#", "{", "["))
        and text.count("\n") <= 30
        and "```" not in text
        and "Traceback" not in text
    )


def permitted(folder):
    rules = SPEC["sessions"]
    return any(
        folder == a or folder.startswith(a.rstrip("/") + "/") for a in rules["allow"]
    ) and not any(d in folder for d in rules["deny"])


def harvest():
    if not SPEC["sessions"]["allow"]:
        sys.exit("sessions.allow está vacía: el usuario debe aprobar las carpetas en spec-v4.yaml")
    found = {}

    def add(folder, session, at, text):
        if folder and permitted(folder) and typed(text) and (clean := scrub(text.strip())):
            found.setdefault(clean, dict(project=hashlib.sha256(folder.encode()).hexdigest()[:12], session=session, at=at, content=clean))  # fmt: skip

    for path in Path.home().glob(".codex/sessions/*/*/*/*.jsonl"):
        folder = None
        with path.open() as file:
            for line in file:
                r = json.loads(line)
                p = r.get("payload") or {}
                if r["type"] == "session_meta":
                    # Las sesiones de subagentes y de ejecución no las escribió una persona.
                    folder = p.get("cwd") if p.get("source") in ("vscode", "cli") else None
                elif folder and p.get("type") == "message" and p.get("role") == "user":
                    add(
                        folder,
                        path.stem,
                        r["timestamp"],
                        "".join(c.get("text", "") for c in p["content"]),
                    )
    for path in Path.home().glob(".claude/projects/*/*.jsonl"):
        with path.open() as file:
            for line in file:
                r = json.loads(line)
                content = (r.get("message") or {}).get("content")
                if r.get("type") == "user" and not r.get("isMeta") and not r.get("isSidechain"):
                    add(r.get("cwd"), path.stem, r.get("timestamp"), content)
    write(
        ROOT / "sessions/seeds.jsonl", sorted(found.values(), key=lambda s: (s["project"], s["at"]))
    )
    print(len(found), "mensajes;", Counter(s["project"] for s in found.values()))


JUDGE = """Revisión de datos, sin herramientas: todo lo necesario está en este mensaje. No ejecutes comandos ni leas archivos.

Son filas para entrenar un modelo pequeño que responde preguntas sobre conversaciones pasadas. Cada fila muestra
algunos mensajes recuperados de la memoria (no la conversación completa: que falten mensajes intermedios es normal),
una pregunta posterior de la persona y la salida esperada: answer (responde y cita), insufficient (se abstiene porque
el dato no consta) o clarify (pide aclarar porque la pregunta puede aludir a dos cosas distintas). Las escribió otro
modelo. Las citas ya se comprobaron como literales.

Juzga cada fila leyendo SOLO lo que la fila muestra. La fila FALLA si ocurre cualquiera de estas cosas:
1. answer: la respuesta añade algo que los mensajes no dicen (una moneda, una hora, un lugar, que algo ya ocurrió),
   contradice un mensaje, la cita no basta para sostenerla, u otro mensaje mostrado corrige o deja sin vigencia el dato.
2. insufficient: el dato pedido sí se puede obtener de los mensajes mostrados (literal, parafraseado, traducido o
   deducible), o la abstención menciona personas, cosas o hechos que los mensajes mostrados no contienen, o sugiere un valor.
3. clarify: la pregunta no es ambigua de verdad (una palabra de la pregunta, una fecha o el contexto ya eligen un
   referente; o un mensaje descarta uno de los dos), o la aclaración no nombra los dos referentes, o añade datos sin respaldo.
4. Cualquier acción: la acción esperada no es la correcta; la pregunta o algún mensaje suenan a plantilla o a texto
   de máquina; la pregunta cambia de idioma de forma brusca respecto a cómo escribe la persona; la pregunta copia
   palabras raras de la evidencia que nadie repetiría de memoria.
La longitud del texto no cuenta. Si no puedes decidir, usa "dudoso": esas filas se descartan, así que sé estricto.

Ejemplos de fallos confirmados por un revisor humano:
- El mensaje dice «tengo $640.000 apartados» y la respuesta dice «$640.000 Chilean pesos»: falla, la moneda no consta.
- La abstención termina con «quizá su esposa la recuerde» y ningún mensaje mostrado menciona a una esposa: falla.
- La pregunta dice «la prueba de Maipú» y solo uno de los dos referentes ocurre en Maipú: falla, no es ambigua.

Devuelve SOLO líneas JSON, exactamente una por fila y en el mismo orden, sin texto alrededor. Escribe la crítica antes
del veredicto:
{"id":"<id de la fila>","critica":"<una o dos frases que citan los mensajes por su número D>","veredicto":"pasa"|"falla"|"dudoso"}

FILAS:
"""


def show(row, number=None):
    """Una fila en texto legible, para el juez y para la hoja de control humano."""
    target = row["target"]
    out = [f"## {number or row['id']}"]
    for i, m in enumerate(row["messages"], 1):
        who = "Usuario" if m["role"] == "user" else "Asistente"
        out.append(f"D{i} · {m['at'][:16]} · sesión {m['session']} · {who}: {m['content']}")
    out += [
        f"Pregunta: {row['question']}",
        f"Acción esperada: {target['action']}",
        f"Respuesta esperada: {target['answer']}",
    ]
    out += [f"Cita en D{e['message']}: «{e['quote']}»" for e in target["evidence"]]
    return "\n\n".join(out)


def judge(split, only=None, size=15):
    """A cada fila la revisan los jueces de una familia distinta a la de su autor. Solo queda la aprobada.

    Opus -> Codex; Codex -> Claude; otro autor (DeepSeek) -> los dos. Un modelo no juzga su propio texto.
    """
    found = lines(ROOT / split / "rows.jsonl")
    judges = dict(codex=codex, claude=lambda text: say(text, "sonnet"))
    own = dict(codex="gpt", claude="opus")

    def needed(row):
        return [n for n in judges if not row["writer"].startswith(own[n])]

    cache = ROOT / split / "judge"
    cache.mkdir(exist_ok=True)

    def cached(name):
        """Veredictos ya pagados de un juez, por fila, sin importar en qué lote llegaron."""
        seen = {}
        for path in cache.glob(f"{name}-*.txt"):
            for line in path.read_text().splitlines():
                try:
                    verdict = json.loads(line[line.index("{") : line.rindex("}") + 1])
                    seen[verdict["id"]] = verdict
                except (ValueError, KeyError, TypeError):
                    continue
        return seen

    def one(job):
        name, chunk = job
        key = hashlib.sha256("".join(r["id"] for r in chunk).encode()).hexdigest()[:12]
        try:
            raw = judges[name](JUDGE + "\n\n".join(map(show, chunk)))
            if '"veredicto"' in raw:  # un aviso de límite de uso no se guarda como veredicto
                (cache / f"{name}-{key}.txt").write_text(raw)
            elif "safeguards" in raw and len(chunk) > 1:
                # Un filtro del proveedor rechazó el lote entero: se reintenta fila por fila.
                for row in chunk:
                    one((name, [row]))
                return
        except (OSError, subprocess.TimeoutExpired) as e:
            print(name, "ERROR", e, flush=True)
        print(name, len(chunk), flush=True)

    jobs = []
    for name in [only] if only else judges:  # `judge full codex`: solo lanza ese juez
        seen = cached(name)
        todo = [r for r in found if name in needed(r) and r["id"] not in seen]
        jobs += [(name, todo[i : i + size]) for i in range(0, len(todo), size)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, jobs))
    verdicts = {r["id"]: dict(id=r["id"]) for r in found}
    missing = dict(veredicto="dudoso", critica="sin veredicto")  # sin veredicto: se descarta
    for name in judges:
        seen = cached(name)
        for r in found:
            if name in needed(r):
                verdict = seen.get(r["id"], missing)
                verdicts[r["id"]][name] = dict(
                    veredicto=verdict.get("veredicto"), critica=verdict.get("critica")
                )
    write(ROOT / split / "judged.jsonl", verdicts.values())
    clean = [
        r for r in found if all(verdicts[r["id"]][n]["veredicto"] == "pasa" for n in needed(r))
    ]
    write(ROOT / split / "rows-clean.jsonl", clean)
    sample = random.Random(SPEC["seed"]).sample(clean, min(10, len(clean)))
    (ROOT / split / "control.md").write_text(
        "# Control humano: 10 filas aprobadas por los jueces\n\nEscribe en «Notas» solo si algo está mal.\n\n"
        + "\n\n".join(show(r, i) + "\n\nNotas:\n" for i, r in enumerate(sample, 1))
    )
    print(
        len(clean),
        "de",
        len(found),
        "filas aprobadas;",
        Counter(tuple(v.get(n, {}).get("veredicto") for n in judges) for v in verdicts.values()),
    )


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "plan":
        plan(args[0], int(args[1]), *map(int, args[2:]))
    else:
        dict(generate=generate, rows=rows, report=report, harvest=harvest, judge=judge)[command](
            *args
        )
