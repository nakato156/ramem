"""Freeze Spanish extractive and synthetic supervision, without running a model.

Run from the repository root: PYTHONPATH=src python experiments/slm-comparison/prepare.py
"""

import argparse
import hashlib
import json
import random
import sys
import unicodedata
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V2 = ROOT / "experiments/v2"
OUT = ROOT / "data/processed/slm-v1"

SEED = 42
SQUAD_REVISION = "34064cfd5fee6b9ca77aceb4fe6a99ae10e50b78"
MLQA_TREE = "e78670648b73fbf32efaa4efa15d48bfaa979f6b717548b6a5790aac8c7a586d"
GOVERNANCE = ROOT / "data/datasets_manifest.yaml"
MLQA_ROOT = ROOT / "data/interim/external-eval-smoke/mlqa-es-dev"
QUOTAS = {"direct": 5, "absence": 5, "correction": 4, "multi_source": 3, "ambiguity": 3}
TRAIN_DOMAINS = (
    "cartografía lunar",
    "mosaicos de vidrio",
    "cine en miniatura",
    "demostración de prismas",
    "calibración sonora",
    "conservación de marionetas",
    "impresión de partituras",
    "exhibición de fósiles",
    "maquetas de puentes",
    "edición de atlas táctiles",
)
DEV_DOMAINS = (
    "inventario de autómatas",
    "digitalización de vitrales",
    "ensayo de poleas",
    "archivo de lenguajes silbados",
    "restauración de relojes de sol",
)
MODIFIERS = (
    "sílex",
    "pizarra",
    "bauxita",
    "pedernal",
    "obsidiana",
    "basalto",
    "granate",
    "marga",
    "esquisto",
    "mica",
    "calcita",
    "jadeíta",
    "azurita",
    "selenita",
    "espinela",
)
FIELDS = (
    ("acabado", ("mate", "satinado", "granulado", "pulido", "cepillado", "esmaltado")),
    ("fecha", ("el martes", "el miércoles", "el jueves", "el viernes", "el sábado", "el domingo")),
    ("duración", ("veinte minutos", "cuarenta minutos", "una hora", "dos horas", "media hora")),
    ("soporte", ("corcho", "madera", "acero", "resina", "fieltro", "cartón")),
    ("formato de entrega", ("un plano", "una ficha", "un folleto", "una lámina", "un informe")),
    ("modo de montaje", ("en diagonal", "en espiral", "en hileras", "en abanico", "en retícula")),
    ("tamaño", ("doce centímetros", "veinte centímetros", "medio metro", "un metro", "dos metros")),
    ("color", ("ocre", "cobre", "marfil", "verde musgo", "rojo óxido", "gris ceniza")),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def json_line(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def message(role, content):
    return {"role": role, "content": content}


def evidence(position, quote):
    return {"message": position, "quote": quote}


def example(identifier, family, source, category, query, messages, action, refs, answer):
    return dict(
        id=identifier,
        family=family,
        source=source,
        category=category,
        query=query,
        messages=messages,
        target=dict(action=action, evidence=refs, answer=answer),
    )


def validate_governance(revision, digest):
    import yaml

    data = yaml.safe_load(GOVERNANCE.read_text(encoding="utf-8"))
    require(data["policy"] == "deny_by_default", "Unexpected dataset governance policy")
    entries = {row["name"]: row for row in data["datasets"]}
    for name, split, license_id, purpose in (
        ("SQuAD-es", "train", "CC-BY-4.0", "train"),
        ("MLQA-es", "validation", "CC-BY-SA-3.0", "development_only"),
    ):
        entry = entries[name]
        require(
            not entry["blocked"]
            and entry["authorized_splits"] == [split]
            and entry["license_status"] == "verified"
            and entry["license"] == license_id
            and entry["function"] == purpose,
            f"Unapproved use of {name}",
        )
    squad = entries["SQuAD-es"]
    require(
        squad["version"] == revision and squad["sha256"] == digest,
        "SQuAD revision or file hash differs from the verified audit",
    )
    return {name: entries[name]["url"] for name in ("SQuAD-es", "MLQA-es")}


def load_mlqa():
    import pyarrow as pa

    from ramem.training.data import _tree_hash

    require(_tree_hash(MLQA_ROOT) == MLQA_TREE, "MLQA development tree hash mismatch")
    inputs = sorted(MLQA_ROOT.glob("validation/*.arrow"))
    require(len(inputs) == 1, "Unexpected MLQA development files")
    with inputs[0].open("rb") as stream:
        rows = pa.ipc.open_stream(stream).read_all().to_pylist()
    require(len(rows) == 500, "Unexpected MLQA development count")
    return rows


def hashes(row, title=None):
    return (
        row["id"],
        title,
        fingerprint(row["context"]),
        fingerprint(normalized(row["context"])),
        fingerprint(normalized(row["question"])),
    )


def prepare_squad(mlqa, frozen_queries):
    import pyarrow.parquet as pq
    from audit_squad import EXPECTED, SOURCE, compare

    from ramem.training.prepare import _is_validation

    source = ROOT / SOURCE
    require(sha256(source) == EXPECTED, "SQuAD training file hash mismatch")
    development, provisional, invalid = [], [], []
    # Keep compact keys and the text only for the eventual sample.
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            answers = row["answers"]
            if not answers["text"]:
                continue
            answer, start = answers["text"][0], answers["answer_start"][0]
            if (
                not answer.strip()
                or start < 0
                or row["context"][start : start + len(answer)] != answer
            ):
                invalid.append(row["id"])
                continue
            title = normalized(row["title"])
            selected = development if _is_validation(title, 5) else provisional
            selected.append(hashes(row, title))

    development_keys = [{row[i] for row in development} for i in range(5)]
    clean, removed = [], []
    for row in provisional:
        destination = (
            removed
            if any(x in keys for x, keys in zip(row, development_keys, strict=True))
            else clean
        )
        destination.append(row)
    report = compare(clean, development)
    validated = read_json(V2 / "reports/datos-modelos/squad.json")
    require(
        report == validated["proposed"] and sorted(invalid) == validated["invalid_first_span"],
        "The corrected SQuAD split differs from the frozen audit",
    )
    mlqa_keys = [{hashes(row)[i] for row in mlqa} for i in (0, 2, 3, 4)]
    frozen_question_hashes = {fingerprint(query) for query in frozen_queries}
    eligible = [
        row[0]
        for row in clean
        if all(row[i] not in keys for i, keys in zip((0, 2, 3, 4), mlqa_keys, strict=True))
        and row[4] not in frozen_question_hashes
    ]
    # Order by a seeded digest, independent of row order and numerical-library versions.
    chosen = sorted(eligible, key=lambda row_id: fingerprint(f"{SEED}/{row_id}"))[:3000]
    chosen_set = set(chosen)
    examples = {}
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            if row["id"] not in chosen_set:
                continue
            answer = row["answers"]["text"][0]
            family = "squad-" + fingerprint(normalized(row["title"]))[:16]
            examples[row["id"]] = example(
                "squad:" + row["id"],
                family,
                "squad-es",
                "extractive",
                row["question"],
                [message("user", row["context"])],
                "answer",
                [evidence(1, answer)],
                answer,
            )
    require(len(examples) == 3000, "Incomplete extractive sample")
    split = dict(
        corrected_train_ids=sorted(x[0] for x in clean),
        corrected_development_ids=sorted(x[0] for x in development),
        excluded_ids=sorted(invalid + [x[0] for x in removed]),
        extra_frozen_exclusions=sorted(set(x[0] for x in clean) - set(eligible)),
        sampled_train_ids=chosen,
    )
    audit = dict(
        corrected=report,
        mlqa_vs_eligible_before_external_exclusion=compare(clean, [hashes(row) for row in mlqa]),
    )
    return [examples[row_id] for row_id in chosen], split, audit


def lay_out_family_turns(rng, project, roles, facts, *, contrast=False):
    """Assign ordered facts to randomly selected slots for each author."""
    noise = {
        "user": (
            "El expediente de {project} lleva una hoja de control.",
            "Guardé las notas de {project} en la carpeta de trabajo.",
            "Dejé margen para comentarios en la ficha de {project}.",
            "Puse juntas las láminas de referencia de {project}.",
            "Basta con una copia de consulta del expediente de {project}.",
            "Añadí un índice para consultar los anexos de {project}.",
            "El folio que abre {project} se puede volver a imprimir.",
        ),
        "assistant": (
            "Puedo ordenar las notas de {project} por asunto.",
            "Vale, mantengo la referencia de {project} junto a las notas.",
            "Puedo hacer una copia para revisar el expediente de {project}.",
            "Luego podemos comprobar los anexos de {project}.",
            "La ficha de {project} admite comentarios en el margen.",
            "Puedo separar las láminas de referencia de {project} del índice.",
            "La hoja de control basta para localizar el expediente de {project}.",
        ),
    }
    history = [None] * len(roles)
    positions = {}
    for role in ("user", "assistant"):
        slots = [i for i, author in enumerate(roles) if author == role]
        selected = [(i, text) for i, (author, text) in enumerate(facts) if author == role]
        if contrast and role == "user":
            last = rng.choice([i for i in slots[1:] if i > roles.index("assistant")])
            chosen = [rng.choice([i for i in slots if i < last]), last]
        else:
            candidates = slots
            if contrast:
                candidates = [i for i in slots if i < positions[2] - 1]
            chosen = sorted(rng.sample(candidates, len(selected)))
        for position, (key, text) in zip(chosen, selected, strict=True):
            positions[key] = position + 1
            history[position] = message(role, text)
        blanks = [i for i in slots if history[i] is None]
        for position, template in zip(blanks, rng.sample(noise[role], len(blanks)), strict=True):
            history[position] = message(role, template.format(project=project))
    return history, positions


def synthetic_family(domain, modifier, split):
    project = f"{domain} {modifier}"
    family = f"synthetic:{project}"
    rng = random.Random(f"{SEED}/{family}")
    fields = rng.sample(FIELDS, len(FIELDS))
    # The author sequence belongs to the family and is shared by all five classes.
    length = rng.randint(5, 8)
    n_user = rng.randint(2, length - 1)
    roles = ["user"] * n_user + ["assistant"] * (length - n_user)
    rng.shuffle(roles)
    while roles.index("assistant") >= max(i for i, r in enumerate(roles) if r == "user"):
        rng.shuffle(roles)
    question_forms = (
        (
            "En {project}, ¿qué dato debo copiar de la ficha para {field}?",
            "Si abrimos la ficha de {project}, ¿qué figura para {field}?",
        )
        if split == "development"
        else (
            "¿Qué {field} anoté para {project}?",
            "Recuérdame qué dato de {field} dejé en la ficha de {project}.",
            "Cuando hablamos de {project}, ¿cómo quedó lo de {field}?",
        )
    )
    confirmed = (
        "Pon {value} en la ficha de {project}, en {field}.",
        "El dato que quiero en {field} de {project} es {value}.",
        "Voy con {value} para {field} de {project}. Apúntalo en la ficha.",
    )
    proposal = (
        "Para {project}, yo probaría {value} como {field}.",
        "Se me ocurre {value} para {field} de {project}.",
        "¿Y si probamos {value} en {field} de {project}?",
    )
    unavailable = (
        "La muestra de {project} con {value} fue una prueba de {field}.",
        "Guardé tu propuesta de {value} para {field} de {project} para revisarla después.",
        "En la ficha de {project}, déjame espacio para anotar {field} más adelante.",
    )

    for index, (field, choices) in enumerate(fields[:5]):
        value, rival = rng.sample(choices, 2)
        slots = dict(project=project, field=field, value=value)
        query = rng.choice(question_forms).format(**slots)
        facts = [
            ("user", f"Apunté {rival} para {field} en la maqueta auxiliar de {project}."),
            ("assistant", rng.choice(proposal).format(**slots)),
            ("user", rng.choice(confirmed).format(**slots)),
        ]
        history, positions = lay_out_family_turns(rng, project, roles, facts, contrast=True)
        main = positions[2]
        require(positions[1] < main, "A proposal must precede its confirmation")
        alternative = history.copy()
        alternative[main - 1] = message("user", rng.choice(unavailable).format(**slots))
        absent_answer = rng.choice(
            (
                "No consta un dato aprobado en esa ficha.",
                "Aún no tengo una decisión registrada para la ficha.",
                "La ficha no tiene ese dato confirmado.",
            )
        )
        for category, action, turns, refs, answer in (
            ("direct", "answer", history, [evidence(main, value)], value),
            ("absence", "insufficient", alternative, [], absent_answer),
        ):
            yield example(
                f"{family}:contrast-{index}-{category}",
                family,
                "synthetic",
                category,
                query,
                turns,
                action,
                refs,
                answer,
            )

    for index, (field, choices) in enumerate(fields[5:7]):
        first, last, rival = rng.sample(choices, 3)
        initial = rng.choice(
            (
                f"Para {field} de {project}, empecé con {first}.",
                f"En el primer borrador de {project} iba {first} para {field}.",
                f"En la ficha de {project}, anoté {first} para {field}.",
            )
        )
        update = rng.choice(
            (
                f"En la ficha de {project}, cambia {field} a {last}.",
                f"Deja {last} en {field} de {project}; esa es la versión que vamos a usar.",
                f"Ya ajusté la ficha de {project}. Ahora pone {last} en {field}.",
            )
        )
        facts = [
            ("user", initial),
            ("user", update),
            ("assistant", rng.choice(proposal).format(project=project, field=field, value=rival)),
        ]
        history, positions = lay_out_family_turns(rng, project, roles, facts)
        previous = rng.choice(
            (
                f"En el primer borrador de {project}, ¿qué había puesto para {field}?",
                f"¿Con qué dato de {field} empecé en {project}?",
                f"¿Qué decía la ficha de {project} para {field} antes de la última revisión?",
            )
        )
        current = rng.choice(question_forms).format(project=project, field=field)
        for ordinal, (query, value) in enumerate(((previous, first), (current, last))):
            yield example(
                f"{family}:revision-{index}-{ordinal}",
                family,
                "synthetic",
                "correction",
                query,
                history,
                "answer",
                [evidence(positions[ordinal], value)],
                value,
            )

    for index, count in enumerate((2, 2, 3)):
        chosen = rng.sample(fields, count)
        values, labels, facts = [], [], []
        for offset, (field, choices) in enumerate(chosen):
            value = rng.choice(choices)
            role = "assistant" if offset == 1 else "user"
            line = (
                rng.choice(proposal).format(
                    project=f"{project} (revisión {index + 1})", field=field, value=value
                )
                if role == "assistant"
                else f"Para la revisión {index + 1} de {project}, anoté {value} para {field}."
            )
            labels.append(f"{field} ({'tu sugerencia' if role == 'assistant' else 'mi nota'})")
            values.append(value)
            facts.append((role, line))
        history, positions = lay_out_family_turns(rng, project, roles, facts)
        refs = [evidence(position, values[key]) for key, position in positions.items()]
        refs.sort(key=lambda ref: ref["message"])
        fields_requested = ", ".join(labels)
        query = rng.choice(
            (
                f"Para la revisión {index + 1} de {project}, ¿qué consta sobre {fields_requested}?",
                f"De {project}, revisión {index + 1}, resume lo dicho sobre {fields_requested}.",
                f"De {project} en la revisión {index + 1}, necesito {fields_requested}.",
            )
        )
        answer = "; ".join(
            f"{field}: {value}" for (field, _), value in zip(chosen, values, strict=True)
        )
        yield example(
            f"{family}:joint-{index}",
            family,
            "synthetic",
            "multi_source",
            query,
            history,
            "answer",
            refs,
            answer,
        )

    for index, (field, choices) in enumerate(rng.sample(fields, 3)):
        left, right = rng.sample(choices, 2)
        a, b = rng.choice(
            (("demostración", "montaje"), ("registro", "exhibición"), ("prueba", "taller"))
        )
        facts = [
            ("user", f"En la ficha de {a} de {project}, dejé {left} para {field}."),
            ("user", f"En la ficha de {b} de {project}, dejé {right} para {field}."),
        ]
        if rng.getrandbits(1):
            facts.reverse()
        history, _ = lay_out_family_turns(rng, project, roles, facts)
        # Keep the same question forms as direct retrieval, with two applicable records here.
        yield example(
            f"{family}:which-{index}",
            family,
            "synthetic",
            "ambiguity",
            rng.choice(question_forms).format(project=project, field=field),
            history,
            "clarify",
            [],
            f"¿Te refieres a la ficha de {a} o a la de {b}?",
        )


def synthetic_split(split, domains, modifiers):
    rows = [
        row
        for domain in domains
        for modifier in modifiers
        for row in synthetic_family(domain, modifier, split)
    ]
    random.Random(f"{SEED}/{split}/order").shuffle(rows)
    require(len(rows) == len(domains) * len(modifiers) * 20, "Wrong synthetic split size")
    return rows


def audit_row(identifier, split, family, query, messages, quotes):
    return dict(
        id=identifier,
        split=split,
        family=family,
        query=query,
        history="\n".join(f"{m['role']}: {m['content']}" for m in messages),
        evidence="\n".join(quotes),
    )


def frozen_inputs(mlqa):
    from competing_memories import competing_cases
    from topic_retrieval import cases as topic_cases

    audits, source_hashes = {}, {}

    def record(path):
        source_hashes[path.relative_to(ROOT).as_posix()] = sha256(path)

    def pilot_row(row, split):
        messages = row["history"]
        refs = set(row["evidence"])
        return audit_row(
            row["id"],
            split,
            row["family"],
            row["query"],
            messages,
            [m["content"] for m in messages if m["id"] in refs],
        )

    for corpus in ("corpus", "pilot2_corpus", "pilot2_corpus_revised"):
        directory = V2 / corpus
        manifest_path = directory / "manifest.json"
        record(manifest_path)
        manifest = read_json(manifest_path)
        for split, meta in manifest["files"].items():
            path = directory / f"{split}.jsonl"
            key = f"frozen:{corpus}:{split}"
            record(path)
            rows = read_jsonl(path)
            require(
                sha256(path) == meta["sha256"] and [r["id"] for r in rows] == meta["ids"],
                f"Frozen pilot checksum or IDs changed: {path}",
            )
            audits[key] = [pilot_row(row, key) for row in rows]

    stories_path = V2 / "topic_stories.json"
    closure = V2 / "reports/cierre-v2/resultados/scores.jsonl"
    for path in (stories_path, closure, V2 / "topic_retrieval.py", V2 / "competing_memories.py"):
        record(path)
    closure_keys = {
        (r["suite"], r["id"], r["family"], r["query"]) for r in read_jsonl(closure) if "query" in r
    }
    expected = set()
    for suite, rows in (
        ("competition", list(competing_cases())),
        ("topics", [row for story in read_json(stories_path) for row in topic_cases(story)]),
    ):
        key = f"frozen:{suite}"
        expected.update((suite, r["id"], r["family"], r["query"]) for r in rows)
        audits[key] = [pilot_row(row, key) for row in rows]
    for split in ("development", "test"):
        for row in audits[f"frozen:pilot2_corpus_revised:{split}"]:
            expected.add((split, row["id"], row["family"], row["query"]))
    require(
        len(closure_keys) == 590 and expected == closure_keys, "The 590-case closure has changed"
    )

    cases_path = V2 / "evidence_cases.json"
    contract_path = V2 / "reports/datos-modelos/contract.json"
    record(cases_path)
    record(contract_path)
    require(sha256(cases_path) == read_json(contract_path)["sha256"], "Evidence probe hash changed")
    for story in read_json(cases_path):
        key = f"frozen:evidence:{story['split']}"
        messages = [message(role, content) for role, content in story["messages"]]
        for index, (query, _, refs) in enumerate(story["cases"]):
            audits.setdefault(key, []).append(
                audit_row(
                    f"{story['family']}:{index}",
                    key,
                    story["family"],
                    query,
                    messages,
                    [quote for _, quote in refs],
                )
            )
    require(
        sum(len(v) for k, v in audits.items() if k.startswith("frozen:evidence:")) == 48,
        "Unexpected evidence probe size",
    )

    record(MLQA_ROOT.parent / "download_manifest.json")
    key = "frozen:mlqa-es:development"
    audits[key] = [
        audit_row(
            r["id"], key, "", r["question"], [message("user", r["context"])], r["answers"]["text"]
        )
        for r in mlqa
    ]
    return audits, source_hashes


def prepared_audit_row(row, split):
    return audit_row(
        row["id"],
        split,
        row["family"],
        row["query"],
        row["messages"],
        [ref["quote"] for ref in row["target"]["evidence"]],
    )


def validate_examples(extractive, synthetic, development):
    rows = extractive + synthetic + development
    require(len({row["id"] for row in rows}) == len(rows), "Duplicate row IDs")
    expected_actions = {
        "direct": "answer",
        "absence": "insufficient",
        "correction": "answer",
        "multi_source": "answer",
        "ambiguity": "clarify",
        "extractive": "answer",
    }
    for row in rows:
        target = row["target"]
        refs = target["evidence"]
        history = row["messages"]
        require(
            set(target) == {"action", "evidence", "answer"}, f"Unexpected target keys: {row['id']}"
        )
        require(target["action"] == expected_actions[row["category"]], f"Wrong action: {row['id']}")
        require(
            row["query"].strip()
            and target["answer"].strip()
            and all(m["role"] in ("user", "assistant") and m["content"].strip() for m in history),
            f"Invalid text or role: {row['id']}",
        )
        require(
            bool(refs) == (target["action"] == "answer"), f"Wrong evidence presence: {row['id']}"
        )
        require(
            len({ref["message"] for ref in refs}) == len(refs), f"Duplicate evidence: {row['id']}"
        )
        for ref in refs:
            index, quote = ref["message"], ref["quote"]
            require(
                set(ref) == {"message", "quote"}
                and type(index) is int
                and 1 <= index <= len(history)
                and quote.strip()
                and quote in history[index - 1]["content"],
                f"Invalid evidence span: {row['id']}",
            )
        if row["category"] == "multi_source":
            require(
                len(refs) >= 2
                and {history[r["message"] - 1]["role"] for r in refs} == {"user", "assistant"},
                f"Multi-source evidence must span messages and authors: {row['id']}",
            )

    for split_rows, family_count in ((synthetic, 150), (development, 15)):
        families = Counter(row["family"] for row in split_rows)
        require(
            len(families) == family_count and set(families.values()) == {20}, "Wrong family size"
        )
        require(
            Counter(row["category"] for row in split_rows)
            == {category: count * family_count for category, count in QUOTAS.items()},
            "Wrong proportions",
        )
        pairs = {}
        role_patterns = {}
        family_quotas = {}
        for row in split_rows:
            pattern = tuple(message["role"] for message in row["messages"])
            role_patterns.setdefault(row["family"], set()).add(pattern)
            family_quotas.setdefault(row["family"], Counter())[row["category"]] += 1
            if row["category"] not in ("direct", "absence"):
                continue
            pair = row["id"].rsplit("-", 1)[0]
            pairs.setdefault(pair, {})[row["category"]] = row
        require(
            all(len(patterns) == 1 for patterns in role_patterns.values())
            and all(counts == QUOTAS for counts in family_quotas.values()),
            "Every synthetic family must share one author sequence across the five categories",
        )
        for pair in pairs.values():
            yes, no = pair["direct"], pair["absence"]
            variants = list(zip(yes["messages"], no["messages"], strict=True))
            require(
                yes["query"] == no["query"] and sum(a != b for a, b in variants) == 1,
                "A contrast must change one turn and preserve the question",
            )


def audit_shortcut(train, development):
    def shape(row):
        messages = row["messages"]
        return len(messages), sum(m["role"] == "user" for m in messages)

    target_report = {}
    for field in ("action", "category"):

        def label(row, field=field):
            return row["category"] if field == "category" else row["target"][field]

        def majority(counts):
            return min(counts, key=lambda value: (-counts[value], value))

        by_shape = {}
        for row in train:
            by_shape.setdefault(shape(row), Counter())[label(row)] += 1
        overall = majority(Counter(map(label, train)))
        predictions = {key: majority(counts) for key, counts in by_shape.items()}
        correct = sum(predictions.get(shape(row), overall) == label(row) for row in development)
        control = sum(overall == label(row) for row in development)
        require(correct <= control, f"Synthetic {field} is predictable from history counts")
        target_report[field] = dict(
            correct=correct,
            total=len(development),
            accuracy=correct / len(development),
            global_majority_correct=control,
            global_majority_label=overall,
        )
    return dict(
        features=["message_count", "user_message_count"],
        algorithm="most frequent training label per feature pair, ties ordered by label",
        unseen_feature_policy="global training majority",
        train_size=len(train),
        development_size=len(development),
        train_feature_pairs=len(by_shape),
        unseen_development_rows=sum(shape(row) not in by_shape for row in development),
        results=target_report,
    )


def correction_positions(rows):
    positions = Counter()
    for row in rows:
        if row["category"] == "correction":
            revision = row["id"].rsplit("-", 1)[-1]
            position = row["target"]["evidence"][0]["message"]
            positions[f"{revision}:{position}"] += 1
    return dict(sorted(positions.items()))


def signatures(row):
    messages = [normalized(text.split(": ", 1)[-1]) for text in row["history"].split("\n")]
    return {
        "id": row["id"],
        "family": row["family"],
        "query": normalized(row["query"]),
        "history": normalized(row["history"]),
        "message": messages,
        "query_evidence": (normalized(row["query"]), normalized(row["evidence"])),
    }


def overlap(left, right):
    def keys(row, field):
        value = row[field]
        return value if field == "message" else [value]

    report = {}
    fields = ("id", "family", "query", "history", "message", "query_evidence")
    for field in fields:
        a = {v for row in left for v in keys(row, field) if v}
        b = {v for row in right for v in keys(row, field) if v}
        shared = a & b
        report[field] = dict(
            shared=len(shared),
            left_matching=sum(any(v in shared for v in keys(row, field)) for row in left),
            right_matching=sum(any(v in shared for v in keys(row, field)) for row in right),
        )
    return report


def audit_overlaps(prepared, frozen):
    aligned = {
        name: [signatures(row) for row in rows] for name, rows in (prepared | frozen).items()
    }
    report = {}
    pairs = [*combinations(prepared, 2), *((a, b) for a in prepared for b in frozen)]
    for left, right in pairs:
        result = overlap(aligned[left], aligned[right])
        report[f"{left} vs {right}"] = result
        require(
            not any(data["shared"] for data in result.values()),
            f"Frozen overlap between {left} and {right}: {result}",
        )
    return report


def write_outputs(files):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make_content in files.items():
        path = OUT / name
        content = make_content()
        if path.exists():
            require(path.read_bytes() == content, f"Existing frozen output differs: {path}")
        else:
            path.write_bytes(content)


def prepare():
    sys.path.insert(0, str(V2))
    from audit_squad import EXPECTED, SOURCE

    urls = validate_governance(SQUAD_REVISION, EXPECTED)
    mlqa = load_mlqa()
    frozen, source_hashes = frozen_inputs(mlqa)
    frozen_queries = {normalized(row["query"]) for rows in frozen.values() for row in rows}
    extractive, split, squad_report = prepare_squad(mlqa, frozen_queries)
    synthetic = synthetic_split("train", TRAIN_DOMAINS, MODIFIERS)
    development = synthetic_split("development", DEV_DOMAINS, MODIFIERS[:3])
    validate_examples(extractive, synthetic, development)

    prepared = {
        "train:extractive": [prepared_audit_row(row, "train:extractive") for row in extractive],
        "train:synthetic": [prepared_audit_row(row, "train:synthetic") for row in synthetic],
        "development": [prepared_audit_row(row, "development") for row in development],
    }
    audit = dict(
        squad=squad_report,
        frozen_overlap=audit_overlaps(prepared, frozen),
        semantic_status="pending",
        shortcut_majority=audit_shortcut(synthetic, development),
        correction_evidence_positions={
            "train": correction_positions(synthetic),
            "development": correction_positions(development),
        },
        counts={name: len(rows) for name, rows in (prepared | frozen).items()},
    )
    train = extractive + synthetic
    random.Random(f"{SEED}/combined").shuffle(train)
    semantic = [row for rows in (prepared | frozen).values() for row in rows]
    json_files = {"squad-split.json": split, "audit.json": audit}
    jsonl_files = {
        "train.jsonl": train,
        "development.jsonl": development,
        "semantic-audit.jsonl": semantic,
    }
    write_outputs(
        {
            **{
                name: lambda value=value: json_line(value).encode()
                for name, value in json_files.items()
            },
            **{
                name: lambda rows=rows: "".join(map(json_line, rows)).encode()
                for name, rows in jsonl_files.items()
            },
        }
    )
    paths = [OUT / name for name in [*json_files, *jsonl_files]]
    manifest = dict(
        version=2,
        revision="balanced-history-length-authors-and-random-evidence-positions",
        seed=SEED,
        purpose="supervised generator formatting and attribution",
        source={
            "squad-es": dict(
                url=urls["SQuAD-es"],
                revision=SQUAD_REVISION,
                split="train",
                license="CC-BY-4.0",
                artifact=SOURCE.as_posix(),
                sha256=EXPECTED,
                transformation=(
                    "Spanish v1.1.0, first exact annotated answer, one evidence message"
                ),
                license_url="https://creativecommons.org/licenses/by/4.0/",
            ),
            "mlqa-es": dict(
                url=urls["MLQA-es"],
                revision="0d43d0f635e3d5768fcc252c97bf59cff847859e",
                split="mlqa.es.es/validation",
                license="CC-BY-SA-3.0",
                tree_sha256=MLQA_TREE,
                usage="audit only",
            ),
            "synthetic": dict(
                method="controlled generator in prepare.py", people="none", seed=SEED
            ),
        },
        code_sha256=sha256(Path(__file__)),
        governance_sha256=sha256(GOVERNANCE),
        frozen_files=source_hashes,
        quotas_per_synthetic_family=QUOTAS,
        split_sizes={"train": len(train), "development": len(development)},
        files={path.name: dict(sha256=sha256(path), bytes=path.stat().st_size) for path in paths},
        limitations=[
            "Synthetic examples repeat templates and vocabulary and lack human validation.",
            "MLQA-es and the frozen pilots are audit-only; no other evaluation data was accessed.",
            "Surface matching was checked. The semantic audit in Colab is pending.",
            "The SQuAD title split is recorded by ID. Its development data is audit-only.",
        ],
    )
    write_outputs({"manifest.json": lambda: json_line(manifest).encode()})
    print(json.dumps(manifest["split_sizes"]))


SEMANTIC_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEMANTIC_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SEMANTIC_THRESHOLD = 0.92


def semantic_direction(similarity, left, right):
    values, indices = similarity.max(dim=1)
    risks = []
    for row, value, index in zip(left, values.tolist(), indices.tolist(), strict=True):
        if value >= SEMANTIC_THRESHOLD:
            neighbor = right[index]
            risks.append(
                dict(
                    id=row["id"],
                    family=row["family"],
                    neighbor=neighbor["id"],
                    neighbor_family=neighbor["family"],
                    cosine=round(value, 6),
                )
            )
    family_pairs = Counter((row["family"], row["neighbor_family"]) for row in risks)
    return dict(
        compared=len(left),
        above_threshold=len(risks),
        maximum_cosine=round(values.max().item(), 6),
        family_pairs=[
            dict(family=a, neighbor_family=b, matching_rows=count)
            for (a, b), count in sorted(family_pairs.items())
        ],
        nearest=risks,
    )


def complete_histories(model, texts):
    """Mean of all non-overlapping windows, weighted by the number of content tokens."""
    import torch

    result = []
    tokenizer = model.tokenizer
    specials = tokenizer.num_special_tokens_to_add(pair=False)
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            batch = texts[start : start + 32]
            tokens = tokenizer(
                batch,
                return_overflowing_tokens=True,
                max_length=model.max_seq_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            owners = tokens.pop("overflow_to_sample_mapping")
            lengths = tokens["attention_mask"].sum(1) - specials
            whole = tokenizer(batch, add_special_tokens=False, truncation=False, verbose=False)
            pieces = []
            for offset in range(0, len(owners), 64):
                inputs = {k: v[offset : offset + 64].to(model.device) for k, v in tokens.items()}
                pieces.append(model(inputs)["sentence_embedding"].cpu())
            vectors = torch.cat(pieces)
            for i, ids in enumerate(whole["input_ids"]):
                mask = owners == i
                require(len(ids) == lengths[mask].sum().item() > 0, "Incomplete history")
                result.append((vectors[mask] * lengths[mask, None]).sum(0))
    return torch.nn.functional.normalize(torch.stack(result), dim=1).to(model.device)


def semantic_audit(path, destination):
    import torch
    from sentence_transformers import SentenceTransformer

    require(path.resolve() != destination.resolve(), "Semantic input and output must differ")
    require(not destination.exists(), f"Semantic report already exists: {destination}")
    require(torch.cuda.is_available(), "Run the semantic audit on a CUDA accelerator in Colab")
    groups = {}
    for row in read_jsonl(path):
        require(
            set(row) == {"id", "split", "family", "query", "history", "evidence"},
            "Unexpected semantic input fields",
        )
        groups.setdefault(row["split"], []).append(row)
    prepared = {name for name in groups if not name.startswith("frozen:")}
    require(
        prepared == {"train:extractive", "train:synthetic", "development"} and len(groups) > 3,
        "Semantic audit requires both training sources, development and the frozen controls",
    )
    pairs = [(a, b) for a, b in combinations(sorted(groups), 2) if a in prepared or b in prepared]
    model = SentenceTransformer(SEMANTIC_MODEL, revision=SEMANTIC_REVISION, device="cuda").float()
    report = dict(
        model=SEMANTIC_MODEL,
        revision=SEMANTIC_REVISION,
        input_sha256=sha256(path),
        threshold=SEMANTIC_THRESHOLD,
        device=torch.cuda.get_device_name(0),
        dtype="float32",
        group_sizes={name: len(rows) for name, rows in groups.items()},
        max_sequence_length=model.max_seq_length,
        scope=(
            "Every pair spanning two different splits where at least one is newly prepared. "
            "Each direction retains its highest-cosine match per row. "
            "Frozen groups are audit-only. history is truncated. "
            "history_full pools all windows by token count. "
            "Similarity flags require human review."
        ),
        views={},
    )
    model.eval()
    for view in ("query_evidence", "history", "history_full"):
        text_groups = {
            name: [
                "\n".join(filter(None, (row["query"], row["evidence"])))
                if view == "query_evidence"
                else row["history"]
                for row in rows
            ]
            for name, rows in groups.items()
        }
        embeddings = {}
        truncated = {}
        for name, texts in text_groups.items():
            truncated[name] = sum(
                len(ids) > model.max_seq_length
                for start in range(0, len(texts), 64)
                for ids in model.tokenizer(
                    texts[start : start + 64], truncation=False, verbose=False
                )["input_ids"]
            )
            if view == "history_full":
                truncated[name] = 0
                embeddings[name] = complete_histories(model, texts)
            else:
                embeddings[name] = model.encode(
                    texts,
                    batch_size=64,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            require(
                torch.isfinite(embeddings[name]).all().item(), f"Non-finite vectors: {view}/{name}"
            )
        comparisons = []
        for a, b in pairs:
            similarity = embeddings[a] @ embeddings[b].T
            forward = semantic_direction(similarity, groups[a], groups[b])
            reverse = semantic_direction(similarity.T, groups[b], groups[a])
            comparisons.append(dict(left=a, right=b, left_to_right=forward, right_to_left=reverse))
        report["views"][view] = dict(truncated=truncated, comparisons=comparisons)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(json_line(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic", metavar=("INPUT_JSONL", "OUTPUT_JSON"), nargs=2, type=Path)
    args = parser.parse_args()
    if args.semantic:
        semantic_audit(*args.semantic)
    else:
        prepare()


if __name__ == "__main__":
    main()
