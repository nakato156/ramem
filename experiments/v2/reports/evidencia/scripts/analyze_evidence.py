"""Comprueba las entradas y separa valor, fuente y abstención por condición."""

import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from answer_pairs import BATCH_SIZE, CITATION_PATTERN, MAX_NEW_TOKENS, TRANSFORMERS_VERSION
from evidence_probe import BASE, REPORT, bind, documents, probes, read, sources
from retrieval_pilot import require


def verified(smoke=False):
    inputs = probes(sources(smoke))
    answers = read(REPORT / ("smoke-answers.jsonl" if smoke else "answers.jsonl"))
    settings = dict(
        rows=inputs,
        model_path="/content/weights/generator",
        transformers=TRANSFORMERS_VERSION,
        batch_size=BATCH_SIZE,
        max_new_tokens=MAX_NEW_TOKENS,
        dtype="float32",
    )
    h = hashlib.sha256(
        json.dumps(settings, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    for row, a in zip(inputs, answers, strict=True):
        where = f"{row['id']} · {row['method']}"
        require(
            all(row[k] == a[k] for k in ("id", "method", "citations")), f"{where}: entrada distinta"
        )
        require(a["input_sha256"] == h, f"{where}: huella de entrada distinta")
        labels = list(dict.fromkeys(CITATION_PATTERN.findall(a["raw_answer"])))
        require(a["cited_labels"] == labels, f"{where}: citas distintas del texto")
    return answers


def recorded(path, expected):
    """Busca la huella en el archivo actual y después en sus versiones confirmadas en Git.

    Así el código puede evolucionar sin perder la verificación de una ejecución congelada.
    """
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected:
        return True
    if Path(path).suffix != ".py":
        return False
    log = ["git", "log", "--format=%H", "--", path]
    for commit in subprocess.check_output(log, text=True).split():
        version = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True)
        if hashlib.sha256(version.stdout).hexdigest() == expected:
            return True
    return False


def main():
    run = json.loads((REPORT / "run.json").read_text())
    require(
        run["generator"] == (BASE / "generator.revision").read_text().strip(), "Revisión distinta"
    )
    for p, h in run["source"].items():
        if not recorded(p, h):
            raise ValueError(f"Ninguna versión de {p} coincide con la ejecución congelada")
    verified(True)
    answers = verified()
    old = {
        r["id"]: r["raw_answer"] for r in read(BASE / "answers.jsonl") if r["method"] == "neutral"
    }
    rows = {r["id"]: r for r in sources()}
    with (REPORT / "revision.csv").open() as f:
        review = list(csv.DictReader(f))
    counts = {}
    same = 0
    pairs = {}
    mapped = []
    for a, t in zip(answers, review, strict=True):
        key, m = a["id"], a["method"]
        require((key, m) == (t["id"], t["method"]), f"{key} · {m}: revisión de otra fila")
        row = rows[key]
        pos = bool(row["evidence"])
        label = t["label"]
        allowed = {"correct", "rival", "other", "abstain"} if pos else {"abstain", "unsupported"}
        require(label in allowed, f"{key} · {m}: etiqueta de revisión inválida")
        labels = a["cited_labels"]
        valid = all(k in a["citations"] for k in labels)
        if m == "neutral":
            same += a["raw_answer"] == old[key]
        if m in ("neutral", "rotated"):
            pairs[key, m] = (a, label)
        s = counts.setdefault(m, Counter())
        s["truncated"] += a["truncated"]
        s["first_D1"] += labels[:1] == ["D1"]
        s["with_citation"] += bool(labels)
        s["invalid_citation"] += not valid
        s["positive" if pos else "negative"] += 1
        s[label] += 1
        if m != "plain":
            supported = valid and any(row["evidence"] == a["citations"][k] for k in labels)
            s["correct_cited"] += label == "correct" and supported
            s["strict_cited"] += (
                label == "correct"
                and supported
                and not a["truncated"]
                and "Sesión:" not in a["raw_answer"]
            )
        if not pos:
            s["clean_abstain"] += label == "abstain" and not labels
            s["invalid_on_absence"] += not valid
        if m in ("neutral", "plain"):
            assigned = bind(a, documents(row))
            origin = row["citations"][assigned] if assigned else []
            role = documents(row)[assigned][0] if assigned else ""
            text = CITATION_PATTERN.sub(" ", a["raw_answer"]).strip()
            rendered = (
                f"{text} [{assigned}]"
                if assigned
                else "No tengo una fuente inequívoca para responder."
            )
            mapped.append(
                dict(id=key, method=m, assigned=assigned, source=origin, role=role, answer=rendered)
            )
            b = counts.setdefault(m + "_bound", Counter())
            if pos:
                b["correct"] += bool(assigned and label == "correct")
                b["correct_cited"] += bool(
                    assigned and label == "correct" and origin == row["evidence"]
                )
                b["rival"] += bool(assigned and label == "rival")
                b["positive_abstain"] += not assigned
                b["lost_correct"] += not assigned and label == "correct"
            else:
                b["abstain"] += not assigned
                b["unsupported"] += bool(assigned)
                if assigned:
                    b["unsupported_" + role] += 1
                b["unconfirmed"] += bool(assigned and row["category"] == "sugerencia")
    rotation = Counter()
    for k in rows:
        a, x = pairs[k, "neutral"]
        b, y = pairs[k, "rotated"]
        rotation["same_output"] += a["raw_answer"] == b["raw_answer"]
        if x == y == "correct" and len(a["cited_labels"]) == len(b["cited_labels"]) == 1:
            left, right = a["cited_labels"][0], b["cited_labels"][0]
            rotation["paired"] += 1
            rotation["same_label"] += left == right
            rotation["same_message"] += bool(
                left in a["citations"] and a["citations"][left] == b["citations"].get(right)
            )
            rotation["same_correct_message"] += bool(
                a["citations"].get(left) == b["citations"].get(right) == rows[k]["evidence"]
            )
    result = dict(same_baseline=same, rotation=rotation, counts=counts)
    (REPORT / "resumen.json").write_text(json.dumps(result, indent=2) + "\n")
    with (REPORT / "atribucion.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(mapped[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(mapped)


if __name__ == "__main__":
    main()
