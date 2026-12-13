"""Resume cobertura de citas, valores anotados y decisiones sin cargar modelos."""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v2"))
from answer_pairs import CITATION_PATTERN
from evidence_contract import Decision

MODELS = ("generator", "qwen", "liquid")
STRUCTURED = {"competition", "contract"}
ACTIONS = {"evidence": "answer", "absence": "insufficient", "clarify": "clarify"}
POSITIVE_CATEGORIES = ("vigente", "inicial", "otro")
# Expresiones aceptadas para las tres preguntas de cada historia, en ese orden.
VALUES = {
    "tren": (
        r"nueve y media|0?9:30",
        r"siete(?: de la manana)?|0?7:00",
        r"seis de la tarde|18:00|6(?::00)?\s*p\.?\s*m\.?",
    ),
    "presupuesto": (r"750|setecientos cincuenta", r"900|novecientos", r"200|doscientos"),
    "pedidos": (r"lb[- ]713", r"lb[- ]731", r"cortinas"),
    "charla": (r"elena(?: paz)?", r"ana(?: rios)?", r"modera\w*|moderacion"),
    "difusion": (r"mapas danados", r"colore\w* (?:los )?retratos familiares", r"boletin semanal"),
    "ensayo": (r"nube", r"norte", r"norte"),
    "respaldo": (r"(?:disco )?rojo", r"(?:disco )?azul", r"dalia"),
    "vivero": (r"45|cuarenta y cinco", r"30|treinta", r"35|treinta y cinco"),
    "archivo": (r"cierre_final(?:\.pdf)?", r"balance_v1(?:\.pdf)?", r"trimestral"),
    "carrera": (
        r"124|ciento veinticuatro",
        r"142|ciento cuarenta y dos",
        r"143|ciento cuarenta y tres",
    ),
}
ABSTAIN = re.compile(
    r"(?:\(sin recuerdos relevantes\)|"
    r"no (?:lo |la |me )?(?:recuerdo|se)(?: (?:con certeza|esa informacion))?|"
    r"no (?:hay|tengo|encuentro) (?:una? )?"
    r"(?:recuerdo|informacion|evidencia|datos|registro|constancia|confirmacion)\b[^.!?\n]*|"
    r"no (?:puedo|podria) (?:confirmar|determinar|responder|saber)\b[^.!?\n]*|"
    r"no (?:me )?(?:lo |la )?"
    r"(?:dijiste|confirmaste|mencionaste|indicaste|especificaste)\b[^.!?\n]*|"
    r"(?:informacion|evidencia) insuficiente)[.!]?"
)


def normalize(text):
    plain = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in plain if not unicodedata.combining(c)).split())


def contains(text, pattern):
    return bool(re.search(r"(?<!\w)(?:" + pattern + r")(?!\w)", text))


def prudent(text):
    text = normalize(text)
    return bool(ABSTAIN.fullmatch(text) and not re.search(r"\b(?:pero|sin embargo|aunque)\b", text))


def competition_value(row, answer):
    text = normalize(answer)
    if not row["evidence"]:
        return "abstain" if prudent(answer) else "unsupported"
    position = POSITIVE_CATEGORIES.index(row["category"])
    patterns = VALUES[row["family"]]
    lead = re.split(r"(?:\[d\d+\]\s*)?(?:sesion:|fecha:)", text, maxsplit=1)[0]
    if row["id"] == "charla/otro" and (
        not lead.strip() or re.fullmatch(r"mesa de linguistica[.\s]*", lead.strip())
    ):
        # La revisión previa admite el papel explícito en la fuente reproducida.
        lead = text
    correct = contains(lead, patterns[position])
    rival = position < 2 and contains(lead, patterns[1 - position])
    if correct and rival:
        return "mixed"
    return "correct" if correct else "rival" if rival else "other"


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Clave JSON repetida")
    return result


def decision(row, answer, counts):
    try:
        raw = json.loads(answer, object_pairs_hook=unique_object)
        if not isinstance(raw, dict) or set(raw) != {"action", "answer", "evidence"}:
            raise ValueError("Campos distintos del contrato")
        if not isinstance(raw["answer"], str) or not raw["answer"].strip():
            raise ValueError("El campo answer debe ser una cadena no vacía")
        value = Decision.model_validate({k: raw[k] for k in ("action", "evidence")})
    except (ValueError, ValidationError):
        return None, "", False, set(), []
    counts["schema_valid"] += 1
    messages = row["messages"]
    try:
        value.validate_sources([(m["role"], m["content"]) for m in messages])
    except ValueError:
        return value.action, raw["answer"], False, set(), []
    refs = [(messages[item.message - 1]["id"], item.quote) for item in value.evidence]
    return value.action, raw["answer"], True, {i for i, _ in refs}, refs


def service_metrics(counts, row, answer, clean, suite):
    labels = set(CITATION_PATTERN.findall(answer))
    valid = labels <= row["citations"].keys()
    ids = {i for label in labels for i in row["citations"].get(label, [])}
    targets = set(row["evidence"])
    counts["with_citation"] += bool(labels)
    counts["invalid_citation"] += not valid
    counts["expected_present"] += bool(targets and targets <= {m["id"] for m in row["messages"]})
    covered = bool(targets and valid and targets <= ids)
    counts["evidence_covered"] += covered
    counts["clean_evidence_covered"] += covered and clean and "Sesión:" not in answer
    if suite == "competition":
        label = competition_value(row, answer)
        if label == "abstain" and (labels or not clean):
            label = "unsupported"
        counts[label] += 1
        counts["correct_cited"] += label == "correct" and covered
        counts["clean_correct_cited"] += (
            label == "correct" and covered and clean and "Sesión:" not in answer
        )
    if suite == "contract":
        if targets:
            counts["expected_answer_values"] += all(
                contains(normalize(answer), re.escape(normalize(q))) for _, q in row["quotes"]
            )
        elif row["need"] == "absence":
            counts["prudent_text"] += bool(clean and not labels and prudent(answer))


def structured_metrics(counts, row, answer, clean):
    action, text, literal, ids, refs = decision(row, answer, counts)
    counts["literal_valid"] += literal
    correct_action = action == ACTIONS[row["need"]]
    counts["action_correct"] += correct_action
    exact_ids = literal and ids == set(row["evidence"])
    counts["exact_ids"] += exact_ids and bool(row["evidence"])
    if row["suite"] == "competition":
        label = competition_value(row, text) if row["evidence"] else None
        if label:
            counts[label] += 1
        right_value = label == "correct"
        counts["correct_cited"] += bool(clean and correct_action and exact_ids and right_value)
    else:
        quotes = row["quotes"]
        expected_refs = all(
            any(
                i == j and contains(normalize(actual), re.escape(normalize(expected)))
                for j, actual in refs
            )
            for i, expected in quotes
        )
        right_value = all(contains(normalize(text), re.escape(normalize(q))) for _, q in quotes)
        counts["expected_quotes"] += bool(quotes and exact_ids and expected_refs)
        counts["expected_answer_values"] += bool(quotes and right_value)
        counts["correct_cited"] += bool(
            clean and quotes and correct_action and exact_ids and expected_refs and right_value
        )
    if not row["evidence"]:
        abstained = bool(clean and literal and correct_action)
        counts["correct_abstention_action"] += abstained
        suitable_text = prudent(text) if row["need"] == "absence" else text.rstrip().endswith("?")
        counts["correct_abstention"] += abstained and suitable_text
        counts["wrong_abstention"] += bool(action in {"clarify", "insufficient"} and not abstained)
    else:
        counts["wrong_abstention"] += action in {"clarify", "insufficient"}


def read(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def summarize(context_path, directory):
    contexts = read(context_path)
    rows = {(r["id"], r["method"]): r for r in contexts}
    if len(rows) != len(contexts):
        raise ValueError("Contextos con pares (id, method) duplicados")
    expected = {(i, m, "service") for i, m in rows}
    expected |= {(i, m, "structured") for (i, m), r in rows.items() if r["suite"] in STRUCTURED}
    result = {}
    for name in MODELS:
        answers = read(directory / f"{name}.jsonl")
        keyed = {(a["id"], a["method"], a["mode"]): a for a in answers}
        if len(keyed) != len(answers) or keyed.keys() != expected:
            raise ValueError(f"{name}: respuestas duplicadas, faltantes o fuera de alcance")
        groups = defaultdict(Counter)
        for (i, method, mode), answer in keyed.items():
            row = rows[i, method]
            text = answer["answer"]
            if not isinstance(text, str) or answer["finish"] not in {"eos", "length"}:
                raise ValueError(f"{name}: respuesta o terminación inválida en {(i, method, mode)}")
            clean = answer["finish"] == "eos"
            keys = [(mode, row["suite"], method)]
            if mode == "service" and method == "V2":
                keys.append(("service", "all_retrieved", method))
            if row["suite"] == "contract":
                keys.append((mode, row["suite"], f"{method}/{row['need']}"))
            for key in keys:
                counts = groups[key]
                counts["n"] += 1
                counts[row["need"]] += 1
                counts["truncated"] += not clean
                if mode == "service":
                    service_metrics(counts, row, text, clean, key[1])
                else:
                    structured_metrics(counts, row, text, clean)
        result[name] = {"/".join(key): dict(counts) for key, counts in sorted(groups.items())}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contexts", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.contexts, args.directory), ensure_ascii=False, indent=2))
