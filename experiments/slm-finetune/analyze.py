"""Las mismas tablas de la comparación base para los modelos ajustados.

Uso: python experiments/slm-finetune/analyze.py data/processed/contexts.jsonl artifacts/slm-finetune
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def paired(evaluation, output, split="primary", baseline=None, tag=None):
    """`tag` (p. ej. _ft_v4) puntúa los ajustados de ese corpus; sin baseline, sin brazo base."""
    import hashlib
    import random

    from ramem.conversation.timeline import structured_answer

    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    items = read(evaluation)
    summary, review, key = {}, [], {}
    runs = {
        f"{model}/{arm}": output / f"{model}_ft_v3" / arm
        for model in ("gemma", "liquid")
        for arm in ("base", "sft")
    }
    if tag:
        runs = {f"{model}/sft": output / f"{model}{tag}" / "sft" for model in ("gemma", "liquid")}
    if baseline:
        baseline = Path(baseline)
        manifest = json.loads((baseline / "manifest.json").read_text())
        inputs = manifest["inputs"]
        input_key = "evaluation" if split == "primary" else "test"
        if hashlib.sha256(evaluation.read_bytes()).hexdigest() != inputs[input_key]["sha256"]:
            raise ValueError("La evaluación no coincide con el baseline")
        for component in ("decoder", "prompt"):
            entry = inputs[component]
            if hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"{component} cambió desde que se congeló el baseline")
        for name, provenance in manifest["outputs"].items():
            if hashlib.sha256((baseline / name).read_bytes()).hexdigest() != provenance["sha256"]:
                raise ValueError(f"Salida alterada en el baseline: {name}")
        runs = {
            **{
                f"{model}/base": baseline / f"{model}_ft_v3" / "base"
                for model in ("gemma", "liquid")
            },
            "ramem-original/base": baseline / "gemma_ft_v3_full" / "ramem-original",
            **{
                f"{model}/sft": output / f"{model}{tag or '_ft_v3_full'}" / "sft"
                for model in ("gemma", "liquid")
            },
        }
    for label, path in runs.items():
        model, arm = label.split("/")
        counts = defaultdict(Counter)
        directory = path if split == "primary" else path.with_name(path.name + f"-{split}")
        answers = read(directory / "answers.jsonl")
        for item, answer in zip(items, answers, strict=True):
            if item["id"] != answer["id"]:
                raise ValueError("Identificadores de evaluación desalineados")
            action = item.get("action", item.get("category"))
            group = counts[action]
            group["n"] += 1
            group["missing_evidence"] += bool(item.get("missing"))
            evidence = tuple(m["content"] for m in item["messages"])
            raw = answer["raw_answer"]
            group["truncated"] += answer["truncated"]
            try:
                result = json.loads(raw)
            except json.JSONDecodeError:
                result = None
            group["json_object"] += isinstance(result, dict)
            group["action_before_contract"] += (
                isinstance(result, dict) and result.get("action") == action
            )
            try:
                structured_answer(raw, evidence)
                valid = not answer["truncated"]
            except (ValueError, TypeError, KeyError, IndexError):
                valid = False
            group["valid_contract"] += valid
            group["action"] += valid and result["action"] == action
            code = hashlib.sha256(f"{label}/{item['id']}".encode()).hexdigest()[:12]
            key[code] = dict(model=model, arm=arm, id=item["id"], valid=valid, result=result)
            if not valid:
                continue
            review.append(
                dict(
                    id=code,
                    question=item["question"],
                    context=[
                        {"role": m["role"], "content": m["content"]} for m in item["messages"]
                    ],
                    reference=item.get("reference", item.get("target")),
                    expected=action,
                    raw_answer=raw,
                )
            )
        summary[label] = counts
    random.Random(42).shuffle(review)
    for filename, obj in (
        ("metrics.json", summary),
        ("review-input.json", review),
        ("review-key.json", key),
    ):
        (output / (filename if split == "primary" else f"{split}-{filename}")).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
        )
    review_path = output / "review.json"
    if split == "primary" and review_path.exists():
        judgements = json.loads(review_path.read_text())
        verdicts = {r["id"]: r for r in judgements}
        if len(verdicts) != len(judgements) or verdicts.keys() - key.keys():
            raise ValueError("Revisión con identificadores repetidos o desconocidos")
        by_id = {r["id"]: r for r in items}
        for code, result in key.items():
            item = by_id[result["id"]]
            group = summary[f"{result['model']}/{result['arm']}"][item["action"]]
            if not result["valid"]:
                continue
            verdict = verdicts[code]
            group["correct_visible"] += verdict["correct_visible"] is True
            group["correct_end_to_end"] += (
                verdict["correct_end_to_end"] is True
                and result["result"]["action"] == item["action"]
            )
        (output / "metrics-reviewed.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if sys.argv[1:2] == ["paired"]:
    paired(Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
    raise SystemExit


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slm-comparison"))
import analyze  # noqa: E402  # Comparación base

names = sorted(p.name[:-6] for p in Path(sys.argv[2]).glob("*_ft*.jsonl"))
analyze.MODELS = tuple(n for n in names if not n.endswith(".dev"))
summary = analyze.summarize(Path(sys.argv[1]), Path(sys.argv[2]))

# Needle solo responde las pruebas estructuradas; se puntúan con la misma función.
rows = {(r["id"], r["method"]): r for r in analyze.read(Path(sys.argv[1]))}
for path in sorted((Path(sys.argv[2]) / "needle").glob("*.jsonl")):
    if path.name.endswith(".dev.jsonl"):
        continue
    groups = defaultdict(Counter)
    for answer in analyze.read(path):
        row = rows[answer["id"], answer["method"]]
        counts = groups[f"structured/{row['suite']}/{answer['method']}"]
        counts["n"] += 1
        analyze.structured_metrics(counts, row, answer["answer"], not answer["error"])
    summary[path.stem] = {k: dict(v) for k, v in sorted(groups.items())}
print(json.dumps(summary, ensure_ascii=False, indent=2))
