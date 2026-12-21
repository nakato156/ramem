"""Consolida candidatos revisados sin lanzar inferencia ni habilitar entrenamiento."""

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from distill import ROOT, fingerprint, write
from transformers import AutoTokenizer

from ramem.conversation.timeline import structured_answer, training_prompt

BUILD = ROOT.with_name("v3-build")
OUT = Path("data/processed/slm-v3-candidates")
PARAMS = yaml.safe_load(Path(__file__).with_name("params.yaml").read_text())


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokenizers():
    for model in ("gemma", "liquid"):
        base = Path(os.getenv("RAMEM_WEIGHTS", "weights")) / model
        for name, expected in PARAMS["models"][model]["files"].items():
            if digest(base / name) != expected:
                raise ValueError(f"Archivo alterado en {model}/{name}")
        yield model, AutoTokenizer.from_pretrained(base, local_files_only=True)


def length(prompt, target, tokenizer):
    text = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
    whole = tokenizer.apply_chat_template([*prompt, dict(role="assistant", content=text)])
    if whole[: len(prefix)] != prefix:
        raise ValueError("incompatible_template")
    return len(whole)


def reviewed(slots):
    for row in lines(ROOT.with_name("live-v3") / "sft-candidates.jsonl"):
        yield row, []
    inputs = {r["id"]: r for r in read(BUILD / "input.json")}
    for path in sorted((BUILD / "review").glob("*.json")):
        teacher = read(BUILD / "teacher" / path.name)
        visible = read(BUILD / "visible" / path.name)
        for verdict, out, view in zip(read(path), teacher, visible, strict=True):
            key = verdict["id"]
            slot = slots[key]
            history = inputs[key]
            plan = read(BUILD / "plans" / f"{key}.json")
            if not (
                key == out["id"] == view["id"] == plan["id"]
                and view["question"] == history["query"]
            ):
                raise ValueError(key)
            messages = []
            issues = list(verdict["issues"])
            for i, text in zip(plan["visible"], plan["texts"], strict=True):
                turn = history["history"][i]
                if text != turn["content"]:
                    issues.append("truncated")
                messages.append(
                    dict(
                        id=str(i + 1),
                        session=str(turn["session"] + 1),
                        sequence=i + 1,
                        role=turn["role"],
                        content=text,
                        recent=turn["session"] == history["session"],
                    )
                )
            if view["messages"] != [dict(role=m["role"], content=m["content"]) for m in messages]:
                raise ValueError(key)
            row = dict(
                id=key,
                source=key.split(":")[0],
                language=slot["language"],
                question=view["question"],
                messages=messages,
                target=out["target"],
            )
            if slot["split"] == "dpo_pool":
                row["rejected"] = out.get("rejected")
            yield row, issues


def main():
    manifest = lines(ROOT / "partitions/manifest.jsonl")
    reserved = {x["id"]: x for x in manifest}
    slots = {
        x["id"]: x
        for x in [*lines(ROOT / "partitions/pilot.jsonl"), *read(BUILD / "assignments.json")]
    }
    if len(manifest) != len(reserved) or len(reserved) != 5000 or slots.keys() != reserved.keys():
        raise ValueError("Particiones incompletas")
    owners = {}
    for item in manifest:
        split = item["split"]
        meta = slots[item["id"]]
        if meta.get("split", "train_sft") != split:
            raise ValueError(item["id"])
        for group in item["groups"]:
            if owners.setdefault(group, split) != split:
                raise ValueError("Familia cruzada")
        if "theme" in meta:
            topic = fingerprint(meta["theme"].split(" / ")[-1])
            if owners.setdefault(topic, split) != split:
                raise ValueError("Tema repetido entre particiones")
    codecs = dict(tokenizers())
    accepted = defaultdict(list)
    seen = set()
    blocked = {
        fingerprint(r["query"])
        for r in read(ROOT.with_name("retrieval-v3") / "input.json")
        if not r["id"].startswith("original:")
    }
    excluded = {}
    lengths = {}
    for row, issues in reviewed(slots):
        key = row["id"]
        partition = reserved[key]
        split = partition["split"]
        if (
            key in seen
            or row["source"] != partition["source"]
            or row["language"] != slots[key]["language"]
        ):
            raise ValueError(key)
        seen.add(key)
        action = row["target"]["action"]
        row["category"] = action
        if action != slots[key]["action"]:
            issues.append("action_mismatch")
        query = fingerprint(row["question"])
        keys = {
            query,
            *(fingerprint(m["content"]) for m in row["messages"] if len(m["content"]) > 70),
        }
        if query in blocked or any(owners.get(k, split) != split for k in keys):
            issues.append("overlap")
        targets = [row["target"]]
        if split == "dpo_pool":
            if not row["rejected"] or row["target"] == row["rejected"]:
                issues.append("missing_preference")
            else:
                targets.append(row["rejected"])
        try:
            prompt = training_prompt(row["question"], row["messages"])
            for target in targets:
                structured_answer(json.dumps(target), tuple(m["content"] for m in row["messages"]))
            sizes = {m: max(length(prompt, t, c) for t in targets) for m, c in codecs.items()}
            if max(sizes.values()) > PARAMS["training"]["max_length"]:
                issues.append("over_length")
        except ValueError:
            issues.append("invalid_contract")
        if issues:
            excluded[key] = sorted(set(issues))
            continue
        lengths[key] = sizes
        blocked.add(query)
        owners.update(dict.fromkeys(keys, split))
        if split == "dpo_pool":
            row["chosen"] = row.pop("target")
        accepted[split].append(row)
    report = dict(
        status="research_candidates_only",
        reserved=Counter(x["split"] for x in manifest),
        checked=len(seen),
        excluded=excluded,
        partitions={},
        lengths=lengths,
    )
    pool = {
        r["id"] for source in ("qaconv", "trust") for r in read(BUILD / f"{source}-excerpt.json")
    }
    withheld = set(read(BUILD / "withheld.json"))
    history = {r["id"] for r in read(BUILD / "input.json")}
    ledger = []
    for key, partition in reserved.items():
        slot = slots[key]
        if key in excluded:
            state = "excluded"
        elif key in seen:
            state = "candidate"
        elif "split" not in slot:
            state = "pilot_quarantine"
        elif key in withheld:
            state = "withheld"
        elif key in history:
            state = "pending_review"
        elif partition["source"] != "original" and key not in pool:
            state = "source_filter"
        else:
            state = "pending"
        ledger.append(
            dict(
                id=key,
                source=partition["source"],
                split=partition["split"],
                language=slot["language"],
                action=slot["action"],
                status=state,
            )
        )
    write(OUT / "inventory.jsonl", ledger)
    report["inventory_sha256"] = digest(OUT / "inventory.jsonl")
    report["states"] = Counter(x["status"] for x in ledger)
    for split in sorted(report["reserved"]):
        rows = accepted[split]
        path = OUT / ({"train_sft": "train", "dpo_pool": "dpo"}.get(split, split) + ".jsonl")
        write(path, rows)
        report["partitions"][split] = dict(
            rows=len(rows),
            sha256=digest(path),
            **{k: Counter(x[k] for x in rows) for k in ("source", "category", "language")},
        )
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["partitions"], len(excluded))


def fingerprints(rows):
    return {
        "ids": {r["id"] for r in rows},
        "families": {r["family"] for r in rows if r.get("family")},
        "questions": {fingerprint(r.get("question", r.get("query"))) for r in rows},
        "long_messages": {
            fingerprint(m["content"])
            for r in rows
            for m in r.get("messages", r.get("history"))
            if len(m["content"]) >= 70
        },
        "contexts": {
            fingerprint(" ".join(m["content"] for m in r.get("messages", r.get("history"))))
            for r in rows
        },
    }


def build_full():
    """Une el corpus histórico acumulado y el último corte revisado de V3."""
    historical = OUT.with_name("slm-v2")
    destination = OUT.with_name("slm-v3-full")
    manifest = {}
    partitions = {}
    for split in ("train", "development", "test"):
        old_path = historical / f"{split}.jsonl"
        new_path = OUT / f"{split}.jsonl"
        for source, path in (("slm-v2", old_path), ("slm-v3", new_path)):
            expected = PARAMS["data"][source].get(path.name)
            if expected and digest(path) != expected:
                raise ValueError(f"Corpus de origen alterado: {path}")
        old = lines(old_path) if split != "test" else []
        new = lines(new_path)
        for row in old:
            row["question"] = row.pop("query")
            row["messages"] = [
                dict(message, id=str(i), session="1", sequence=i, recent=False)
                for i, message in enumerate(row["messages"], 1)
            ]
        merged = old + new
        if len({r["id"] for r in merged}) != len(merged):
            raise ValueError(f"Identificadores repetidos en {split}")
        partitions[split] = merged
        manifest[split] = dict(historical=len(old), reviewed_v3=len(new))
    independent = read(ROOT.with_name("v3-sft-eval") / "input.json")
    partitions["independent"] = independent

    from itertools import combinations

    fingerprints_by_split = {name: fingerprints(rows) for name, rows in partitions.items()}
    audit = {}
    for (left, first), (right, second) in combinations(fingerprints_by_split.items(), 2):
        counts = {name: len(values & second[name]) for name, values in first.items()}
        if any(counts.values()):
            raise ValueError(f"Solapamiento entre {left} y {right}: {counts}")
        audit[f"{left}/{right}"] = counts
    for split in manifest:
        path = destination / f"{split}.jsonl"
        write(path, partitions[split])
        manifest[split]["sha256"] = digest(path)
    manifest["split_audit"] = audit
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def build_weighted():
    """Muestrea solo entrenamiento y preserva los cortes retenidos byte a byte."""
    import random

    parent = OUT.with_name("slm-v3-full")
    destination = OUT.with_name("slm-v3-weighted")
    provenance = read(parent / "manifest.json")
    for split in ("train", "development", "test"):
        file = parent / f"{split}.jsonl"
        if digest(file) != provenance[split]["sha256"]:
            raise ValueError(f"Corte de origen alterado: {file}")
    rng = random.Random(42)
    rows = lines(parent / "train.jsonl")
    quotas = {"answer": 4186, "insufficient": 2283, "clarify": 1142}
    if len(rows) != sum(quotas.values()):
        raise ValueError("Las cuotas deben sumar el tamaño original")
    selected = []
    for action, quota in quotas.items():
        pool = [r for r in rows if r["target"]["action"] == action]
        cycles, remainder = divmod(quota, len(pool))
        selected.extend(pool * cycles + rng.sample(pool, remainder))
    rng.shuffle(selected)
    write(destination / "train.jsonl", selected)
    for split in ("development", "test"):
        filename = f"{split}.jsonl"
        (destination / filename).write_bytes((parent / filename).read_bytes())
    manifest = dict(
        parent=str(parent),
        seed=42,
        quotas=quotas,
        unique_rows=len({r["id"] for r in selected}),
        source_sha256=provenance["train"]["sha256"],
        split_audit=provenance["split_audit"],
        files={
            name: digest(destination / name)
            for name in ("train.jsonl", "development.jsonl", "test.jsonl")
        },
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def build_v4():
    """Corpus V4: historias aprobadas por los jueces más lo que se conserva del corpus anterior.

    Se retiran las plantillas sintéticas y casi todo SQuAD traducido. Ninguna familia de un corte
    comparte texto con uno de mayor prioridad (independiente > prueba > desarrollo > entrenamiento).
    """
    import random

    stories = Path("data/interim/v4")
    parent = OUT.with_name("slm-v3-full")
    destination = OUT.with_name("slm-v4")
    old = lines(parent / "train.jsonl")
    rng = random.Random(42)
    kept = [r for r in old if r["source"] in ("original", "qaconv", "trust")]
    for source, quota in (("squad-es", 350), ("squad-es-v2", 150)):
        kept += rng.sample([r for r in old if r["source"] == source], quota)
    partitions = {
        "independent": read(ROOT.with_name("v3-sft-eval") / "input.json"),
        "test": lines(stories / "test/rows-clean.jsonl"),
        "development": lines(stories / "dev/rows-clean.jsonl"),
        "train": lines(stories / "full/rows-clean.jsonl") + kept,
    }
    manifest, above = {}, {}
    for split, rows in partitions.items():
        clash = set()
        for row in rows:
            mine = fingerprints([row])
            if any(mine[k] & v for k, v in above.items() if k != "families"):
                clash.add(row.get("family", row["id"]))
        rows = [r for r in rows if r.get("family", r["id"]) not in clash]
        for key, values in fingerprints(rows).items():
            above.setdefault(key, set()).update(values)
        if split == "independent":
            continue
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Identificadores repetidos en {split}")
        rng.shuffle(rows)
        write(destination / f"{split}.jsonl", rows)
        manifest[split] = dict(
            rows=len(rows),
            families_removed_for_overlap=len(clash),
            sources=dict(Counter(r["source"] for r in rows)),
            actions=dict(Counter(r["target"]["action"] for r in rows)),
            writers=dict(Counter(r.get("writer", "anterior") for r in rows)),
            sha256=digest(destination / f"{split}.jsonl"),
        )
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["full"]:
        build_full()
    elif sys.argv[1:] == ["weighted"]:
        build_weighted()
    elif sys.argv[1:] == ["v4"]:
        build_v4()
    else:
        main()
