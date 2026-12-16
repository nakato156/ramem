"""Particiones previas a la traducción y piloto de investigación."""

import hashlib
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path("data/interim/slm-v3")
SPLITS = ("train_sft", "dpo_pool", "development", "test")
QUOTAS = {
    "qaconv": (1200, 150, 150, 200),
    "trust": (600, 250, 100, 100),
    "original": (1200, 350, 250, 450),
}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


def fingerprint(s):
    return hashlib.sha256(re.sub(r"\W+", " ", s.casefold()).strip().encode()).hexdigest()


def sources():
    with zipfile.ZipFile("data/raw/qaconv/data.zip") as z:
        data = json.loads(z.read("QAConv-V1.1/trn.json"))
        articles = json.loads(z.read("QAConv-V1.1/article_segment.json"))
    for x in data:
        sid = x["article_segment_id"]
        if not sid.startswith(("supreme_court-", "newsdial-", "openslack-")):
            continue
        turns = articles[sid]["seg_dialog"]
        if not turns or not x["article_full_id"]:
            continue
        yield "qaconv", x["id"], x["article_full_id"], x["question"], x["answers"], turns
    with open("data/raw/trust-align/train.json") as stream:
        for i, line in enumerate(stream):
            x = json.loads(line)
            prompt = x["prompt"].split("\n\nQuestion: ")[-1]
            parts = re.split(r"\n+Document \[\d+\]", prompt.removesuffix("\n\nAnswer:"))
            if len(parts) < 2:
                continue
            docs = [dict(text=t.strip(), speaker="Document") for t in parts[1:]]
            titles = [d["text"].split("):")[0] for d in docs]
            yield "trust", str(i), titles, parts[0].strip(), x["chosen"], docs


def compact(source, answer, turns):
    if source == "qaconv":
        matches = [
            i for i, t in enumerate(turns) if any(a.lower() in t["text"].lower() for a in answer)
        ]
        if not matches:
            return []
        i = matches[0]
        return turns[max(i - 1, 0) : i + 2]
    refs = re.findall(r"\[(\d+)\]", answer)
    if not refs or int(refs[0]) > len(turns):
        return []
    return [t for i, t in enumerate(turns, 1) if str(i) in refs or i == 1][:3]


def partition():
    rng = random.Random(42)
    old = set()
    for path in [
        Path("data/processed/contexts.jsonl"),
        *Path("data/processed").glob("slm-v[12]/*.jsonl"),
    ]:
        for line in path.open():
            row = json.loads(line)
            old.add(fingerprint(row.get("query", "")))
            old.update(fingerprint(m["content"]) for m in row.get("messages", []))
    groups = {}
    pilot = []
    for src, num, families, q, answer, turns in sources():
        key = src + ":" + str(num)
        ids = {fingerprint(f) for f in families} | {fingerprint(q)}
        ids.update(fingerprint(t["text"]) for t in turns if len(t["text"]) > 70)
        if ids & old or len(q) < 16:
            continue
        excerpt = compact(src, answer, turns)
        text = " ".join(t["text"] for t in excerpt)
        eligible = bool(
            120 < len(text) < 1200
            and not re.search(r"@|https?://|\d{7}|\b(?:phone|email|address)\b", q + text, re.I)
        )
        groups[key] = (src, ids, eligible)
        if eligible:
            pilot.append(
                dict(id=key, question=q, reference=answer, context=[t["text"] for t in excerpt])
            )
    used = set()
    manifest = []
    for src, counts in QUOTAS.items():
        labels = [split for split, n in zip(SPLITS, counts, strict=True) for _ in range(n)]
        rng.shuffle(labels)
        if src == "original":
            keys = [f"original:{i}" for i in range(len(labels))]
        else:
            keys = [k for k, v in groups.items() if v[0] == src]
            rng.shuffle(keys)
        assigned = {}
        for k in keys:
            if not labels:
                break
            if src == "original":
                ids = {fingerprint(k)}
            else:
                _, ids, _ = groups[k]
            linked = {assigned[i] for i in ids if i in assigned}
            if len(linked) > 1 or (linked and next(iter(linked)) not in labels):
                continue
            split = next(iter(linked)) if linked else labels[-1]
            labels.remove(split)
            assigned.update(dict.fromkeys(ids, split))
            manifest.append(dict(id=k, source=src, split=split, groups=sorted(ids)))
        assert not labels, (src, len(labels))
        used.update(r["id"] for r in manifest if r["split"] == "train_sft")
    seen = set()
    cases = []
    rng.shuffle(pilot)
    counts = Counter()
    for x in pilot:
        k = x["id"]
        src, ids, _ = groups[k]
        if k in used and not ids & seen and counts[src] < {"qaconv": 40, "trust": 20}[src]:
            cases.append(x)
            seen.update(ids)
            counts[src] += 1
    print(counts)
    assert len(cases) == 60
    cases.extend(dict(id=k) for k in sorted(used) if k.startswith("original:"))
    cases = cases[:100]
    for src, n in [("original", 40), ("qaconv", 40), ("trust", 20)]:
        subset = [r for r in cases if r["id"].startswith(src + ":")]
        langs = ["es"] * (n // 2) + ["en"] * (3 * n // 10) + ["mixed"] * (n // 5)
        actions = (
            ["answer"] * (n * 55 // 100)
            + ["insufficient"] * (3 * n // 10)
            + ["clarify"] * (n * 15 // 100)
        )
        rng.shuffle(langs)
        rng.shuffle(actions)
        for row, lang, act in zip(subset, langs, actions, strict=True):
            row.update(language=lang, action=act)
    write(ROOT / "partitions/manifest.jsonl", manifest)
    write(ROOT / "partitions/pilot.jsonl", cases)


def audit(second=False):
    """Recalcula los diagnósticos sin consultar al profesor ni cargar pesos."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier

    from ramem.conversation.timeline import structured_answer, training_prompt

    root = ROOT.with_name("pilot2") if second else ROOT

    def rows(stage, start=0):
        return [
            r
            for n in range(start, 100, 10)
            for r in json.loads((root / stage / f"{n}.json").read_text())
        ]

    slots = list(map(json.loads, (ROOT / "partitions/pilot.jsonl").read_text().splitlines()))
    allocated = {}
    for r in map(json.loads, (ROOT / "partitions/manifest.jsonl").read_text().splitlines()):
        for group in r["groups"]:
            assert allocated.setdefault(group, r["split"]) == r["split"]
    results = []
    features = []
    transitions = Counter()
    defects = Counter()
    drafts = json.loads((root / "ready.json").read_text()) if second else rows("translated")
    contexts = rows("visible" if second else "retrieved")
    answers = rows("teacher" if second else "distilled")
    truncated = set()
    for slot, draft, visible, out, review in zip(
        slots, drafts, contexts, answers, rows("review"), strict=True
    ):
        key = slot["id"]
        assert all(x["id"] == key for x in [draft, visible, out, review])
        messages = []
        for item in visible["messages"]:
            if second:
                index = item["index"]
                original = draft["messages"][index]
                role = original["role"]
                assert item["role"] == role
                text = original["content"]
                if role not in ("user", "assistant"):
                    text = f"{role}: {text}"
                assert text.strip().startswith(item["content"])
                if len(text.strip()) > len(item["content"]):
                    truncated.add(key)
                # Imported excerpts are attributed within the text, as in retrieval.
                role = role if role in ("user", "assistant") else "user"
            else:
                index = draft["messages"].index(item["content"])
                role = item["role"]
            messages.append(
                dict(
                    id=str(index + 1),
                    session="1",
                    sequence=index + 1,
                    content=item["content"],
                    role=role,
                    recent=False,
                )
            )
        training_prompt(visible["question"], messages)
        target = {k: v for k, v in out.items() if k != "id"}
        issues = set(review["issues"])
        try:
            structured_answer(json.dumps(target), tuple(m["content"] for m in messages))
        except ValueError:
            issues.add("invalid")
        transitions[slot["action"] + " -> " + target["action"]] += 1
        if slot["action"] != target["action"]:
            issues.add("mismatch")
        defects.update(issues)
        source = key.split(":")[0]
        features.append(
            dict(
                source=source,
                n=len(messages),
                length=sum(len(m["content"]) for m in messages),
                query=len(visible["question"]),
                first=visible["question"].lower().split()[0],
                language=slot["language"],
            )
        )
        results.append(
            dict(
                id=key,
                source=source,
                language=slot["language"],
                question=visible["question"],
                messages=messages,
                target=target,
                issues=sorted(issues),
            )
        )
    X = DictVectorizer().fit_transform(features)
    y = [r["target"]["action"] for r in results]
    score = cross_val_score(
        DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42),
        X,
        y,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
    ).mean()
    report = dict(
        actions=Counter(y),
        transitions=transitions,
        issues=defects,
        flagged=sum(bool(r["issues"]) for r in results),
        shortcut_accuracy=round(float(score), 3),
        baseline=max(Counter(y).values()) / len(y),
    )
    if second:
        report["truncated"] = sorted(truncated)
        controls = rows("control", 60)
        losses = {}
        for ref, full, visible in zip(controls, drafts[60:], contexts[60:], strict=True):
            assert ref["id"] == full["id"] == visible["id"]
            texts = tuple(m["content"] for m in full["messages"])
            structured_answer(json.dumps({k: v for k, v in ref.items() if k != "id"}), texts)
            cited = {item["message"] for item in ref["evidence"]}
            retrieved = {m["index"] + 1 for m in visible["messages"]}
            if cited - retrieved:
                losses[ref["id"]] = sorted(cited - retrieved)
        report["control_actions"] = Counter(r["action"] for r in controls)
        report["missing_control_citations"] = losses
        report["over_five"] = sum(len(row["messages"]) > 5 for row in drafts)
        for name in QUOTAS:
            subset = [row for row in results if row["source"] == name]
            report[name] = dict(count=len(subset), flagged=sum(bool(x["issues"]) for x in subset))
        before = list(map(json.loads, (ROOT / "pilot.jsonl").read_text().splitlines()))
        assert [x["id"] for x in before] == [x["id"] for x in results]
        report["changes"] = Counter(
            f"{bool(a['issues'])} -> {bool(b['issues'])}"
            for a, b in zip(before, results, strict=True)
        )
    write(root / "pilot.jsonl", results)
    (root / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["partition", "audit", "audit2"])
    stage = parser.parse_args().stage
    if stage == "partition":
        partition()
    else:
        audit(second=stage == "audit2")
