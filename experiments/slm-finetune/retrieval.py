"""Diagnóstico de selección con plan semántico neutro. prepare local, rank en GPU."""

import json
import sys
from pathlib import Path


def prepare():
    sys.path.insert(0, "experiments/v2")
    from competing_memories import competing_cases

    p = Path("data/interim/pilot2")
    rows = []
    refs = [
        r for i in range(60, 100, 10) for r in json.loads((p / f"control/{i}.json").read_text())
    ]
    for r, ref in zip(json.loads((p / "ready.json").read_text())[60:], refs, strict=True):
        assert r["id"] == ref["id"]
        rows.append(
            dict(
                id=r["id"],
                query=r["question"],
                history=[dict(m, session=0) for m in r["messages"]],
                session=1,
                evidence=sorted({m["message"] - 1 for m in ref["evidence"]}),
                category=ref["action"],
            )
        )
    rows.extend(competing_cases())
    Path("data/interim/retrieval-v3/input.json").write_text(json.dumps(rows, ensure_ascii=False))


def choices(ranked, history):
    yield "A", ranked[:5]
    yield "B", ranked[:10]

    def neighbors(i):
        return [
            j
            for j in (i - 1, i + 1)
            if 0 <= j < len(history) and history[j]["session"] == history[i]["session"]
        ]

    from ramem.conversation.v2 import with_neighbors

    yield "C", with_neighbors(ranked, [m["session"] for m in history], 5)
    selected = []
    for i in ranked:
        if i in selected:
            continue
        pair = [i]
        j = i + 1 if history[i]["role"] == "user" else i - 1
        if j in neighbors(i) and history[j]["role"] != history[i]["role"]:
            pair.append(j)
        if len(selected) + len(pair) <= 10:
            selected.extend(pair)
    yield "D", selected


def rank():
    from datetime import datetime

    from ramem.conversation.timeline import Turn, render
    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    model = EmbeddingGemmaEmbedder("google/embeddinggemma-300m", 256, device="cuda")
    rows = json.loads(Path("input.json").read_text())
    for r in rows:
        h = r["history"]
        pool = [i for i, m in enumerate(h) if m["session"] != r["session"]]
        recent = set(range(len(h))) - set(pool)
        vec = model.embed_query(r["query"])
        scores = model.embed_documents([h[i]["content"] for i in pool]) @ vec
        ranked = [pool[j] for j in sorted(range(len(pool)), key=lambda j: (-scores[j], -j))]
        turns = [
            Turn(
                str(i),
                str(m["session"]),
                i,
                m["role"],
                m["content"],
                datetime.fromisoformat(m["at"]) if "at" in m else None,
                i in recent,
            )
            for i, m in enumerate(h)
        ]
        r["methods"] = {}
        for key, ids in choices(ranked, h):
            assert len(set(ids)) == len(ids) and not recent.intersection(ids)
            ids.sort()

            def cost(seq, items=turns):
                return (len(render([items[i] for i in seq])) + 3) // 4

            assert cost(ids) <= 2048 and cost(sorted(recent)) + (len(r["query"]) + 3) // 4 <= 768
            r["methods"][key] = dict(
                ids=ids,
                tokens=cost(ids),
                coverage=set(r["evidence"]) <= set(ids),
                visible=sorted(set(ids) | recent),
            )
    Path("results.json").write_text(json.dumps(rows, ensure_ascii=False))


def report():
    rows = json.loads(Path("data/interim/retrieval-v3/results.json").read_text())
    root = Path("data/interim/retrieval-v3")
    negatives = [x for path in root.glob("negative-*.json") for x in json.loads(path.read_text())]
    for method in "ABCD":
        predictions = [x for x in negatives if method in x["methods"]]
        assert sorted(x["row"] for x in predictions) == [
            i
            for i, r in enumerate(rows)
            if r["category"] in ("insufficient", "sugerencia", "ausente")
        ]
        print(
            method,
            "abstenciones",
            sum(x["action"] == "insufficient" for x in predictions),
            len(predictions),
        )
    for subset in (rows[:40], rows[40:]):
        for method in "ABCD":
            good = [r for r in subset if r["evidence"]]
            missed = [r["id"] for r in good if not r["methods"][method]["coverage"]]
            print(
                method,
                len(good) - len(missed),
                len(good),
                round(sum(r["methods"][method]["tokens"] for r in subset) / len(subset)),
                missed,
            )


def stage(planned=False):
    """Solo familias SFT propias. Nunca incluir competencia ni filas observadas."""
    from ramem.conversation.timeline import structured_answer, training_prompt

    base = Path("data/interim/retrieval-v3")
    root = base.with_name("live-v3") if planned else base
    pilot = Path("data/interim/slm-v3/partitions")
    allowed = {
        r["id"]
        for r in map(json.loads, (pilot / "manifest.jsonl").read_text().splitlines())
        if r["split"] == "train_sft" and r["source"] == "original"
    }
    slots = {r["id"]: r for r in map(json.loads, (pilot / "pilot.jsonl").read_text().splitlines())}
    results = {r["id"]: r for r in json.loads((base / "results.json").read_text())}
    clean = []
    for n in range(60, 100, 10):
        batches = [
            json.loads((root / folder / f"{n}.json").read_text())
            for folder in ("visible", "teacher", "review")
        ]
        for row, out, review in zip(*batches, strict=True):
            key = row["id"]
            assert key == out["id"] == review["id"] and key in allowed
            case = results[key]
            if planned:
                record = json.loads((root / "plans" / f"{key}.json").read_text())
                expected = record["visible"]
            else:
                expected = case["methods"]["C"]["ids"]
            assert expected == [m["index"] for m in row["messages"]]
            assert case["query"] == row["question"]
            messages = []
            for m in row["messages"]:
                i = m["index"]
                assert m["content"] == case["history"][i]["content"]
                messages.append(
                    dict(
                        id=str(i + 1),
                        session="1",
                        sequence=i + 1,
                        role=m["role"],
                        content=m["content"],
                        recent=False,
                    )
                )
            training_prompt(row["question"], messages)
            target = {k: v for k, v in out.items() if k != "id"}
            structured_answer(json.dumps(target), tuple(m["content"] for m in messages))
            if planned:
                prior = json.loads((base / "review" / f"{n}.json").read_text())
                previous = next(x for x in prior if x["id"] == key)
                if previous["issues"]:
                    print("revisión previa", key, previous["issues"])
                    continue
            if review["issues"] or target["action"] != slots[key]["action"]:
                print("revisar", key, review["issues"])
                continue
            clean.append(
                dict(
                    id=key,
                    family=key,
                    source="original",
                    language=slots[key]["language"],
                    question=row["question"],
                    messages=messages,
                    target=target,
                )
            )
    assert len(clean) == len({r["id"] for r in clean})
    (root / "sft-candidates.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean)
    )
    print(len(clean), "candidatos SFT")


def live():
    """Run the configured planner on GPU, without exposing annotations to either model."""
    import os
    from datetime import UTC, datetime, timedelta
    from tempfile import TemporaryDirectory

    from ramem.config import AppConfig, RetrievalConfig
    from ramem.conversation.service import ConversationService
    from ramem.memory.embeddings import EmbeddingGemmaEmbedder
    from ramem.memory.planner import FunctionPlanner

    planner = FunctionPlanner(device="cuda")
    embedder = EmbeddingGemmaEmbedder("google/embeddinggemma-300m", 256, device="cuda")
    rows = json.loads(Path("input.json").read_text())

    def replay(row):
        path = Path("plans") / (row["id"].replace("/", "-") + ".json")
        if path.exists():
            return
        with TemporaryDirectory() as tmp:
            os.environ["RAMEM_DATA_DIR"] = tmp
            config = AppConfig(
                retrieval=RetrievalConfig(
                    architecture="v2", expand_neighbors=True, timezone=row.get("zone", "UTC")
                )
            )
            service = ConversationService(config, embedder=embedder)
            store = service.store
            sessions = {}
            source = {}
            for i, m in enumerate(row["history"]):
                if m["session"] not in sessions:
                    sessions[m["session"]] = store.create_session().session_id
                stamp = (
                    datetime.fromisoformat(m["at"])
                    if "at" in m
                    else (datetime(2025, 1, 1, tzinfo=UTC) + timedelta(minutes=i))
                )
                msg = store.append_message(
                    sessions[m["session"]], m["role"], m["content"], created_at=stamp
                )
                source[msg.message_id] = i
            if row["session"] not in sessions:
                sessions[row["session"]] = store.create_session().session_id
            active = sessions[row["session"]]
            stamp = datetime.fromisoformat(row.get("at", "2025-01-02T00:00:00+00:00"))
            store.append_message(active, "user", row["query"], created_at=stamp)
            plans = []

            def predict(query, today, recent):
                try:
                    plan = planner(query, today, recent)
                except (ValueError, RuntimeError, OSError):
                    if not planner.outputs:
                        raise
                    for session in sessions.values():
                        history = [m for m in store.messages(session) if m.created_at < stamp]
                        for chunk in service.chunker.build_history_chunks(history):
                            store.add_chunk(chunk)
                    service.worker.drain()
                    raise
                plans.append(plan.model_dump(mode="json"))
                return plan

            builder = service.context_builder
            builder.planner = predict
            context = builder.build(active, row["query"])
            if not planner.outputs:
                raise RuntimeError("El planificador no generó salida")
            ids = [source[k] for k in context.timeline_ids]
            assert len(ids) == len(set(ids))
            result = dict(
                id=row["id"],
                plan=plans[0] if plans else None,
                raw=planner.outputs[0],
                route=builder.route,
                visible=ids,
                texts=context.visible_texts,
                memory_tokens=context.memory_tokens,
            )
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False))
            print(row["id"], builder.route, len(ids), flush=True)

    for row in rows:
        replay(row)


def inspect_live():
    from collections import Counter

    base = Path("data/interim/retrieval-v3")
    root = Path("data/interim/live-v3")
    rows = json.loads((base / "results.json").read_text())
    visible = []
    for name, cases in [("original", rows[:40]), ("competition", rows[40:])]:
        counts = Counter()
        for row in cases:
            key = row["id"]
            live = json.loads((root / "plans" / (key.replace("/", "-") + ".json")).read_text())
            assert live["id"] == key
            ids = live["visible"]
            assert ids == sorted(set(ids))
            counts[live["route"]] += 1
            counts["changed"] += ids != row["methods"]["C"]["visible"]
            p = live["plan"] or {}
            counts["current"] += p.get("scope") == "current"
            counts["semantic"] += bool(p.get("semantic_query"))
            if row["evidence"]:
                counts["positive"] += 1
                counts["covered"] += set(row["evidence"]) <= set(ids)
                if not set(row["evidence"]) <= set(ids):
                    print("Evidencia ausente", key)
                counts["scope_conflict"] += p.get("scope") == "current" and any(
                    row["history"][i]["session"] != row["session"] for i in row["evidence"]
                )
                counts["role_conflict"] += any(
                    p.get("role", "both") not in ("both", row["history"][i]["role"])
                    for i in row["evidence"]
                )
            if name == "original":
                messages = []
                for i, t in zip(ids, live["texts"], strict=True):
                    m = row["history"][i]
                    assert t == m["content"]
                    messages.append(dict(index=i, role=m["role"], content=t))
                visible.append(dict(id=key, question=row["query"], messages=messages))
        print(name, counts)
        (root / f"{name}.json").write_text(json.dumps(counts, indent=2))
        if name == "original":
            (root / "visible").mkdir(exist_ok=True)
            for i in range(0, 40, 10):
                (root / "visible" / f"{i + 60}.json").write_text(
                    json.dumps(visible[i : i + 10], ensure_ascii=False)
                )


def freeze_evaluation():
    """Materializa la evidencia visible de cada historia de evaluación."""
    from datetime import UTC, datetime, timedelta

    from ramem.conversation.timeline import training_prompt

    rows = json.loads(Path("input.json").read_text())
    if len(rows) != 60 or len({r["id"] for r in rows}) != 60:
        raise ValueError("Se requieren 60 historias únicas")
    frozen = []
    start = datetime(2025, 1, 1, tzinfo=UTC)
    for row in rows:
        plan = json.loads((Path("plans") / f"{row['id']}.json").read_text())
        if plan["id"] != row["id"]:
            raise ValueError(row["id"])
        messages = []
        for idx, content in zip(plan["visible"], plan["texts"], strict=True):
            turn = row["history"][idx]
            messages.append(
                dict(
                    id=str(idx),
                    session=str(turn["session"] + 1),
                    sequence=idx,
                    at=turn.get("at", (start + timedelta(minutes=idx)).isoformat()),
                    role=turn["role"],
                    recent=turn["session"] == row["session"],
                    content=content,
                )
            )
        training_prompt(row["query"], messages)
        frozen.append(
            dict(
                id=row["id"],
                question=row["query"],
                messages=messages,
                language=row["language"],
                action=row["action"],
                reference=row["reference"],
                missing=sorted(set(row["evidence"]) - set(plan["visible"])),
            )
        )
    Path("evaluation.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in frozen)
    )


if __name__ == "__main__":
    {
        "prepare": prepare,
        "rank": rank,
        "live": live,
        "freeze-eval": freeze_evaluation,
        "inspect": inspect_live,
        "report": report,
        "stage": stage,
        "stage-live": lambda: stage(planned=True),
    }[sys.argv[1]]()
