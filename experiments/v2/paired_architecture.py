"""Comparación emparejada del constructor V1 con la arquitectura opcional V2."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zoneinfo import ZoneInfo

from competing_memories import competing_cases
from corpus import digest
from pilot import MODELS, weights
from pilot2_corpus import load
from pilot2_run import provenance, write
from retrieval_pilot import before_query, instant, prepare_case, score
from topic_retrieval import SOURCE, cases

from ramem.conversation.models import RetrievedMemory
from ramem.conversation.v2 import PlannedContextBuilder
from ramem.memory.planner import FunctionPlanner, Plan

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "pilot2_corpus_revised"
BATCH = 8


def datasets():
    stories = json.loads(SOURCE.read_text())
    return dict(
        competition=list(competing_cases()),
        development=load(CORPUS, "development"),
        test=load(CORPUS, "test"),
        topics=[c for story in stories for c in cases(story)],
    )


def turn(case):
    prior = sorted(before_query(case), key=lambda m: (instant(m["at"]), m["id"]))
    local = [m for m in prior if m["session"] == case["session"]]
    today = instant(case["at"]).astimezone(ZoneInfo(case["zone"])).date().isoformat()
    return case["query"], today, [dict(role=m["role"], content=m["content"]) for m in local[-2:]]


def compare(case, embedder, plan, out, ms, folder, answer=False, controls=False):
    history = before_query(case)
    service, active, current, messages, source, originals, _ = prepare_case(
        case, history, folder, embedder
    )
    one = service.context_builder

    def replay(query, today, recent):
        assert (query, today, recent) == turn(case)
        if plan is None:
            raise ValueError("Llamada inválida")
        return plan

    two = PlannedContextBuilder(service.store, service.retriever, one.config, replay, case["zone"])
    rows = []
    builders = [("V1", one), ("V2", two)]
    if controls:
        neutral = PlannedContextBuilder(
            service.store, service.retriever, one.config, lambda *_: Plan(), case["zone"]
        )
        builders.append(("neutral", neutral))
    for name, builder in builders:
        start = perf_counter()
        context = builder.build(active, case["query"])
        elapsed = (perf_counter() - start) * 1000
        if name == "V1":
            reference = context.recent_messages
        else:
            assert context.recent_messages == reference
        recent = {
            source[m.message_id]
            for m in context.recent_messages
            if m.message_id != current.message_id and m.content == messages[m.message_id].content
        }
        cites = {}
        for memory in context.memories:
            chunk = memory.chunk
            cites[memory.evidence_id] = [source[k] for k in chunk.message_ids]
            if chunk.chunk_id not in originals:
                assert len(chunk.message_ids) == 1
                m = messages[chunk.message_ids[0]]
                assert chunk.text == service.chunker._render([m])
                originals[chunk.chunk_id] = chunk
        row = score(
            case,
            name,
            context,
            messages,
            source,
            recent,
            elapsed + (ms if name == "V2" else 0),
            builder.route if name != "V1" else "v1",
            originals,
        )
        assert set(row["visible"]) == {i for ids in cites.values() for i in ids}
        assert not recent.intersection(row["visible"])
        row.update(citations=cites, memory_tokens=context.memory_tokens)
        if answer:
            row["prompt"] = service._prompt(context)
        if name == "V2":
            row.update(plan=plan.model_dump(mode="json") if plan else None, raw=out, planner_ms=ms)
        rows.append(row)
    if controls and answer:
        # The annotated source is only exposed in this diagnostic condition.
        evidence = [m for k, m in messages.items() if source[k] in case["evidence"]]
        memories = tuple(
            RetrievedMemory(chunk=service.chunker.build_history_chunks([m])[0]) for m in evidence
        )
        ideal = one.build_from_memories(case["query"], memories).model_copy(
            update={"recent_messages": reference, "recent_tokens": context.recent_tokens}
        )
        citations = {
            m.evidence_id: [source[k] for k in m.chunk.message_ids] for m in ideal.memories
        }
        assert [i for ids in citations.values() for i in ids] == case["evidence"]
        assert all(
            m.chunk.text == service.chunker._render([msg])
            for m, msg in zip(ideal.memories, evidence, strict=True)
        )
        rows.append(
            dict(id=case["id"], method="ideal", prompt=service._prompt(ideal), citations=citations)
        )
    return rows


def main():
    import torch

    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--answers", type=Path)
    args = p.parse_args()
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    if args.answers:
        from answer_pairs import generate

        rows = list(map(json.loads, (root / "scores.jsonl").read_text().splitlines()))
        generate(
            [
                {k: r[k] for k in ("id", "method", "prompt", "citations")}
                for r in rows
                if "prompt" in r
            ],
            args.answers,
            root,
        )
        return
    suites = datasets()
    if args.smoke:
        suites = {"development": suites["development"][:2]}
    manifest = provenance(CORPUS, "paired")
    audit = json.loads((HERE / "reports/pilot-02/revised/audit.json").read_text())
    if audit["manifest"] != manifest["manifest"] or audit["blocking"] or not audit["semantic"]:
        raise ValueError("Auditoría incompatible")
    manifest["models"].pop("audit")
    manifest["models"]["FunctionGemma"] = list(MODELS["FunctionGemma"])
    manifest["runtime"]["device"] = torch.cuda.get_device_name()
    manifest["settings"].update(batch=BATCH, precision="float32", smoke=args.smoke)
    manifest["datasets"] = {
        k: digest(json.dumps(v, sort_keys=True).encode()) for k, v in suites.items()
    }
    for name in (
        "paired_architecture.py",
        "topic_retrieval.py",
        "topic_stories.json",
        "competing_memories.py",
        "answer_pairs.py",
    ):
        manifest["source"]["experiments/v2/" + name] = digest((HERE / name).read_bytes())
    path = root / "run.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Otra configuración")
    write(path, manifest)
    embedder = EmbeddingGemmaEmbedder(weights("embedding"), 256, device="cuda")
    planner = FunctionPlanner(weights("FunctionGemma"), "cuda")
    all_rows = []
    for label, items in suites.items():
        for i in range(0, len(items), BATCH):
            batch = items[i : i + BATCH]
            path = root / f"{label}-{i:03}.json"
            if not path.exists():
                torch.cuda.synchronize()
                start = perf_counter()
                plans = planner.predict_batch([turn(c) for c in batch])
                torch.cuda.synchronize()
                ms = (perf_counter() - start) * 1000 / len(batch)
                pairs = []
                for case, plan, raw in zip(batch, plans, planner.outputs, strict=True):
                    with TemporaryDirectory() as tmp:
                        pair = compare(
                            case,
                            embedder,
                            plan,
                            raw,
                            ms,
                            Path(tmp),
                            args.smoke or label == "competition",
                        )
                    pairs.extend(dict(r, suite=label) for r in pair)
                temp = path.with_suffix(".tmp")
                write(temp, pairs)
                temp.replace(path)
            pairs = json.loads(path.read_text())
            assert [(r["id"], r["method"]) for r in pairs] == [
                (c["id"], m) for c in batch for m in ("V1", "V2")
            ]
            all_rows.extend(pairs)
            print(label, i + len(batch), "/", len(items), flush=True)
        with (root / "scores.tmp").open("w") as f:
            for r in all_rows:
                print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
        (root / "scores.tmp").replace(root / "scores.jsonl")


if __name__ == "__main__":
    main()
