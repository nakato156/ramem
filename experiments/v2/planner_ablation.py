"""Reproduce los planes guardados y retira su influencia sobre la misma búsqueda."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from corpus import digest
from paired_architecture import BATCH, CORPUS, HERE, compare, datasets
from pilot import weights
from pilot2_run import provenance, write
from retrieval_pilot import ordered, require

from ramem.memory.planner import Plan, parse_functiongemma

BASE = HERE / "reports/arquitectura-v2/resultados"


def frozen():
    suites = datasets()
    run = json.loads((BASE / "run.json").read_text())
    require(
        run["datasets"]
        == {k: digest(json.dumps(v, sort_keys=True).encode()) for k, v in suites.items()},
        "Los conjuntos no corresponden a la ejecución de referencia",
    )
    fields = ("suite", "id", "method")
    scores = ordered(
        list(map(json.loads, (BASE / "scores.jsonl").read_text().splitlines())),
        fields,
        [(k, c["id"], m) for k, v in suites.items() for c in v for m in ("V1", "V2")],
        "Referencia de arquitectura",
    )
    return suites, {tuple(r[k] for k in fields): r for r in scores}


def check_case(case, name, rows, embedder, answer):
    prev = rows[name, case["id"], "V2"]
    plan = Plan.model_validate(prev["plan"]) if prev["plan"] else None
    if plan:
        assert parse_functiongemma(prev["raw"]) == plan
    with TemporaryDirectory() as tmp:
        result = compare(case, embedder, plan, prev["raw"], 0, Path(tmp), answer, controls=True)
    for r in result[:2]:
        ref = rows[name, case["id"], r["method"]]
        for key in (
            "query",
            "recent",
            "citations",
            "visible",
            "hits",
            "memory_tokens",
            "route",
            "prompt",
        ):
            if key in ref:
                assert ref[key] == r[key], (case["id"], r["method"], key)
    return [dict(r, suite=name) for r in result]


def main():
    import torch

    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--answers", type=Path)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.answers:
        from answer_pairs import generate

        rows = list(map(json.loads, (out / "scores.jsonl").read_text().splitlines()))
        generate(
            [
                {k: r[k] for k in ("id", "method", "prompt", "citations")}
                for r in rows
                if "prompt" in r and r["method"] != "V1"
            ],
            args.answers,
            out,
        )
        return

    suites, rows = frozen()
    run = provenance(CORPUS, "ablation")
    old = json.loads((BASE / "run.json").read_text())
    assert run["manifest"] == old["manifest"]
    run["runtime"]["device"] = torch.cuda.get_device_name()
    assert run["runtime"] == old["runtime"]
    run["models"].pop("audit")
    run["models"]["FunctionGemma_replay"] = old["models"]["FunctionGemma"]
    run["datasets"] = old["datasets"]
    run["settings"].update(smoke=args.smoke, batch=BATCH, precision="float32")
    for name in (
        "planner_ablation.py",
        "paired_architecture.py",
        "answer_pairs.py",
        "competing_memories.py",
        "topic_retrieval.py",
        "topic_stories.json",
        "reports/arquitectura-v2/resultados/scores.jsonl",
    ):
        run["source"]["experiments/v2/" + name] = digest((HERE / name).read_bytes())
    path = out / "run.json"
    if path.exists():
        assert json.loads(path.read_text()) == run
    write(path, run)
    if args.smoke:
        suites = {"development": suites["development"][:2]}
    embedder = EmbeddingGemmaEmbedder(weights("embedding"), 256, device="cuda")
    with (out / "scores.jsonl").open("w") as f:
        for name, items in suites.items():
            for i in range(0, len(items), BATCH):
                path = out / f"{name}-{i:03}.json"
                batch = items[i : i + BATCH]
                if not path.exists():
                    result = []
                    for case in batch:
                        result.extend(
                            check_case(
                                case, name, rows, embedder, args.smoke or name == "competition"
                            )
                        )
                    temp = path.with_suffix(".tmp")
                    write(temp, result)
                    temp.replace(path)
                for r in json.loads(path.read_text()):
                    print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
                f.flush()
                print(name, i + len(batch), "/", len(items), flush=True)


if __name__ == "__main__":
    main()
