"""Compara entradas de FunctionGemma en desarrollo con un historial común."""

import argparse
import json
from copy import copy
from functools import partial
from pathlib import Path

from compare_functiongemma import BATCH_SIZE, Planner
from corpus import digest
from pilot import MODELS, messages, weights
from pilot2_corpus import load
from pilot2_run import provenance, write
from retrieval_pilot import evaluate_case

VARIANTS = ("original", "sin_contexto", "separado", "restricciones", "unica")
HERE = Path(__file__).resolve().parent


def prompt(name, turn, variant):
    turns = messages(name, turn)
    today, query = turn["today"], turn["query"]
    if variant == "sin_contexto":
        turns[1]["content"] = f"Hoy es {today}. {query}"
    elif variant in ("separado", "restricciones"):
        history = sorted(turn["history"], key=lambda item: (item["at"], item["id"]))
        lines = [f"{item['role']}: {item['content']}" for item in history]
        turns[1]["content"] = "\n".join(
            [f"Hoy es {today}.", "Contexto reciente:", *lines, "Petición actual:", query]
        )
        if variant == "restricciones":
            turns[0]["content"] += (
                " Use only constraints requested in the current question."
                " Omit optional fields when unspecified. Do not infer filters from recent context."
            )
    elif variant == "unica":
        turns[0]["content"] += " Return exactly one function call. Stop after the first call."
    elif variant != "original":
        raise ValueError(variant)
    return turns


def main():
    import torch

    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = HERE / "pilot2_corpus_revised"
    cases = load(root, "development")
    if args.smoke:
        cases = cases[:2]
    record = provenance(root, "development")
    audit = json.loads(args.audit.read_text())
    if not audit["semantic"] or audit["blocking"] or record["manifest"] != audit["manifest"]:
        raise ValueError("Auditoría incompatible")
    for name in (
        "input_experiment.py",
        "compare_functiongemma.py",
        "trace_functiongemma.py",
        "evaluate.py",
    ):
        record["source"]["experiments/v2/" + name] = digest((HERE / name).read_bytes())
    record["settings"].update(
        variants=list(VARIANTS),
        inference_batch_size=BATCH_SIZE,
        max_new_tokens=128,
        do_sample=False,
        precision="float32",
    )
    record["models"]["FunctionGemma"] = list(MODELS["FunctionGemma"])
    record["runtime"]["device"] = torch.cuda.get_device_name()
    record["ids"] = [c["id"] for c in cases]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != record:
        raise ValueError("Configuración incompatible")
    write(manifest, record)
    embedder = EmbeddingGemmaEmbedder(weights("embedding"), 256, device="cuda")
    shared = Planner()
    rows = []
    for start in range(0, len(cases), BATCH_SIZE):
        batch = cases[start : start + BATCH_SIZE]
        path = out / f"batch-{start:03}.json"
        if not path.exists():
            planners = {}
            for variant in VARIANTS:
                planner = copy(shared)
                planner.predictions = {}
                planner.predict(batch, partial(prompt, variant=variant))
                planners[variant] = planner
            current = []
            for case in batch:
                group = evaluate_case(case, embedder, planners)
                for row in group[1:]:
                    row["trace"] = planners[row["method"]].traces[case["id"]]
                current.extend(group)
            tmp = path.with_suffix(".tmp")
            write(tmp, current)
            tmp.replace(path)
        current = json.loads(path.read_text())
        if [(r["id"], r["method"]) for r in current] != [
            (c["id"], m) for c in batch for m in ("V1", *VARIANTS)
        ]:
            raise ValueError(path)
        rows.extend(current)
        print(f"{start + len(batch)}/{len(cases)}", flush=True)
    with (out / "scores.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
