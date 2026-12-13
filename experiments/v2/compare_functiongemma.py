"""Compara V1 con la llamada nativa de FunctionGemma y el ejecutor del primer piloto."""

import argparse
import json
import os
from contextlib import closing
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
from corpus import SEED, digest
from evaluate import execute
from pilot import MODELS, messages, tool, weights
from pilot2_corpus import load
from pilot2_run import METRICS, paired, provenance, write
from plans import database
from retrieval_pilot import before_query, evaluate_case, instant
from trace_functiongemma import inspect_call

METHODS = ("V1", "V2 FunctionGemma")
BATCH_SIZE = 8


class Planner:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        set_seed(SEED)
        path = weights("FunctionGemma")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = (
            AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to("cuda").eval()
        )
        self.tools = [tool()]
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.predictions = {}

    @staticmethod
    def input_turn(case, history):
        active = [row for row in history if row["session"] == case["session"]]
        recent = [
            next(row for row in reversed(active) if row["role"] == role)
            for role in ("user", "assistant")
        ]
        today = instant(case["at"]).astimezone(ZoneInfo(case["zone"])).date().isoformat()
        return dict(query=case["query"], today=today, history=recent)

    def predict(self, cases, build_messages=messages):
        torch = self.torch
        with torch.inference_mode():
            torch.cuda.synchronize()
            start = perf_counter()
            prompts = [
                self.tokenizer.apply_chat_template(
                    build_messages("FunctionGemma", self.input_turn(case, before_query(case))),
                    tools=self.tools,
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for case in cases
            ]
            inputs = self.tokenizer(
                prompts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to("cuda")
            checks = []

            def check_finite(_input_ids, scores):
                checks.append(torch.isfinite(scores.amax(dim=1)).all())
                return scores

            pad = self.tokenizer.pad_token_id
            generated = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=128,
                pad_token_id=pad,
                logits_processor=[check_finite],
            )
            if not torch.stack(checks).all().item():
                raise FloatingPointError(f"Generación inestable: {cases[0]['id']}")
            self.torch.cuda.synchronize()
            generation_ms = (perf_counter() - start) * 1000
            eos = self.model.generation_config.eos_token_id
            outputs = generated[:, inputs.input_ids.shape[1] :].tolist()
            batch = [inspect_call(tokens, self.tokenizer, eos, pad) for tokens in outputs]
            elapsed = (perf_counter() - start) * 1000 / len(cases)
        self.traces = {}
        for case, prompt, (plan, error, trace) in zip(cases, prompts, batch, strict=True):
            trace.update(
                prompt=prompt,
                eos=eos,
                pad=pad,
                batch_size=len(cases),
                batch_generation_ms=generation_ms,
                inference_ms=elapsed,
            )
            self.traces[case["id"]] = trace
            self.predictions[case["id"]] = (plan, error, elapsed)

    def __call__(self, case, history, embedder):
        plan, error, inference_ms = self.predictions.pop(case["id"])
        self.traces[case["id"]]["execution_ms"] = 0.0
        if plan is None:
            return [], inference_ms, plan, error
        # El ejecutor del piloto usa índices contiguos para direccionar los vectores.
        dense_history = [dict(row, id=i) for i, row in enumerate(history)]
        vectors = (
            embedder.embed_documents([row["content"] for row in dense_history])
            if (plan.action == "search" and plan.semantic_query)
            else None
        )
        execution_case = dict(self.input_turn(case, history), history=dense_history)
        with closing(database(execution_case)) as db, self.torch.inference_mode():
            self.torch.cuda.synchronize()
            start = perf_counter()
            ids = execute(db, execution_case, plan, True, embedder, vectors)
            self.torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
        self.traces[case["id"]]["execution_ms"] = elapsed
        return [history[key]["id"] for key in ids], inference_ms + elapsed, plan, error


def summarize(rows, output, provisional):
    rng = np.random.default_rng(SEED)
    report = [
        "# V1 frente a FunctionGemma con planes",
        "",
        "Prueba reservada del segundo piloto." if provisional else "Comprobación de integración.",
        "",
        "V1 usa el constructor de contexto de producción. V2 genera una llamada nativa con "
        "FunctionGemma en 32 bits, valida el plan y ejecuta SQLite y la búsqueda semántica del "
        "primer piloto. Una llamada inválida se registra con recuperación vacía.",
        "",
        "La cobertura incluye la ventana reciente. Los tiempos excluyen la construcción de índices "
        "y la carga de modelos. V1 mide cada consulta. En V2, el tiempo de generación y lectura "
        "del plan se reparte entre hasta ocho preguntas del lote y se suma a la ejecución "
        "individual. El tiempo de V2 por pregunta se interpreta como coste amortizado.",
        "",
        "| Categoría | Método | Cobertura | Preguntas completas | Recuperación indebida | "
        "Mediana (ms) | P95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    categories = dict.fromkeys(["Total", *(row["category"] for row in rows)])
    summaries = {}

    def display(values):
        return "—" if not values else f"{np.mean(values):.1%}"

    for category in categories:
        summaries[category] = {}
        for method in METHODS:
            selected = [
                row
                for row in rows
                if row["method"] == method and (category == "Total" or category == row["category"])
            ]
            summaries[category][method] = selected
            metrics = [display([r[key] for r in selected if r[key] is not None]) for key in METRICS]
            latency = np.quantile([r["ms"] for r in selected], [0.5, 0.95])
            report.append(
                f"| {category} | {method} | {' | '.join(metrics)} | "
                f"{latency[0]:.1f} | {latency[1]:.1f} |"
            )

    relative = {}
    report.extend(
        [
            "",
            "## Diferencias emparejadas",
            "",
            "Intervalos del 95 % con 10.000 remuestreos por familia.",
            "",
            "| Categoría | Métrica | Diferencia en puntos | Intervalo |",
            "|---|---|---:|---:|",
        ]
    )
    for category, methods in summaries.items():
        base, new = (methods[method] for method in METHODS)
        relative[category] = {}
        for key, label in zip(
            METRICS, ("Cobertura", "Evidencia completa", "Indebida"), strict=True
        ):
            effect = paired(new, base, key, rng)
            relative[category][key] = effect
            if effect:
                report.append(
                    f"| {category} | {label} | {effect['delta'] * 100:+.1f} | "
                    f"[{effect['low'] * 100:+.1f}, {effect['high'] * 100:+.1f}] |"
                )
    planned = summaries["Total"][METHODS[1]]
    invalid = sum(row["plan"] is None for row in planned)
    report.extend(
        [
            "",
            f"FunctionGemma produjo {len(planned) - invalid} planes válidos "
            f"en {len(planned)} preguntas.",
            "",
            "El corpus contiene preguntas generadas y anotaciones revisadas automáticamente.",
        ]
    )
    (output / "README.md").write_text("\n".join(report) + "\n")
    write(output / "intervalos.json", relative)


def main():
    import torch

    from ramem.memory.embeddings import EmbeddingGemmaEmbedder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit debe ser positivo")
    split = "development" if args.limit else "test"
    record = provenance(args.corpus, split)
    record["source"]["experiments/v2/trace_functiongemma.py"] = digest(
        Path(__file__).with_name("trace_functiongemma.py").read_bytes()
    )
    record["settings"].update(max_new_tokens=128, do_sample=False, precision="float32")
    record["source"]["experiments/v2/compare_functiongemma.py"] = digest(
        Path(__file__).read_bytes()
    )
    record["source"]["experiments/v2/evaluate.py"] = digest(
        Path(__file__).with_name("evaluate.py").read_bytes()
    )
    record["models"]["FunctionGemma"] = list(MODELS["FunctionGemma"])
    record["runtime"]["device"] = torch.cuda.get_device_name()
    audit = json.loads(args.audit.read_text())
    if not audit["semantic"] or audit["blocking"] or audit["manifest"] != record["manifest"]:
        raise ValueError("La auditoría semántica no corresponde al corpus")
    cases = load(args.corpus, split)
    cases = cases[: args.limit] if args.limit else cases
    record["settings"]["inference_batch_size"] = BATCH_SIZE
    record["ids"] = [row["id"] for row in cases]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != record:
        raise ValueError("Los resultados parciales usan otra configuración")
    write(manifest, record)
    embedder = EmbeddingGemmaEmbedder(weights("embedding"), 256, device="cuda")
    plan = Planner()
    rows = []
    for start in range(0, len(cases), BATCH_SIZE):
        batch = cases[start : start + BATCH_SIZE]
        paths = [args.output / f"case-{start + i:03}.json" for i in range(len(batch))]
        # Repetir el lote incompleto con idéntico relleno y coste amortizado.
        replay = not all(path.exists() for path in paths)
        if replay:
            plan.predict(batch)
        for case, path in zip(batch, paths, strict=True):
            if replay:
                pair = evaluate_case(case, embedder, plan)
                pair[1]["trace"] = plan.traces[case["id"]]
                tmp = path.with_suffix(".tmp")
                write(tmp, pair)
                os.replace(tmp, path)
            else:
                pair = json.loads(path.read_text())
            expected = [(case["id"], method) for method in METHODS]
            if [(row["id"], row["method"]) for row in pair] != expected or "trace" not in pair[1]:
                raise ValueError(f"Resultados inválidos en {path}")
            rows.extend(pair)
        print(f"{len(rows) // 2}/{len(cases)}", flush=True)
    with (args.output / "scores.jsonl").open("w") as scores:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=scores)
    summarize(rows, args.output, not args.limit)


if __name__ == "__main__":
    main()
