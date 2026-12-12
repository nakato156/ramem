"""Experimento de desarrollo. Los modelos nunca reciben etiquetas."""

import json
import os
import re
import time
from pathlib import Path

from audit import verify
from corpus import ROOT, SEED, digest, read_split
from plans import Plan

OUT = Path("results")
MODELS = {
    "FunctionGemma": ("google/functiongemma-270m-it", "39eccb091651513a5dfb56892d3714c1b5b8276c"),
    "SmolLM2": ("Chloemp/smollm2-135m-xlam-fullft", "1a84fb52e94e9929fac8d80fef3849d3960abea2"),
    "embedding": ("google/embeddinggemma-300m", "57c266a740f537b4dc058e1b0cda161fd15afa75"),
    "audit": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    ),
}


def weights(name):
    from huggingface_hub import snapshot_download

    repo, rev = MODELS[name]
    if os.getenv("RAMEM_WEIGHTS") and repo.startswith("google/"):
        return str(Path(os.environ["RAMEM_WEIGHTS"]) / repo)
    return snapshot_download(
        repo,
        revision=rev,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja"],
        ignore_patterns=["onnx/*", "openvino/*"],
    )


def audit():
    from sentence_transformers import SentenceTransformer

    OUT.mkdir(exist_ok=True)
    net = SentenceTransformer(weights("audit"), device="cuda")
    net.max_seq_length = 512

    def encode(texts):
        return net.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    report = verify(OUT / "audit.json", encode)
    print(report["count"], report["coverage"])


def development():
    report = json.loads((OUT / "audit.json").read_bytes())
    if (
        report["flags"]
        or not report["semantic"]
        or report["manifest"] != digest((ROOT / "manifest.json").read_bytes())
    ):
        raise ValueError("Auditoría incompleta")
    return read_split("development")


def tool():
    descriptions = {
        "action": "search history, clarify ambiguity or skip memory",
        "scope": "session to search, default all",
        "role": "speaker, default both",
        "order": "asc for first, desc for last (default)",
        "limit": "number of messages, 1 to 10, default 5",
        "start_date": "inclusive first day YYYY-MM-DD",
        "end_date": "inclusive last day YYYY-MM-DD",
        "semantic_query": "topic in Spanish, omit for positional lookup",
    }
    props = {}
    for name, field in Plan.model_json_schema()["properties"].items():
        props[name] = dict(type=field.get("type", "string"), description=descriptions[name])
        if "enum" in field:
            props[name]["enum"] = field["enum"]
    return dict(
        type="function",
        function=dict(
            name="memory",
            description="Retrieve prior conversation messages",
            parameters=dict(type="object", properties=props, required=["action"]),
        ),
    )


def messages(name, case):
    instruction = (
        "You are a model that can do function calling with the following functions. "
        "Call memory once."
    )
    if name == "SmolLM2":
        # Formato de entrenamiento publicado por Chloemp. El tokenizador ignora tools.
        definition = tool()["function"]
        fields = definition["parameters"]["properties"]
        for field in fields.values():
            field["type"] = {"string": "str", "integer": "int"}[field["type"]]
        definition["parameters"] = fields
        instruction = "You are a function-calling assistant. Available tools:\n" + json.dumps(
            [definition]
        )
    previous, reply = case["history"][-2:]
    recent = (
        f"Hoy es {case['today']}. Te dije «{previous['content']}» "
        f"y respondiste «{reply['content']}»."
    )
    return [
        dict(role="system", content=instruction),
        dict(role="user", content=f"{recent} {case['query']}"),
    ]


def parse(name, text):
    if name == "FunctionGemma":
        # El token de parada abre la respuesta de la herramienta, sin formar parte del plan.
        text = text.rstrip().removesuffix("<start_function_response>")
        match = re.fullmatch(
            r"\s*<start_function_call>call:memory(\{.*\})<end_function_call>\s*(?:<end_of_turn>)?\s*",
            text,
            re.S,
        )
        if not match:
            raise ValueError("Formato de llamada")
        body = re.sub(r"<escape>(.*?)<escape>", lambda m: json.dumps(m[1]), match[1])
        args = json.loads(re.sub(r"([,{]\s*)(\w+)\s*:", r'\1"\2":', body))
    else:
        (call,) = json.loads(text)
        if call["name"] != "memory":
            raise ValueError("Herramienta desconocida")
        args = call["arguments"]
    if not isinstance(args, dict) or "action" not in args:
        raise ValueError("Falta la acción")
    return Plan.model_validate(args)


def infer(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    cases = development()
    set_seed(SEED)
    path = weights(name)
    tokenizer = AutoTokenizer.from_pretrained(
        path, **({"extra_special_tokens": {}} if name == "SmolLM2" else {})
    )
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to("cuda").eval()
    opts = {"tools": [tool()]} if name == "FunctionGemma" else {}
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    batch_size = 8

    class CheckFinite:
        def __call__(self, input_ids, scores):
            # Se permiten valores -inf de tokens enmascarados.
            self.checks.append(torch.isfinite(scores.amax(dim=1)).all())
            return scores

    check = CheckFinite()
    with (OUT / f"{name}.jsonl").open("w") as file, torch.inference_mode():
        for i in range(0, len(cases), batch_size):
            batch = cases[i : i + batch_size]
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            prompts = [
                tokenizer.apply_chat_template(
                    messages(name, c), add_generation_prompt=True, tokenize=False, **opts
                )
                for c in batch
            ]
            inputs = tokenizer(
                prompts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to("cuda")
            check.checks = []
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=128,
                pad_token_id=tokenizer.pad_token_id,
                logits_processor=[check],
            )
            if not torch.stack(check.checks).all().item():
                raise FloatingPointError(f"Generación inestable en lote {i}")
            predictions = []
            for case, tokens in zip(
                batch, output[:, inputs.input_ids.shape[1] :].tolist(), strict=True
            ):
                while tokens and tokens[-1] == tokenizer.pad_token_id:
                    tokens.pop()
                text = tokenizer.decode(tokens, skip_special_tokens=name == "SmolLM2")
                try:
                    plan = parse(name, text.removesuffix("<eos>")).model_dump(mode="json")
                    error = None
                except (ValueError, KeyError, TypeError) as exc:
                    plan = None
                    error = type(exc).__name__
                predictions.append(dict(id=case["id"], plan=plan, error=error, tokens=len(tokens)))
            elapsed = (time.perf_counter() - start) * 1000
            for row in predictions:
                row.update(
                    batch=i // batch_size, ms=elapsed, mib=torch.cuda.max_memory_allocated() / 2**20
                )
                print(json.dumps(row, ensure_ascii=False), file=file, flush=True)
            print(name, i + len(batch), sum(p["plan"] is not None for p in predictions), flush=True)


def provenance():
    import importlib.metadata
    import sys

    import torch

    root = Path(__file__).resolve().parents[2]
    files = [
        *Path(__file__).resolve().parent.glob("*.py"),
        *(root / "src/ramem").rglob("*.py"),
        root / "data/datasets_manifest.yaml",
        ROOT / "manifest.json",
    ]
    info = dict(
        seed=SEED,
        precision="float32",
        batch_size=8,
        max_new_tokens=128,
        models=MODELS,
        python=sys.version,
        gpu=torch.cuda.get_device_name(),
        versions={
            name: importlib.metadata.version(name)
            for name in [
                "torch",
                "transformers",
                "sentence-transformers",
                "lancedb",
                "huggingface-hub",
                "numpy",
                "pandas",
                "pydantic",
            ]
        },
        revision=(root / "revision.txt").read_text().strip()
        if (root / "revision.txt").exists()
        else None,
        sha256={str(path.relative_to(root)): digest(path.read_bytes()) for path in sorted(files)},
    )
    (OUT / "environment.json").write_text(json.dumps(info, indent=2))
