"""Genera respuestas con cualquier modelo y las puntúa contra un corte fijo.

Uso, desde la raíz del repositorio:
    python experiments/slm-finetune/benchmark.py generate <corte> <pesos> <salida> [lote]
    python experiments/slm-finetune/benchmark.py score <corte> <salida>... [--out carpeta]

Cortes: independent (60 casos ajenos al corpus), test y development (los de slm-v4). `generate`
necesita una tarjeta CUDA; `score` no. Con --out guarda metrics.json y dos archivos para una
revisión ciega: review-input.json (sin decir qué modelo respondió) y review-key.json. Si la carpeta
ya contiene review.json, con {id, correct_visible, correct_end_to_end} por respuesta, suma esos
aciertos.
"""

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from ramem.conversation.timeline import structured_answer, training_prompt

SETTINGS = yaml.safe_load(Path(__file__).with_name("params.yaml").read_text())
SPLITS = {
    "independent": (Path(SETTINGS["independent"]["path"]), SETTINGS["independent"]["sha256"]),
    **{
        s: (Path(SETTINGS["data"]["path"]) / f"{s}.jsonl", SETTINGS["data"]["files"][f"{s}.jsonl"])
        for s in ("test", "development")
    },
}
MAX_NEW_TOKENS = 128
TRANSFORMERS_VERSION = "4.57.6"


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def rows(split):
    path, digest = SPLITS[split]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path} no coincide con la huella fijada")
    return lines(path)


def generate(split, weights, output, batch=SETTINGS["batch"]):
    """Escribe <output>/answers.jsonl por lotes. Se reanuda si coinciden entradas, lote y pesos."""
    from ramem.generation.model_manager import model_fingerprint

    prompts = [(r["id"], training_prompt(r["question"], r["messages"])) for r in rows(split)]
    settings = [prompts, batch, MAX_NEW_TOKENS, TRANSFORMERS_VERSION, model_fingerprint(weights)]
    run = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    path = Path(output) / "answers.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    answers = lines(path) if path.exists() else []
    if any(a.get("run_sha256") != run for a in answers):
        raise ValueError(f"El archivo contiene resultados de otra ejecución: {path}")
    if len(answers) == len(prompts):
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__, set_seed

    if __version__ != TRANSFORMERS_VERSION or not torch.cuda.is_available():
        raise RuntimeError(f"Se requiere una GPU CUDA y Transformers {TRANSFORMERS_VERSION}.")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 32 bits: FunctionGemma dio valores no finitos en 16 bits en la T4.
    model = AutoModelForCausalLM.from_pretrained(
        weights, dtype=torch.float32, local_files_only=True
    )
    model = model.to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    finite = []

    def check_logits(_model, _inputs, out):
        finite.append(torch.isfinite(out.logits[:, -1, :]).all())

    with model.register_forward_hook(check_logits), torch.inference_mode():
        for start in range(len(answers), len(prompts), batch):
            chunk = prompts[start : start + batch]
            texts = [
                tokenizer.apply_chat_template(p, add_generation_prompt=True, tokenize=False)
                for _, p in chunk
            ]
            inputs = tokenizer(
                texts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to(model.device)
            finite.clear()
            tokens = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
            )
            if not finite or not torch.stack(finite).all().item():
                raise FloatingPointError(f"Generación con valores no finitos en el lote {start}.")
            for (key, _), new in zip(
                chunk, tokens[:, inputs.input_ids.shape[1] :].tolist(), strict=True
            ):
                end = next((i for i, token in enumerate(new) if token in eos_ids), None)
                answers.append(
                    dict(
                        id=key,
                        raw_answer=tokenizer.decode(new[:end], skip_special_tokens=True),
                        truncated=end is None,
                        generated_tokens=len(new[:end]),
                        run_sha256=run,
                    )
                )
            # Reemplazo atómico: un corte a mitad de escritura no pierde los lotes anteriores.
            partial = path.with_suffix(".tmp")
            partial.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers))
            os.replace(partial, path)


def score(split, outputs, out=None):
    """Cuenta por acción esperada. `action` exige además que la salida cumpla el contrato."""
    items = rows(split)
    summary, review, key = {}, [], {}
    for label in map(str, outputs):
        counts = summary[label] = defaultdict(Counter)
        for item, answer in zip(items, lines(Path(label) / "answers.jsonl"), strict=True):
            if item["id"] != answer["id"]:
                raise ValueError("Identificadores de evaluación desalineados")
            action = item.get("action", item.get("category"))
            raw, group = answer["raw_answer"], counts[action]
            try:
                result = json.loads(raw)
            except json.JSONDecodeError:
                result = None
            try:
                structured_answer(raw, tuple(m["content"] for m in item["messages"]))
                valid = not answer["truncated"]
            except (ValueError, TypeError, KeyError, IndexError):
                valid = False
            group["n"] += 1
            group["truncated"] += answer["truncated"]
            group["json_object"] += isinstance(result, dict)
            group["valid_contract"] += valid
            group["action"] += valid and result["action"] == action
            code = hashlib.sha256(f"{label}/{item['id']}".encode()).hexdigest()[:12]
            key[code] = dict(run=label, id=item["id"], expected=action, valid=valid, result=result)
            if valid:
                context = [dict(role=m["role"], content=m["content"]) for m in item["messages"]]
                review.append(
                    dict(
                        id=code,
                        question=item["question"],
                        context=context,
                        reference=item.get("reference", item.get("target")),
                        expected=action,
                        raw_answer=raw,
                    )
                )
    if out:
        if (out / "review.json").exists():
            verdicts = {v["id"]: v for v in json.loads((out / "review.json").read_text())}
            if verdicts.keys() != {r["id"] for r in review}:
                raise ValueError("review.json no corresponde a estas respuestas")
            for code, verdict in verdicts.items():
                k = key[code]
                group = summary[k["run"]][k["expected"]]
                right = k["result"]["action"] == k["expected"]
                group["correct_visible"] += verdict["correct_visible"] is True
                group["correct_end_to_end"] += verdict["correct_end_to_end"] is True and right
        random.Random(42).shuffle(review)
        out.mkdir(parents=True, exist_ok=True)
        for name, content in (("metrics", summary), ("review-input", review), ("review-key", key)):
            (out / f"{name}.json").write_text(
                json.dumps(content, ensure_ascii=False, indent=2) + "\n"
            )
    for label, counts in summary.items():
        print(label)
        for action, group in counts.items():
            print(f"  {action:13}", dict(group))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("generate")
    make.add_argument("split", choices=SPLITS)
    make.add_argument("weights", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("batch", type=int, nargs="?", default=SETTINGS["batch"])
    rate = commands.add_parser("score")
    rate.add_argument("split", choices=SPLITS)
    rate.add_argument("outputs", type=Path, nargs="+")
    rate.add_argument("--out", type=Path)
    args = vars(parser.parse_args())
    dict(generate=generate, score=score)[args.pop("command")](**args)
