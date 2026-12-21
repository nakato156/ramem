"""Ajuste fino con Unsloth y evaluación con el guion de la comparación base.

Uso: python experiments/slm-finetune/run.py all gemma [--corpus slm-v2] [--smoke]
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "slm-comparison"), str(HERE.parent / "v2")]
SETTINGS = yaml.safe_load((HERE / "params.yaml").read_text())
# Corpus de entrenamiento y sufijo de sus resultados; RAMEM_CORPUS lo fija --corpus.
CORPUS = os.environ.get("RAMEM_CORPUS", "slm-v1")
TIMELINE = CORPUS.startswith(("slm-v3", "slm-v4"))
DATA = Path(
    os.getenv(
        "RAMEM_DATA",
        str(Path("data/processed") / ("slm-v3-candidates" if CORPUS == "slm-v3" else CORPUS)),
    )
)
TAG = {
    "slm-v1": "_ft",
    "slm-v2": "_ft_sq",
    "slm-v3": "_ft_v3",
    "slm-v3-full": "_ft_v3_full",
    "slm-v3-weighted": "_ft_v3_full",
    "slm-v4": "_ft_v4",
}[CORPUS]
WEIGHTS = Path(os.environ.setdefault("RAMEM_WEIGHTS", "weights"))
PACKAGES = ("torch", "transformers", "unsloth", "unsloth_zoo", "peft", "bitsandbytes")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name, out, smoke):
    """Descarga la revisión fijada si falta y comprueba todas las huellas."""
    spec, root = SETTINGS["models"][name], WEIGHTS / name
    if not (root / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            local_dir=root,
            allow_patterns=["*.json", "*.jinja", "*.safetensors", "tokenizer.model"],
        )
    for file, digest in {"model.safetensors": spec["sha256"], **spec["files"]}.items():
        if sha(root / file) != digest:
            raise ValueError(f"{name}: {file} no coincide con la huella fijada")
    for file, digest in SETTINGS["data"][CORPUS].items():
        if sha(DATA / file) != digest:
            raise ValueError(f"{file} no coincide con la huella fijada")


def supervised(split):
    """Conserva los formatos históricos y comparte la línea temporal de V3."""
    for line in (DATA / f"{split}.jsonl").read_text().splitlines():
        row = json.loads(line)
        if TIMELINE:
            from ramem.conversation.timeline import training_prompt

            yield row, training_prompt(row["question"], row["messages"])
            continue
        from run import tasks

        fake = dict(
            row,
            suite="contract",
            method="fixed",
            recent=[],
            citations={},
            prompt=None,
            messages=[dict(m, at="") for m in row["messages"]],
        )
        yield row, next(tasks([fake], False))[1]["prompt"]


def examples(tokenizer, split, limit):
    """Solo se supervisa la respuesta, incluido el token con que la plantilla cierra el turno."""
    for row, prompt in supervised(split):
        target = json.dumps(row["target"], ensure_ascii=False, separators=(",", ":"))
        prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
        whole = tokenizer.apply_chat_template([*prompt, dict(role="assistant", content=target)])
        if whole[: len(prefix)] != prefix or len(whole) > limit:
            raise ValueError(f"Fila incompatible con la plantilla: {row['id']}")
        yield dict(
            input_ids=whole,
            attention_mask=[1] * len(whole),
            labels=[-100] * len(prefix) + whole[len(prefix) :],
        )


def train(name, out, smoke):
    from unsloth import FastModel, is_bfloat16_supported  # isort: skip (antes que transformers)
    import torch
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    if TIMELINE:
        fetch(name, out, smoke)
    p, spec = SETTINGS["training"], SETTINGS["models"][name]
    total = torch.cuda.get_device_properties(0).total_memory
    # Tope duro: si el entrenamiento no cabe en una tarjeta de 4 GB, falla aquí.
    torch.cuda.set_per_process_memory_fraction(min(1.0, p["vram_cap_gib"] * 2**30 / total))
    set_seed(SETTINGS["seed"])
    model, tokenizer = FastModel.from_pretrained(
        str(WEIGHTS / name),
        max_seq_length=p["max_length"],
        load_in_4bit=True,
        full_finetuning=False,
        local_files_only=True,
    )
    model = FastModel.get_peft_model(
        model,
        r=p["rank"],
        lora_alpha=p["alpha"],
        lora_dropout=0,
        bias="none",
        target_modules=spec["target_modules"],
        random_state=SETTINGS["seed"],
    )
    data = {s: list(examples(tokenizer, s, p["max_length"])) for s in ("train", "development")}
    if smoke:  # las filas más largas, para medir el pico de memoria
        data = {s: sorted(d, key=lambda r: -len(r["input_ids"]))[:32] for s, d in data.items()}
    adapted = Counter(k.split(".")[-2] for k, _ in model.named_modules() if k.endswith(".lora_A"))
    half = is_bfloat16_supported()
    trainer = Trainer(
        model=model,
        train_dataset=data["train"],
        eval_dataset=data["development"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        args=TrainingArguments(
            output_dir=str(out / f"{name}{TAG}" / "checkpoints"),
            per_device_train_batch_size=p["batch"],
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=p["accumulation"],
            num_train_epochs=p["epochs"],
            learning_rate=p["learning_rate"],
            lr_scheduler_type="linear",
            warmup_ratio=p["warmup_ratio"],
            weight_decay=p["weight_decay"],
            optim="adamw_8bit",
            bf16=half,
            fp16=not half,
            logging_steps=1 if smoke else 10,
            eval_strategy="epoch",
            save_strategy="no",
            seed=SETTINGS["seed"],
            report_to="none",
        ),
    )
    start = monotonic()
    trainer.train()
    seconds = monotonic() - start
    history = trainer.state.log_history
    if not all(math.isfinite(v) for h in history for k, v in h.items() if k.endswith("loss")):
        raise FloatingPointError("Pérdida no finita")
    adapter = out / f"{name}{TAG}" / "adapter"
    model.save_pretrained(adapter)
    record = dict(
        model=name,
        repo=spec["repo"],
        revision=spec["revision"],
        base_sha256=spec["sha256"],
        adapter_sha256=sha(adapter / "adapter_model.safetensors"),
        adapted_modules=dict(adapted),
        trainable_parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),
        rows={s: len(d) for s, d in data.items()},
        seconds=seconds,
        vram_cap_bytes=int(p["vram_cap_gib"] * 2**30),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu=torch.cuda.get_device_name(),
        half_precision="bfloat16" if half else "float16",
        model_dtype=str(model.dtype),
        commit=os.environ.get("RAMEM_COMMIT"),
        packages={k: version(k) for k in PACKAGES},
        files={k: sha(v) for k, v in [("run.py", __file__), ("params.yaml", HERE / "params.yaml")]},
        corpus=CORPUS,
        data=SETTINGS["data"][CORPUS],
        history=history,
    )
    (out / f"{name}{TAG}.train.json").write_text(json.dumps(record, indent=2))
    print(name, seconds, record["peak_reserved_bytes"] / 2**30, dict(adapted), flush=True)


def merge(name, out, smoke):
    """Funde el adaptador en los pesos de 32 bits que usa la evaluación."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base, target = WEIGHTS / name, WEIGHTS / f"{name}{TAG}"
    shutil.rmtree(target, ignore_errors=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.float32, device_map={"": 0}, local_files_only=True
    )
    model = PeftModel.from_pretrained(model, out / f"{name}{TAG}" / "adapter").merge_and_unload()
    model.save_pretrained(target, max_shard_size="20GB")
    for file in base.iterdir():
        if file.is_file() and not (target / file.name).exists():
            shutil.copy(file, target)


def bench(name, out, smoke):
    """Las mismas 836 generaciones de la comparación base, con su mismo código."""
    import run as baseline

    tuned = f"{name}{TAG}"
    spec = {k: v for k, v in SETTINGS["models"][name].items() if k in ("repo", "revision")}
    spec |= dict(
        base_sha256=SETTINGS["models"][name]["sha256"],
        adapter_sha256=sha(out / tuned / "adapter" / "adapter_model.safetensors"),
        sha256=sha(WEIGHTS / tuned / "model.safetensors"),
        commit=os.environ.get("RAMEM_COMMIT"),
    )
    if TIMELINE:
        baseline.CONTEXTS = Path("data/processed/contexts-timeline.jsonl")
    baseline.CONFIG = out / f"{tuned}.params.yaml"
    baseline.CONFIG.write_text(
        yaml.safe_dump({"batch": SETTINGS["batch"], "models": {tuned: spec}})
    )
    sys.argv = ["run.py", tuned, *(["--smoke"] if smoke else [])]
    baseline.main()


def dev(name, out, smoke):
    """Las filas de desarrollo del corpus, con el formato del entrenamiento."""
    import answer_pairs

    tuned = f"{name}{TAG}"
    items = list(supervised("development"))[: 4 if smoke else None]
    jobs = [dict(id=r["id"], method="plain", prompt=p, citations={}) for r, p in items]
    answer_pairs.BATCH_SIZE = SETTINGS["batch"]
    raw = answer_pairs.generate(jobs, WEIGHTS / tuned, out / tuned / "dev")
    counts = defaultdict(Counter)
    for (row, _), line in zip(items, raw.read_text().splitlines(), strict=True):
        group = counts[row["category"]]
        group["n"] += 1
        try:
            got = json.loads(json.loads(line)["raw_answer"])
        except ValueError:
            continue
        group["json"] += 1
        group["action"] += isinstance(got, dict) and got.get("action") == row["target"]["action"]
        group["exact"] += got == row["target"]
    record = dict(
        sha256=sha(WEIGHTS / tuned / "model.safetensors"),
        answers_sha256=sha(raw),
        commit=os.environ.get("RAMEM_COMMIT"),
        counts=counts,
    )
    (out / f"{tuned}.dev.json").write_text(json.dumps(record, indent=2))
    print(tuned, "dev", {k: dict(v) for k, v in counts.items()}, flush=True)


def paired(name, out, smoke):
    """Genera base y ajuste sobre las mismas entradas congeladas."""
    import answer_pairs

    from ramem.conversation.timeline import prompt, training_prompt

    evaluation = Path(os.environ["RAMEM_EVAL"])
    if sha(evaluation) != os.environ["RAMEM_EVAL_SHA256"]:
        raise ValueError("La evaluación no coincide con la huella congelada")
    answer_pairs.BATCH_SIZE = SETTINGS["batch"]
    arms = (("base", name), ("sft", f"{name}{TAG}"))
    if CORPUS in {"slm-v3-full", "slm-v3-weighted", "slm-v4"}:
        arms = (("sft", f"{name}{TAG}"),)
    if reference := os.getenv("RAMEM_REFERENCE"):
        arms = (("ramem-original", reference),)
        spec = yaml.safe_load((HERE.parent / "slm-comparison/params.yaml").read_text())
        expected = spec["models"]["generator"]["sha256"]
        if sha(WEIGHTS / reference / "model.safetensors") != expected:
            raise ValueError("Los pesos de RaMem original no coinciden con la revisión fijada")
    native = bool(reference and os.getenv("RAMEM_REFERENCE_NATIVE") == "1")
    if native:
        arms = (("ramem-native", reference),)
    for split, path in (("", evaluation), ("-test", DATA / "test.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if smoke:
            rows = rows[:3]
        jobs = [
            dict(
                id=row["id"],
                method="plain",
                citations={},
                prompt=training_prompt(row["question"], row["messages"]),
            )
            for row in rows
        ]
        if native:
            for job in jobs:
                job["prompt"][0] = prompt("", "", structured=False)[0]
        for arm, model in arms:
            answer_pairs.generate(jobs, WEIGHTS / model, out / f"{name}{TAG}" / f"{arm}{split}")


STAGES = dict(fetch=fetch, train=train, merge=merge, bench=bench, dev=dev, paired=paired)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", *STAGES])
    parser.add_argument("model", choices=SETTINGS["models"])
    parser.add_argument("--corpus", choices=SETTINGS["data"], default=CORPUS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.corpus != CORPUS:  # las rutas se fijan al importar: se relanza con el corpus pedido
        os.environ["RAMEM_CORPUS"] = args.corpus
        os.execv(sys.executable, [sys.executable, *sys.argv])
    if TIMELINE and args.smoke:
        TAG += "_smoke"
    out = args.out or Path("smoke" if args.smoke else "result")
    out.mkdir(exist_ok=True)
    if args.stage != "all":
        STAGES[args.stage](args.model, out, args.smoke)
    else:  # un proceso por etapa, para liberar la memoria de la tarjeta entre ellas
        stages = (
            ("fetch", "train", "merge", "dev", "paired")
            if TIMELINE
            else ("fetch", "train", "merge", "bench", "dev")
        )
        for stage in stages:
            flags = ["--smoke"] if args.smoke else []
            subprocess.run(
                [sys.executable, __file__, stage, args.model, "--out", str(out), *flags], check=True
            )
