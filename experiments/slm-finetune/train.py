"""Ajusta un generador pequeño con el corpus preparado y funde el adaptador.

Uso, desde la raíz del repositorio:
    python experiments/slm-finetune/train.py <gemma|liquid> [--smoke] [--out results]

Deja el adaptador en <out>/<modelo>_ft_v4/adapter y los pesos fundidos, listos para benchmark.py,
en $RAMEM_WEIGHTS/<modelo>_ft_v4. --smoke entrena con las 32 filas más largas, para medir el pico
de memoria.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import yaml

HERE = Path(__file__).resolve().parent
SETTINGS = yaml.safe_load((HERE / "params.yaml").read_text())
DATA = Path(SETTINGS["data"]["path"])
WEIGHTS = Path(os.getenv("RAMEM_WEIGHTS", "weights"))
PACKAGES = ("torch", "transformers", "unsloth", "unsloth_zoo", "peft", "bitsandbytes")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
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
    for file, digest in SETTINGS["data"]["files"].items():
        if sha(DATA / file) != digest:
            raise ValueError(f"{file} no coincide con la huella fijada")


def examples(tokenizer, split, limit):
    """Solo se supervisa la respuesta, incluido el token con que la plantilla cierra el turno."""
    from ramem.conversation.timeline import training_prompt

    for line in (DATA / f"{split}.jsonl").read_text().splitlines():
        row = json.loads(line)
        prompt = training_prompt(row["question"], row["messages"])
        target = json.dumps(row["target"], ensure_ascii=False, separators=(",", ":"))
        prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
        whole = tokenizer.apply_chat_template([*prompt, dict(role="assistant", content=target)])
        if whole[: len(prefix)] != prefix or len(whole) > limit:
            raise ValueError(f"Fila incompatible con la plantilla o demasiado larga: {row['id']}")
        yield dict(
            input_ids=whole,
            attention_mask=[1] * len(whole),
            labels=[-100] * len(prefix) + whole[len(prefix) :],
        )


def train(name, tuned, out, smoke):
    from unsloth import FastModel, is_bfloat16_supported  # isort: skip (antes que transformers)
    import torch
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    fetch(name)
    p, spec = SETTINGS["training"], SETTINGS["models"][name]
    total = torch.cuda.get_device_properties(0).total_memory
    # Tope duro: si el entrenamiento pide más memoria que la prevista, falla aquí.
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
    if smoke:
        data = {s: sorted(d, key=lambda r: -len(r["input_ids"]))[:32] for s, d in data.items()}
    adapted = Counter(k.split(".")[-2] for k, _ in model.named_modules() if k.endswith(".lora_A"))
    half = is_bfloat16_supported()
    trainer = Trainer(
        model=model,
        train_dataset=data["train"],
        eval_dataset=data["development"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        args=TrainingArguments(
            output_dir=str(out / tuned / "checkpoints"),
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
    adapter = out / tuned / "adapter"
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
        packages={k: version(k) for k in PACKAGES},
        files={k: sha(HERE / k) for k in ("train.py", "params.yaml")},
        data=SETTINGS["data"],
        history=history,
    )
    (out / f"{tuned}.train.json").write_text(json.dumps(record, indent=2))
    print(name, seconds, record["peak_reserved_bytes"] / 2**30, dict(adapted), flush=True)


def merge(name, tuned, out, smoke):
    """Funde el adaptador en los pesos de 32 bits que usa la evaluación."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base, target = WEIGHTS / name, WEIGHTS / tuned
    shutil.rmtree(target, ignore_errors=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.float32, device_map={"": 0}, local_files_only=True
    )
    model = PeftModel.from_pretrained(model, out / tuned / "adapter").merge_and_unload()
    model.save_pretrained(target, max_shard_size="20GB")
    for file in base.iterdir():
        if file.is_file() and not (target / file.name).exists():
            shutil.copy(file, target)


STAGES = dict(train=train, merge=merge)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SETTINGS["models"])
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage:
        tuned = f"{args.model}_ft_v4" + "_smoke" * args.smoke
        STAGES[args.stage](args.model, tuned, args.out, args.smoke)
    else:  # un proceso por etapa, para liberar la memoria de la tarjeta entre ellas
        for stage in STAGES:
            subprocess.run([sys.executable, *sys.argv, "--stage", stage], check=True)
