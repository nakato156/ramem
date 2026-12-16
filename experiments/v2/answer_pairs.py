"""Genera respuestas a los mismos casos con los mensajes preparados para V1 y V2."""

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from ramem.generation.model_manager import model_fingerprint

BATCH_SIZE = 6
MAX_NEW_TOKENS = 128
TRANSFORMERS_VERSION = "4.57.6"
CITATION_PATTERN = re.compile(r"\[(D\d+)\]")


def _write_answers(path, answers):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            for answer in answers:
                file.write(json.dumps(answer, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def generate(rows, model_path, output):
    """Genera en Colab y devuelve la ruta al archivo consolidado answers.jsonl.

    Cada fila aporta id, method, prompt y citations. El prompt contiene los
    mensajes que se pasarían al backend del servicio. Para reanudar, usa las
    mismas filas en el mismo orden y conserva los pesos en la misma ruta. Cada
    respuesta guarda en model_sha256 la huella de los pesos y del tokenizador.
    Los archivos históricos sin huella del modelo se verifican en los análisis archivados.
    """
    model_path = Path(model_path).resolve(strict=True)
    keys = [(row["id"], row["method"]) for row in rows]
    if len(keys) != len(set(keys)) or any(
        method not in {"V1", "V2", "neutral", "ideal", "rotated", "empty", "plain", "no_recent"}
        for _, method in keys
    ):
        raise ValueError("Se requiere un identificador único por método.")

    settings = {
        "rows": rows,
        "model_path": str(model_path),
        "transformers": TRANSFORMERS_VERSION,
        "batch_size": BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "dtype": "float32",
    }
    input_sha256 = hashlib.sha256(
        json.dumps(settings, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "answers.jsonl"
    answers = []
    if path.exists():
        with path.open(encoding="utf-8") as file:
            answers = [json.loads(line) for line in file]
        saved_keys = [(answer["id"], answer["method"]) for answer in answers]
        if saved_keys != keys[: len(answers)] or any(
            answer["input_sha256"] != input_sha256 for answer in answers
        ):
            raise ValueError(f"El archivo contiene resultados de otra ejecución: {path}")
        if len(answers) < len(rows) and len(answers) % BATCH_SIZE:
            raise ValueError(f"El archivo termina con un lote incompleto: {path}")
    if not rows:
        if not path.exists():
            _write_answers(path, answers)
        return path
    model_files = model_fingerprint(model_path)
    model_sha256 = hashlib.sha256(json.dumps(model_files, sort_keys=True).encode()).hexdigest()
    if any(answer.get("model_sha256") != model_sha256 for answer in answers):
        raise ValueError(
            f"Las respuestas guardadas no acreditan estos pesos y tokenizador: {path}. "
            "Genera en otro directorio."
        )
    if len(answers) == len(rows):
        return path

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__, set_seed

    if __version__ != TRANSFORMERS_VERSION or not torch.cuda.is_available():
        raise RuntimeError(f"Se requiere una GPU CUDA y Transformers {TRANSFORMERS_VERSION}.")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, local_files_only=True)
        .to("cuda")
        .eval()
    )
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())

    finite_checks = []

    def check_logits(_model, _inputs, output):
        finite_checks.append(torch.isfinite(output.logits[:, -1, :]).all())

    with model.register_forward_hook(check_logits), torch.inference_mode():
        for start in range(len(answers), len(rows), BATCH_SIZE):
            batch = rows[start : start + BATCH_SIZE]
            texts = [
                tokenizer.bos_token + row["prompt"]
                if isinstance(row["prompt"], str)
                else tokenizer.apply_chat_template(
                    row["prompt"], add_generation_prompt=True, tokenize=False
                )
                for row in batch
            ]
            inputs = tokenizer(
                texts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to(model.device)
            finite_checks.clear()
            tokens = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
            )
            if not finite_checks or not torch.stack(finite_checks).all().item():
                raise FloatingPointError(f"Generación con valores no finitos en el lote {start}.")
            continuations = tokens[:, inputs.input_ids.shape[1] :].tolist()
            for row, continuation in zip(batch, continuations, strict=True):
                eos_index = next(
                    (index for index, token in enumerate(continuation) if token in eos_ids),
                    None,
                )
                truncated = eos_index is None
                answer_tokens = continuation[:eos_index]
                answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)
                answers.append(
                    {
                        "id": row["id"],
                        "method": row["method"],
                        "raw_answer": answer,
                        "finish_reason": "length" if truncated else "eos",
                        "truncated": truncated,
                        "generated_tokens": len(answer_tokens),
                        "citations": row["citations"],
                        "cited_labels": list(dict.fromkeys(CITATION_PATTERN.findall(answer))),
                        "input_sha256": input_sha256,
                        "model_sha256": model_sha256,
                    }
                )
            _write_answers(path, answers)
    return path
