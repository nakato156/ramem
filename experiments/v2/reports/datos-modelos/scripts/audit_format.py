"""Comprueba la longitud de ejemplos sin cargar pesos ni ejecutar entrenamiento."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from audit_squad import EXPECTED, SOURCE
from tokenizers import Tokenizer, __version__

from ramem.training.prepare import SYSTEM_POLICY, _is_validation

TOKENIZER = Path.home() / ".local/share/ramem/models/ramem-gemma-1b/tokenizer.json"


def audit():
    hashes = {}
    for path in (SOURCE, TOKENIZER):
        with path.open("rb") as f:
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    assert hashes[SOURCE.name] == EXPECTED
    assert (
        hashes[TOKENIZER.name] == "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795"
    )
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    data = pq.read_table(
        SOURCE, columns=["id", "question", "context", "answers"], use_threads=False
    )
    groups = [[], []]
    for i, key in enumerate(data["id"].to_pylist()):
        groups[int(_is_validation(key, 5))].append(i)
    result = {}
    for name, indices in zip(("train_sample", "validation_sample"), groups, strict=True):
        sample = np.random.default_rng(42).permutation(indices)[:256]
        lengths = []
        for r in data.take(sample).to_pylist():
            example = (
                f"{SYSTEM_POLICY}\n\nEVIDENCIA:\n[D1] {r['context']}\n\n"
                f"PREGUNTA:\n{r['question']}\n\nRESPUESTA:\n{r['answers']['text'][0]} [D1]"
            )
            lengths.append(len(tokenizer.encode(example, add_special_tokens=False).ids) + 2)
        result[name] = dict(
            n=len(lengths),
            max_tokens=max(lengths),
            over_512=sum(n > 512 for n in lengths),
            over_1024=sum(n > 1024 for n in lengths),
        )
    return dict(hashes=hashes, tokenizers=__version__, lengths=result)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
