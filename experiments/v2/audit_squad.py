"""Inspección de solo lectura del origen español, sin cargar un modelo."""

import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ramem.training.data import _tree_hash
from ramem.training.prepare import _is_validation

SOURCE = Path("data/raw/squad-es-parquet/v1.1.0/train/0000.parquet")
EXPECTED = "2094faf781d956d9ae44b9d056bdbd6057789f6ea790909e0f41ad64aaeda89f"


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def compare(train, validation):
    report = {}
    for i, name in enumerate(("id", "title", "exact_context", "context", "question")):
        left = {r[i] for r in train}
        right = {r[i] for r in validation}
        report[name] = dict(
            shared=len(left & right),
            train_matching=sum(r[i] in right for r in train),
            validation_matching=sum(r[i] in left for r in validation),
        )
    return dict(
        train=len(train),
        validation=len(validation),
        overlap=report,
        hashes={
            k: fingerprint("\n".join(sorted(r[0] for r in rows)))
            for k, rows in [("train", train), ("validation", validation)]
        },
    )


def audit():
    with SOURCE.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED
    rows = []
    invalid = set()
    missing = empty = 0
    for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=1024):
        for r in batch.to_pylist():
            a = r["answers"]
            if not a["text"]:
                missing += 1
                continue
            start, answer = a["answer_start"][0], a["text"][0]
            text = r["context"]
            empty += int(not answer.strip())
            if not answer.strip() or start < 0 or text[start : start + len(answer)] != answer:
                invalid.add(r["id"])
            rows.append(
                (
                    r["id"],
                    normalized(r["title"]),
                    fingerprint(text),
                    fingerprint(normalized(text)),
                    fingerprint(normalized(r["question"])),
                )
            )

    def split(field):
        groups = [[], []]
        for row in rows:
            groups[int(_is_validation(row[field], 5))].append(row)
        return groups

    train, val = split(0)

    def sample(data, size):
        return [data[i] for i in np.random.default_rng(42).permutation(len(data))[:size]]

    new_train, new_val = split(1)
    original_by_title = compare(new_train, new_val)
    new_val = [r for r in new_val if r[0] not in invalid]
    keys = {(i, r[i]) for r in new_val for i in range(5)}
    clean = [
        r for r in new_train if r[0] not in invalid and not any((i, r[i]) in keys for i in range(5))
    ]
    root = Path("data/interim/external-eval-smoke/mlqa-es-dev")
    tree = _tree_hash(root)
    assert tree == "e78670648b73fbf32efaa4efa15d48bfaa979f6b717548b6a5790aac8c7a586d"
    mlqa = pa.ipc.open_stream(next(root.rglob("*.arrow"))).read_all().to_pylist()
    external = [
        (
            r["id"],
            None,
            fingerprint(r["context"]),
            fingerprint(normalized(r["context"])),
            fingerprint(normalized(r["question"])),
        )
        for r in mlqa
    ]
    proposal = compare(clean, new_val)
    assert not any(v["shared"] for v in proposal["overlap"].values())
    return dict(
        source=EXPECTED,
        numpy=np.__version__,
        no_answers=missing,
        blank=empty,
        invalid_first_span=sorted(invalid),
        mlqa_tree=tree,
        mlqa_vs_full=compare(rows, external),
        mlqa_vs_proposed=compare(clean, external),
        duplicate_ids=len(rows) - len({r[0] for r in rows}),
        by_question_id=compare(train, val),
        sample_simulation=compare(sample(train, 30000), sample(val, 256)),
        by_title=original_by_title,
        removed=len(new_train) - len(clean),
        proposed=proposal,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
