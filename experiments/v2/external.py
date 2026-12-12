"""Audita fuentes de evaluación sin usarlas para predecir ni entrenar."""

import json
from hashlib import sha256
from itertools import pairwise, permutations
from pathlib import Path

from audit import norm
from corpus import QUOTAS, read_split
from pilot import OUT, weights

ROOT = Path(__file__).resolve().parents[2]


def sources():
    from huggingface_hub import hf_hub_download

    from ramem.evaluation.benchmark_adapters import convert_locomo, convert_longmemeval
    from ramem.evaluation.datasets import authorize_dataset, load_manifest

    manifest = load_manifest(ROOT / "data/datasets_manifest.yaml")
    for name, filename, convert in [
        ("LoCoMo", "raw/locomo10.json", convert_locomo),
        ("LongMemEval", "longmemeval_s_cleaned.json", convert_longmemeval),
    ]:
        entry = next(x for x in manifest.datasets if x.name == name)
        authorize_dataset(entry, entry.authorized_splits[0], "evaluate")
        repo = str(entry.url).split("/datasets/")[1]
        path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=entry.version))
        if sha256(path.read_bytes()).hexdigest() != entry.sha256:
            raise ValueError(name)
        yield name, convert(path)


def audit_external():
    import numpy as np
    from sentence_transformers import SentenceTransformer

    from ramem.evaluation.memory import load_memory_benchmark

    model = SentenceTransformer(weights("audit"), device="cuda")

    def fingerprint(text):
        return sha256(norm(text).encode()).digest()

    texts = {}
    fragments = {}

    def register(name, entries):
        texts[name] = []
        fragments[name] = set()
        for query, messages in entries:
            texts[name].append(norm(query))
            fragments[name].update(fingerprint(a + " " + b) for a, b in pairwise(messages))

    for s in QUOTAS:
        register(s, ((r["query"], [m["content"] for m in r["history"]]) for r in read_split(s)))
    v1 = load_memory_benchmark(ROOT / "data/benchmarks/ramem-memory-es-dev.jsonl")
    register(
        "V1",
        (
            (c.query, [text for s in c.sessions for t in s.turns for text in (t.user, t.assistant)])
            for c in v1
        ),
    )
    for name, cases in sources():
        print(name, len(cases), flush=True)
        register(
            name, ((c.query, [m.content for s in c.sessions for m in s.messages]) for c in cases)
        )
    vectors = {
        name: model.encode(q, normalize_embeddings=True, show_progress_bar=False)
        for name, q in texts.items()
    }
    report = {}
    for a, b in permutations(texts, 2):
        similar = np.max(vectors[a] @ vectors[b].T, axis=1)
        report[f"{a} -> {b}"] = dict(
            count=len(texts[a]),
            exact=sum(q in set(texts[b]) for q in texts[a]),
            semantic=int((similar >= 0.92).sum()),
            shared_fragments=len(fragments[a] & fragments[b]),
        )
    (OUT / "external.json").write_text(json.dumps(report, indent=2))
    if any(
        any(r[k] for k in ["exact", "semantic", "shared_fragments"])
        for key, r in report.items()
        if key.split(" -> ")[0] in QUOTAS and key.split(" -> ")[1] not in QUOTAS
    ):
        raise ValueError("Hay candidatos externos que requieren revisión")
