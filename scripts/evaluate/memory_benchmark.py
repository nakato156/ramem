"""Validate and evaluate the pinned conversational memory datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import string
import subprocess
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ramem.config import load_config, resolve_data_paths
from ramem.conversation.models import RetrievedMemory
from ramem.conversation.service import ConversationService
from ramem.evaluation.benchmark_adapters import convert_locomo, convert_longmemeval, write_cases
from ramem.evaluation.datasets import authorize_dataset, load_manifest
from ramem.evaluation.memory import group_cases, ingest_cases, load_memory_benchmark, retrieve


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def isolated(config_path: Path) -> Iterator[ConversationService]:
    config = load_config(config_path)
    if config.generation.provider in {"auto", "llama_cpp"} and config.generation.gguf_path is None:
        root = resolve_data_paths(config)[0].parent
        gguf = root / "models" / "ramem-gemma-1b" / config.generation.gguf_filename
        config = config.model_copy(
            update={"generation": config.generation.model_copy(update={"gguf_path": gguf})}
        )
    with tempfile.TemporaryDirectory(prefix="ramem-eval-") as directory:
        root = Path(directory)
        yield ConversationService(
            config.model_copy(
                update={
                    "storage": config.storage.model_copy(
                        update={
                            "index_path": root / "store.sqlite3",
                            "lance_path": root / "memory.lance",
                        }
                    ),
                    "telemetry": config.telemetry.model_copy(
                        update={"traces_dir": root / "traces"}
                    ),
                }
            )
        )


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def text_fields(cases):
    for case in cases:
        yield case.query
        if case.answer:
            yield case.answer
        for session in case.sessions:
            yield from (message.content for message in session.messages)
            for turn in session.turns:
                yield turn.user
                yield turn.assistant


def ngrams(text):
    words = re.findall(r"\w+", text.casefold())
    return zip(*(words[index:] for index in range(13)), strict=False)


def check(args):
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("preflight requires a clean Git checkout")
    locomo = args.format == "locomo"
    name, split = ("LoCoMo", "evaluation") if locomo else ("LongMemEval", "test")
    entry = next(item for item in load_manifest(args.manifest).datasets if item.name == name)
    authorize_dataset(entry, split, "evaluate")
    if digest(args.raw) != entry.sha256:
        raise ValueError("raw dataset checksum mismatch")
    cases = (convert_locomo if locomo else convert_longmemeval)(args.raw)
    dev = {
        gram
        for path in args.against
        for text in text_fields(load_memory_benchmark(path))
        for gram in ngrams(text)
    }
    if dev and any(gram in dev for text in text_fields(cases) for gram in ngrams(text)):
        raise ValueError("13-gram overlap with development data")
    questions = Counter(tuple(re.findall(r"\w+", case.query.casefold())) for case in cases)
    write_cases(cases, args.output)
    metadata = {
        "dataset": entry.name,
        "revision": entry.version,
        "dataset_sha256": entry.sha256,
        "cases_sha256": digest(args.output),
        "cases": len(cases),
        "duplicate_queries": sum(count - 1 for count in questions.values()),
        "categories": Counter(case.source_category for case in cases),
        "development_sha256": {str(path): digest(path) for path in args.against},
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata))


def answer(args):
    cases = load_memory_benchmark(args.cases)
    if any(not case.case_id.startswith("locomo-") for case in cases):
        raise ValueError("generation is scoped to LoCoMo")
    config = load_config(args.config)
    model = config.generation.gguf_path or (
        resolve_data_paths(config)[0].parent
        / "models"
        / "ramem-gemma-1b"
        / config.generation.gguf_filename
    )
    signature = {
        "config": config.model_dump(mode="json"),
        "model_sha256": digest(model)
        if config.generation.provider in {"auto", "llama_cpp"}
        else None,
        "config_sha256": digest(args.config),
        "cases_sha256": digest(args.cases),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_diff_sha256": hashlib.sha256(
            subprocess.check_output(
                ["git", "diff", "--binary", "HEAD", "--", "src", str(Path(__file__).resolve())]
            )
        ).hexdigest(),
        "runner_sha256": digest(Path(__file__)),
        "lock_sha256": digest(Path("uv.lock")),
        "condition": args.condition,
    }
    previous = rows(args.output) if args.output.exists() else []
    completed = {row["case_id"] for row in previous}
    if len(completed) != len(previous) or completed - {case.case_id for case in cases}:
        raise ValueError("invalid resume case IDs")
    if any(row["run"] != signature for row in previous):
        raise ValueError("incompatible resume manifest")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with isolated(args.config) as service, args.output.open("a", encoding="utf-8") as output:
        k = service.config.retrieval.final_k
        for corpus, group in group_cases(cases).items():
            pending = [case for case in group if case.case_id not in completed]
            if not pending:
                continue
            try:
                ids: dict[str, str] = {}
                ingest_cases(service, tuple(group), message_ids=ids)
                source_order = {mid: index for index, mid in enumerate(ids.values())}
                chunks = sorted(
                    service.store.all_chunks(),
                    key=lambda chunk: (
                        min(source_order[str(mid)] for mid in chunk.message_ids),
                        chunk.start_offset,
                    ),
                )
                original = {item.chunk_id: item for item in chunks}
                source_messages = {
                    ids[message.source_id]: message
                    for case in group
                    for session in case.sessions
                    for message in session.messages
                    if message.source_id in ids
                }
                # Each chunk starts with the date header. The normal rendering then
                # preserves message order and adds one role prefix per message.
                spans = {}
                for chunk in chunks:
                    offset = chunk.text.index("\n") + 1
                    ends = {}
                    for mid in map(str, chunk.message_ids):
                        message = source_messages[mid]
                        role = "Usuario" if message.role == "user" else "Asistente"
                        line = f"{role}: {message.content.strip()}"
                        if not chunk.text.startswith(line, offset):
                            # The chunker splits oversized messages one at a time.
                            if len(chunk.message_ids) != 1:
                                raise ValueError("cannot locate source message span")
                            ends[mid] = len(chunk.text)
                            break
                        ends[mid] = offset + len(line)
                        offset = ends[mid] + 1
                    spans[chunk.chunk_id] = ends
                baseline = service.store.stats().model_dump(exclude={"database_bytes"})
                for case in pending:
                    gold = {
                        ids[mid]
                        for mid in case.relevant_turn_ids
                        if mid in ids and case.category != "abstention"
                    }
                    if args.condition == "none":
                        ranking = ()
                    elif args.condition == "oracle":
                        ranking = tuple(
                            RetrievedMemory(chunk=chunk)
                            for chunk in chunks
                            if any(str(mid) in gold for mid in chunk.message_ids)
                        )[:k]
                    else:
                        ranking = retrieve(service, case.query, args.condition, k)
                    prediction, context, cited, invalid = service.answer_read_only(
                        case.query, ranking
                    )
                    visible: set[str] = set()
                    supported = []
                    for item in context.memories:
                        chunk = item.chunk
                        evidence = {
                            mid
                            for mid, end in spans[chunk.chunk_id].items()
                            if mid in gold
                            and end <= len(chunk.text)
                            and original[chunk.chunk_id].text.startswith(chunk.text)
                        }
                        visible.update(evidence)
                        if evidence and item.evidence_id in cited:
                            supported.append(item.evidence_id)
                    if baseline != service.store.stats().model_dump(
                        exclude={"database_bytes"}
                    ) or service.index.count() != len(chunks):
                        raise RuntimeError("generation changed benchmark memory")
                    output.write(
                        json.dumps(
                            {
                                "run": signature,
                                "case_id": case.case_id,
                                "corpus_id": corpus,
                                "condition": args.condition,
                                "prediction": prediction,
                                "cited": cited,
                                "invalid": invalid,
                                "supported": supported,
                                "visible_gold": len(visible),
                                "gold": len(gold),
                                "retrieved_gold": len(
                                    {str(mid) for item in ranking for mid in item.chunk.message_ids}
                                    & gold
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    output.flush()
            finally:
                service.delete_all()


def locomo_score(category, prediction, reference):
    from nltk.stem import PorterStemmer

    stemmer = PorterStemmer()

    def tokens(text):
        text = text.translate(str.maketrans("", "", string.punctuation)).lower()
        text = re.sub(r"\b(a|an|the|and)\b", " ", text)
        return Counter(stemmer.stem(token) for token in text.split())

    def f1(left, right):
        first, second = tokens(left), tokens(right)
        shared = sum((first & second).values())
        return 2 * shared / (first.total() + second.total()) if shared else 0.0

    if category == "adversarial":
        return float(
            any(
                value in prediction.lower()
                for value in ("no information available", "not mentioned")
            )
        )
    if category == "open_domain":
        reference = reference.split(";", 1)[0].strip()
    if category == "multi_hop":
        return statistics.fmean(
            max(f1(guess.strip(), target.strip()) for guess in prediction.split(","))
            for target in reference.split(",")
        )
    return f1(prediction, reference)


def paired_interval(differences):
    groups = list(differences.values())
    rng = random.Random(2026)
    samples = sorted(
        statistics.fmean(value for group in rng.choices(groups, k=len(groups)) for value in group)
        for _ in range(10000)
    )
    return [samples[250], samples[9749]]


def score(args):
    cases = {case.case_id: case for case in load_memory_benchmark(args.cases)}
    cases_hash = digest(args.cases)
    per_condition = defaultdict(dict)
    manifests = {}
    summaries = {}
    for path in args.answers:
        for row in rows(path):
            case = cases[row["case_id"]]
            condition = row["condition"]
            if case.case_id in per_condition[condition]:
                raise ValueError("duplicate answer prediction")
            if row["run"]["cases_sha256"] != cases_hash:
                raise ValueError("answer predictions do not match cases")
            if manifests.setdefault(condition, row["run"]) != row["run"]:
                raise ValueError("mixed generation manifests within one condition")
            prediction = re.sub(r"\[D\d+\]", "", row["prediction"])
            per_condition[condition][case.case_id] = {
                "f1": locomo_score(case.source_category, prediction, case.answer or ""),
                "citation_hit": float(bool(row["supported"])),
                "invalid_citation": float(bool(row["invalid"])),
                "citation_precision": (
                    len(row["supported"]) / len(row["cited"]) if row["cited"] else None
                ),
                "visible_recall": row["visible_gold"] / row["gold"] if row["gold"] else None,
                "abstention": float(
                    not row["cited"]
                    and not row["invalid"]
                    and bool(
                        re.search(
                            r"no (lo )?recuerd|not mentioned|no information",
                            prediction,
                            re.I,
                        )
                    )
                )
                if case.category == "abstention"
                else None,
            }
    fingerprints = [
        {key: value for key, value in manifest.items() if key != "condition"}
        for manifest in manifests.values()
    ]
    if fingerprints and any(value != fingerprints[0] for value in fingerprints):
        raise ValueError("generation conditions have different configurations or data")
    for condition, values in per_condition.items():
        if values.keys() != cases.keys():
            raise ValueError(f"incomplete answer condition: {condition}")
        groups = defaultdict(list)
        for case_id, metrics in values.items():
            for key, value in metrics.items():
                if value is not None:
                    groups[key].append(value)
                    groups[f"{cases[case_id].source_category}/{key}"].append(value)
        summaries[condition] = {
            key: {"mean": statistics.fmean(values), "n": len(values)}
            for key, values in groups.items()
        }
    intervals = {}
    if "hybrid" in per_condition:
        for condition, values in per_condition.items():
            if condition == "hybrid":
                continue
            differences = defaultdict(list)
            for case_id, case in cases.items():
                differences[case.corpus_id or case_id].append(
                    per_condition["hybrid"][case_id]["f1"] - values[case_id]["f1"]
                )
            intervals[condition] = paired_interval(differences)
    retrieval = defaultdict(lambda: defaultdict(dict))
    for path in args.retrieval:
        for row in rows(path):
            case_id = row["case_id"]
            if case_id not in cases or case_id in retrieval[row["mode"]]:
                raise ValueError("unknown or duplicate retrieval case")
            retrieval[row["mode"]][case_id] = row["scores"]
    retrieval_summary = {}
    for mode, predictions in retrieval.items():
        if predictions.keys() != cases.keys():
            raise ValueError(f"incomplete retrieval mode: {mode}")
        metrics = defaultdict(list)
        for case_id, values in predictions.items():
            case = cases[case_id]
            for metric, value in values.items():
                metrics[metric].append(value)
                metrics[f"{case.source_category}/{metric}"].append(value)
        retrieval_summary[mode] = {
            key: {"mean": statistics.fmean(values), "n": len(values)}
            for key, values in metrics.items()
        }
    repeat_agreement = None
    if args.repeat_retrieval:

        def hybrid_rankings(paths):
            return {
                row["case_id"]: row["ranking"][:10]
                for path in paths
                for row in rows(path)
                if row["mode"] == "hybrid"
            }

        first = hybrid_rankings(args.retrieval)
        second = hybrid_rankings([args.repeat_retrieval])
        if first.keys() != cases.keys() or second.keys() != cases.keys():
            raise ValueError("incomplete hybrid repetition")
        repeat_agreement = statistics.fmean(first[key] == second[key] for key in cases)
        if repeat_agreement < 0.99:
            raise ValueError(f"hybrid ranking agreement below 99%: {repeat_agreement:.2%}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "answers": summaries,
                "generation_manifests": manifests,
                "retrieval": retrieval_summary,
                "hybrid_repeat_agreement": repeat_agreement,
                "hybrid_f1_difference_ci95": intervals,
                "input_sha256": {
                    str(path): digest(path) for path in [args.cases, *args.answers, *args.retrieval]
                },
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    preflight = sub.add_parser("check")
    preflight.add_argument("format", choices=("locomo", "longmemeval"))
    preflight.add_argument("raw", type=Path)
    preflight.add_argument("--manifest", type=Path, default=Path("data/datasets_manifest.yaml"))
    preflight.add_argument("--against", type=Path, nargs="*", default=[])
    preflight.add_argument("--output", type=Path, required=True)
    preflight.set_defaults(run=check)
    generation = sub.add_parser("answer")
    generation.add_argument("cases", type=Path)
    generation.add_argument("--config", type=Path, required=True)
    generation.add_argument(
        "--condition", choices=("none", "bm25", "dense", "hybrid", "oracle"), required=True
    )
    generation.add_argument("--output", type=Path, required=True)
    generation.set_defaults(run=answer)
    scoring = sub.add_parser("score")
    scoring.add_argument("--cases", type=Path, required=True)
    scoring.add_argument("--answers", type=Path, nargs="+", default=[])
    scoring.add_argument("--retrieval", type=Path, nargs="+", default=[])
    scoring.add_argument("--repeat-retrieval", type=Path)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
