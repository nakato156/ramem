"""Validate and evaluate the pinned conversational memory datasets."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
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
from types import SimpleNamespace

from ramem.config import AppConfig, load_config, resolve_data_paths
from ramem.conversation.models import RetrievedMemory
from ramem.conversation.service import CITATION_PATTERN, ConversationService
from ramem.evaluation.benchmark_adapters import convert_locomo, convert_longmemeval, write_cases
from ramem.evaluation.datasets import authorize_dataset, load_manifest
from ramem.evaluation.memory import (
    cases_digest,
    group_cases,
    ingest_cases,
    load_memory_benchmark,
    open_jsonl,
    retrieve,
    score_ranking,
)
from ramem.generation.model_manager import embedding_fingerprint, resolve_model_snapshot

MODES = ("bm25", "dense", "hybrid")
CONDITIONS = ("none", *MODES, "oracle")
RETRIEVAL_RUN_KEYS = {"schema", "cases_sha256", "code_sha256", "config", "embedding_files", "k"}
ANSWER_RUN_KEYS = {
    "schema",
    "config",
    "model_sha256",
    "embedding_files",
    "config_sha256",
    "cases_sha256",
    "code_commit",
    "working_diff_sha256",
    "runner_sha256",
    "lock_sha256",
    "condition",
}


def digest(path: Path) -> str:
    """Hash the content; a .gz file has the same digest as its uncompressed original."""
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def isolated(config: AppConfig) -> Iterator[ConversationService]:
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
    with open_jsonl(path) as stream:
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


def complete_visible_messages(memories, source_messages, source_ids):
    """The timeline renders each selected source message, possibly shortened."""
    visible = {}
    for item in memories:
        (mid,) = map(str, item.chunk.message_ids)
        visible[item.evidence_id] = (
            [source_ids[mid]] if item.chunk.text == source_messages[mid] else []
        )
    return visible


def answer(args):
    cases = load_memory_benchmark(args.cases)
    if any(not case.case_id.startswith("locomo-") for case in cases):
        raise ValueError("generation is scoped to LoCoMo")
    config = load_config(args.config)
    if config.retrieval.embedding_provider == "embeddinggemma":
        snapshot = resolve_model_snapshot(
            config.retrieval.embedding_model_id,
            cache_dir=os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
        )
        config = config.model_copy(
            update={
                "retrieval": config.retrieval.model_copy(
                    update={"embedding_model_id": str(snapshot)}
                )
            }
        )
    model = config.generation.gguf_path or (
        resolve_data_paths(config)[0].parent
        / "models"
        / "ramem-gemma-1b"
        / config.generation.gguf_filename
    )
    signature = {
        "schema": 1,
        "config": config.model_dump(mode="json"),
        "embedding_files": embedding_fingerprint(config.retrieval),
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
    with isolated(config) as service, args.output.open("a", encoding="utf-8") as output:
        k = service.config.retrieval.final_k
        for corpus, group in group_cases(cases).items():
            pending = [case for case in group if case.case_id not in completed]
            if not pending:
                continue
            try:
                ids: dict[str, str] = {}
                ingest_cases(service, tuple(group), message_ids=ids)
                source_order = {mid: index for index, mid in enumerate(ids.values())}
                source_ids = {mid: source for source, mid in ids.items()}
                chunks = sorted(
                    service.store.all_chunks(),
                    key=lambda chunk: (
                        min(source_order[str(mid)] for mid in chunk.message_ids),
                        chunk.start_offset,
                    ),
                )
                source_messages = {
                    ids[message.source_id]: message.content.strip()
                    for case in group
                    for session in case.sessions
                    for message in session.messages
                    if message.source_id in ids
                }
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
                    visible_by_label = complete_visible_messages(
                        context.memories, source_messages, source_ids
                    )
                    visible = {ids[mid] for mids in visible_by_label.values() for mid in mids}
                    supported = [
                        label
                        for label in cited
                        if any(ids[mid] in gold for mid in visible_by_label.get(label, []))
                    ]
                    retrieved = {str(mid) for item in ranking for mid in item.chunk.message_ids}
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
                                "visible_by_label": visible_by_label,
                                "retrieved_turn_ids": sorted(source_ids[mid] for mid in retrieved),
                                "visible_gold": len(visible & gold),
                                "gold": len(gold),
                                "retrieved_gold": len(retrieved & gold),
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


def source_index(group):
    """Map each ingested session to its message IDs, as ingest_cases stores them."""
    index = {}
    for case in group:
        for session in case.sessions:
            if session.source_id is not None and session.source_id in index:
                continue
            index.setdefault(session.source_id, set()).update(
                message.source_id for message in session.messages if message.content.strip()
            )
    return index


def derive_scores(case, ranking, index, k):
    """Recompute retrieval metrics from a stored ranking and the case annotations."""
    memories = []
    for item in ranking:
        session, messages = item["session"], item["messages"]
        if session not in index:
            raise ValueError(f"{case.case_id}: ranking cites an unknown session")
        # Turn-based or unnamed sessions have no source message IDs.
        known = index[session] | ({None} if session is None or not index[session] else set())
        if not messages or not set(messages) <= known:
            raise ValueError(f"{case.case_id}: ranking cites messages outside its session")
        if case.relevant_phrases and "text" not in item:
            raise ValueError(f"{case.case_id}: phrase recall needs the ranking text")
        memories.append(
            SimpleNamespace(
                chunk=SimpleNamespace(
                    session_id=session, message_ids=messages, text=item.get("text", "")
                )
            )
        )
    return score_ranking(
        case,
        tuple(memories),
        {sid: sid for sid in index if sid is not None},
        {mid: mid for messages in index.values() for mid in messages},
        {1, 5, 10, k},
    )


def same_scores(stored, derived):
    return stored.keys() == derived.keys() and all(
        type(value) in (int, float) and math.isclose(value, derived[key], abs_tol=1e-12)
        for key, value in stored.items()
    )


def load_retrieval(paths, cases, indexes, legacy):
    """Return {mode: {case_id: (derived scores, top-10 ranking)}} and the run manifest."""
    expected_hash = None if legacy or not paths else cases_digest(tuple(cases.values()))
    found = defaultdict(dict)
    manifest = None
    for path in paths:
        for row in rows(path):
            case = cases.get(row["case_id"])
            mode = row["mode"]
            if case is None or case.case_id in found[mode]:
                raise ValueError("unknown or duplicate retrieval case")
            run = row.get("run")
            if legacy:
                if run is not None:
                    raise ValueError("--legacy only accepts retrieval without a manifest")
            elif not isinstance(run, dict):
                raise ValueError(f"{path}: retrieval without a manifest requires --legacy")
            elif run.keys() != RETRIEVAL_RUN_KEYS or run["schema"] != 1:
                raise ValueError("unsupported retrieval manifest")
            elif not isinstance(run["embedding_files"], dict) or (
                run["config"].get("retrieval", {}).get("embedding_provider") == "embeddinggemma"
                and not run["embedding_files"]
            ):
                raise ValueError("retrieval manifest does not identify the embedding files")
            elif run["cases_sha256"] != expected_hash:
                raise ValueError("retrieval predictions do not match cases")
            elif manifest is not None and run != manifest:
                raise ValueError("mixed retrieval manifests")
            manifest = run
            corpus = case.corpus_id or case.case_id
            if (row["corpus_id"], row["category"], row["source_category"]) != (
                corpus,
                case.category,
                case.source_category,
            ):
                raise ValueError(f"{case.case_id}: retrieval metadata does not match the case")
            # Historical runs used the default k of 10.
            derived = derive_scores(case, row["ranking"], indexes[corpus], run["k"] if run else 10)
            if not same_scores(row["scores"], derived):
                raise ValueError(f"{case.case_id}/{mode}: stored scores differ from the ranking")
            found[mode][case.case_id] = derived, row["ranking"][:10]
    for mode, values in found.items():
        if values.keys() != cases.keys():
            raise ValueError(f"incomplete retrieval mode: {mode}")
    return found, manifest


def require_exact(kind, found, selected, default):
    expected = set(selected or default)
    if set(found) != expected:
        raise ValueError(
            f"{kind} do not match: missing {sorted(expected - set(found))}, "
            f"unexpected {sorted(set(found) - expected)}"
        )


def verify_legacy(report, paths, repeat):
    """Check inputs against a historical score report; return the inputs it never recorded."""
    recorded = json.loads(report.read_text(encoding="utf-8"))["input_sha256"]
    expected = {Path(name).name: value for name, value in recorded.items()}
    if len(expected) != len(recorded):
        raise ValueError("ambiguous file names in the legacy report")
    unverified = []
    for path in [*paths, *([repeat] if repeat else [])]:
        name = path.name.removesuffix(".gz")
        if name not in expected and path == repeat:
            # Historical reports did not record the repetition file.
            unverified.append(str(path))
        elif expected.get(name) != digest(path):
            raise ValueError(f"{path}: content does not match the legacy report")
    return unverified


def check_answer(row, case, index, cases_hash, legacy):
    run = row["run"]
    if not legacy and (run.keys() != ANSWER_RUN_KEYS or run["schema"] != 1):
        raise ValueError("answers without a current manifest require --legacy")
    if legacy and "schema" in run:
        raise ValueError("--legacy only accepts historical answer manifests")
    if not legacy and (
        not isinstance(run["embedding_files"], dict)
        or (
            run["config"].get("retrieval", {}).get("embedding_provider") == "embeddinggemma"
            and not run["embedding_files"]
        )
    ):
        raise ValueError("answer manifest does not identify the embedding files")
    if run["cases_sha256"] != cases_hash:
        raise ValueError("answer predictions do not match cases")
    if run["condition"] != row["condition"]:
        raise ValueError("answer condition does not match its manifest")
    if row["corpus_id"] != (case.corpus_id or case.case_id):
        raise ValueError(f"{case.case_id}: answer corpus does not match the case")
    known = {mid for messages in index.values() for mid in messages}
    annotated = set() if case.category == "abstention" else set(case.relevant_turn_ids) & known
    gold = len(annotated)
    cited = list(dict.fromkeys(CITATION_PATTERN.findall(row["prediction"])))
    if not legacy:
        by_label = row["visible_by_label"]
        retrieved = set(row["retrieved_turn_ids"])
        if not retrieved <= known or any(not set(ids) <= retrieved for ids in by_label.values()):
            raise ValueError(
                f"{case.case_id}: visible or retrieved evidence is outside its sources"
            )
        visible = {mid for ids in by_label.values() for mid in ids}
        supported = {label for label in cited if annotated.intersection(by_label.get(label, []))}
        if (
            not set(cited) <= by_label.keys()
            or set(row["invalid"]) & by_label.keys()
            or row["visible_gold"] != len(visible & annotated)
            or row["retrieved_gold"] != len(retrieved & annotated)
            or set(row["supported"]) != supported
        ):
            raise ValueError(f"{case.case_id}: answer evidence differs from the stored context")
    if (
        cited != row["cited"]
        or set(cited) & set(row["invalid"])
        or any(len(set(row[key])) != len(row[key]) for key in ("invalid", "supported"))
    ):
        raise ValueError(f"{case.case_id}: answer citations contradict the output")
    if (
        row["gold"] != gold
        or not 0 <= row["visible_gold"] <= gold
        or not 0 <= row["retrieved_gold"] <= gold
        or not set(row["supported"]) <= set(row["cited"])
    ):
        raise ValueError(f"{case.case_id}: answer evidence contradicts the annotations")


def score(args):
    if not args.answers and not args.retrieval:
        raise ValueError("score requires --answers or --retrieval")
    if args.repeat_retrieval and not args.retrieval:
        raise ValueError("--repeat-retrieval requires --retrieval")
    inputs = [args.cases, *args.answers, *args.retrieval]
    unverified = verify_legacy(args.legacy, inputs, args.repeat_retrieval) if args.legacy else []
    cases = {case.case_id: case for case in load_memory_benchmark(args.cases)}
    indexes = {
        corpus: source_index(group) for corpus, group in group_cases(tuple(cases.values())).items()
    }
    cases_hash = digest(args.cases)
    per_condition = defaultdict(dict)
    manifests = {}
    summaries = {}
    for path in args.answers:
        for row in rows(path):
            case = cases.get(row["case_id"])
            condition = row["condition"]
            if case is None or case.case_id in per_condition[condition]:
                raise ValueError("unknown or duplicate answer prediction")
            check_answer(
                row, case, indexes[case.corpus_id or case.case_id], cases_hash, bool(args.legacy)
            )
            if manifests.setdefault(condition, row["run"]) != row["run"]:
                raise ValueError("mixed generation manifests within one condition")
            prediction = re.sub(r"\[D\d+\]", "", row["prediction"])
            f1 = locomo_score(case.source_category, prediction, case.answer or "")
            adversarial = case.source_category == "adversarial"
            per_condition[condition][case.case_id] = {
                # Historical metric: mixes token F1 with adversarial abstention.
                "f1": f1,
                "answerable_f1": None if case.category == "abstention" else f1,
                "adversarial_abstention": f1 if adversarial else None,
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
    if args.answers or args.conditions:
        require_exact("answer conditions", per_condition, args.conditions, CONDITIONS)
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
    retrieval, retrieval_run = load_retrieval(args.retrieval, cases, indexes, bool(args.legacy))
    if (
        retrieval_run is not None
        and fingerprints
        and fingerprints[0]["embedding_files"] != retrieval_run["embedding_files"]
    ):
        raise ValueError("answer and retrieval runs use different embedding files")
    if args.retrieval or args.modes:
        require_exact("retrieval modes", retrieval, args.modes, MODES)
    retrieval_summary = {}
    for mode, predictions in retrieval.items():
        metrics = defaultdict(list)
        for case_id, (values, _) in predictions.items():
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
        if "hybrid" not in retrieval:
            raise ValueError("hybrid repetition requires the hybrid retrieval mode")
        repeat, repeat_run = load_retrieval(
            [args.repeat_retrieval], cases, indexes, bool(args.legacy)
        )
        require_exact("repetition modes", repeat, ("hybrid",), ())
        if repeat_run != retrieval_run:
            raise ValueError("hybrid repetition used a different retrieval manifest")
        repeat_agreement = statistics.fmean(
            retrieval["hybrid"][key][1] == repeat["hybrid"][key][1] for key in cases
        )
        if repeat_agreement < 0.99:
            raise ValueError(f"hybrid ranking agreement below 99%: {repeat_agreement:.2%}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "answers": summaries,
                "generation_manifests": manifests,
                "retrieval_manifest": retrieval_run,
                "legacy_report": str(args.legacy) if args.legacy else None,
                "unverified_inputs": unverified,
                "retrieval": retrieval_summary,
                "hybrid_repeat_agreement": repeat_agreement,
                "hybrid_f1_difference_ci95": intervals,
                "input_sha256": {
                    str(path): digest(path)
                    for path in [
                        *inputs,
                        *([args.repeat_retrieval] if args.repeat_retrieval else []),
                    ]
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
    generation.add_argument("--condition", choices=CONDITIONS, required=True)
    generation.add_argument("--output", type=Path, required=True)
    generation.set_defaults(run=answer)
    scoring = sub.add_parser("score")
    scoring.add_argument("--cases", type=Path, required=True)
    scoring.add_argument("--answers", type=Path, nargs="+", default=[])
    scoring.add_argument("--retrieval", type=Path, nargs="+", default=[])
    scoring.add_argument("--repeat-retrieval", type=Path)
    scoring.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, help="score only this subset (default: all)"
    )
    scoring.add_argument(
        "--modes", nargs="+", choices=MODES, help="score only this subset (default: all)"
    )
    scoring.add_argument(
        "--legacy",
        type=Path,
        metavar="SCORED_JSON",
        help="accept artifacts without current manifests, verified against the uncompressed "
        "input_sha256 of this historical score report",
    )
    scoring.add_argument("--output", type=Path, required=True)
    scoring.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
