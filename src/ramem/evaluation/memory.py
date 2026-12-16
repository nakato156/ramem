from __future__ import annotations

import gzip
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TextIO, cast
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field

from ramem.conversation.models import RetrievedMemory
from ramem.conversation.service import ConversationService
from ramem.generation.model_manager import embedding_fingerprint


class BenchmarkTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    user: str
    assistant: str


class BenchmarkMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    role: Literal["user", "assistant"]
    content: str


class BenchmarkSession(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    source_id: str | None = None
    turns: tuple[BenchmarkTurn, ...] = ()
    messages: tuple[BenchmarkMessage, ...] = ()
    date: str = ""


class MemoryBenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    corpus_id: str | None = None
    category: Literal["extraction", "cross_session", "update", "temporal", "abstention"]
    sessions: tuple[BenchmarkSession, ...]
    query: str
    relevant_phrases: tuple[str, ...] = ()
    relevant_session_ids: tuple[str, ...] = ()
    relevant_turn_ids: tuple[str, ...] = ()
    source_category: str | None = None
    answer: str | None = None
    split: Literal["development", "holdout"] = "development"


class CategoryMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cases: int
    recall_at_k: float | None = Field(ge=0.0, le=1.0)


class MemoryBenchmarkResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: str
    cases: int
    k: int
    recall_at_k: float | None = Field(ge=0.0, le=1.0)
    categories: dict[str, CategoryMetrics]
    mean_latency_ms: float
    p95_latency_ms: float
    indexed_messages: int
    indexed_chunks: int
    metrics: dict[str, dict[str, float | int | None]] = Field(default_factory=dict)
    evidence_status: dict[str, int] = Field(default_factory=dict)


def open_jsonl(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return cast(TextIO, gzip.open(path, "rt", encoding="utf-8"))
    return path.open(encoding="utf-8")


def cases_digest(cases: tuple[MemoryBenchmarkCase, ...]) -> str:
    """Hash parsed cases, independently of file formatting or compression."""
    result = hashlib.sha256()
    for case in cases:
        result.update(case.model_dump_json().encode() + b"\n")
    return result.hexdigest()


def retrieval_manifest(
    service: ConversationService, cases: tuple[MemoryBenchmarkCase, ...], k: int
) -> dict[str, object]:
    """Identify a retrieval run. It must not vary between a run and its repetition."""
    code = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        code.update(path.read_bytes())
    return {
        "schema": 1,
        "cases_sha256": cases_digest(cases),
        "code_sha256": code.hexdigest(),
        "embedding_files": embedding_fingerprint(service.config.retrieval),
        # Storage and telemetry are temporary paths; generation does not affect retrieval.
        "config": service.config.model_dump(
            mode="json", exclude={"storage", "telemetry", "generation"}
        ),
        "k": k,
    }


def load_memory_benchmark(path: Path) -> tuple[MemoryBenchmarkCase, ...]:
    cases: list[MemoryBenchmarkCase] = []
    with open_jsonl(path) as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                cases.append(MemoryBenchmarkCase.model_validate_json(line))
            except Exception as error:
                raise ValueError(f"invalid benchmark row {line_number} in {path}") from error
    if not cases:
        raise ValueError(f"memory benchmark is empty: {path}")
    identifiers = [case.case_id for case in cases]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("memory benchmark case_id values must be unique")
    return tuple(cases)


def ingest_cases(
    service: ConversationService,
    cases: tuple[MemoryBenchmarkCase, ...],
    *,
    message_ids: dict[str, str] | None = None,
) -> dict[tuple[str, str], str]:
    source_sessions: dict[tuple[str, str], str] = {}
    for case in cases:
        corpus_id = case.corpus_id or case.case_id
        for source in case.sessions:
            key = (corpus_id, source.source_id or "")
            if source.source_id is not None and key in source_sessions:
                continue
            session = service.open_session(new=True, title=source.title)
            if source.source_id is not None:
                source_sessions[key] = str(session.session_id)
            if source.messages:
                source_messages = [item for item in source.messages if item.content.strip()]
                date = source_date(source.date)
                history = [
                    service.store.append_message(
                        session.session_id,
                        item.role,
                        item.content,
                        created_at=date,
                    )
                    for item in source_messages
                ]
                persisted = service.store.messages(session.session_id)
                if [(item.role, item.content) for item in persisted] != [
                    (item.role, item.content.strip()) for item in source_messages
                ]:
                    raise RuntimeError("persisted benchmark messages differ from source")
                if message_ids is not None:
                    for item, stored in zip(source_messages, history, strict=True):
                        if item.source_id in message_ids:
                            raise ValueError(f"duplicate source message {item.source_id}")
                        message_ids[item.source_id] = str(stored.message_id)
                for position, chunk in enumerate(service.chunker.build_history_chunks(history)):
                    stable_id = uuid5(
                        NAMESPACE_URL, f"ramem:{corpus_id}:{source.source_id}:{position}"
                    )
                    service.store.add_chunk(chunk.model_copy(update={"chunk_id": stable_id}))
            else:
                for turn in source.turns:
                    service.store.append_message(session.session_id, "user", turn.user)
                    service.store.append_message(session.session_id, "assistant", turn.assistant)
                    messages = service.store.messages(session.session_id, limit=3)
                    for chunk in service.chunker.build_exchange_chunks(messages):
                        service.store.add_chunk(chunk)
    _, failed = service.worker.drain(batch_size=512)
    chunks = service.store.all_chunks()
    if failed or service.index.count() != len(chunks):
        details = "; ".join(service.store.index_job_errors())
        raise RuntimeError(
            f"benchmark index is incomplete: {failed} failed jobs, "
            f"{service.index.count()} indexed of {len(chunks)} chunks. {details}"
        )
    indexed = {str(row["chunk_id"]) for row in service.index.rows()}
    if indexed != {str(chunk.chunk_id) for chunk in chunks}:
        raise RuntimeError("benchmark index disagrees with SQLite")
    if message_ids is not None:
        covered = {str(mid) for chunk in chunks for mid in chunk.message_ids}
        if set(message_ids.values()) - covered:
            raise RuntimeError("benchmark chunks dropped source messages")
    return source_sessions


def source_date(value: str) -> datetime:
    for fmt in ("%I:%M %p on %d %B, %Y", "%Y/%m/%d (%a) %H:%M", "%d %b %Y"):
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return datetime(1970, 1, 1, tzinfo=UTC)


Mode = Literal["bm25", "dense", "hybrid"]


def retrieve(
    service: ConversationService,
    query: str,
    mode: Mode,
    k: int,
) -> tuple[RetrievedMemory, ...]:
    if mode == "hybrid":
        original = service.retriever.config
        service.retriever.config = original.model_copy(update={"mode": "hybrid", "final_k": k})
        try:
            return service.search(query)
        finally:
            service.retriever.config = original
    rows = (
        service.store.lexical_search(query, limit=k)
        if mode == "bm25"
        else service.index.dense_search(query, limit=k)
    )
    return tuple(RetrievedMemory(chunk=service.retriever._chunk(row)) for row in rows)


def group_cases(
    cases: tuple[MemoryBenchmarkCase, ...],
) -> dict[str, list[MemoryBenchmarkCase]]:
    groups: dict[str, list[MemoryBenchmarkCase]] = defaultdict(list)
    for case in cases:
        groups[case.corpus_id or case.case_id].append(case)
    return groups


def score_ranking(
    case: MemoryBenchmarkCase,
    memories: tuple[RetrievedMemory, ...],
    sessions: dict[str, str],
    messages: dict[str, str],
    cutoffs: set[int],
) -> dict[str, float]:
    if case.category == "abstention":
        return {}
    expected_sessions = {sessions[sid] for sid in case.relevant_session_ids}
    annotated = set(case.relevant_turn_ids)
    expected_messages = {messages[mid] for mid in annotated if mid in messages}
    partial = bool(annotated - messages.keys())
    turn_metric = "partial_turn" if partial else "turn"
    scores = {}
    for cutoff in cutoffs:
        retrieved = memories[:cutoff]
        if expected_sessions:
            found = {str(item.chunk.session_id) for item in retrieved}
            session_metric = "partial_session" if partial else "session"
            scores[f"{session_metric}_recall@{cutoff}"] = len(found & expected_sessions) / len(
                expected_sessions
            )
        if expected_messages:
            found = {str(mid) for item in retrieved for mid in item.chunk.message_ids}
            scores[f"{turn_metric}_recall@{cutoff}"] = len(found & expected_messages) / len(
                expected_messages
            )
        if case.relevant_phrases:
            body = "\n".join(item.chunk.text.casefold() for item in retrieved)
            scores[f"phrase_recall@{cutoff}"] = sum(
                phrase.casefold() in body for phrase in case.relevant_phrases
            ) / len(case.relevant_phrases)
    if expected_messages:
        scores[f"{turn_metric}_mrr@10"] = next(
            (
                1 / rank
                for rank, item in enumerate(memories[:10], start=1)
                if any(str(mid) in expected_messages for mid in item.chunk.message_ids)
            ),
            0.0,
        )
    return scores


class RetrievalCheckpoint(BaseModel):
    fingerprint: str
    completed: list[str]
    latencies: dict[Mode, list[float]]
    aggregates: dict[Mode, dict[str, list[float]]]
    categories: dict[Mode, dict[str, list[float]]]
    total_messages: int
    total_chunks: int
    evidence_status: dict[str, int]
    predictions: list[dict[str, object]]


def evaluate_memory_modes(
    service: ConversationService,
    cases: tuple[MemoryBenchmarkCase, ...],
    *,
    modes: tuple[Mode, ...],
    k: int = 10,
    predictions: list[dict[str, object]] | None = None,
    checkpoint: tuple[Path, str] | None = None,
) -> dict[Mode, MemoryBenchmarkResult]:
    if k <= 0 or not cases:
        raise ValueError("benchmark requires cases and a positive k")
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("benchmark modes must be non-empty and unique")
    manifest = retrieval_manifest(service, cases, k) if predictions is not None else None
    stats = service.store.stats()
    if stats.sessions or stats.messages or stats.chunks or service.index.count():
        raise ValueError("benchmark requires a dedicated empty store")
    latencies: dict[Mode, list[float]] = defaultdict(list)
    aggregates: dict[Mode, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    categories: dict[Mode, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    total_messages = total_chunks = 0
    evidence_status: Counter[str] = Counter()
    groups = group_cases(cases)
    completed: list[str] = []
    if checkpoint and checkpoint[0].exists():
        saved = RetrievalCheckpoint.model_validate_json(checkpoint[0].read_bytes())
        if (
            saved.fingerprint != checkpoint[1]
            or saved.completed != list(groups)[: len(saved.completed)]
        ):
            raise ValueError("retrieval checkpoint does not match this run")
        completed = saved.completed
        latencies.update(saved.latencies)
        for mode, values in saved.aggregates.items():
            aggregates[mode].update(values)
        for mode, values in saved.categories.items():
            categories[mode].update(values)
        total_messages, total_chunks = saved.total_messages, saved.total_chunks
        evidence_status.update(saved.evidence_status)
        if predictions is not None:
            predictions.extend(saved.predictions)
    completed_set = set(completed)
    for corpus, group in groups.items():
        if corpus in completed_set:
            continue
        try:
            message_map: dict[str, str] = {}
            session_map = {
                sid: stored
                for (_, sid), stored in ingest_cases(
                    service, tuple(group), message_ids=message_map
                ).items()
            }
            stats = service.store.stats()
            total_messages += stats.messages
            total_chunks += stats.chunks
            session_sources = {stored: sid for sid, stored in session_map.items()}
            message_sources = {stored: mid for mid, stored in message_map.items()}
            for case in group:
                unresolved = set(case.relevant_turn_ids) - message_map.keys()
                if case.category == "abstention":
                    status = "abstention"
                elif case.relevant_turn_ids and unresolved:
                    status = (
                        "no_usable_evidence"
                        if len(unresolved) == len(case.relevant_turn_ids)
                        else "partial_evidence"
                    )
                elif case.relevant_session_ids or case.relevant_turn_ids or case.relevant_phrases:
                    status = "annotated"
                else:
                    status = "no_usable_evidence"
                evidence_status[status] += 1
                for mode in modes:
                    started = time.perf_counter()
                    ranking = retrieve(service, case.query, mode, max(k, 10))
                    elapsed = (time.perf_counter() - started) * 1000
                    latencies[mode].append(elapsed)
                    scores = score_ranking(case, ranking, session_map, message_map, {1, 5, 10, k})
                    unmarked_sessions = (
                        [
                            sid
                            for sid in case.relevant_session_ids
                            if not any(mid.startswith(f"{sid}#") for mid in case.relevant_turn_ids)
                        ]
                        if case.source_category and not case.case_id.startswith("locomo-")
                        else []
                    )
                    if unmarked_sessions:
                        for key, score in scores.items():
                            aggregates[mode][f"partial_turn_annotation/{key}"].append(score)
                    for key, score in scores.items():
                        aggregates[mode][key].append(score)
                        aggregates[mode][f"{case.category}/{key}"].append(score)
                        if case.source_category:
                            aggregates[mode][f"source/{case.source_category}/{key}"].append(score)
                    primary = scores.get(f"session_recall@{k}", scores.get(f"phrase_recall@{k}"))
                    if primary is not None:
                        categories[mode][case.category].append(primary)
                    if predictions is not None:
                        predictions.append(
                            {
                                "run": manifest,
                                "case_id": case.case_id,
                                "corpus_id": corpus,
                                "mode": mode,
                                "category": case.category,
                                "source_category": case.source_category,
                                "scores": scores,
                                "latency_ms": elapsed,
                                "unresolved_turn_ids": sorted(unresolved),
                                "gold_sessions_without_marked_turns": unmarked_sessions,
                                "ranking": [
                                    {
                                        "session": session_sources.get(str(item.chunk.session_id)),
                                        "messages": [
                                            message_sources.get(str(mid))
                                            for mid in item.chunk.message_ids
                                        ],
                                        "start": item.chunk.start_offset,
                                        "end": item.chunk.end_offset,
                                        # Phrase recall cannot be re-derived without text.
                                        **(
                                            {"text": item.chunk.text}
                                            if case.relevant_phrases
                                            else {}
                                        ),
                                    }
                                    for item in ranking
                                ],
                            }
                        )
        finally:
            service.delete_all()
        if checkpoint:
            completed.append(corpus)
            path, fingerprint = checkpoint
            saved = RetrievalCheckpoint(
                fingerprint=fingerprint,
                completed=completed,
                latencies=dict(latencies),
                aggregates=dict(aggregates),
                categories=dict(categories),
                total_messages=total_messages,
                total_chunks=total_chunks,
                evidence_status=dict(evidence_status),
                predictions=predictions or [],
            )
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(saved.model_dump_json(), encoding="utf-8")
            temporary.replace(path)
    return {
        mode: MemoryBenchmarkResult(
            dataset="LoCoMo"
            if cases[0].case_id.startswith("locomo-")
            else ("LongMemEval" if cases[0].source_category else "RaMem-Memory-ES"),
            cases=len(cases),
            k=k,
            recall_at_k=average(
                [value for values in categories[mode].values() for value in values]
            ),
            categories={
                category: CategoryMetrics(
                    cases=sum(case.category == category for case in cases),
                    recall_at_k=average(categories[mode][category]),
                )
                for category in sorted({case.category for case in cases})
            },
            mean_latency_ms=statistics.fmean(latencies[mode]),
            p95_latency_ms=sorted(latencies[mode])[math.ceil(0.95 * len(latencies[mode])) - 1],
            evidence_status=dict(evidence_status),
            indexed_messages=total_messages,
            indexed_chunks=total_chunks,
            metrics={
                key: {"n": len(values), "mean": average(values)}
                for key, values in aggregates[mode].items()
            },
        )
        for mode in modes
    }


def average(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def evaluate_memory_retrieval(
    service: ConversationService,
    cases: tuple[MemoryBenchmarkCase, ...],
    *,
    k: int = 10,
    mode: Mode = "hybrid",
    predictions: list[dict[str, object]] | None = None,
) -> MemoryBenchmarkResult:
    return evaluate_memory_modes(
        service,
        cases,
        modes=(mode,),
        k=k,
        predictions=predictions,
    )[mode]


def write_benchmark_result(result: MemoryBenchmarkResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
