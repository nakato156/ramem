"""RAMEM demo on public, synthetic SOC-2508 chats. Steps and context: docs/demo.md.

overlap  fails unless the demo text shares no exact message and no 13-gram with SQuAD-es train,
         the only data the generator was fine-tuned on.
run      ingests the demo corpus into RAMEM_DATA_DIR (must be empty), checks for each question
         whether an expected session is in the top-k memories and, with --gguf, whether the
         answer cites one of them. Each question's own chat session is deleted afterwards.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import pyarrow.parquet as pq

from ramem.config import load_config, resolve_data_paths
from ramem.conversation.service import ConversationService
from ramem.evaluation.benchmark_adapters import read_jsonl
from ramem.evaluation.memory import ingest_cases, load_memory_benchmark
from ramem.evaluation.prepare import _normalized_hash

NGRAM = 13


def ngrams(text: str, n: int = NGRAM) -> set[str]:
    words = re.findall(r"\w+", text.casefold())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def overlap(cases_path: Path, squad_parquet: Path) -> int:
    cases = load_memory_benchmark(cases_path)
    demo = [case.query for case in cases] + [
        text
        for case in cases
        for session in case.sessions
        for turn in session.turns
        for text in (turn.user, turn.assistant)
    ]
    demo.extend(case.answer for case in cases if case.answer)
    demo.extend(
        message.content
        for case in cases
        for session in case.sessions
        for message in session.messages
    )
    demo_hashes = {_normalized_hash(text) for text in demo}
    demo_grams = set().union(*(ngrams(text) for text in demo))
    rows = pq.read_table(squad_parquet, columns=["context", "question"]).to_pylist()
    train = {str(row["context"]) for row in rows} | {str(row["question"]) for row in rows}
    exact = sum(_normalized_hash(text) in demo_hashes for text in train)
    shared: set[str] = set()
    for text in train:
        shared |= demo_grams & ngrams(text)
    print(
        json.dumps(
            {
                "demo_texts": len(demo),
                "train_texts": len(train),
                "exact_matches": exact,
                "shared_13grams": len(shared),
                "examples": sorted(shared)[:5],
            },
            ensure_ascii=False,
        )
    )
    return 1 if exact or shared else 0


def run(cases_path: Path, questions_path: Path, gguf: Path | None, output: Path) -> int:
    config = load_config()
    if gguf is not None:
        generation = config.generation.model_copy(update={"gguf_path": gguf})
        config = config.model_copy(update={"generation": generation})
    sqlite_path, _, _ = resolve_data_paths(config)
    if sqlite_path.exists():
        sys.exit(f"{sqlite_path.parent} ya tiene datos; usa un RAMEM_DATA_DIR vacío")
    service = ConversationService(config)
    cases = load_memory_benchmark(cases_path)
    questions = {str(row["case_id"]): row for row in read_jsonl(questions_path)}
    sessions = ingest_cases(service, cases)
    results = []
    for case in cases:
        expected = {sessions[("soc-demo", source)] for source in case.relevant_session_ids}
        memories = service.search(case.query)
        retrieved = {str(memory.chunk.session_id) for memory in memories}
        row: dict[str, object] = {
            "case_id": case.case_id,
            "category": case.category,
            "query": case.query,
            "expected_answer": questions[case.case_id].get("expected_answer"),
            "retrieval_hit": bool(expected & retrieved) if expected else None,
        }
        if gguf is not None:
            session = service.open_session(new=True, title=f"demo:{case.case_id}")
            answer = service.ask(session.session_id, case.query)
            cited = {
                str(memory.chunk.session_id)
                for memory in answer.context.memories
                if memory.evidence_id in answer.cited_evidence_ids
            }
            clean = not answer.invalid_citation_ids
            row["answer"] = answer.answer
            row["citation_ok"] = (
                clean and bool(cited & expected) if expected else clean and not cited
            )
            service.delete_session(session.session_id)
        results.append(row)
        mark = {True: "✔", False: "✘", None: "—"}[row["retrieval_hit"]]  # type: ignore[index]
        print(f"{mark} {case.case_id} [{case.category}] {case.query}")
        if "answer" in row:
            print(f"    {row['answer']}")
    answerable = [row["retrieval_hit"] for row in results if row["retrieval_hit"] is not None]
    summary: dict[str, object] = {
        "k": config.retrieval.final_k,
        "questions": len(results),
        "retrieval_hit_at_k": statistics.fmean(bool(hit) for hit in answerable),
    }
    if gguf is not None:
        summary["citation_ok"] = statistics.fmean(bool(row["citation_ok"]) for row in results)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("overlap")
    check.add_argument("cases", type=Path)
    check.add_argument("squad_parquet", type=Path)
    demo = commands.add_parser("run")
    demo.add_argument("cases", type=Path)
    demo.add_argument("questions", type=Path)
    demo.add_argument("--gguf", type=Path)
    demo.add_argument("--output", type=Path, default=Path("reports/metrics/demo-soc-es.json"))
    args = parser.parse_args()
    if args.command == "overlap":
        sys.exit(overlap(args.cases, args.squad_parquet))
    sys.exit(run(args.cases, args.questions, args.gguf, args.output))


if __name__ == "__main__":
    assert ngrams("a b c d e f g h i j k l m n", 13) == {
        "a b c d e f g h i j k l m",
        "b c d e f g h i j k l m n",
    }
    main()
