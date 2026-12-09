from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Literal

from ramem.evaluation.memory import (
    BenchmarkSession,
    BenchmarkTurn,
    MemoryBenchmarkCase,
)

Category = Literal["extraction", "cross_session", "update", "temporal", "abstention"]

LONGMEM_CATEGORY: dict[str, Category] = {
    "single-session-user": "extraction",
    "single-session-assistant": "extraction",
    "single-session-preference": "extraction",
    "multi-session": "cross_session",
    "knowledge-update": "update",
    "temporal-reasoning": "temporal",
}


def _paired_turns(messages: list[dict[str, Any]]) -> tuple[BenchmarkTurn, ...]:
    turns: list[BenchmarkTurn] = []
    pending_user: str | None = None
    for message in messages:
        role = str(message.get("role", "")).casefold()
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        if role == "user":
            pending_user = content
        elif role == "assistant" and pending_user is not None:
            turns.append(BenchmarkTurn(user=pending_user, assistant=content))
            pending_user = None
    return tuple(turns)


def convert_longmemeval(path: Path) -> tuple[MemoryBenchmarkCase, ...]:
    """Convert the official dataset without reimplementing its answer evaluator."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("LongMemEval input must be a JSON list")
    cases: list[MemoryBenchmarkCase] = []
    for row in payload:
        question_id = str(row["question_id"])
        abstention = question_id.endswith("_abs")
        session_ids = [str(value) for value in row["haystack_session_ids"]]
        dates = [str(value) for value in row["haystack_dates"]]
        histories = row["haystack_sessions"]
        if not (len(session_ids) == len(dates) == len(histories)):
            raise ValueError(f"unaligned LongMemEval sessions in {question_id}")
        sessions_list: list[BenchmarkSession] = []
        for source_id, date, messages in zip(
            session_ids,
            dates,
            histories,
            strict=True,
        ):
            turns = _paired_turns(messages)
            if turns:
                sessions_list.append(
                    BenchmarkSession(
                        title=f"{source_id} · {date}",
                        source_id=source_id,
                        turns=turns,
                    )
                )
        category: Category = (
            "abstention"
            if abstention
            else LONGMEM_CATEGORY.get(str(row["question_type"]), "cross_session")
        )
        cases.append(
            MemoryBenchmarkCase(
                case_id=question_id,
                category=category,
                sessions=tuple(sessions_list),
                query=str(row["question"]),
                relevant_session_ids=()
                if abstention
                else tuple(str(value) for value in row["answer_session_ids"]),
            )
        )
    return tuple(cases)


def convert_locomo(path: Path) -> tuple[MemoryBenchmarkCase, ...]:
    """Convert LoCoMo QA evidence IDs to session-level retrieval cases."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("LoCoMo input must be a JSON list")
    cases: list[MemoryBenchmarkCase] = []
    for sample in payload:
        sample_id = str(sample["sample_id"])
        conversation = sample["conversation"]
        speaker_a = str(conversation["speaker_a"])
        session_keys = sorted(
            (
                key
                for key, value in conversation.items()
                if key.startswith("session_")
                and not key.endswith("_date_time")
                and isinstance(value, list)
            ),
            key=lambda value: int(value.removeprefix("session_")),
        )
        dialog_to_session: dict[str, str] = {}
        sessions: list[BenchmarkSession] = []
        for key in session_keys:
            messages: list[dict[str, Any]] = []
            for turn in conversation[key]:
                dialog_to_session[str(turn["dia_id"])] = key
                messages.append(
                    {
                        "role": "user" if str(turn["speaker"]) == speaker_a else "assistant",
                        "content": str(turn["text"]),
                    }
                )
            paired = _paired_turns(messages)
            if paired:
                date = str(conversation.get(f"{key}_date_time", ""))
                sessions.append(
                    BenchmarkSession(
                        title=f"{key} · {date}",
                        source_id=key,
                        turns=paired,
                    )
                )
        for index, qa in enumerate(sample["qa"]):
            evidence = tuple(
                dict.fromkeys(
                    dialog_to_session[str(dialog_id)]
                    for dialog_id in qa.get("evidence", [])
                    if str(dialog_id) in dialog_to_session
                )
            )
            raw_category = int(qa.get("category", 1))
            category_by_number: dict[int, Category] = {
                1: "extraction",
                2: "cross_session",
                3: "temporal",
                4: "abstention",
            }
            category = category_by_number.get(raw_category, "cross_session")
            cases.append(
                MemoryBenchmarkCase(
                    case_id=f"locomo-{sample_id}-{index:04d}",
                    corpus_id=f"locomo-{sample_id}",
                    category=category,
                    sessions=tuple(sessions) if index == 0 else (),
                    query=str(qa["question"]),
                    relevant_session_ids=evidence,
                )
            )
    return tuple(cases)


SESSION_GAP_HOURS = 3
DELAY_UNIT_HOURS = {"days": 24.0, "hours": 1.0, "minutes": 1 / 60}
DELAY_PATTERN = re.compile(r'(days|hours|minutes)="(\d+)"')


def soc_sessions(row: dict[str, Any], *, language: str = "es") -> list[list[dict[str, str]]]:
    """Split one SOC-2508 chat into sessions at delays of SESSION_GAP_HOURS or more.

    persona1 plays the RAMEM user and persona2 the assistant, as in the LoCoMo adapter.
    Messages without text in ``language`` (images, gifs) are skipped.
    """
    user_id = str(row["experience"]["persona1"]["id"])
    sessions: list[list[dict[str, str]]] = [[]]
    for part in row["chat_parts"]:
        role = "user" if str(part["sender"]) == user_id else "assistant"
        for message in part["messages"]:
            tag = str(message.get("tag") or "")
            if tag.startswith("<delay"):
                delays = DELAY_PATTERN.findall(tag)
                hours = sum(int(value) * DELAY_UNIT_HOURS[unit] for unit, value in delays)
                if hours >= SESSION_GAP_HOURS and sessions[-1]:
                    sessions.append([])
                continue
            text = str(message.get(language) or "").strip()
            if not text:
                continue
            current = sessions[-1]
            if current and current[-1]["role"] == role:
                current[-1]["content"] += "\n" + text
            else:
                current.append({"role": role, "content": text})
    return [session for session in sessions if session]


ORPHAN_SIDE = "…"


def _soc_turns(messages: list[dict[str, str]]) -> tuple[BenchmarkTurn, ...]:
    """Pair messages like _paired_turns, but keep unanswered or unprompted ones.

    SOC sessions often open with the other persona or end on the user; dropping those
    messages would drop facts the questions ask about.
    """
    turns: list[BenchmarkTurn] = []
    pending: str | None = None
    for message in messages:
        if message["role"] == "user":
            if pending is not None:
                turns.append(BenchmarkTurn(user=pending, assistant=ORPHAN_SIDE))
            pending = message["content"]
        else:
            turns.append(BenchmarkTurn(user=pending or ORPHAN_SIDE, assistant=message["content"]))
            pending = None
    if pending is not None:
        turns.append(BenchmarkTurn(user=pending, assistant=ORPHAN_SIDE))
    return tuple(turns)


def convert_soc(
    rows: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    *,
    distractors: int = 30,
) -> tuple[MemoryBenchmarkCase, ...]:
    """Build one shared corpus of SOC-2508 chats and one retrieval case per question.

    The corpus holds every chat a question refers to plus the first ``distractors`` chats
    (by chat_id) with at least two sessions. Questions are written by hand: SOC ships none.
    """
    by_id = {str(row["chat_id"]): row for row in rows}
    wanted = list(dict.fromkeys(str(question["chat_id"]) for question in questions))
    missing = [chat_id for chat_id in wanted if chat_id not in by_id]
    if missing:
        raise ValueError(f"questions refer to unknown chats: {missing}")
    extra = [
        chat_id
        for chat_id in sorted(by_id)
        if chat_id not in wanted and len(soc_sessions(by_id[chat_id])) >= 2
    ][:distractors]
    sessions: list[BenchmarkSession] = []
    for chat_id in wanted + extra:
        for index, messages in enumerate(soc_sessions(by_id[chat_id]), start=1):
            turns = _soc_turns(messages)
            if turns:
                source_id = f"{chat_id}/s{index}"
                sessions.append(BenchmarkSession(title=source_id, source_id=source_id, turns=turns))
    known = {session.source_id for session in sessions}
    cases: list[MemoryBenchmarkCase] = []
    for position, question in enumerate(questions):
        relevant = tuple(
            f"{question['chat_id']}/{session}" for session in question.get("relevant_sessions", [])
        )
        unknown = [source_id for source_id in relevant if source_id not in known]
        if unknown:
            raise ValueError(f"{question['case_id']}: unknown or empty sessions {unknown}")
        cases.append(
            MemoryBenchmarkCase(
                case_id=str(question["case_id"]),
                corpus_id="soc-demo",
                category=question["category"],
                sessions=tuple(sessions) if position == 0 else (),
                query=str(question["query"]),
                relevant_session_ids=relevant,
            )
        )
    return tuple(cases)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_cases(cases: tuple[MemoryBenchmarkCase, ...], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(case.model_dump_json() + "\n" for case in cases),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adapt official memory datasets to RAMEM retrieval cases"
    )
    parser.add_argument("format", choices=("longmemeval", "locomo", "soc"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--questions", type=Path, help="soc only: hand-written questions JSONL")
    parser.add_argument("--distractors", type=int, default=30, help="soc only")
    args = parser.parse_args()
    if args.format == "soc":
        if args.questions is None:
            parser.error("soc requires --questions")
        import pyarrow.parquet as pq

        rows = pq.read_table(args.input).to_pylist()
        cases = convert_soc(rows, read_jsonl(args.questions), distractors=args.distractors)
    else:
        converter = convert_longmemeval if args.format == "longmemeval" else convert_locomo
        cases = converter(args.input)
    write_cases(cases, args.output)
    print(json.dumps({"cases": len(cases), "output": str(args.output)}))


if __name__ == "__main__":
    main()
