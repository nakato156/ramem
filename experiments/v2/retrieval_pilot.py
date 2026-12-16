"""Segundo piloto. Ejecuta el constructor de contexto de producción sobre historias aisladas."""

import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5
from zoneinfo import ZoneInfo

from plans import Plan
from pydantic import Field

from ramem.config import AppConfig
from ramem.conversation.models import RetrievedMemory
from ramem.conversation.service import ConversationService
from ramem.memory.lance import LanceMemoryIndex
from ramem.memory.retriever import ConversationalRetriever

METHODS = ("V1", "V2 reglas", "V2 referencia")
BLOCKS = 5
TOKENS = 2048


class ReferencePlan(Plan):
    session: int | None = Field(default=None, ge=0)


def rules(case):
    query = case["query"].casefold()
    positions = re.findall(r"\b(primer mensaje|último mensaje|al inicio)\b", query)
    relative = re.findall(r"\b(hoy|ayer|anteayer)\b", query)
    explicit = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", query)
    sessions = re.findall(r"\bsesión (\d+)\b", query)
    scopes = re.findall(r"\b(esta sesión|sesión anterior|primera sesión)\b", query)
    authors = re.findall(r"\b(del usuario|del asistente)\b", query)
    if (
        len(positions) > 1
        or len(relative) + len(explicit) > 1
        or len(sessions) + len(scopes) > 1
        or len(authors) > 1
        or re.search(r"\b(o|quizá|tal vez|alguna sesión)\b", query)
    ):
        return None
    scope = {
        "esta sesión": "current",
        "sesión anterior": "previous",
        "primera sesión": "first",
    }.get(next(iter(scopes), ""), "all")
    if positions == ["al inicio"] and not sessions and not scopes:
        if not re.search(r"\bal inicio de la conversación\b", query):
            return None
        scope = "current"
    session = int(sessions[0]) - 1 if sessions else None
    if session is not None and session < 0:
        return None
    day = None
    if relative:
        offset = {"hoy": 0, "ayer": 1, "anteayer": 2}[relative[0]]
        zone = ZoneInfo(case["zone"])
        day = instant(case["at"]).astimezone(zone).date() - timedelta(days=offset)
    if explicit:
        try:
            day = date.fromisoformat(explicit[0])
        except ValueError:
            return None
    if not positions and day is None and scope == "all" and session is None:
        return None
    role = {"del usuario": "user", "del asistente": "assistant"}.get(
        next(iter(authors), ""), "both"
    )
    # Las preguntas que piden mensajes de una fecha se ordenan cronológicamente.
    listing = re.search(r"\b(qué mensajes|lista los mensajes|enumer[a-z]* los mensajes)\b", query)
    return ReferencePlan(
        scope=scope,
        session=session,
        role=role,
        start_date=day,
        end_date=day,
        order="asc" if positions and positions[0] != "último mensaje" else "desc",
        limit=1 if positions else BLOCKS,
        semantic_query="tema" if not positions and not listing else None,
    )


def instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Cada instante requiere una zona o desplazamiento")
    return stamp.astimezone(UTC)


def before_query(case):
    cutoff = instant(case["at"])
    return [
        item
        for item in case["history"]
        if instant(item["at"]) < cutoff and item["id"] != case.get("current_message")
    ]


def history_db(history):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE history(id INTEGER PRIMARY KEY, session INTEGER, role TEXT, at TEXT)")
    db.executemany(
        "INSERT INTO history VALUES (?, ?, ?, ?)",
        [(m["id"], m["session"], m["role"], instant(m["at"]).isoformat()) for m in history],
    )
    db.execute("PRAGMA query_only=ON")
    return db


def select(db, case, plan):
    if plan.action != "search":
        return []
    conditions = ["at < ?"]
    args = [instant(case["at"]).isoformat()]

    def match(clause, value):
        conditions.append(clause)
        args.append(value)

    active = case["session"]
    session = plan.session
    if session is None and plan.scope != "all":
        session = {"current": active, "first": 0, "previous": active - 1}[plan.scope]
    if session is not None:
        match("session = ?", session)
    if plan.role != "both":
        match("role = ?", plan.role)
    zone = ZoneInfo(case["zone"])
    for clause, day in (
        ("at >= ?", plan.start_date),
        ("at < ?", plan.end_date + timedelta(days=1) if plan.end_date else None),
    ):
        if day is not None:
            match(clause, datetime.combine(day, time.min, zone).astimezone(UTC).isoformat())
    order = "ASC" if plan.order == "asc" else "DESC"
    sql = f"SELECT id FROM history WHERE {' AND '.join(conditions)} ORDER BY at {order}, id {order}"
    if not plan.semantic_query:
        sql += " LIMIT ?"
        args.append(min(plan.limit, BLOCKS))
    return [row[0] for row in db.execute(sql, args)]


class CandidateIndex(LanceMemoryIndex):
    """Reutiliza la búsqueda híbrida de producción con prefiltrado de LanceDB."""

    candidate_ids = ()

    @property
    def table(self):
        table = super().table
        if not self.candidate_ids:
            return table
        predicate = "chunk_id IN (" + ", ".join(f"'{key}'" for key in self.candidate_ids) + ")"

        class FilteredTable:
            def search(self, **kwargs):
                return table.search(**kwargs).where(predicate, prefilter=True)

            def __getattr__(self, name):
                return getattr(table, name)

        return FilteredTable()


def evaluate_case(case, embedder, functiongemma=None):
    history = before_query(case)
    with TemporaryDirectory() as folder, closing(history_db(history)) as db:
        return compare(case, history, db, Path(folder), embedder, functiongemma)


def prepare_case(case, history, root, embedder):
    config = AppConfig(
        context={"token_budget": TOKENS},
        retrieval={"final_k": BLOCKS},
        storage={"index_path": root / "messages.db", "lance_path": root / "history"},
        telemetry={"traces_dir": root / "logs"},
    )
    service = ConversationService(config, embedder=embedder)
    store, chunker = service.store, service.chunker
    sessions = {
        key: store.create_session(f"Sesión {key + 1}").session_id
        for key in sorted({case["session"], *(m["session"] for m in history)})
    }
    messages, source, single = {}, {}, {}
    by_session = defaultdict(list)
    for row in sorted(history, key=lambda m: (instant(m["at"]), m["id"])):
        message = store.append_message(
            sessions[row["session"]], row["role"], row["content"], created_at=instant(row["at"])
        )
        source[message.message_id] = row["id"]
        messages[message.message_id] = message
        by_session[row["session"]].append(message)
        single[row["id"]] = chunker._chunk(
            [message], message.content, start=0, end=len(message.content)
        )

    chunks = [c for items in by_session.values() for c in chunker.build_history_chunks(items)]
    chunks = [
        chunk.model_copy(update={"chunk_id": uuid5(NAMESPACE_URL, f"{case['family']}/chunk/{i}")})
        for i, chunk in enumerate(chunks)
    ]
    single = {
        key: chunk.model_copy(
            update={"chunk_id": uuid5(NAMESPACE_URL, f"{case['family']}/message/{key}")}
        )
        for key, chunk in single.items()
    }
    originals = {chunk.chunk_id: chunk for chunk in [*chunks, *single.values()]}
    for chunk in chunks:
        store.add_chunk(chunk)
    service.index.upsert(chunks)
    active = sessions[case["session"]]
    query = case["query"]
    current = store.append_message(active, "user", query, created_at=instant(case["at"]))
    return service, active, current, messages, source, originals, single


def compare(case, history, db, root, embedder, functiongemma):
    service, active, current, messages, source, originals, single = prepare_case(
        case, history, root, embedder
    )
    store, builder = service.store, service.context_builder
    query = case["query"]
    start = perf_counter()
    original = builder.build(active, query)
    original_ms = (perf_counter() - start) * 1000
    recent = {
        source[msg.message_id]
        for msg in original.recent_messages
        if msg.message_id != current.message_id and msg.content == messages[msg.message_id].content
    }
    results = [
        score(case, METHODS[0], original, messages, source, recent, original_ms, "v1", originals)
    ]

    def score_plan(method, planner):
        ranked_ids, elapsed, plan, error = planner(case, history, embedder)
        start = perf_counter()
        ranked = tuple(RetrievedMemory(chunk=single[key]) for key in ranked_ids)
        context = builder.build_from_memories(query, ranked).model_copy(
            update={
                "recent_messages": original.recent_messages,
                "recent_tokens": original.recent_tokens,
            }
        )
        latency = elapsed + (perf_counter() - start) * 1000
        result = score(
            case,
            method,
            context,
            messages,
            source,
            recent,
            latency,
            plan.action if plan is not None else "invalid",
            originals,
            ranked_ids,
        )
        result.update(plan=plan.model_dump(mode="json") if plan else None, error=error)
        return result

    if functiongemma is not None:
        planners = (
            functiongemma
            if isinstance(functiongemma, dict)
            else {"V2 FunctionGemma": functiongemma}
        )
        results.extend(score_plan(name, planner) for name, planner in planners.items())
        return results

    index = CandidateIndex(root / "individual", embedder)
    index.upsert(list(single.values()))
    ranker = ConversationalRetriever(index, embedder, service.config.retrieval, store)

    for method, planner in (
        (METHODS[1], lambda: rules(case)),
        (METHODS[2], lambda: ReferencePlan.model_validate(case["plan"]) if case["plan"] else None),
    ):
        start = perf_counter()
        plan = planner()
        if plan is None:
            context = original
            route = "v1"
            candidate_ids = None
        else:
            active_messages = store.messages(active)
            window = builder._recent_window(active_messages)
            recent_ids = {
                source[msg.message_id]
                for msg in window
                if msg.message_id != current.message_id
                and msg.content == messages[msg.message_id].content
            }
            candidate_ids = select(db, case, plan)
            eligible = [key for key in candidate_ids if key not in recent_ids]
            if plan.semantic_query and eligible:
                index.candidate_ids = tuple(single[key].chunk_id for key in eligible)
                previous_user = [
                    item.content for item in active_messages[:-1] if item.role == "user"
                ][-2:]
                ranked = ranker.retrieve("\n".join([*previous_user, query]))[: plan.limit]
            else:
                ranked = tuple(RetrievedMemory(chunk=single[key]) for key in eligible)
            context = builder.build_from_memories(query, ranked).model_copy(
                update={
                    "recent_messages": window,
                    "recent_tokens": sum(builder._tokens(item.content) for item in window),
                }
            )
            route = plan.action
        latency = (perf_counter() - start) * 1000 + (original_ms if plan is None else 0)
        results.append(
            score(
                case,
                method,
                context,
                messages,
                source,
                recent,
                latency,
                route,
                originals,
                candidate_ids,
            )
        )
    return results


def score(case, method, context, messages, source, recent, ms, route, originals, candidates=None):
    timeline = getattr(context, "timeline_ids", ())
    blocks = len({m.chunk.chunk_id for m in context.memories})
    if blocks > BLOCKS or context.memory_tokens > TOKENS:
        raise ValueError("Presupuesto de memoria excedido")
    ranges = defaultdict(list)
    for memory in context.memories:
        chunk = memory.chunk
        keys = chunk.message_ids
        if timeline:
            assert len(keys) == 1
            ranges[keys[0]].append((chunk.start_offset, chunk.end_offset))
            continue
        original = originals[chunk.chunk_id]
        if len(keys) == 1 and original.text == messages[keys[0]].content:
            ranges[keys[0]].append((0, len(chunk.text)))
            continue
        cursor = original.text.index("\n") + 1
        for key in keys:
            message = messages[key]
            label = "Usuario: " if message.role == "user" else "Asistente: "
            start = cursor + len(label)
            length = len(message.content) if len(keys) > 1 else len(original.text) - start
            included = min(length, len(chunk.text) - start)
            if included > 0:
                offset = original.start_offset
                ranges[key].append((offset, offset + included))
            cursor = start + length + 1

    visible = set()
    for key, intervals in ranges.items():
        end = 0
        for start, stop in sorted(intervals):
            if start > end:
                break
            end = max(end, stop)
        if end >= len(messages[key].content):
            visible.add(source[key])
    return dict(
        id=case["id"],
        family=case["family"],
        category=case["category"],
        query=case["query"],
        need=case["need"],
        method=method,
        route=route,
        ms=ms,
        candidates=candidates,
        evidence=sorted(set(case["evidence"])),
        recent=sorted(recent),
        visible=sorted(visible),
        **outcomes(case["evidence"], visible, recent, case["need"], context.memories),
    )


def outcomes(evidence, visible, recent, need, blocks):
    """Deriva las métricas a partir de lo que llegó al contexto."""
    evidence = set(evidence)
    hits = evidence & {*visible, *recent}
    return dict(
        hits=sorted(hits),
        recall=len(hits) / len(evidence) if evidence else None,
        complete=evidence <= hits if evidence else None,
        undue=bool(blocks) if need == "absence" else None,
    )


def require(condition, message):
    """Valida también con `python -O`, que elimina las instrucciones assert."""
    if not condition:
        raise ValueError(message)


def ordered(rows, fields, expected, label):
    """Exige exactamente las claves previstas, sin repetir, y devuelve las filas en ese orden."""
    found = {tuple(row[field] for field in fields): row for row in rows}
    expected = list(expected)
    missing, extra = set(expected) - found.keys(), found.keys() - set(expected)
    require(
        not missing and not extra and len(rows) == len(found) == len(expected),
        f"{label}: claves faltantes {sorted(missing)[:3]}, ajenas {sorted(extra)[:3]}, "
        f"{len(rows) - len(found)} repetidas",
    )
    return [found[key] for key in expected]


def verify_result(case, row):
    """Contrasta una fila guardada con su caso y vuelve a derivar sus métricas.

    Las filas sin `citations` no registran los bloques parciales. En ellas la recuperación
    indebida se deriva de los mensajes completos visibles.
    """
    where = f"{row['id']} · {row['method']}"
    for key in ("id", "family", "query", "category", "need"):
        require(row[key] == case[key], f"{where}: {key} difiere del caso")
    require(row["evidence"] == sorted(set(case["evidence"])), f"{where}: evidencia distinta")
    require((row["need"] == "evidence") == bool(row["evidence"]), f"{where}: necesidad incoherente")
    known = {message["id"] for message in before_query(case)}
    for key in ("recent", "visible"):
        ids = set(row[key])
        require(len(ids) == len(row[key]) and ids <= known, f"{where}: {key} inválido")
    blocks = row.get("citations", row["visible"])
    if "citations" in row:
        cited = {i for ids in blocks.values() for i in ids}
        require(set(row["visible"]) == cited, f"{where}: los bloques citables no son los visibles")
    derived = outcomes(row["evidence"], row["visible"], row["recent"], row["need"], blocks)
    for key, value in derived.items():
        require(row[key] == value, f"{where}: {key} guarda {row[key]!r} y se deriva {value!r}")
