from datetime import UTC, datetime, timedelta
from datetime import timezone as tz
from pathlib import Path

import pytest

from ramem.config import AppConfig, RetrievalConfig
from ramem.conversation.service import ConversationService
from ramem.conversation.v2 import PlannedContextBuilder
from ramem.memory.embeddings import HashingEmbedder
from ramem.memory.planner import Plan


@pytest.fixture
def builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PlannedContextBuilder:
    monkeypatch.setenv("RAMEM_DATA_DIR", str(tmp_path))
    assert AppConfig().retrieval.architecture == "v1"
    config = AppConfig(retrieval=RetrievalConfig(architecture="v2", timezone="America/Lima"))
    service = ConversationService(config, embedder=HashingEmbedder(256))
    result = service.context_builder
    assert isinstance(result, PlannedContextBuilder)
    return result


def test_position_uses_local_date_and_never_replaces_recent(builder: PlannedContextBuilder) -> None:
    store = builder.store
    old = store.create_session().session_id
    active = store.create_session().session_id
    now = datetime(2026, 1, 2, 2, tzinfo=UTC)
    first = store.append_message(old, "user", "antes", created_at=now - timedelta(hours=1))
    store.append_message(active, "user", "reciente", created_at=now - timedelta(minutes=1))
    store.append_message(active, "user", "consulta", created_at=now)
    store.append_message(old, "user", "futuro", created_at=now + timedelta(hours=1))
    builder.planner = lambda q, day, recent: Plan.model_validate(
        dict(limit=1, order="asc", start_date=day, end_date=day)
    )
    context = builder.build(active, "consulta")
    assert context.memories[0].chunk.message_ids == (first.message_id,)
    builder.planner = lambda *_: Plan(limit=1)
    assert not builder.build(active, "consulta").memories


def test_topic_preserves_evidence_despite_bad_filters(builder: PlannedContextBuilder) -> None:
    store = builder.store
    old = store.create_session().session_id
    active = store.create_session().session_id
    first = store.append_message(old, "user", "difusión")
    second = store.append_message(old, "user", "difusión mapas")
    store.append_message(active, "user", "difusión mapas")
    builder.planner = lambda *_: Plan(role="assistant", scope="current")
    context = builder.build(active, "difusión mapas")
    assert [m.chunk.message_ids for m in context.memories] == [
        (first.message_id,),
        (second.message_id,),
    ]


def test_invalid_call_falls_back(builder: PlannedContextBuilder) -> None:
    session = builder.store.create_session().session_id
    builder.store.append_message(session, "user", "hola")

    def invalid(*args: object) -> Plan:
        raise ValueError

    builder.planner = invalid
    assert builder.build(session, "hola").recent_messages[-1].content == "hola"
    assert builder.route == "fallback"


def test_fallback_timeline_matches_training(builder, monkeypatch):
    from ramem.conversation.models import RetrievedMemory
    from ramem.conversation.timeline import structured_answer, training_prompt
    from ramem.memory.chunking import ConversationChunker

    store = builder.store
    old, active = (store.create_session().session_id for _ in range(2))
    base = datetime(2026, 2, 3, tzinfo=UTC)
    messages = [
        store.append_message(session, "user", text, created_at=base + timedelta(hours=i))
        for i, (session, text) in enumerate(
            [
                (old, "Antes"),
                (active, "Reciente"),
                (old, "Corrección"),
                (active, "Pregunta"),
                (old, "Futuro"),
            ]
        )
    ]
    chunker = ConversationChunker()
    ranked = tuple(
        RetrievedMemory(chunk=chunker.build_history_chunks([messages[i]])[0])
        for i in (4, 2, 0, 2, 1)
    )
    monkeypatch.setattr(builder.retriever, "retrieve", lambda *a, **kw: ranked)

    def fail(*args):
        raise ValueError

    builder.planner = fail
    context = builder.build(active, "Pregunta")
    assert context.timeline_ids == tuple(m.message_id for m in messages[:3])
    assert [m.evidence_id for m in context.memories] == ["D1", "D3"]
    rows = [
        dict(
            id=m.message_id,
            session=m.session_id,
            sequence=m.sequence,
            at=m.created_at.astimezone(timezone).isoformat(),
            recent=m.session_id == active,
            role=m.role,
            content=m.content,
        )
        for m, timezone in zip(messages[:3], [UTC, tz(timedelta(hours=-5)), UTC], strict=True)
    ]
    assert ConversationService._prompt(context, structured=True) == training_prompt(
        "Pregunta", rows
    )
    raw = '{"action":"answer","answer":"Sí","evidence":[{"message":2,"quote":"Reciente"}]}'
    assert structured_answer(raw, context.visible_texts) == "Sí [D2]"
    with pytest.raises(ValueError):
        structured_answer(
            raw.replace('"action":"answer"', '"action":"insufficient"'), context.visible_texts
        )
    with pytest.raises(ValueError):
        structured_answer(raw.replace("Reciente", "Futuro"), context.visible_texts)

    builder.config = builder.config.model_copy(update={"token_budget": 36})
    limited = builder.build_from_memories("Pregunta", ranked[1:3])
    assert limited.timeline_ids == (messages[2].message_id,)
    assert limited.memory_tokens <= 36


def test_neighbors_keep_anchors_and_session_boundaries():
    from ramem.conversation.v2 import with_neighbors

    assert with_neighbors([2, 3, 0, 1, 4], [0, 0, 0, 1, 1], 2) == [2, 3, 1, 4]
    assert with_neighbors([2, 0, 1], [0, 1, 2], 2) == [2, 0]
