from datetime import UTC, datetime, timedelta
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
