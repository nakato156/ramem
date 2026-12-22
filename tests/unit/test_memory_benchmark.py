from pathlib import Path

from ramem.config import AppConfig, RetrievalConfig, StorageConfig, TelemetryConfig
from ramem.conversation.service import ConversationService
from ramem.evaluation.memory import evaluate_memory_retrieval, load_memory_benchmark
from ramem.memory.embeddings import HashingEmbedder


def test_memory_benchmark_is_reproducible(tmp_path: Path) -> None:
    dataset = tmp_path / "benchmark.jsonl"
    dataset.write_text(
        '{"case_id":"one","category":"extraction","sessions":'
        '[{"title":"p","turns":[{"user":"Mi clave es orquídea azul",'
        '"assistant":"La clave es orquídea azul"}]}],"query":"¿Cuál es la clave?",'
        '"relevant_phrases":["orquídea azul"],"split":"development"}\n',
        encoding="utf-8",
    )
    config = AppConfig(
        retrieval=RetrievalConfig(
            embedding_provider="hashing",
            embedding_dimension=64,
            final_k=10,
        ),
        storage=StorageConfig(
            index_path=tmp_path / "ramem.sqlite3",
            lance_path=tmp_path / "memory.lance",
        ),
        telemetry=TelemetryConfig(traces_dir=tmp_path / "traces"),
    )
    service = ConversationService(config, embedder=HashingEmbedder(64))

    result = evaluate_memory_retrieval(service, load_memory_benchmark(dataset), k=10)

    assert result.recall_at_k == 1.0
    assert result.indexed_messages == 2


def test_modes_isolate_corpora_and_exclude_abstention(tmp_path: Path) -> None:
    from ramem.evaluation.memory import MemoryBenchmarkCase, evaluate_memory_modes

    cases = tuple(
        MemoryBenchmarkCase.model_validate(
            {
                "case_id": f"{corpus}-question",
                "corpus_id": corpus,
                "category": category,
                "sessions": [
                    {
                        "title": "Session",
                        "source_id": "s1",
                        "messages": [
                            {"source_id": "empty", "role": "user", "content": " "},
                            {"source_id": "m1", "role": "assistant", "content": text},
                        ],
                    }
                ],
                "query": text,
                "relevant_session_ids": ["s1"],
                "relevant_turn_ids": ["m1"],
            }
        )
        for corpus, category, text in [
            ("a", "extraction", "Azul"),
            ("b", "abstention", "Verde"),
        ]
    )
    config = AppConfig(
        retrieval=RetrievalConfig(embedding_provider="hashing", embedding_dimension=64),
        storage=StorageConfig(
            index_path=tmp_path / "ramem.sqlite3",
            lance_path=tmp_path / "memory.lance",
        ),
    )
    service = ConversationService(config, embedder=HashingEmbedder(64))
    predictions: list[dict[str, object]] = []
    modes = ("bm25", "dense", "hybrid")
    checkpoint = (tmp_path / "checkpoint.json", "fixture")
    results = evaluate_memory_modes(
        service,
        cases,
        modes=modes,
        predictions=predictions,
        checkpoint=checkpoint,
    )
    resumed: list[dict[str, object]] = []
    assert (
        evaluate_memory_modes(
            service,
            cases,
            modes=modes,
            predictions=resumed,
            checkpoint=checkpoint,
        )
        == results
    )
    assert resumed == predictions
    for result in results.values():
        assert result.metrics["turn_recall@1"] == {"n": 1, "mean": 1.0}
        assert result.categories["abstention"].recall_at_k is None
        assert result.indexed_messages == 2
    assert len(predictions) == 6
    assert all(isinstance(row["ranking"], list) and len(row["ranking"]) == 1 for row in predictions)
    assert service.index.count() == service.store.stats().messages == 0


def test_jsonl_keeps_unicode_line_separators_inside_a_record(tmp_path: Path) -> None:
    import json

    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "case_id": "a",
                "category": "extraction",
                "sessions": [],
                "query": "Previous\u2028conversation",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_memory_benchmark(path)[0].query == "Previous\u2028conversation"
