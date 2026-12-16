import hashlib
import json

import pytest
from analyze_architecture import responses, verify_context
from answer_pairs import BATCH_SIZE, MAX_NEW_TOKENS, TRANSFORMERS_VERSION, generate

from ramem.generation.model_manager import model_fingerprint


def test_context_rejects_altered_completeness():
    message = dict(id=1, session=0, content="La clave es azul.", at="2026-01-01T00:00:00Z")
    case = dict(
        id="question",
        family="family",
        query="¿Cuál era la clave?",
        category="autor",
        evidence=[1],
        need="evidence",
        session=1,
        at="2026-01-02T00:00:00Z",
        history=[message],
    )
    row = {key: case[key] for key in ("id", "family", "query", "category", "need", "evidence")}
    row.update(
        method="V2",
        route="search",
        recent=[],
        visible=[1],
        hits=[1],
        recall=1.0,
        complete=True,
        undue=None,
        citations={"D1": [1]},
        memory_tokens=10,
    )
    verify_context(case, row, [])
    with pytest.raises(ValueError, match="complete"):
        verify_context(case, row | {"complete": False}, [])


def test_responses_reject_citations_missing_from_the_answer():
    row = dict(
        id="question",
        method="V2",
        citations={"D1": [1]},
        evidence=[1],
        category="autor",
        need="evidence",
    )
    answer = dict(
        id="question",
        method="V2",
        citations={"D1": [1]},
        cited_labels=["D1"],
        raw_answer="Azul [D1]",
        input_sha256="run",
        truncated=False,
        finish_reason="eos",
    )
    review = dict(id="question", method="V2", label="correct")
    assert responses([row], [answer], [review])["evidence"]["V2"]["correct_cited"] == 1
    with pytest.raises(ValueError, match="citas no se derivan"):
        responses([row], [answer | {"raw_answer": "Azul"}], [review])


def test_generation_resume_rejects_replaced_tokenizer(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    tokenizer = model / "tokenizer.json"
    tokenizer.write_text("{}")
    rows = [dict(id="question", method="V2", prompt="¿Cuál era la clave?", citations={})]
    settings = dict(
        rows=rows,
        model_path=str(model),
        transformers=TRANSFORMERS_VERSION,
        batch_size=BATCH_SIZE,
        max_new_tokens=MAX_NEW_TOKENS,
        dtype="float32",
    )
    input_hash = hashlib.sha256(
        json.dumps(settings, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    model_hash = hashlib.sha256(
        json.dumps(model_fingerprint(model), sort_keys=True).encode()
    ).hexdigest()
    output = tmp_path / "answers.jsonl"
    output.write_text(
        json.dumps(
            dict(id="question", method="V2", input_sha256=input_hash, model_sha256=model_hash)
        )
        + "\n"
    )
    assert generate(rows, model, tmp_path) == output
    tokenizer.write_text('{"updated":true}')
    with pytest.raises(ValueError, match="pesos y tokenizador"):
        generate(rows, model, tmp_path)
