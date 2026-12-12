import json
from pathlib import Path

from ramem.evaluation.benchmark_adapters import convert_locomo, convert_longmemeval, convert_soc


def test_longmemeval_adapter_preserves_official_evidence_sessions(tmp_path: Path) -> None:
    source = tmp_path / "longmem.json"
    source.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "answer": "verde",
                    "question_type": "knowledge-update",
                    "question": "¿Cuál es el dato vigente?",
                    "haystack_session_ids": ["answer_s1", "filler", "filler"],
                    "haystack_dates": ["2026/01/01", "2026/01/02", "2026/01/03"],
                    "haystack_sessions": [
                        [
                            {"role": "user", "content": "Ahora es verde", "has_answer": True},
                            {"role": "assistant", "content": "Entendido"},
                        ],
                        [{"role": "assistant", "content": "Distractor"}],
                        [{"role": "assistant", "content": "Distractor"}],
                    ],
                    "answer_session_ids": ["answer_s1"],
                }
            ]
        ),
        encoding="utf-8",
    )

    case = convert_longmemeval(source)[0]

    assert case.category == "update"
    assert case.sessions[0].source_id == "session-001"
    assert case.relevant_session_ids == ("session-001",)
    assert case.relevant_turn_ids == ("session-001#0",)
    assert len({session.source_id for session in case.sessions}) == 3
    assert "answer_s1" not in case.model_dump_json()


def test_locomo_adapter_maps_dialog_evidence_to_session(tmp_path: Path) -> None:
    source = tmp_path / "locomo.json"
    source.write_text(
        json.dumps(
            [
                {
                    "sample_id": "sample",
                    "conversation": {
                        "speaker_a": "Ana",
                        "speaker_b": "Luis",
                        "session_1_date_time": "1 Jan 2026",
                        "session_1": [
                            {
                                "speaker": "Luis",
                                "dia_id": "d0",
                                "text": "Mira",
                                "blip_caption": "Una foto",
                            },
                            {"speaker": "Ana", "dia_id": "d1", "text": "Viajo a Lima"},
                            {"speaker": "Luis", "dia_id": "d2", "text": "Buen viaje"},
                        ],
                    },
                    "qa": [
                        {
                            "question": "¿Adónde viaja Ana?",
                            "answer": "Lima",
                            "category": 1,
                            "evidence": ["d1"],
                        },
                        {"question": "¿Viaja a Roma?", "category": 5, "evidence": ["d0"]},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    case, adversarial = convert_locomo(source)

    assert case.category == "cross_session"
    assert case.relevant_session_ids == ("session_1",)
    assert case.sessions[0].messages[0].content == "Luis: Mira [shared a photo: Una foto]"
    assert adversarial.category == "abstention"
    assert adversarial.relevant_turn_ids == ("d0",)


def test_soc_adapter_splits_sessions_on_long_delays() -> None:
    def chat(chat_id: str, parts: list[tuple[str, list[dict[str, str]]]]) -> dict[str, object]:
        return {
            "chat_id": chat_id,
            "experience": {"persona1": {"id": "u"}},
            "chat_parts": [{"sender": sender, "messages": messages} for sender, messages in parts],
        }

    rows = [
        chat(
            "c1",
            [
                ("u", [{"es": "Mi cactus es un agave"}, {"es": "y está al sur"}]),
                ("a", [{"es": "Buena elección"}, {"es": "", "tag": '<delay hours="5"/>'}]),
                ("u", [{"es": "", "tag": "<image>x</image>"}, {"es": "Ya lo planté"}]),
                ("a", [{"es": "", "tag": '<delay minutes="20"/>'}, {"es": "¡Genial!"}]),
            ],
        ),
        chat("c2", [("u", [{"es": "hola"}]), ("a", [{"es": "hola"}])]),
    ]
    questions = [
        {
            "case_id": "q1",
            "chat_id": "c1",
            "category": "cross_session",
            "query": "¿Qué planté?",
            "relevant_sessions": ["s2"],
        }
    ]

    (case,) = convert_soc(rows, questions, distractors=5)

    assert [session.source_id for session in case.sessions] == ["c1/s1", "c1/s2"]
    assert case.sessions[0].turns[0].user == "Mi cactus es un agave\ny está al sur"
    assert case.sessions[1].turns[0].assistant == "¡Genial!"
    assert case.relevant_session_ids == ("c1/s2",)
    assert case.corpus_id == "soc-demo"


def test_soc_adapter_keeps_messages_without_a_counterpart() -> None:
    row = {
        "chat_id": "c1",
        "experience": {"persona1": {"id": "u"}},
        "chat_parts": [
            {"sender": "u", "messages": [{"es": "hola"}, {"es": "", "tag": '<delay hours="4"/>'}]},
            {"sender": "a", "messages": [{"es": "te recomiendo agave"}]},
            {"sender": "u", "messages": [{"es": "gracias"}]},
        ],
    }
    question = {"case_id": "q", "chat_id": "c1", "category": "extraction", "query": "?"}

    (case,) = convert_soc([row], [question])

    assert [(t.user, t.assistant) for s in case.sessions for t in s.turns] == [
        ("hola", "…"),
        ("…", "te recomiendo agave"),
        ("gracias", "…"),
    ]
