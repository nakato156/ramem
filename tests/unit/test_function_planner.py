from types import SimpleNamespace

import pytest

from ramem.memory.planner import FunctionPlanner, Plan, functiongemma_messages, parse_functiongemma

CALL = "<start_function_call>call:memory{action:<escape>search<escape>}<end_function_call>"


def test_functiongemma_prompt_preserves_chronological_context():
    messages = functiongemma_messages(
        "¿Y hoy?",
        "2025-03-02",
        [{"role": "user", "content": "Primero"}, {"role": "assistant", "content": "Segundo"}],
    )
    assert "Omit optional fields when unspecified." in messages[0]["content"]
    assert messages[1]["content"].splitlines() == [
        "Hoy es 2025-03-02.",
        "Contexto reciente:",
        "user: Primero",
        "assistant: Segundo",
        "Petición actual:",
        "¿Y hoy?",
    ]
    assert functiongemma_messages("actual", "2025-03-02", [])[1]["content"].endswith(
        "Contexto reciente:\nPetición actual:\nactual"
    )


def test_native_parser_preserves_literal_content_and_validates_plan():
    text = (
        "<start_function_call>call:memory{action:<escape>search<escape>,"
        "semantic_query:<escape>salud, dato: nuevo<escape>,limit:2}"
        "<end_function_call><start_function_response>"
    )
    assert parse_functiongemma(text) == Plan(semantic_query="salud, dato: nuevo", limit=2)
    for invalid in (CALL + CALL, CALL.replace("action", "role"), CALL.replace("search", "unknown")):
        with pytest.raises(ValueError):
            parse_functiongemma(invalid)


@pytest.mark.parametrize(
    "params",
    [
        {"scope": "other"},
        {"role": "*"},
        {"limit": 11},
        {"limit": True},
        {"sql": "DELETE"},
        {"start_date": "2026-02-02", "end_date": "2026-01-01"},
    ],
)
def test_plan_rejects_invalid_fields(params):
    with pytest.raises(ValueError):
        Plan(**params)


def test_empty_batch_does_not_load_the_model():
    planner = FunctionPlanner()
    planner.outputs = ["prior output"]
    assert planner.predict_batch([]) == []
    assert planner.outputs == []


def test_batch_rejects_only_invalid_rows_and_stops_after_the_first_call(monkeypatch):
    torch = pytest.importorskip("torch")
    planner = FunctionPlanner()
    end, eos, pad = 1, 2, 0

    class Inputs(dict):
        def to(self, device):
            self.input_ids = self["input_ids"].to(device)
            return self

    class Tokenizer:
        pad_token_id = pad
        unk_token_id = None

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["tools"][0]["function"]["name"] == "memory"
            return messages[1]["content"]

        def __call__(self, prompts, **kwargs):
            return Inputs(input_ids=torch.full((len(prompts), 2), 3, dtype=torch.long))

        def convert_tokens_to_ids(self, token):
            assert token == "<end_function_call>"
            return end

        def decode(self, tokens, **kwargs):
            return {(4, end): CALL, (5, eos): "invalid<eos>"}[tuple(tokens)]

    class Model:
        generation_config = SimpleNamespace(eos_token_id=eos)

        def generate(self, input_ids, eos_token_id, logits_processor, do_sample, **kwargs):
            assert not do_sample
            assert eos_token_id == [end, eos]
            (processor,) = logits_processor
            size = len(input_ids)
            scores = torch.zeros((size, 6))
            if size == 3:
                scores[1, 0] = float("nan")
            processor(input_ids, scores)
            outputs = [[4, end, 0], [4, end, 0], [5, eos, 0]] if size == 3 else [[5, eos, 0]]
            return torch.cat([input_ids, torch.tensor(outputs)], dim=1)

    monkeypatch.setattr(planner, "_model", Model())
    monkeypatch.setattr(planner, "_tokenizer", Tokenizer())
    assert planner.predict_batch([("actual", "2025-03-02", [])] * 3) == [
        Plan(),
        None,
        None,
    ]
    assert planner.outputs == [CALL, CALL, "invalid<eos>"]
    with pytest.raises(ValueError, match="plan válido"):
        planner("actual", "2025-03-02", [])
    assert planner.outputs == ["invalid<eos>"]
