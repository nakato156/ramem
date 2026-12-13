import json
from typing import ClassVar

import pytest
from trace_functiongemma import inspect_call


class Tokenizer:
    pieces: ClassVar = {
        0: "<pad>",
        1: "<start_function_call>call:memory{action:<escape>clarify<escape>}<end_function_call>",
        2: "<start_function_response>",
        3: "<eos>",
        4: "<start_function_call>call:memory{action:}<end_function_call>",
        5: "<start_function_call>call:memory{action:<escape>invalid<escape>}<end_function_call>",
        6: "incomplete",
    }

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(self.pieces[token] for token in tokens)


@pytest.mark.parametrize(("end", "pad", "stop"), [(2, 0, "start_function_response"), (3, 3, "eos")])
def test_native_stop_and_padding(end, pad, stop):
    plan, error, trace = inspect_call([1, end, pad, pad], Tokenizer(), [2, 3], pad)
    assert plan.action == "clarify" and error is None
    assert trace["ids"] == [1, end, pad, pad]
    assert trace["raw"].endswith(Tokenizer.pieces[end])
    assert trace["generated"] == 2 and trace["stop"] == stop
    assert trace["parser_input"] == trace["raw"].removesuffix("<eos>")
    json.dumps(trace)


@pytest.mark.parametrize(
    ("token", "error"), [(4, "JSONDecodeError"), (5, "ValidationError"), (6, "ValueError")]
)
def test_rejection_and_stop_are_independent(token, error):
    plan, actual_error, trace = inspect_call([token], Tokenizer(), 3, 0, 1)
    assert plan is None and actual_error == error
    assert trace["stop"] == "token_limit" and trace["detail"]
