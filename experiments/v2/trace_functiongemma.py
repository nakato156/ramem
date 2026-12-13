"""Conserva la salida nativa sin modificar lo que recibe el lector del piloto."""

import json

from pilot import parse
from pydantic import ValidationError


def inspect_call(tokens, tokenizer, eos, pad, limit=128):
    ids = list(tokens)
    effective = ids.copy()
    while effective and effective[-1] == pad:
        effective.pop()

    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    end = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), None)
    if end is not None:
        stop = "eos"
        if tokenizer.decode([ids[end - 1]]) == "<start_function_response>":
            stop = "start_function_response"
    elif len(ids) == limit:
        stop = "token_limit"
    else:
        stop = "unknown"

    raw = tokenizer.decode(ids[:end], skip_special_tokens=False)
    parser_input = tokenizer.decode(effective).removesuffix("<eos>")
    plan = error = detail = None
    classification = "accepted"
    try:
        plan = parse("FunctionGemma", parser_input)
    except (ValueError, KeyError, TypeError) as exc:
        error = type(exc).__name__
        detail = str(exc)
        if isinstance(exc, json.JSONDecodeError):
            classification = "invalid_json"
        elif isinstance(exc, ValidationError):
            classification = "invalid_arguments"
        else:
            classification = "parser_rejected"

    return (
        plan,
        error,
        dict(
            ids=ids,
            raw=raw,
            parser_input=parser_input,
            stop=stop,
            generated=len(ids[:end]),
            detail=detail,
            classification=classification,
        ),
    )
