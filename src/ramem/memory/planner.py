"""Typed memory plans and the optional FunctionGemma adapter."""

import json
import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FUNCTIONGEMMA_ID = "google/functiongemma-270m-it"
FUNCTIONGEMMA_REVISION = "39eccb091651513a5dfb56892d3714c1b5b8276c"
END_FUNCTION_CALL = "<end_function_call>"
INSTRUCTION = (
    "You are a model that can do function calling with the following functions. Call memory once."
)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["search", "clarify", "skip"] = "search"
    scope: Literal["current", "first", "previous", "all"] = "all"
    role: Literal["user", "assistant", "both"] = "both"
    order: Literal["asc", "desc"] = "desc"
    limit: int = Field(default=5, ge=1, le=10, strict=True)
    start_date: date | None = None
    end_date: date | None = None
    semantic_query: str | None = Field(default=None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def interval(self) -> "Plan":
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("Intervalo invertido")
        return self


def memory_tool() -> dict[str, Any]:
    descriptions = {
        "action": "search history, clarify ambiguity or skip memory",
        "scope": "session to search, default all",
        "role": "speaker, default both",
        "order": "asc for first, desc for last (default)",
        "limit": "number of messages, 1 to 10, default 5",
        "start_date": "inclusive first day YYYY-MM-DD",
        "end_date": "inclusive last day YYYY-MM-DD",
        "semantic_query": "topic in Spanish, omit for positional lookup",
    }
    props = {}
    for name, field in Plan.model_json_schema()["properties"].items():
        props[name] = dict(type=field.get("type", "string"), description=descriptions[name])
        if "enum" in field:
            props[name]["enum"] = field["enum"]
    return dict(
        type="function",
        function=dict(
            name="memory",
            description="Retrieve prior conversation messages",
            parameters=dict(type="object", properties=props, required=["action"]),
        ),
    )


def legacy_memory_messages(
    query: str, today: str, previous: str, reply: str, instruction: str = INSTRUCTION
) -> list[dict[str, str]]:
    """Reproduce the original pilot prompt."""
    content = f"Hoy es {today}. Te dije «{previous}» y respondiste «{reply}». {query}"
    return [dict(role="system", content=instruction), dict(role="user", content=content)]


def functiongemma_messages(
    query: str, today: str, recent: list[dict[str, str]]
) -> list[dict[str, str]]:
    instruction = (
        f"{INSTRUCTION} Use only constraints requested in the current question."
        " Omit optional fields when unspecified. Do not infer filters from recent context."
    )
    lines = [f"{message['role']}: {message['content']}" for message in recent]
    content = "\n".join(
        [f"Hoy es {today}.", "Contexto reciente:", *lines, "Petición actual:", query]
    )
    return [dict(role="system", content=instruction), dict(role="user", content=content)]


def validate_memory_arguments(args: object) -> Plan:
    if not isinstance(args, dict) or "action" not in args:
        raise ValueError("Falta la acción")
    return Plan.model_validate(args)


def parse_functiongemma(text: str) -> Plan:
    # El token de parada puede abrir la respuesta de la herramienta.
    text = text.rstrip().removesuffix("<eos>").rstrip().removesuffix("<start_function_response>")
    match = re.fullmatch(
        r"\s*<start_function_call>call:memory(\{.*\})<end_function_call>\s*(?:<end_of_turn>)?\s*",
        text,
        re.S,
    )
    if not match:
        raise ValueError("Formato de llamada")

    def quote_native(match: re.Match[str]) -> str:
        if match[1] is not None:
            return json.dumps(match[1])
        if match[2] is not None:
            return f'{match[2]}"{match[3]}":'
        return match[0]

    body = re.sub(
        r'<escape>(.*?)<escape>|([,{]\s*)(\w+)\s*:|"(?:[^"\\]|\\.)*"',
        quote_native,
        match[1],
        flags=re.S,
    )
    return validate_memory_arguments(json.loads(body))


class FunctionPlanner:
    """Generate one validated memory plan per turn using FunctionGemma."""

    def __init__(self, model_id: str = FUNCTIONGEMMA_ID, device: str = "cpu") -> None:
        self.model_id = model_id
        self.device = device
        self.outputs: list[str] = []
        self._model: Any = None
        self._tokenizer: Any = None

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        revision = FUNCTIONGEMMA_REVISION if self.model_id == FUNCTIONGEMMA_ID else None
        tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            self.model_id, revision=revision
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model: Any = AutoModelForCausalLM.from_pretrained(
            self.model_id, revision=revision, dtype=torch.float32
        )
        self._tokenizer = tokenizer
        self._model = model.to(self.device).eval()

    def __call__(self, query: str, today: str, recent: list[dict[str, str]]) -> Plan:
        (plan,) = self.predict_batch([(query, today, recent)])
        if plan is None:
            raise ValueError("FunctionGemma no produjo un plan válido")
        return plan

    def predict_batch(
        self, turns: list[tuple[str, str, list[dict[str, str]]]]
    ) -> list[Plan | None]:
        self.outputs = []
        if not turns:
            return []
        if self._model is None:
            self._load_model()

        import torch

        tokenizer = self._tokenizer
        tools = [memory_tool()]
        prompts = [
            tokenizer.apply_chat_template(
                functiongemma_messages(query, today, recent),
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
            )
            for query, today, recent in turns
        ]
        inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(
            self.device
        )
        prompt_length = inputs.input_ids.shape[1]
        end = tokenizer.convert_tokens_to_ids(END_FUNCTION_CALL)
        if end is None or end == tokenizer.unk_token_id:
            raise ValueError("El tokenizador no reconoce el fin de la llamada")

        eos = self._model.generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
        stop_ids.add(end)
        pad = tokenizer.pad_token_id

        stop_tokens = torch.tensor(sorted(stop_ids), device=inputs.input_ids.device)
        active = torch.ones(len(turns), dtype=torch.bool, device=inputs.input_ids.device)
        valid = active.clone()

        def check_finite(input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            if input_ids.shape[1] > prompt_length:
                active.logical_and_(~torch.isin(input_ids[:, -1], stop_tokens))
            # A masked token may carry negative infinity. Every active row needs a usable token.
            finite = torch.isfinite(scores)
            usable = finite.any(dim=1) & (finite | torch.isneginf(scores)).all(dim=1)
            valid.logical_and_(~active | usable)
            return scores.masked_fill(~usable[:, None], 0)

        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=128,
                eos_token_id=sorted(stop_ids),
                pad_token_id=pad,
                logits_processor=[check_finite],
            )

        plans: list[Plan | None] = []
        for tokens, is_valid in zip(
            generated[:, prompt_length:].tolist(), valid.tolist(), strict=True
        ):
            while tokens and tokens[-1] == pad and tokens[-1] not in stop_ids:
                tokens.pop()
            stop = next(
                (index + 1 for index, token in enumerate(tokens) if token in stop_ids), None
            )
            output = tokenizer.decode(tokens[:stop], skip_special_tokens=False)
            self.outputs.append(output)
            try:
                plans.append(parse_functiongemma(output) if is_valid else None)
            except ValueError:
                plans.append(None)
        return plans
