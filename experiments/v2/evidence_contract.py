"""Contrato de decisión independiente del modelo y auditoría del piloto sintético."""

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "evidence_cases.json"


class Support(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    message: int = Field(ge=1)
    quote: str = Field(min_length=1)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["answer", "insufficient", "clarify"]
    evidence: list[Support]

    @model_validator(mode="after")
    def validate_action(self):
        if (self.action == "answer") != bool(self.evidence):
            raise ValueError("Solo una respuesta debe incluir respaldo")
        return self

    def validate_sources(self, messages):
        seen = set()
        for item in self.evidence:
            key = (item.message, item.quote)
            if (
                key in seen
                or not item.quote.strip()
                or item.message > len(messages)
                or item.quote not in messages[item.message - 1][1]
            ):
                raise ValueError("Cita repetida, vacía o ajena al mensaje")
            seen.add(key)


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def audit():
    raw = SOURCE.read_bytes()
    stories = json.loads(raw)
    previous = HERE / "reports/cierre-v2/resultados/scores.jsonl"
    known = {
        normalized(row["query"])
        for row in map(json.loads, previous.read_text().splitlines())
        if "query" in row
    }
    unique = set()
    counts = {}
    for story in stories:
        split = story["split"]
        if split not in ("development", "validation"):
            raise ValueError("Partición no autorizada")
        report = counts.setdefault(split, Counter())
        report["families"] += 1
        messages = story["messages"]
        for role, text in messages:
            if role not in ("user", "assistant") or not text.strip():
                raise ValueError("Mensaje inválido")
        for kind, text in [
            ("family", story["family"]),
            *(("message", m[1]) for m in messages),
            *(("query", c[0]) for c in story["cases"]),
        ]:
            key = (kind, normalized(text))
            if key in unique or not key[1] or (kind == "query" and key[1] in known):
                raise ValueError(f"Duplicado o texto vacío en {story['family']}")
            unique.add(key)
        for _, action, refs in story["cases"]:
            decision = Decision(
                action=action, evidence=[Support(message=i, quote=q) for i, q in refs]
            )
            decision.validate_sources(messages)
            report[action] += 1
            report["multiple"] += int(len(refs) > 1)
            for i, _ in refs:
                report[f"position_{i}"] += 1
                report[messages[i - 1][0]] += 1
    if set(counts) != {"development", "validation"}:
        raise ValueError("Falta una partición")
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        purpose="evaluation_only",
        prior_queries=len(known),
        splits=counts,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
