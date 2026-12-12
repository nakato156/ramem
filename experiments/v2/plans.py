"""Contrato compartido. Ningún fragmento de SQL proviene de los modelos."""

import sqlite3
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    def interval(self):
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("Intervalo invertido")
        return self


def compile_plan(plan, today, session_count=3):
    if plan.action != "search":
        return "", []
    clauses = ["day <= ?"]
    args = [today]
    if plan.scope != "all":
        clauses.append("session = ?")
        args.append(
            dict(current=session_count - 1, previous=session_count - 2, first=0)[plan.scope]
        )
    if plan.role != "both":
        clauses.append("role = ?")
        args.append(plan.role)
    for op, value in [(">=", plan.start_date), ("<=", plan.end_date)]:
        if value:
            clauses.append(f"day {op} ?")
            args.append(value.isoformat())
    order = "ASC" if plan.order == "asc" else "DESC"
    # Se ordena por significado antes de aplicar el límite si hay tema.
    sql = "SELECT id FROM history WHERE " + " AND ".join(clauses)
    sql += f" ORDER BY id {order}"
    if not plan.semantic_query:
        sql += " LIMIT ?"
        args.append(plan.limit)
    return sql, args


def database(case):
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE history(id INTEGER PRIMARY KEY,"
        "session INTEGER,day TEXT,role TEXT,content TEXT)"
    )
    db.executemany("INSERT INTO history VALUES(:id,:session,:day,:role,:content)", case["history"])
    db.execute("PRAGMA query_only=ON")
    return db


def candidates(db, case, plan):
    sql, args = compile_plan(plan, case["today"], 1 + case["history"][-1]["session"])
    return [i for (i,) in db.execute(sql, args)] if sql else []
