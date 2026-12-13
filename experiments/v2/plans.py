"""Contrato compartido. Ningún fragmento de SQL proviene de los modelos."""

import sqlite3

from ramem.memory.planner import Plan as Plan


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
