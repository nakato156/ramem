"""Opt-in retrieval over original messages. No model-generated SQL is executed."""

from collections.abc import Callable, Sequence
from datetime import date
from uuid import UUID
from zoneinfo import ZoneInfo

import numpy as np

from ramem.config import ContextConfig
from ramem.conversation.context import ConversationalContextBuilder
from ramem.conversation.models import ContextBundle, ConversationMessage, RetrievedMemory
from ramem.conversation.store import ConversationStore
from ramem.memory.chunking import ConversationChunker
from ramem.memory.planner import Plan
from ramem.memory.retriever import ConversationalRetriever

Planner = Callable[[str, str, list[dict[str, str]]], Plan]


def matches(
    message: ConversationMessage, plan: Plan, scope: UUID | None, day: date
) -> tuple[bool, bool, bool]:
    return (
        plan.role == "both" or message.role == plan.role,
        plan.scope == "all" or message.session_id == scope,
        (plan.start_date is None or plan.start_date <= day)
        and (plan.end_date is None or day <= plan.end_date),
    )


def with_neighbors(ranked: list[int], sessions: Sequence[object], limit: int) -> list[int]:
    """Keep all anchors first. Expand by one turn on either side in the same session."""
    selected = ranked[:limit]
    for i in ranked[:limit]:
        for j in (i - 1, i + 1):
            if 0 <= j < len(sessions) and sessions[i] == sessions[j] and j not in selected:
                selected.append(j)
    return selected[: 2 * limit]


class PlannedContextBuilder(ConversationalContextBuilder):
    def __init__(
        self,
        store: ConversationStore,
        retriever: ConversationalRetriever,
        config: ContextConfig,
        planner: Planner,
        timezone: str,
    ) -> None:
        super().__init__(store, retriever, config)
        self.planner = planner
        self.zone = ZoneInfo(timezone)
        self.route = ""

    def build(self, session_id: UUID | str, query: str) -> ContextBundle:
        active = self.store.messages(session_id)
        if not active or active[-1].role != "user" or active[-1].content != query.strip():
            raise ValueError("La consulta debe ser el último mensaje del usuario")
        current = active[-1]
        history = self.store.prior_messages(current)
        local = [m for m in history if m.session_id == current.session_id]
        recent = self._recent_window((*local, current))
        seen = {m.message_id for m in recent}
        today = current.created_at.astimezone(self.zone).date().isoformat()
        turns = [{"role": m.role, "content": m.content} for m in recent[:-1][-2:]]
        try:
            plan = self.planner(query, today, turns)
        except (ValueError, RuntimeError, OSError):
            # A production index can contain later messages in a historical replay.
            self.route = "fallback"
            return super().build(session_id, query)
        else:
            self.route = plan.action
            memories = (
                self._select(history, current, seen, query, plan) if plan.action == "search" else ()
            )
        return self.build_from_memories(query, memories, recent)

    def _select(
        self,
        history: list[ConversationMessage],
        current: ConversationMessage,
        seen: set[UUID],
        query: str,
        plan: Plan,
    ) -> tuple[RetrievedMemory, ...]:
        sessions = list(dict.fromkeys(m.session_id for m in history))
        previous = next((s for s in reversed(sessions) if s != current.session_id), None)
        scope = {
            "first": sessions[0] if sessions else None,
            "previous": previous,
            "current": current.session_id,
        }.get(plan.scope)

        def match(m: ConversationMessage) -> tuple[bool, bool, bool]:
            return matches(m, plan, scope, m.created_at.astimezone(self.zone).date())

        limit = min(plan.limit, self.retriever.config.final_k)
        if plan.limit == 1 and not plan.semantic_query:
            # Select before excluding the recent window: never substitute the second message.
            pool = [m for m in history if all(match(m))]
            chosen = pool[:1] if plan.order == "asc" else pool[-1:]
        else:
            pool = [m for m in history if m.message_id not in seen]
            if not pool:
                return ()
            embedder = self.retriever.embedder
            vector = embedder.embed_query(query)
            if plan.semantic_query and plan.semantic_query != query:
                vector = 0.75 * vector + 0.25 * embedder.embed_query(plan.semantic_query)
            # A guessed constraint can break a near tie but cannot remove a candidate.
            scores: list[float] = []
            for start in range(0, len(pool), 32):
                batch = pool[start : start + 32]
                values = embedder.embed_documents([m.content for m in batch]) @ vector
                if not np.isfinite(values).all():
                    raise FloatingPointError("Similitud no finita")
                scores.extend(
                    float(v) - 0.03 * match(m).count(False)
                    for m, v in zip(batch, values, strict=True)
                )
            indices = sorted(
                range(len(pool)), key=lambda i: (-scores[i], i if plan.order == "asc" else -i)
            )
            selected = indices[:limit]
            if self.retriever.config.expand_neighbors and limit > 1:
                selected = with_neighbors(indices, [m.session_id for m in pool], limit)
            chosen = [pool[i] for i in selected]
        chunker = ConversationChunker(
            self.retriever.config.chunk_tokens, self.config.chars_per_token
        )
        return tuple(
            RetrievedMemory(chunk=chunker.build_history_chunks([m])[0])
            for m in chosen
            if m.message_id not in seen
        )
