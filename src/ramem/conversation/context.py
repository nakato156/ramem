from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from uuid import UUID

from ramem.config import ContextConfig
from ramem.conversation.models import (
    ContextBundle,
    ConversationMessage,
    RetrievedMemory,
)
from ramem.conversation.store import ConversationStore
from ramem.conversation.timeline import Turn, chronological, render
from ramem.memory.retriever import ConversationalRetriever


class ConversationalContextBuilder:
    def __init__(
        self,
        store: ConversationStore,
        retriever: ConversationalRetriever,
        config: ContextConfig,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.config = config
        self._token_counter: Callable[[str], int] | None = None
        self._token_truncator: Callable[[str, int, bool], str] | None = None

    def use_tokenizer(
        self,
        counter: Callable[[str], int],
        truncator: Callable[[str, int, bool], str],
    ) -> None:
        self._token_counter = counter
        self._token_truncator = truncator

    def build(self, session_id: UUID | str, query: str) -> ContextBundle:
        messages = self.store.messages(session_id)
        current = messages[-1]
        history = tuple(m for m in messages[:-1] if m.created_at < current.created_at)
        recent = self._recent_window((*history, current))
        previous_user = [item.content for item in history if item.role == "user"][-2:]
        retrieval_query = "\n".join([*previous_user, query])
        recent_ids = {item.message_id for item in recent}
        excluded = {
            chunk.chunk_id
            for chunk in self.store.all_chunks()
            if set(chunk.message_ids) <= recent_ids
        }
        memories = self.retriever.retrieve(
            retrieval_query, excluded_chunk_ids={str(i) for i in excluded}
        )
        return self.build_from_memories(query, memories, recent)

    def build_from_memories(
        self,
        query: str,
        memories: tuple[RetrievedMemory, ...],
        recent: tuple[ConversationMessage, ...] = (),
    ) -> ContextBundle:
        current = recent[-1] if recent else None
        visible = {m.message_id: m for m in recent[:-1]}
        sources = self.store.messages_by_id({i for m in memories for i in m.chunk.message_ids})
        ranked: dict[UUID, RetrievedMemory] = {}
        spans: dict[UUID, list[tuple[int, int]]] = {}
        for memory in memories:
            for key in memory.chunk.message_ids:
                m = sources.get(key)
                if not m or key in visible:
                    continue
                if current and m.created_at >= current.created_at:
                    continue
                ranked.setdefault(key, memory)
                chunk = memory.chunk
                start, stop = 0, len(m.content)
                if len(chunk.message_ids) == 1 and m.content not in chunk.text:
                    start = chunk.start_offset
                    stop = min(chunk.end_offset, len(m.content))
                spans.setdefault(key, []).append((start, stop))

        # Keep the highest-ranked excerpt and join adjacent or overlapping pieces.
        for key, parts in spans.items():
            left, right = parts[0]
            for start, stop in sorted(parts, reverse=True):
                if start <= right and stop >= left:
                    left = min(left, start)
            for start, stop in sorted(parts):
                if start <= right and stop >= left:
                    right = max(right, stop)
            content = sources[key].content[left:right]
            sources[key] = sources[key].model_copy(update={"content": content})
            spans[key] = [(left, right)]

        def turn(m: ConversationMessage, local: bool) -> Turn:
            return Turn(
                str(m.message_id),
                str(m.session_id),
                m.sequence,
                m.role,
                m.content,
                m.created_at,
                local,
            )

        def fit(candidates: list[Turn], budget: int) -> list[Turn]:
            result = []
            for item in candidates:
                # Include the header and separator before spending the remaining budget.
                header = replace(item, content="").render(len(sources) + len(recent) + 1)
                room = budget - self._tokens(header + "\n\n")
                if room <= 0:
                    continue
                if self._tokens(item.content) > room:
                    item = replace(
                        item, content=self._truncate(item.content, room, keep_end=item.recent)
                    )
                cost = self._tokens(item.render(len(sources) + len(recent) + 1) + "\n\n")
                if item.content.strip() and cost <= budget:
                    result.append(item)
                    budget -= cost
            return result

        query_cost = self._tokens(query) if current else 0
        local = fit(
            [turn(m, True) for m in reversed(recent[:-1])],
            self.config.recent_token_budget - query_cost,
        )
        past = fit([turn(sources[k], False) for k in ranked], self.config.token_budget)
        ordered = chronological(past + local)
        selected = []
        kept = []
        for number, item in enumerate(ordered, 1):
            key = UUID(item.id)
            if item.recent:
                kept.append(visible[key].model_copy(update={"content": item.content}))
                continue
            original = ranked[key]
            chunk = original.chunk.model_copy(
                update={
                    "message_ids": (key,),
                    "created_at": sources[key].created_at,
                    "text": item.content,
                    "start_offset": spans[key][0][0],
                    "end_offset": spans[key][0][0] + len(item.content),
                    "token_count": self._tokens(item.content),
                }
            )
            selected.append(
                original.model_copy(update={"chunk": chunk, "evidence_id": f"D{number}"})
            )
        if current:
            kept.append(current)
        return ContextBundle(
            query=query,
            recent_messages=tuple(kept),
            memories=tuple(selected),
            rendered_context=render(ordered),
            timeline_ids=tuple(UUID(t.id) for t in ordered),
            visible_texts=tuple(t.content for t in ordered),
            memory_tokens=self._tokens(render(past)) if past else 0,
            recent_tokens=query_cost + (self._tokens(render(local)) if local else 0),
            token_budget=self.config.token_budget,
        )

    def _recent_window(
        self,
        messages: tuple[ConversationMessage, ...],
    ) -> tuple[ConversationMessage, ...]:
        selected: list[ConversationMessage] = []
        used = 0
        for message in reversed(messages):
            tokens = self._tokens(message.content)
            remaining = self.config.recent_token_budget - used
            if remaining <= 0:
                break
            if tokens > remaining:
                excerpt = self._truncate(message.content, remaining, keep_end=True)
                selected.append(message.model_copy(update={"content": excerpt}))
                used += self._tokens(excerpt)
                break
            selected.append(message)
            used += tokens
        return tuple(reversed(selected))

    def _tokens(self, text: str) -> int:
        if self._token_counter is not None:
            return max(1, self._token_counter(text))
        return max(1, (len(text) + self.config.chars_per_token - 1) // self.config.chars_per_token)

    def _truncate(self, text: str, max_tokens: int, *, keep_end: bool) -> str:
        if self._token_truncator is not None:
            return self._token_truncator(text, max_tokens, keep_end)
        characters = max_tokens * self.config.chars_per_token
        return text[-characters:] if keep_end else text[:characters]
