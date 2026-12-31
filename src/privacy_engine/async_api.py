"""Async wrappers for PrivacyEngine and LLMGuard using bounded thread offload."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from .engine import PrivacyEngine
from .llm.guard import LLMGuard, ProtectedMessages
from .session import Protected, Receipt


class AsyncPrivacyEngine:
    """Non-blocking asyncio facade over a local CPU ``PrivacyEngine``."""

    def __init__(self, engine: PrivacyEngine | None = None, *, max_concurrency: int = 4, **engine_kwargs):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.engine = engine if engine is not None else PrivacyEngine(**engine_kwargs)
        self._sem = asyncio.Semaphore(max_concurrency)

    async def protect(
        self,
        text: str,
        *,
        session=None,
        principal: str = "local",
    ) -> Protected:
        async with self._sem:
            return await asyncio.to_thread(
                self.engine.protect, text, session=session, principal=principal
            )

    async def protect_dict(
        self,
        payload: Any,
        *,
        session=None,
        principal: str = "local",
        skip_keys: frozenset[str] | set[str] = frozenset(),
    ) -> Protected:
        async with self._sem:
            return await asyncio.to_thread(
                self.engine.protect_dict, payload, session=session, principal=principal, skip_keys=skip_keys
            )

    async def protect_batch(
        self,
        texts: Sequence[str],
        *,
        session=None,
        principal: str = "local",
        max_workers: int = 1,
    ) -> list[Protected]:
        async with self._sem:
            return await asyncio.to_thread(
                self.engine.protect_batch,
                texts,
                session=session,
                principal=principal,
                max_workers=max_workers,
            )

    async def restore(self, text: str, **kwargs) -> str:
        async with self._sem:
            return await asyncio.to_thread(self.engine.restore, text, **kwargs)


class AsyncLLMGuard:
    """Non-blocking asyncio facade over ``LLMGuard``."""

    def __init__(self, guard: LLMGuard | None = None, *, max_concurrency: int = 4, **guard_kwargs):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.guard = guard if guard is not None else LLMGuard(**guard_kwargs)
        self._sem = asyncio.Semaphore(max_concurrency)

    async def __aenter__(self) -> AsyncLLMGuard:
        return self

    async def __aexit__(self, *_exc) -> None:
        self.guard.close()

    def close(self) -> None:
        self.guard.close()

    async def protect_messages(self, messages: Sequence[Mapping[str, Any]]) -> ProtectedMessages:
        async with self._sem:
            return await asyncio.to_thread(self.guard.protect_messages, messages)

    async def protect_tool_call(self, name: str, arguments: Mapping[str, Any]) -> Protected:
        async with self._sem:
            return await asyncio.to_thread(self.guard.protect_tool_call, name, arguments)

    async def restore_text(self, text: str, *, receipt: Receipt, **kwargs) -> str:
        async with self._sem:
            return await asyncio.to_thread(self.guard.restore_text, text, receipt=receipt, **kwargs)

    async def stream_restore(
        self,
        chunks: AsyncIterator[str],
        *,
        receipt: Receipt,
        references: str = "any",
        on_new_findings: str = "mask",
        allow_unreferenced: bool = True,
        buffer_chars: int = 256,
    ) -> AsyncIterator[str]:
        from .llm.stream import StreamRestorer

        restorer = StreamRestorer(
            self.guard.engine,
            self.guard.session,
            receipt,
            principal=self.guard._principal,
            purpose=self.guard._purpose,
            references=references,
            on_new_findings=on_new_findings,
            allow_unreferenced=allow_unreferenced,
            buffer_chars=buffer_chars,
        )
        async for chunk in chunks:
            async with self._sem:
                piece = await asyncio.to_thread(restorer.feed, chunk)
            if piece:
                yield piece
        async with self._sem:
            tail = await asyncio.to_thread(restorer.flush)
        if tail:
            yield tail
