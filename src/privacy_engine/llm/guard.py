"""High-level LLM helpers for chat messages, tool calls, RAG chunks, and streaming."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import json

from ..engine import PrivacyEngine
from ..policy import Policy
from ..session import Protected, Receipt, Session
from ..types import ProtectionError
from .stream import StreamRestorer


@dataclass(frozen=True, slots=True, repr=False)
class ProtectedMessages:
    """Protected chat message array plus session receipts for safe restoration."""

    messages: list[dict]
    receipts: tuple[Receipt, ...]
    session: Session
    blocked_count: int


def _allow_local_display(check) -> bool:
    return check.purpose == "display"


class LLMGuard:
    """Ergonomic context manager for protecting LLM chats, RAG chunks, and tool calls.

    Shares one ephemeral ``Session`` across all calls inside the ``with`` block so
    entities receive consistent pseudonyms across turns and documents.
    """

    def __init__(
        self,
        engine: PrivacyEngine | None = None,
        *,
        policy=None,
        model: str = "rules",
        threads: int = 1,
        principal: str = "local",
        purpose: str = "display",
        ttl: int = 600,
        max_requests: int = 64,
        authorise=None,
    ):
        self._principal = principal
        self._purpose = purpose
        if engine is not None and (model != "rules" or threads != 1):
            raise ValueError("Pass either engine or model/threads, not both")
        if engine is None:
            resolved_policy = Policy.preset("llm") if policy is None else Policy.parse(policy)
            auth = _allow_local_display if authorise is None else authorise
            self.engine = PrivacyEngine(
                policy=resolved_policy, model=model, threads=threads, authorise=auth
            )
        else:
            self.engine = engine
            if authorise is not None and engine._authorise is None:
                engine._authorise = authorise
        self._ttl = ttl
        self._max_requests = max_requests
        self._session: Session | None = None

    @property
    def session(self) -> Session:
        if self._session is None:
            self._session = self.engine.session(
                principal=self._principal,
                ttl=self._ttl,
                max_requests=self._max_requests,
            )
        return self._session

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self) -> LLMGuard:
        _ = self.session
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def protect_messages(
        self,
        messages: Sequence[Mapping],
        *,
        protect_system: bool = False,
    ) -> ProtectedMessages:
        """Protect OpenAI/Anthropic-style chat message arrays inside one session.

        Handles string ``content``, list-of-block ``content`` (``{"type": "text", "text": ...}``),
        and OpenAI ``tool_calls`` JSON argument strings.
        """
        session = self.session
        out: list[dict] = []
        receipts: list[Receipt] = []
        blocked = 0

        for msg in messages:
            if not isinstance(msg, Mapping):
                raise ProtectionError("Each chat message must be a mapping")
            copied = dict(msg)
            role = copied.get("role")
            if role == "system" and not protect_system:
                out.append(copied)
                continue

            content = copied.get("content")
            if type(content) is str and content:
                res = self.engine.protect(content, session=session, principal=self._principal)
                if not res.allowed:
                    raise ProtectionError(f"Message withheld: {res.audit.reason}")
                copied["content"] = res.require()
                receipts.append(res.request)
                blocked += len(res.audit.actions)
            elif type(content) is list:
                new_blocks = []
                for block in content:
                    if isinstance(block, Mapping) and block.get("type") == "text" and type(block.get("text")) is str:
                        bcopy = dict(block)
                        if bcopy["text"]:
                            res = self.engine.protect(bcopy["text"], session=session, principal=self._principal)
                            if not res.allowed:
                                raise ProtectionError(f"Content block withheld: {res.audit.reason}")
                            bcopy["text"] = res.require()
                            receipts.append(res.request)
                            blocked += len(res.audit.actions)
                        new_blocks.append(bcopy)
                    else:
                        new_blocks.append(block)
                copied["content"] = new_blocks

            tool_calls = copied.get("tool_calls")
            if type(tool_calls) is list:
                new_calls = []
                for tc in tool_calls:
                    if not isinstance(tc, Mapping):
                        new_calls.append(tc)
                        continue
                    tcopy = dict(tc)
                    fn = tcopy.get("function")
                    if isinstance(fn, Mapping) and "arguments" in fn:
                        fcopy = dict(fn)
                        raw_args = fcopy["arguments"]
                        if type(raw_args) is str and raw_args.strip():
                            parsed = json.loads(raw_args)
                            res = self.engine.protect_dict(parsed, session=session, principal=self._principal)
                            if not res.allowed:
                                raise ProtectionError(f"Tool arguments withheld: {res.audit.reason}")
                            fcopy["arguments"] = res.require()
                            receipts.append(res.request)
                            blocked += len(res.audit.actions)
                        elif type(raw_args) in (dict, list):
                            res = self.engine.protect_dict(raw_args, session=session, principal=self._principal)
                            if not res.allowed:
                                raise ProtectionError(f"Tool arguments withheld: {res.audit.reason}")
                            fcopy["arguments"] = json.loads(res.require())
                            receipts.append(res.request)
                            blocked += len(res.audit.actions)
                        tcopy["function"] = fcopy
                    new_calls.append(tcopy)
                copied["tool_calls"] = new_calls

            out.append(copied)

        return ProtectedMessages(out, tuple(receipts), session, blocked)

    def protect_chunks(self, chunks: Sequence[str]) -> list[Protected]:
        """Protect RAG document chunks sharing one session for consistent pseudonyms."""
        session = self.session
        results: list[Protected] = []
        for chunk in chunks:
            res = self.engine.protect(chunk, session=session, principal=self._principal)
            if not res.allowed:
                raise ProtectionError(f"Chunk withheld: {res.audit.reason}")
            results.append(res)
        return results

    def protect_tool_call(self, tool_name: str, arguments: dict | list) -> Protected:
        """Protect structured tool-call arguments without requiring a rigid schema."""
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ProtectionError("Tool name must be a non-empty string")
        res = self.engine.protect_dict(arguments, session=self.session, principal=self._principal)
        if not res.allowed:
            raise ProtectionError(f"Tool call withheld: {res.audit.reason}")
        return res

    def restore_text(
        self,
        text: str,
        *,
        receipt: Receipt,
        references: str = "any",
        on_new_findings: str = "mask",
        allow_unreferenced: bool = True,
    ) -> str:
        """Safely restore pseudonyms in an LLM text reply (supports reordering & repeats)."""
        return self.engine.restore(
            text,
            session=self.session,
            request=receipt,
            principal=self._principal,
            purpose=self._purpose,
            references=references,
            on_new_findings=on_new_findings,
            allow_unreferenced=allow_unreferenced,
        )

    def stream_restore(
        self,
        chunks: Iterator[str],
        *,
        receipt: Receipt,
        references: str = "any",
        on_new_findings: str = "mask",
        allow_unreferenced: bool = True,
        buffer_chars: int = 256,
    ) -> Iterator[str]:
        """Yield safely restored chunks from a streaming LLM text iterator."""
        restorer = StreamRestorer(
            self.engine,
            self.session,
            receipt,
            principal=self._principal,
            purpose=self._purpose,
            references=references,
            on_new_findings=on_new_findings,
            allow_unreferenced=allow_unreferenced,
            buffer_chars=buffer_chars,
        )
        for chunk in chunks:
            emitted = restorer.feed(chunk)
            if emitted:
                yield emitted
        tail = restorer.flush()
        if tail:
            yield tail
