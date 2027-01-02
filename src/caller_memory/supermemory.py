"""Caller memory in Supermemory. One namespace per verified caller, one document per note or call recap."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date
import re
from typing import Mapping
from urllib.parse import quote

import aiohttp

from .base import Note, ProviderError

ORIGIN = "https://api.supermemory.ai"
_SCOPE = re.compile(r"[A-Za-z0-9_-]{1,100}")
_PAGE = 100


@dataclass(frozen=True)
class Memory:
    date: str
    text: str = field(repr=False)


@dataclass(frozen=True)
class CallerNotes:
    buckets: dict[str, list[str]] = field(repr=False)
    last_calls: list[Memory] = field(repr=False)


class SupermemoryProvider:
    name = "supermemory"

    def __init__(self, api_key: str, *, buckets: Mapping[str, str] | None = None, about: str = "",
                 timeout: float = 3.0):
        self._api_key, self._buckets, self._about = api_key, dict(buckets or {}), about
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._http: aiohttp.ClientSession | None = None

    async def save(self, scope: str, note: Note) -> None:
        body = {"id": note.note_id, "content": note.text, "dreaming": "instant", "date": date.today().isoformat(),
                "metadata": {"note_id": note.note_id, "source": "ava"}}
        if self._about:
            body["supportingContext"] = self._about
        await self._request("POST", scope, "document", body)

    async def search(self, scope: str, query: str, limit: int) -> list[Note]:
        if limit < 1:
            return []
        found = await self._search(scope, query, "chunks", limit)
        return [Note(item["metadata"]["note_id"], item["chunk"]) for item in found
                if isinstance(item.get("chunk"), str) and isinstance(item["metadata"].get("note_id"), str)]

    async def delete(self, scope: str, note_id: str) -> bool:
        await self._request("DELETE", scope, "document", {"ids": [note_id]})
        try:
            await self._request("GET", scope, f"document/{quote(note_id, safe='')}")
            return False
        except ProviderError as error:
            if error.code != "not_found":
                raise
        page = 1
        while True:
            listed = await self._request("POST", scope, f"list/memories?limit={_PAGE}&page={page}",
                                         {"include": {"forgotten": True}})
            memories, pagination = listed.get("memories"), listed.get("pagination")
            if not isinstance(memories, list) or not isinstance(pagination, dict):
                raise ProviderError("provider_unavailable", outcome_known=False)
            if any(_metadata(memory).get("note_id") == note_id for memory in memories):
                return False
            if pagination.get("hasMore") is not True:
                return True
            page += 1

    async def recall(self, scope: str, query: str, limit: int) -> list[Memory]:
        found = await self._search(scope, query, "hybrid", limit)
        memories = []
        for item in found:
            text = item.get("memory") or item.get("chunk")
            if _has_text(text):
                when = item["metadata"].get("temporalContext")
                said = when.get("documentDate") if isinstance(when, dict) else None
                memories.append(Memory(_day(said), text))
        return memories

    async def profile(self, scope: str) -> CallerNotes:
        profile, last_calls = await asyncio.gather(
            self._request("POST", scope, "profile", {}), self._last_calls(scope),
        )
        try:
            saved = profile["profile"]["buckets"]
            buckets = {name: [memory["memory"] for memory in saved.get(name) or [] if _has_text(memory["memory"])]
                       for name in self._buckets}
        except (KeyError, TypeError, AttributeError):
            raise ProviderError("provider_unavailable", outcome_known=False) from None
        return CallerNotes({name: found for name, found in buckets.items() if found}, last_calls)

    async def _last_calls(self, scope: str) -> list[Memory]:
        recent = await self._request("POST", scope, "list/documents?limit=3&sort=createdAt&order=desc",
                                     {"include": {"content": True}})
        try:
            return [Memory(_day(document["system"]["createdAt"]), document["content"])
                    for document in recent["documents"] if _has_text(document["content"])][:2]
        except (KeyError, TypeError):
            raise ProviderError("provider_unavailable", outcome_known=False) from None

    async def set_buckets(self, scope: str) -> None:
        if self._buckets:
            await self._request("PUT", scope, "profile/buckets", {"buckets": self._buckets})

    async def close(self) -> None:
        if self._http is not None:
            await self._http.close()

    async def _search(self, scope: str, query: str, mode: str, limit: int) -> list[dict]:
        found = (await self._request("POST", scope, "search", {
            "query": query, "searchMode": mode, "limit": limit, "threshold": 0,
        })).get("results")
        if not isinstance(found, list):
            raise ProviderError("provider_unavailable", outcome_known=False)
        return [{**item, "metadata": _metadata(item)} for item in found if isinstance(item, dict)]

    async def _request(self, method: str, scope: str, path: str, body: dict | None = None) -> dict:
        if not _SCOPE.fullmatch(scope):
            raise ProviderError("invalid_scope", outcome_known=True)
        if self._http is None:
            self._http = aiohttp.ClientSession(
                timeout=self._timeout, headers={"Authorization": f"Bearer {self._api_key}"},
                connector=aiohttp.TCPConnector(keepalive_timeout=300),
            )
        try:
            async with self._http.request(method, f"{ORIGIN}/ns/{scope}/{path}", json=body,
                                          allow_redirects=False) as response:
                status = response.status
                payload = await response.json(content_type=None) if status == 200 else None
        except aiohttp.ClientConnectorError:
            raise ProviderError("provider_unavailable", outcome_known=True) from None
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            raise ProviderError("provider_unavailable", outcome_known=False) from None
        if status == 404:
            raise ProviderError("not_found", outcome_known=True)
        if status in (401, 403):
            raise ProviderError("key_rejected", outcome_known=True)
        if status == 409:
            raise ProviderError("name_taken", outcome_known=True)
        if status == 429:
            raise ProviderError("rate_limited", outcome_known=True)
        if 400 <= status < 500 and status != 408:
            raise ProviderError("provider_rejected", outcome_known=True)
        if not isinstance(payload, dict):
            raise ProviderError("provider_unavailable", outcome_known=False)
        return payload


def _metadata(item) -> dict:
    metadata = item.get("metadata") if isinstance(item, dict) else None
    return metadata if isinstance(metadata, dict) else {}


def _has_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _day(value) -> str:
    return value[:10] if isinstance(value, str) else ""
