"""In-process stand-in for the Supermemory v5 routes the adapter uses. Synthetic data only."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json

from aiohttp import web
from aiohttp.test_utils import TestServer

CHUNK = 900
FIELDS = {
    "document": {"id", "content", "dreaming", "date", "metadata", "supportingContext"},
    "delete": {"ids"},
    "search": {"query", "searchMode", "limit", "threshold"},
    "profile": {"buckets"},
    "profile/buckets": {"buckets"},
    "list/memories": {"include", "filter"},
    "list/documents": {"filter", "include"},
}


class FakeSupermemory:
    def __init__(self):
        self.documents: dict[tuple[str, str], dict] = {}
        self.memories: list[dict] = []
        self.buckets: dict[str, dict] = {}
        self.requests: list[tuple[str, str, dict | None]] = []
        self.authorization: set[str | None] = set()
        self.erases_memories = False
        self.unprocessed: set[str] = set()
        self.fail: dict[str, list[int]] = {}
        self.delay: dict[str, float] = {}
        self.loses_replies = 0
        self._clock = datetime(2027, 1, 1, tzinfo=timezone.utc)

    def bodies(self, operation: str) -> list[dict]:
        return [body for name, _, body in self.requests if name == operation]

    def wire(self) -> str:
        return json.dumps(self.requests)

    def remember(self, scope: str, note_id: str, memory: str, bucket: str | None = None) -> None:
        self.memories.append({"scope": scope, "memory": memory, "bucket": bucket, "forgotten": False,
                              "metadata": {"note_id": note_id}})

    async def handle(self, request: web.Request) -> web.Response:
        scope, path = request.match_info["scope"], request.match_info["path"]
        body = json.loads(await request.text() or "null")
        operation = "get" if request.method == "GET" else "delete" if request.method == "DELETE" else path
        self.requests.append((operation, scope, body))
        self.authorization.add(request.headers.get("Authorization"))
        await asyncio.sleep(self.delay.get(operation, 0))
        if self.fail.get(operation):
            return web.json_response({"error": "synthetic"}, status=self.fail[operation].pop(0))
        if operation != "get" and not set(body or {}) <= FIELDS[operation]:
            return web.json_response({"error": "unknown field"}, status=400)
        return getattr(self, "_" + operation.replace("/", "_"))(request, scope, body)

    def _get(self, request, scope, body):
        document = self.documents.get((scope, request.match_info["path"].removeprefix("document/")))
        if document is None:
            return web.json_response({"error": "not found"}, status=404)
        return web.json_response({**document, "system": {"createdAt": document["createdAt"]}})

    def _document(self, request, scope, body):
        known = (scope, body["id"]) in self.documents
        self._clock += timedelta(minutes=1)
        self.documents.setdefault((scope, body["id"]), {**body, "createdAt": self._clock.isoformat()})
        if not known:
            self.remember(scope, body["id"], body["content"])
        if self.loses_replies:
            self.loses_replies -= 1
            request.transport.close()
        return web.json_response({"id": body["id"], "status": "queued"})

    def _delete(self, request, scope, body):
        errors = []
        for note_id in body["ids"]:
            if self.documents.pop((scope, note_id), None) is None:
                errors.append({"id": note_id, "error": "Document not found"})
            mine = [m for m in self.memories if m["scope"] == scope and m["metadata"]["note_id"] == note_id]
            for memory in mine:
                memory["forgotten"] = True
                if self.erases_memories:
                    self.memories.remove(memory)
        return web.json_response({"count": len(body["ids"]) - len(errors), "errors": errors})

    def _search(self, request, scope, body):
        results = [{"id": note_id, "chunk": document["content"][start:start + CHUNK], "similarity": 0.6,
                    "metadata": {**document["metadata"], "temporalContext": {"documentDate": document.get("date")}}}
                   for (owner, note_id), document in self.documents.items() if owner == scope
                   for start in reversed(range(0, len(document["content"]), CHUNK))]
        if body["searchMode"] == "hybrid":
            results = [{"id": "memory", "memory": memory["memory"], "similarity": 0.7, "metadata": memory["metadata"]}
                       for memory in self.memories
                       if memory["scope"] == scope and memory["bucket"] and not memory["forgotten"]] + results
        return web.json_response({"results": results[:body["limit"]]})

    def _profile(self, request, scope, body):
        buckets = {"preferences": []}
        for memory in self.memories:
            if memory["scope"] == scope and memory["bucket"] and not memory["forgotten"]:
                buckets.setdefault(memory["bucket"], []).append({"id": "memory", "memory": memory["memory"]})
        return web.json_response({"profile": {"static": [], "dynamic": [], "buckets": buckets}})

    def _profile_buckets(self, request, scope, body):
        if not any(owner == scope for owner, _ in self.documents):
            return web.json_response({"error": "not found"}, status=404)
        self.buckets[scope] = body["buckets"]
        return web.json_response({"buckets": body["buckets"]})

    def _list_documents(self, request, scope, body):
        assert request.query["sort"] == "createdAt" and request.query["order"] == "desc"
        mine = sorted(((d["createdAt"], note_id, d) for (owner, note_id), d in self.documents.items() if owner == scope),
                      reverse=True)
        assert body == {"include": {"content": True}}
        return web.json_response({"documents": [
            {"id": note_id, "summary": "rewritten", "metadata": d["metadata"], "system": {"createdAt": d["createdAt"]},
             "content": None if note_id in self.unprocessed else d["content"]}
            for _, note_id, d in mine[:int(request.query["limit"])]]})

    def _list_memories(self, request, scope, body):
        limit, page = int(request.query["limit"]), int(request.query["page"])
        mine = [m for m in self.memories if m["scope"] == scope and not body.get("filter")]
        shown = mine[(page - 1) * limit:page * limit]
        return web.json_response({
            "memories": [{"id": "memory", "memory": m["memory"], "isForgotten": m["forgotten"],
                          "metadata": m["metadata"]} for m in shown],
            "pagination": {"currentPage": page, "hasMore": page * limit < len(mine)},
        })


@asynccontextmanager
async def running_supermemory(monkeypatch):
    fake = FakeSupermemory()
    app = web.Application()
    app.router.add_route("*", "/ns/{scope}/{path:.+}", fake.handle)
    async with TestServer(app) as server:
        monkeypatch.setattr("src.caller_memory.supermemory.ORIGIN", str(server.make_url("")).rstrip("/"))
        yield fake
