"""The Supermemory provider against an in-process server. No network, key or caller data."""

import json

import pytest
import pytest_asyncio

from src.caller_memory.base import Note, ProviderError
from src.caller_memory.supermemory import Memory, SupermemoryProvider
from tests.caller_memory.fake_supermemory import running_supermemory

pytestmark = pytest.mark.asyncio
SCOPE = "caller_" + "a" * 64
BUCKETS = {"caller_preferences": "How the caller likes things done.", "open_issues": "What is not finished."}


@pytest_asyncio.fixture
async def server(monkeypatch):
    async with running_supermemory(monkeypatch) as fake:
        yield fake


@pytest_asyncio.fixture
async def provider(server):
    adapter = SupermemoryProvider("synthetic-key", buckets=BUCKETS, about="Calls to a heating company.", timeout=0.5)
    yield adapter
    await adapter.close()


async def test_a_note_is_saved_as_one_document_in_the_callers_namespace(server, provider):
    await provider.save(SCOPE, Note("call-1", "Mornings only."))
    operation, scope, body = server.requests[0]
    assert (operation, scope) == ("document", SCOPE)
    assert body.pop("date")
    assert body == {"id": "call-1", "content": "Mornings only.", "dreaming": "instant",
                    "supportingContext": "Calls to a heating company.",
                    "metadata": {"note_id": "call-1", "source": "ava"}}
    assert server.authorization == {"Bearer synthetic-key"}


async def test_a_forgotten_memory_that_still_holds_text_is_not_reported_as_deleted(server, provider):
    await provider.save(SCOPE, Note("call-1", "Mornings only."))
    assert await provider.delete(SCOPE, "call-1") is False
    assert server.memories[0]["forgotten"] is True
    server.erases_memories = True
    assert await provider.delete(SCOPE, "call-1") is True
    assert all("filter" not in body for body in server.bodies("list/memories"))


async def test_leftovers_beyond_the_first_page_still_count(server, provider):
    for number in range(120):
        server.remember(SCOPE, f"other-{number}", "Something else.")
    server.remember(SCOPE, "call-1", "Mornings only.")
    server.memories[-1]["forgotten"] = True
    assert await provider.delete(SCOPE, "call-1") is False


@pytest.mark.parametrize("status, code, known", [
    (400, "provider_rejected", True), (401, "key_rejected", True), (403, "key_rejected", True),
    (404, "not_found", True), (408, "provider_unavailable", False), (429, "rate_limited", True),
    (302, "provider_unavailable", False), (500, "provider_unavailable", False), (503, "provider_unavailable", False),
])
async def test_only_a_definite_refusal_is_a_known_outcome(server, provider, status, code, known):
    server.fail["document"] = [status]
    with pytest.raises(ProviderError) as caught:
        await provider.save(SCOPE, Note("call-1", "private text"))
    assert (caught.value.code, caught.value.outcome_known) == (code, known)
    assert "private" not in repr(caught.value)


async def test_a_lost_reply_or_timeout_is_unknown_and_repeating_the_save_is_harmless(server, provider):
    server.loses_replies = 1
    with pytest.raises(ProviderError) as caught:
        await provider.save(SCOPE, Note("call-1", "Mornings only."))
    assert caught.value.outcome_known is False
    await provider.save(SCOPE, Note("call-1", "Mornings only."))
    assert await provider.search(SCOPE, "mornings", 5) == [Note("call-1", "Mornings only.")]
    server.delay["document"] = 1
    with pytest.raises(ProviderError) as caught:
        await provider.save(SCOPE, Note("call-2", "Email."))
    assert caught.value.outcome_known is False


async def test_an_unreachable_service_is_a_known_outcome(monkeypatch):
    monkeypatch.setattr("src.caller_memory.supermemory.ORIGIN", "http://127.0.0.1:1")
    provider = SupermemoryProvider("synthetic-key")
    with pytest.raises(ProviderError) as caught:
        await provider.save(SCOPE, Note("call-1", "Mornings only."))
    assert caught.value.outcome_known is True
    await provider.close()


async def test_profile_returns_configured_buckets_and_the_last_two_calls_in_full(server, provider):
    long_recap = "Boiler visit booked. " * 60
    for number, text in enumerate(("First call.", "Second call.", long_recap)):
        await provider.save(SCOPE, Note(f"call-{number}", text))
    server.remember(SCOPE, "call-0", "Mornings only.", "caller_preferences")
    server.remember(SCOPE, "call-0", "Not asked for.", "somebody_elses_bucket")
    server.remember("caller_other", "call-9", "Another caller.", "caller_preferences")
    profile = await provider.profile(SCOPE)
    assert profile.buckets == {"caller_preferences": ["Mornings only."]}
    assert profile.last_calls == [Memory("2027-01-01", long_recap), Memory("2027-01-01", "Second call.")]
    assert "Mornings" not in repr(profile) and "Boiler" not in repr(profile.last_calls)


async def test_a_recap_that_is_still_being_processed_does_not_hide_the_earlier_ones(server, provider):
    for number, text in enumerate(("First call.", "Second call.", "Third call.")):
        await provider.save(SCOPE, Note(f"call-{number}", text))
    server.unprocessed.add("call-2")
    server.remember(SCOPE, "call-0", "Mornings only.", "caller_preferences")
    profile = await provider.profile(SCOPE)
    assert [memory.text for memory in profile.last_calls] == ["Second call.", "First call."]
    assert profile.buckets == {"caller_preferences": ["Mornings only."]}


async def test_a_first_time_caller_has_an_empty_profile(provider):
    profile = await provider.profile(SCOPE)
    assert profile.buckets == {} and profile.last_calls == []


async def test_recall_returns_memories_and_recap_text_with_dates(server, provider):
    await provider.save(SCOPE, Note("call-1", "Boiler visit booked, side gate."))
    server.remember(SCOPE, "call-1", "Use the side gate.", "caller_preferences")
    found = await provider.recall(SCOPE, "side gate", 4)
    assert [memory.text for memory in found] == ["Use the side gate.", "Boiler visit booked, side gate."]
    assert found[0].date == "" and len(found[1].date) == 10
    assert server.bodies("search")[-1] == {"query": "side gate", "searchMode": "hybrid", "limit": 4, "threshold": 0}


async def test_malformed_answers_are_errors_not_empty_results(server, provider, monkeypatch):
    from aiohttp import web

    for reply in ({}, {"results": None}, {"profile": {"buckets": []}}, {"documents": [{}]}, []):
        for operation in ("_search", "_profile", "_list_documents", "_list_memories"):
            monkeypatch.setattr(server, operation, lambda *_, reply=reply: web.json_response(reply))
        for call in (provider.search(SCOPE, "x", 3), provider.recall(SCOPE, "x", 3), provider.profile(SCOPE),
                     provider.delete(SCOPE, "call-1")):
            with pytest.raises(ProviderError):
                await call


@pytest.mark.parametrize("scope", ["", "../other", "a/b", "a b", "a?x=1"])
async def test_a_scope_that_could_change_the_path_is_refused(server, provider, scope):
    with pytest.raises(ProviderError):
        await provider.search(scope, "x", 3)
    assert server.requests == []


async def test_note_ids_cannot_change_the_path(server, provider):
    assert await provider.delete(SCOPE, "../../ns/other?x=1") is True
    assert {scope for _, scope, _ in server.requests} == {SCOPE}
    assert json.dumps(server.bodies("delete")) == '[{"ids": ["../../ns/other?x=1"]}]'
