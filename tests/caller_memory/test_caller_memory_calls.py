"""Caller memory across synthetic calls: verify, profile buckets, search, hang up, recap. No network or caller data."""

import asyncio
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from src.caller_memory.base import memory_scope
from src.caller_memory.call import QUOTED, clean_recap
from src.core.caller_identity import AccessRequest, CallerIdentity, Requirement, Trust, VerificationPolicy
from src.core.models import CallSession
from src.core.session_store import SessionStore
from src.post_call_summary import SummaryGenerationResult
from src.tools.business.search_memory import SearchMemoryTool, connect_caller_memory
from src.tools.caller_access import CallerAccess, ToolAccess
from src.tools.context import ToolExecutionContext
from src.tools.execution_history import execute_in_call_tool, record_in_call_tool_result
from src.tools.registry import ToolRegistry
from src.tools.runtime_config import ToolRuntimeGeneration
from tests.caller_memory.fake_supermemory import running_supermemory

pytestmark = pytest.mark.asyncio
KEY = "synthetic-scope-key-" + "0" * 20
MAYA = CallerIdentity("northside", "subject-maya", Trust.PIN)
SAM = CallerIdentity("northside", "subject-sam", Trust.PIN)
SCOPE = memory_scope(KEY.encode(), MAYA)
CONFIG = {"enabled": True, "summary_provider": "openai_llm"}
RECAP = "The caller's boiler loses pressure. A visit is booked for 2027-01-06 at 9 AM. Use the side gate."


class Call:
    opened: list = []

    def __init__(self, name, *, config=CONFIG, tools=("search_memory",), verifier=True, takes_context=True,
                 rule=VerificationPolicy(), candidate=None):
        self.store, self.shared, self.is_current = SessionStore(), [], AsyncMock(return_value=True)
        self.in_model, self.rule, self.candidate = None, rule, candidate
        self.session = CallSession(name, name, agent_slug="desk", caller_number="+441614960000")
        self.session.start_time = datetime(2027, 1, 4, 12, tzinfo=timezone.utc)
        self.session.tool_runtime_registry = ToolRegistry.isolated()
        self.session.tool_runtime_registry.register(SearchMemoryTool)
        self.session.tool_runtime_generation = ToolRuntimeGeneration(
            1, {}, self.session.tool_runtime_registry, "test", "now", self.access if verifier else None)
        if verifier:
            self.session.caller_access = self.access(self.session)
        self.takes_context, self.searches = takes_context, 0
        connect_caller_memory(self.session, config, list(tools), self.refresh_model)
        self.memory = self.session.caller_memory
        if self.memory is not None:
            self.opened.append(self.memory)
        self.summarize = AsyncMock(return_value=SummaryGenerationResult(text=RECAP, status="ok"))

    def access(self, session):
        return CallerAccess(
            session, tenant="northside", resolve=lambda name, _: ToolAccess(name, True, self.rule, self.candidate),
            is_current=self.is_current, allowed_tools=frozenset({"search_memory"}), ttl_seconds=300,
            challenge_seconds=30,
        )

    async def refresh_model(self):
        text = self.memory.background()
        if not self.takes_context:
            return False
        self.in_model = text
        if text:
            self.shared.append(text)
        return bool(text)

    async def settle(self):
        while self.memory is not None and self.memory._refreshing:
            await asyncio.wait(set(self.memory._refreshing))

    async def verify(self, person=MAYA):
        verification = self.session.caller_access.verification
        policy = VerificationPolicy(True, tool=Requirement.PIN if person.trust is Trust.PIN else Requirement.EXTERNAL)
        verification.revoke()
        request = AccessRequest(self.session.caller_access.scope, "lamp", "lamp", person)
        assert verification.complete(verification.begin(request, policy, permitted=True), request, person, policy,
                                     permitted=True)
        if self.memory is not None and self.memory._loading is not None:
            await asyncio.wait({self.memory._loading})
        await self.settle()

    def says(self, role, text):
        self.session.conversation_history = [*self.session.conversation_history, {"role": role, "content": text}]

    async def search(self, query="boiler visit"):
        if self.searches == 0:
            await self.store.upsert_call(self.session)
        self.searches += 1
        registry = self.session.tool_runtime_registry
        context = ToolExecutionContext(
            call_id=self.session.call_id, expected_session=self.session, session_store=self.store,
            tool_registry=registry, tool_call_id=f"search-{self.searches}",
        )
        return await execute_in_call_tool(registry.get("search_memory"), {"query": query}, context, "search_memory")

    async def hang_up(self):
        self.session.cleanup_in_progress = True
        self.session.retire_caller_access()
        await self.memory.finish(self.summarize)


@pytest_asyncio.fixture
async def server(monkeypatch):
    monkeypatch.setenv("SUPERMEMORY_API_KEY", "synthetic-key")
    monkeypatch.setenv("CALLER_MEMORY_KEY", KEY)
    monkeypatch.setattr("src.caller_memory.call._RETRY_SECONDS", 0)
    async with running_supermemory(monkeypatch) as fake:
        yield fake
        while Call.opened:
            await Call.opened.pop().finish(None)


@pytest_asyncio.fixture
async def returning(server):
    first = Call("first")
    first.says("user", "My boiler loses pressure. Use the side gate.")
    first.says("assistant", "A visit is booked.")
    await first.verify()
    await first.hang_up()
    server.remember(SCOPE, first.session.history_record_id, "Use the side gate.", "caller_preferences")
    return server


async def test_the_next_call_starts_with_profile_buckets_and_the_last_call(returning):
    second = Call("second")
    await second.verify()
    assert len(second.shared) == 1
    label, profile = second.shared[0].split("\n")
    assert label == f"Profile buckets. {QUOTED}"
    assert json.loads(profile) == {"buckets": {"caller_preferences": ["Use the side gate."]},
                                   "last_calls": [{"date": "2027-01-01", "text": RECAP}]}
    await second.verify()
    assert second.in_model == second.shared[0] and len(returning.bodies("profile")) == 2


async def test_a_first_time_caller_gets_nothing_extra(server):
    call = Call("first")
    await call.verify()
    assert call.shared == [] and call.memory.background() is None
    assert (await call.search())["data"] == {"about": "Nothing about this is saved from earlier calls.", "notes": []}


async def test_nothing_is_read_or_saved_without_verification(server):
    call = Call("unverified")
    call.says("user", "It is Maya, you know my number.")
    result = await call.search()
    assert result["status"] == "blocked" and result["error_code"] == "verification_required"
    await call.hang_up()
    call.summarize.assert_not_awaited()
    assert server.requests == [] and call.shared == []


@pytest.mark.parametrize("options", [
    {"config": None}, {"config": {**CONFIG, "enabled": False}}, {"tools": ()}, {"verifier": False},
])
async def test_memory_stays_off_unless_configured_granted_and_verifiable(server, options):
    call = Call("off", **options)
    assert call.memory is None
    assert call.session.tool_runtime_registry.get("search_memory").is_enabled is False
    if call.session.caller_access is not None:
        await call.verify()
    assert server.requests == []


@pytest.mark.parametrize("name, value", [("SUPERMEMORY_API_KEY", ""), ("CALLER_MEMORY_KEY", ""), ("CALLER_MEMORY_KEY", "short")])
async def test_a_missing_or_weak_key_turns_memory_off_without_printing_it(server, monkeypatch, caplog, name, value):
    monkeypatch.setenv(name, value)
    assert Call("off").memory is None
    assert "Caller memory is off" in caplog.text and KEY not in caplog.text and "synthetic-key" not in caplog.text


async def test_search_returns_quoted_notes_and_only_this_callers(returning):
    returning.remember(memory_scope(KEY.encode(), SAM), "other", "Sam owes 90 pounds.", "open_issues")
    call = Call("second")
    await call.verify()
    result = await call.search()
    assert result["status"] == "success" and "message" not in result
    assert result["data"]["about"] == QUOTED and "profile_buckets" not in result["data"]
    assert [note["text"] for note in result["data"]["notes"]] == ["Use the side gate.", RECAP]
    assert "Sam" not in repr(result)


async def test_profile_buckets_come_with_the_first_search_when_the_provider_cannot_take_them(returning):
    call = Call("second", takes_context=False)
    await call.verify()
    assert call.shared == [] and call.memory.background().startswith("Profile buckets.")
    first, second = await call.search(), await call.search()
    assert first["data"]["profile_buckets"]["buckets"] == {"caller_preferences": ["Use the side gate."]}
    assert "profile_buckets" not in second["data"]


async def test_expiry_hides_memory_but_the_recap_is_still_saved(returning):
    call = Call("second", takes_context=False)
    call.says("user", "Can you move the visit?")
    await call.verify()
    assert call.memory.background()
    call.session.caller_access.verification.revoke()
    assert call.memory.background() is None and (await call.search())["status"] == "blocked"
    await call.hang_up()
    assert len(returning.documents) == 2


async def test_a_transfer_hides_memory_and_ends_what_the_recap_covers(returning):
    call = Call("second")
    call.says("user", "My boiler again.")
    await call.verify()
    await call.search()
    assert await call.store.store_deferred_transfer(call.session, {"id": "action", "kind": "transfer"}) == "armed"
    call.says("user", "Somebody else is talking now.")
    await call.settle()
    assert call.memory.background() is None and call.in_model is None
    assert (await call.search())["status"] == "blocked"
    await call.hang_up()
    assert [turn["content"] for turn in call.summarize.await_args.kwargs["conversation_history"]] == ["My boiler again."]


async def test_verifying_again_after_a_cancelled_transfer_restores_memory(returning):
    call = Call("second", takes_context=False)
    await call.verify()
    call.session.revoke_caller_access()
    assert call.memory.background() is None
    call.says("user", "I am back.")
    await call.verify()
    assert call.memory.background() and (await call.search())["status"] == "success"
    await call.hang_up()
    assert call.summarize.await_args.kwargs["conversation_history"][-1]["content"] == "I am back."


@pytest.mark.parametrize("other", [SAM, CallerIdentity("northside", "subject-maya", Trust.EXTERNAL)])
async def test_two_verified_identities_on_one_call_share_nothing_and_save_nothing(returning, other):
    call = Call("second")
    call.says("user", "Hello.")
    await call.verify()
    assert call.in_model
    await call.verify(other)
    assert call.in_model is None and call.memory.background() is None and (await call.search())["status"] == "blocked"
    await call.verify()
    assert (await call.search())["status"] == "blocked"
    await call.hang_up()
    call.summarize.assert_not_awaited()


@pytest.mark.parametrize("rule, candidate, allowed", [
    (VerificationPolicy(True, tool=Requirement.PIN), MAYA, True),
    (VerificationPolicy(True, tool=Requirement.EXTERNAL), MAYA, False),
    (VerificationPolicy(True, agent=Requirement.EXTERNAL), MAYA, False),
    (VerificationPolicy(True, tool=Requirement.PIN), SAM, False),
    (VerificationPolicy(False, tool=Requirement.PIN), MAYA, False),
])
async def test_rules_for_search_memory_also_cover_the_buckets_and_the_recap(returning, rule, candidate, allowed):
    before = len(returning.requests)
    call = Call("second", rule=rule, candidate=candidate)
    call.says("user", "Hello.")
    await call.verify()
    assert bool(call.in_model) is allowed
    if allowed:
        assert (await call.search())["status"] == "success"
    await call.hang_up()
    assert len(returning.documents) == 1 + allowed
    assert allowed or not [request for request in returning.requests[before:] if request[0] in ("search", "document")]


async def test_a_caller_withdrawn_during_the_call_loses_memory_at_the_next_search(returning):
    call = Call("second")
    call.says("user", "Hello.")
    await call.verify()
    call.is_current.return_value = False
    assert (await call.search())["status"] == "blocked"
    await call.settle()
    assert call.in_model is None and call.memory.background() is None
    await call.hang_up()
    assert len(returning.documents) == 1


@pytest.mark.parametrize("step", ["search", "profile"])
async def test_an_answer_that_arrives_after_access_is_lost_is_dropped(returning, step):
    call = Call("second")
    returning.delay[step] = 0.1
    if step == "search":
        await call.verify()
        call.shared.clear()
        pending = asyncio.create_task(call.search())
        await asyncio.sleep(0)
    else:
        pending = asyncio.create_task(call.verify())
    while not returning.bodies(step) or len(returning.bodies("profile")) < 2:
        await asyncio.wait({pending}, timeout=0.005)
    call.session.revoke_caller_access()
    result = await pending
    assert call.shared == [] and "side gate" not in repr(result)


@pytest.mark.parametrize("problem", ["slow", "down", "limited"])
async def test_search_trouble_never_breaks_the_call(returning, monkeypatch, problem):
    monkeypatch.setattr("src.caller_memory.call.SEARCH_SECONDS", 0.05)
    call = Call("second")
    await call.verify()
    if problem == "slow":
        returning.delay["search"] = 0.3
    else:
        returning.fail["search"] = [503 if problem == "down" else 429]
    result = await call.search()
    assert result == {"status": "error", "message": "I can't see the earlier notes right now, but I can still help."}


async def test_profile_trouble_is_retried_once_then_the_call_goes_on(returning):
    returning.fail["profile"] = [503]
    call = Call("second")
    await call.verify()
    assert len(call.shared) == 1
    returning.fail["profile"] = [503, 503]
    call = Call("third")
    await call.verify()
    assert call.shared == [] and (await call.search())["status"] == "success"


async def test_hanging_up_saves_one_recap_and_sets_the_profile_buckets(server):
    call = Call("first")
    call.says("system", "Agent prompt")
    call.says("user", "My boiler loses pressure. My number is +44 161 496 0000.")
    call.says("assistant", "A visit is booked.")
    call.says("tool", "Notes from an earlier call")
    await call.verify()
    await call.hang_up()
    request = call.summarize.await_args.kwargs
    assert [turn["role"] for turn in request["conversation_history"]] == ["user", "assistant"]
    assert request["provider"] == "openai_llm" and "Monday 2027-01-04" in request["system_prompt"]
    (saved,) = server.bodies("document")
    assert saved["id"] == call.session.history_record_id and saved["content"] == RECAP
    assert list(server.buckets) == [SCOPE] and set(server.buckets[SCOPE]) == {"about_the_caller", "caller_preferences", "open_issues"}
    wire = server.wire()
    for private in ("northside", "subject-maya", "desk", "first", "0000", KEY):
        assert private not in wire
    assert call.memory._provider._http.closed


@pytest.mark.parametrize("written", [
    SummaryGenerationResult(text="NONE", status="ok"), SummaryGenerationResult(text=" none. ", status="ok"),
    SummaryGenerationResult(text="", status="error", error_code="empty_response"),
    SummaryGenerationResult(text="partial", status="timeout", error_code="timeout"),
])
async def test_no_recap_is_saved_when_there_is_nothing_to_keep(server, written):
    call = Call("first")
    call.says("user", "Please don't remember this call.")
    call.summarize.return_value = written
    await call.verify()
    await call.hang_up()
    assert server.documents == {}


@pytest.mark.parametrize("reason", ["silent", "retired", "unavailable", "no_model"])
async def test_no_recap_is_saved_for(server, reason):
    call = Call("first")
    if reason != "silent":
        call.says("user", "Hello.")
    await call.verify()
    if reason == "retired":
        call.is_current.return_value = False
    elif reason == "unavailable":
        call.is_current.side_effect = TimeoutError("private")
    elif reason == "no_model":
        call.summarize = None
    await call.hang_up()
    assert server.documents == {}


@pytest.mark.parametrize("trouble, attempts, saved", [
    ([503, 429], 3, 1), ([503, 503, 503], 3, 0), ([401], 1, 0), ([400], 1, 0),
])
async def test_recap_saves_are_retried_only_when_that_can_help(server, trouble, attempts, saved):
    server.fail["document"] = list(trouble)
    call = Call("first")
    call.says("user", "My boiler loses pressure.")
    await call.verify()
    await call.hang_up()
    assert len(server.bodies("document")) == attempts and len(server.documents) == saved


async def test_a_bucket_name_your_organisation_already_uses_does_not_resend_the_recap(server, caplog):
    server.fail["profile/buckets"] = [409]
    call = Call("first")
    call.says("user", "My boiler loses pressure.")
    await call.verify()
    await call.hang_up()
    assert len(server.bodies("document")) == 1 and len(server.bodies("profile/buckets")) == 1
    assert "Setting the profile buckets failed: name_taken" in caplog.text and "Saving the call recap" not in caplog.text


async def test_a_lost_reply_still_leaves_one_recap(server):
    server.loses_replies = 1
    call = Call("first")
    call.says("user", "My boiler loses pressure.")
    await call.verify()
    await call.hang_up()
    assert len(server.bodies("document")) == 2 and len(server.documents) == 1 and len(server.memories) == 1


async def test_searches_leave_no_query_or_note_in_call_history(returning):
    call = Call("second")
    await call.verify()
    result = await call.search("the side gate question")
    record = await record_in_call_tool_result(
        session_store=call.store, call_id="second", expected_session=call.session, tool_call_id="search-1",
        tool_name="search_memory", parameters={"query": "the side gate question"}, result=result,
    )
    assert record["status"] == "success" and "side gate" not in repr(record)


@pytest.mark.parametrize("text", ["word " * 30, "word " * 200, "é" * 900, "बॉयलर " * 200])
async def test_results_stay_small_enough_for_every_provider(server, text):
    server.documents = {(SCOPE, name): {"id": name, "content": text, "metadata": {"note_id": name}, "createdAt": "2027-01-01"}
                        for name in ("one", "two")}
    for number in range(40):
        server.remember(SCOPE, f"call-{number}", f"{number} {text}", ("caller_preferences", "open_issues")[number % 2])
    call = Call("second", takes_context=False)
    await call.verify()
    first, second = await call.search(), await call.search()
    for result in (first, second):
        sent = json.dumps({**result, "message": ""}, ensure_ascii=False)
        assert result["data"]["notes"] and len(sent) < 4000 and len(sent.encode()) < 8000
    buckets = first["data"]["profile_buckets"]
    assert len(buckets["last_calls"]) == 2 and all(len(entry["text"]) > 140 for entry in buckets["last_calls"])
    assert buckets["buckets"] and len(call.memory.background()) < 3000


async def test_half_an_emoji_in_a_note_does_not_break_the_call(returning):
    returning.remember(SCOPE, "other", "Likes texts \ud83d", "caller_preferences")
    call = Call("second", takes_context=False)
    await call.verify()
    result = await call.search()
    assert result["status"] == "success" and "Likes texts ?" in json.dumps(result, ensure_ascii=False).encode().decode()


@pytest.mark.parametrize("said, kept", [
    ("Call +44 (0161) 496 0000 or 0161-496-0000.", "Call [number removed] or [number removed]."),
    ("Card 4242 4242 4242 4242 was declined.", "Card [number removed] was declined."),
    ("The PIN is 482913.", "The PIN is [removed]."),
    ("Password was reset on 5 January.", "Password was reset on 5 January."),
    ("Visits 2027-01-05, 2027-01-06 14:30 and 2027-01-07.", "Visits 2027-01-05, 2027-01-06 14:30 and 2027-01-07."),
    ("On 05.01.2027 09:00, or 06-01-2027 10:30.", "On 05.01.2027 09:00, or 06-01-2027 10:30."),
    ("Paid 1,200 pounds for order 12345678.", "Paid 1,200 pounds for order 12345678."),
])
async def test_recaps_drop_numbers_that_identify_or_unlock(said, kept):
    assert clean_recap(said) == kept


async def test_recaps_are_bounded_at_a_word():
    recap = clean_recap("boiler " * 400)
    assert len(recap) <= 1200 and recap.endswith("boiler")
