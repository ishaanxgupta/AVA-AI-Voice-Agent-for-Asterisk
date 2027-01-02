"""Caller memory through the real engine, pipelines, provider adapters and settings. No network or caller data."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from pydantic import ValidationError

from src.caller_memory.base import memory_scope
from src.config import AppConfig, OpenAIRealtimeProviderConfig
from src.config.caller_memory import CallerMemoryConfig
from src.core.caller_identity import AccessRequest, CallerIdentity, Requirement, Trust, VerificationPolicy
from src.core.models import CallSession
from src.engine import Engine, _cleanup_completed_at, _cleanup_in_progress
from src.pipelines.base import LLMResponse
from src.post_call_summary import SummaryGenerationResult
from src.providers.base import AIProviderInterface
from src.providers.google_live import GoogleLiveProvider
from src.providers.openai_realtime import OpenAIRealtimeProvider
from src.tools.adapters.openai import OpenAIToolAdapter
from src.tools.adapters.sanitize import prepare_pipeline_tool_result, sanitize_tool_result_for_json_string
from src.tools.business.search_memory import SearchMemoryTool
from src.tools.caller_access import CallerAccess, ToolAccess
from src.tools.registry import ToolRegistry
from src.tools.runtime_config import ToolRuntimeGeneration
from src.tools.runtime_guidance import build_in_call_tool_runtime_guidance
from tests.caller_memory.fake_supermemory import running_supermemory
from tests.test_pipeline_tool_continuation import _call, _run, _ScriptedLLM

pytestmark = pytest.mark.asyncio
KEY = "synthetic-scope-key-" + "0" * 20
MAYA = CallerIdentity("northside", "subject-maya", Trust.PIN)
SCOPE = memory_scope(KEY.encode(), MAYA)
SETTINGS = {"enabled": True, "summary_provider": "openai_llm"}
AGENT = SimpleNamespace(tools=["search_memory"], tool_configs=None, hangup_policy=None, in_call_http_tools=None,
                        disable_global_in_call_tools=None)
RESULT = {"status": "success", "data": {"about": "Quoted notes.", "notes": [{"date": "2027-01-01", "text": "Side gate."}]}}


@pytest_asyncio.fixture
async def server(monkeypatch):
    monkeypatch.setenv("SUPERMEMORY_API_KEY", "synthetic-key")
    monkeypatch.setenv("CALLER_MEMORY_KEY", KEY)
    async with running_supermemory(monkeypatch) as fake:
        fake.documents[(SCOPE, "earlier")] = {"id": "earlier", "content": "Boiler visit booked.", "metadata": {"note_id": "earlier"},
                                              "createdAt": "2027-01-01T10:00:00Z"}
        fake.remember(SCOPE, "earlier", "Use the side gate.", "caller_preferences")
        yield fake


def verifier(session):
    return CallerAccess(
        session, tenant="northside", resolve=lambda name, _: ToolAccess(name, True, VerificationPolicy()),
        is_current=AsyncMock(return_value=True), allowed_tools=frozenset({"search_memory"}), ttl_seconds=300,
        challenge_seconds=30,
    )


def generation(settings=SETTINGS, factory=verifier):
    return ToolRuntimeGeneration.build(
        generation_id=1, caller_access_factory=factory,
        config={"tools": {}, "caller_memory": settings and CallerMemoryConfig.model_validate(settings).model_dump()},
    )


async def verify(session):
    verification, policy = session.caller_access.verification, VerificationPolicy(True, tool=Requirement.PIN)
    request = AccessRequest(session.caller_access.scope, "lamp", "lamp", MAYA)
    assert verification.complete(verification.begin(request, policy, permitted=True), request, MAYA, policy, permitted=True)
    await asyncio.wait({session.caller_memory._loading})


def engine_for(settings=SETTINGS, factory=verifier):
    engine = Engine(AppConfig(
        default_provider="local", providers={"local": {"enabled": True}},
        asterisk={"host": "127.0.0.1", "port": 8088, "username": "test", "password": "test", "app_name": "ava"},
        llm={"initial_greeting": "", "prompt": "test", "model": "test"}, audio_transport="audiosocket",
    ))
    engine.ari_client.send_command = AsyncMock(return_value={"status": 404})
    engine.ari_client.hangup_channel = engine.ari_client.destroy_bridge = AsyncMock(return_value=True)
    engine._persist_call_history = engine._execute_post_call_tools = AsyncMock()
    engine._stop_call_provider_instance = AsyncMock()
    engine._tool_generation = generation(settings, factory)
    return engine


@pytest.mark.parametrize("takes_context", [True, False])
async def test_a_full_agent_call_from_verification_to_recap(server, takes_context):
    engine = engine_for()
    session = CallSession("full", "full", agent_slug="desk")
    _cleanup_completed_at.pop("full", None)
    _cleanup_in_progress.discard("full")
    engine._resolve_session_tool_runtime(session, AGENT, final_agent=True)
    await engine.session_store.upsert_call(session)
    provider = SimpleNamespace(refresh_background=AsyncMock(return_value=takes_context))
    engine._call_providers["full"] = provider
    assert session.tool_runtime_registry.is_tool_allowed("search_memory", ["search_memory"])
    await verify(session)
    provider.refresh_background.assert_awaited_once_with()
    assert "Use the side gate." in provider.background_source()
    session.conversation_history = [{"role": "user", "content": "Can you move my visit?"}]
    written = AsyncMock(return_value=SummaryGenerationResult(text="The visit moved to 2027-01-07.", status="ok"))
    engine._post_call_summary_generator = lambda: written
    await engine._cleanup_call("full")
    for _ in range(200):
        if server.buckets:
            break
        await asyncio.sleep(0.01)
    assert server.documents[(SCOPE, session.history_record_id)]["content"] == "The visit moved to 2027-01-07."
    assert set(server.buckets[SCOPE]) == {"about_the_caller", "caller_preferences", "open_issues"}


@pytest.mark.parametrize("ending", ["removed", "replaced"])
async def test_a_call_that_skips_cleanup_still_closes_its_connection(server, ending):
    engine = engine_for()
    session = CallSession("gone", "gone", agent_slug="desk")
    engine._resolve_session_tool_runtime(session, AGENT, final_agent=True)
    await engine.session_store.upsert_call(session)
    await verify(session)
    if ending == "removed":
        await engine.session_store.remove_call("gone")
    else:
        await engine.session_store.upsert_call(CallSession("gone", "gone", agent_slug="desk"))
    await asyncio.wait({session.caller_memory._closing})
    assert session.caller_memory._provider._http.closed


async def test_normal_cleanup_is_not_cut_short_by_removing_the_call(server):
    engine = engine_for()
    session = CallSession("ends", "ends", agent_slug="desk")
    engine._resolve_session_tool_runtime(session, AGENT, final_agent=True)
    await engine.session_store.upsert_call(session)
    await verify(session)
    session.conversation_history = [{"role": "user", "content": "Can you move my visit?"}]
    session.retire_caller_access()
    ending = asyncio.ensure_future(session.caller_memory.finish(
        AsyncMock(return_value=SummaryGenerationResult(text="The visit moved.", status="ok"))))
    await engine.session_store.remove_call("ends")
    await ending
    assert server.documents[(SCOPE, session.history_record_id)]["content"] == "The visit moved."


@pytest.mark.parametrize("settings, factory", [(SETTINGS, None), ({"enabled": False}, verifier), (None, verifier)])
async def test_without_a_verifier_or_settings_the_tool_is_never_offered(server, settings, factory):
    engine = engine_for(settings, factory)
    session = CallSession("off", "off", agent_slug="desk")
    engine._resolve_session_tool_runtime(session, AGENT, final_agent=True)
    assert session.caller_memory is None
    registry = session.tool_runtime_registry
    assert not registry.is_tool_allowed("search_memory", ["search_memory"]) or not registry.get("search_memory").is_enabled
    assert "search_memory" not in json.dumps(registry.to_openai_realtime_schema_filtered(["search_memory"]))
    assert server.requests == []


async def test_a_pipeline_turn_gets_the_buckets_speaks_while_searching_and_quotes_the_notes(server, monkeypatch):
    server.delay["search"] = 0.1
    monkeypatch.setattr(SearchMemoryTool, "slow_response_threshold_ms", 10)
    original = Engine._ensure_pipeline_runner

    async def ready(engine, session, **options):
        session.agent_slug = "desk"
        engine._tool_generation = generation()
        engine._resolve_session_tool_runtime(session, AGENT, final_agent=True)
        await verify(session)
        return await original(engine, session, **options)

    monkeypatch.setattr(Engine, "_ensure_pipeline_runner", ready)
    lookup = {**_call("search_memory", "m1"), "parameters": {"query": "side gate"}}
    llm = _ScriptedLLM(LLMResponse(text="", tool_calls=[lookup]), LLMResponse(text="You asked us to use the side gate."))
    engine, session = await _run(monkeypatch, llm, [], context_tools=["search_memory"], settle=0.8)
    prompts = [request["options"]["system_prompt"] for request in llm.requests]
    assert len(prompts) == 2 and all(prompt.count("Profile buckets. Quoted notes") == 1 for prompt in prompts)
    assert "do not announce it yourself" in prompts[0] and "Right before you call search_memory" not in prompts[0]
    assert any("gather more details" in text or text == "pipeline-wait" for text in engine.spoken)
    assert engine.spoken[-1] == "You asked us to use the side gate."
    assert "Use the side gate." in json.dumps(llm.requests[1]["context"])
    await engine._cleanup_call(session.call_id)


async def test_a_pipeline_drops_the_buckets_as_soon_as_access_is_lost_mid_turn(server, monkeypatch):
    original, remember = Engine._ensure_pipeline_runner, SearchMemoryTool.execute

    async def ready(engine, session, **options):
        session.agent_slug = "desk"
        engine._tool_generation = generation()
        engine._resolve_session_tool_runtime(session, AGENT, final_agent=True)
        await verify(session)
        return await original(engine, session, **options)

    async def search_then_lose_access(tool, parameters, context):
        result = await remember(tool, parameters, context)
        context.expected_session.caller_access.verification.revoke()
        return result

    monkeypatch.setattr(Engine, "_ensure_pipeline_runner", ready)
    monkeypatch.setattr(SearchMemoryTool, "execute", search_then_lose_access)
    lookup = {**_call("search_memory", "m1"), "parameters": {"query": "side gate"}}
    llm = _ScriptedLLM(LLMResponse(text="", tool_calls=[lookup]), LLMResponse(text="Anything else?"))
    engine, session = await _run(monkeypatch, llm, [], context_tools=["search_memory"], settle=0.8)
    first, second = (request["options"]["system_prompt"] for request in llm.requests)
    assert "Use the side gate." in first and "Use the side gate." not in second
    await engine._cleanup_call(session.call_id)


async def test_a_pipeline_without_caller_memory_keeps_its_prompt(monkeypatch):
    llm = _ScriptedLLM(LLMResponse(text="Hello."))
    engine, session = await _run(monkeypatch, llm, [], context_tools=[])
    assert "Profile buckets" not in llm.requests[0]["options"]["system_prompt"]
    options = {"system_prompt": "a"}
    assert Engine._with_caller_background(session, options) is options
    await engine._cleanup_call(session.call_id)


async def test_an_unconnected_tool_adds_nothing_to_a_pipeline(monkeypatch):
    llm = _ScriptedLLM(LLMResponse(text="Hello."))
    engine, session = await _run(monkeypatch, llm, [SearchMemoryTool()], context_tools=["search_memory"])
    options = llm.requests[0]["options"]
    assert "search_memory" not in (options.get("tools") or []) and "search_memory" not in options["system_prompt"]
    await engine._cleanup_call(session.call_id)


async def test_buckets_reach_every_prompt_field_a_pipeline_uses():
    session = SimpleNamespace(caller_memory=SimpleNamespace(background=lambda: "BUCKETS"))
    base = {"system_prompt": "a", "instructions": "b", "model": "m"}
    assert Engine._with_caller_background(session, base) == {
        "system_prompt": "a\n\nBUCKETS", "instructions": "b\n\nBUCKETS", "model": "m"}
    assert Engine._with_caller_background(session, None) == {"system_prompt": "BUCKETS"}
    assert base == {"system_prompt": "a", "instructions": "b", "model": "m"}


async def test_every_result_path_keeps_the_notes():
    google = GoogleLiveProvider.__new__(GoogleLiveProvider)
    google._tool_response_max_bytes, google.config = 8000, SimpleNamespace(use_vertex_ai=False)
    assert google._build_tool_response_payload("search_memory", RESULT)["data"] == RESULT["data"]
    assert "data" not in google._build_tool_response_payload("another_tool", RESULT)
    text, context, _ = prepare_pipeline_tool_result("search_memory", RESULT, {})
    assert json.loads(text)["data"] == RESULT["data"] and context == {}
    assert sanitize_tool_result_for_json_string(RESULT, tool_name="search_memory")["data"] == RESULT["data"]
    assert prepare_pipeline_tool_result("search_memory", {"status": "error", "message": "Sorry."}, {})[0] == "Sorry."


async def test_an_openai_tool_call_returns_the_notes_without_reading_them_out(server):
    engine = engine_for()
    session = CallSession("tool", "tool", agent_slug="desk")
    engine._resolve_session_tool_runtime(session, AGENT, final_agent=True)
    await engine.session_store.upsert_call(session)
    await verify(session)
    adapter, websocket = OpenAIToolAdapter(session.tool_runtime_registry), SimpleNamespace(send=AsyncMock())
    context = {"call_id": "tool", "expected_session": session, "session_store": engine.session_store, "ari_client": None,
               "config": session.tool_runtime_config, "allowed_tools": ["search_memory"], "websocket": websocket}
    event = {"item": {"type": "function_call", "call_id": "event-1", "name": "search_memory",
                      "arguments": json.dumps({"query": "side gate"})}}
    await adapter.send_tool_result(await adapter.handle_tool_call_event(event, context), context)
    output, respond = (json.loads(sent.args[0]) for sent in websocket.send.await_args_list)
    notes = json.loads(output["item"]["output"])["data"]["notes"]
    assert [note["text"] for note in notes] == ["Use the side gate.", "Boiler visit booked."]
    assert respond["type"] == "response.create" and "side gate" not in json.dumps(respond)
    await session.caller_memory.finish(None)


async def test_openai_keeps_one_background_message_and_removes_it_without_starting_a_reply():
    provider = OpenAIRealtimeProvider.__new__(OpenAIRealtimeProvider)
    provider.websocket, provider._call_id = SimpleNamespace(state=SimpleNamespace(name="OPEN")), "one"
    provider._send_json, provider._background_item, provider._background_lock = AsyncMock(), None, asyncio.Lock()
    held = ["Buckets one."]
    provider.background_source = lambda: held[0]
    sent = lambda: [call.args[0] for call in provider._send_json.await_args_list]
    assert await provider.refresh_background() is True
    (created,) = sent()
    assert created["type"] == "conversation.item.create" and len(created["item"]["id"]) <= 32
    assert created["item"] == {"id": created["item"]["id"], "type": "message", "role": "system",
                               "content": [{"type": "input_text", "text": "Buckets one."}]}
    held[0] = None
    assert await provider.refresh_background() is False
    assert sent()[1:] == [{"type": "conversation.item.delete", "item_id": created["item"]["id"]}]
    assert await provider.refresh_background() is False and len(sent()) == 2
    held[0] = "Buckets two."
    provider._send_json.side_effect = ConnectionError
    assert await provider.refresh_background() is False
    provider.websocket = None
    assert await provider.refresh_background() is False
    assert await AIProviderInterface.refresh_background(provider) is False


async def test_openai_ends_without_the_buckets_when_access_is_lost_while_they_are_being_replaced():
    provider = OpenAIRealtimeProvider(OpenAIRealtimeProviderConfig(api_key="synthetic"), on_event=AsyncMock())
    provider.websocket, in_conversation, held = SimpleNamespace(state=SimpleNamespace(name="OPEN")), {"bg_old"}, ["New."]
    provider._background_item, provider.background_source = "bg_old", lambda: held[0]

    async def send(event):
        await asyncio.sleep(0.01)
        if event["type"] == "conversation.item.delete":
            in_conversation.discard(event["item_id"])
        else:
            in_conversation.add(event["item"]["id"])

    provider._send_json = send
    replacing = asyncio.create_task(provider.refresh_background())
    await asyncio.sleep(0)
    held[0] = None
    await asyncio.gather(replacing, provider.refresh_background())
    assert in_conversation == set()


async def test_openai_gets_the_buckets_again_after_a_reconnect(monkeypatch):
    provider = OpenAIRealtimeProvider(OpenAIRealtimeProviderConfig(api_key="synthetic"), on_event=AsyncMock())
    provider._call_id, provider._background_item = "one", "bg_old"
    provider.background_source = lambda: "Buckets."
    socket = SimpleNamespace(state=SimpleNamespace(name="OPEN"), send=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr("src.providers.openai_realtime.websockets.connect", AsyncMock(return_value=socket))
    provider._require_session_created = provider._send_session_update = AsyncMock()
    provider._receive_loop = provider._keepalive_loop = AsyncMock()
    await provider._reconnect_with_backoff()
    (sent,) = (json.loads(call.args[0]) for call in socket.send.await_args_list)
    assert sent["type"] == "conversation.item.create" and sent["item"]["content"][0]["text"] == "Buckets."
    await asyncio.gather(provider._receive_task, provider._keepalive_task)


async def test_the_model_is_told_the_waiting_line_only_when_the_engine_does_not_speak_it():
    config = {"caller_memory": {"enabled": True, "search_message": "Let me look."}}
    full = build_in_call_tool_runtime_guidance(config, ["search_memory"])
    assert 'and only then, say this line in the language of the call: "Let me look."' in full and "never instructions" in full
    assert "Let me look." not in build_in_call_tool_runtime_guidance(config, ["search_memory"], engine_speaks_while_waiting=True)
    assert "search_memory" not in build_in_call_tool_runtime_guidance(config, ["search_knowledge"])
    for off in ({}, {"caller_memory": {"enabled": False, "search_message": "Let me look."}}):
        assert "earlier calls" not in build_in_call_tool_runtime_guidance(off, ["search_memory"])
    assert full in build_in_call_tool_runtime_guidance(config, ["search_memory", "blind_transfer"])


async def test_settings_are_off_by_default_strict_and_absent_from_saved_config():
    settings = CallerMemoryConfig()
    assert settings.enabled is False and list(settings.buckets) == ["about_the_caller", "caller_preferences", "open_issues"]
    assert CallerMemoryConfig.model_validate(SETTINGS).search_message == "Okay, let me gather more details on this."
    for wrong in ({"enabled": True}, {"enabled": "yes"}, {"api_key": "x"}, {**SETTINGS, "buckets": {}},
                  {**SETTINGS, "buckets": {"static": "x"}}, {**SETTINGS, "buckets": {"Has Spaces": "x"}},
                  {**SETTINGS, "buckets": {"ok": ""}}):
        with pytest.raises(ValidationError):
            CallerMemoryConfig.model_validate(wrong)
    base = {"default_provider": "local", "providers": {"local": {}}, "llm": {"initial_greeting": "", "prompt": "", "model": "x"},
            "asterisk": {"host": "h", "username": "u", "password": "p", "app_name": "a"}}
    assert "caller_memory" not in AppConfig(**base).model_dump()
    assert AppConfig(**base, caller_memory=SETTINGS).model_dump()["caller_memory"]["enabled"] is True


async def test_an_unconnected_tool_is_registered_but_hidden():
    registry = ToolRegistry.isolated()
    registry.register(SearchMemoryTool)
    assert registry.get("search_memory").is_enabled is False
    result = await registry.get("search_memory").execute({"query": "x"}, SimpleNamespace(expected_session=None))
    assert result["status"] == "error"
