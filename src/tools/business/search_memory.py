"""Search the verified caller's earlier calls when the conversation needs a detail from them."""

from __future__ import annotations

import logging
import os

from src.caller_memory.call import TOOL_NAME, CallerMemory
from src.caller_memory.supermemory import SupermemoryProvider
from src.config.caller_memory import CallerMemoryConfig
from src.tools.base import Tool, ToolCategory, ToolDefinition, ToolParameter

logger = logging.getLogger(__name__)


class SearchMemoryTool(Tool):
    supports_caller_verification = True
    slow_response_threshold_ms = 300

    def __init__(self, memory: CallerMemory | None = None):
        self.memory = memory

    @property
    def slow_response_message(self):
        return self.memory.search_message if self.memory else ""

    @property
    def is_enabled(self):
        return self.memory is not None

    @property
    def definition(self):
        return ToolDefinition(
            name=TOOL_NAME,
            description=(
                "Look up a detail from this verified caller's earlier calls, such as what was agreed, booked or "
                "reported. Use it only when the answer is not already in the conversation or the profile buckets."
            ),
            category=ToolCategory.BUSINESS,
            parameters=[
                ToolParameter(
                    name="query", type="string", required=True,
                    description="What to look for, in a few words. For example: boiler pressure visit.",
                )
            ],
        )

    async def execute(self, parameters, context):
        query = parameters.get("query") if isinstance(parameters, dict) else None
        session = getattr(context, "expected_session", None)
        access = getattr(session, "caller_access", None)
        if (self.memory is None or access is None or session.caller_memory is not self.memory
                or not isinstance(query, str) or not query.strip() or len(query) > 500):
            return {"status": "error", "message": "I can't look that up right now, but I can still help."}
        if not access.protected_invocation(context.tool_call_id):
            access.claim(context.tool_call_id)
        return await self.memory.recall(query.strip())


def connect_caller_memory(session, config, agent_tools, refresh_model):
    """Give a call caller memory only if it is set up, this Agent has the tool and a caller verifier is connected."""
    if (not isinstance(config, dict) or not config.get("enabled") or TOOL_NAME not in (agent_tools or [])
            or session.routing_method == "system_phone" or session.oneshot_attempt_id):
        return
    access = session.caller_access
    if access is None or getattr(session.tool_runtime_generation, "caller_access_factory", None) is None:
        logger.info("Caller memory is off for this call: no caller verifier is connected")
        return
    settings = CallerMemoryConfig.model_validate(config)
    api_key, scope_key = os.getenv("SUPERMEMORY_API_KEY", "").strip(), os.getenv("CALLER_MEMORY_KEY", "").strip()
    if not api_key or len(scope_key) < 32:
        logger.error("Caller memory is off: set SUPERMEMORY_API_KEY and a CALLER_MEMORY_KEY of 32 or more characters")
        return
    memory = CallerMemory(
        session, SupermemoryProvider(api_key, buckets=settings.buckets, about=settings.about),
        scope_key=scope_key.encode(), summary_provider=settings.summary_provider,
        search_message=settings.search_message, refresh_model=refresh_model,
    )
    registry = session.tool_runtime_registry.clone()
    registry.register_instance(SearchMemoryTool(memory))
    session.caller_memory, session.tool_runtime_registry = memory, registry
    access.verification.on_verified = memory.verified
