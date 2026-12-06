"""Spike S4: a restored agent whose history calls a tool that is gone.

Design: "Old teams on new code: upgrading stored documents in akgentic", spike S4.

One ``BaseAgent`` with a small test tool, ``lookup_order``. The first turn runs on a
scripted pydantic-ai ``FunctionModel``: it calls ``lookup_order("42")``, gets
"shipped" back, and replies to the human. So the stored history holds a real tool call
and its return. The team is stopped, and the tool is removed from the agent's
``StartMessage`` config, the way an upgrade would drop a tool that no longer exists.
The restore respawns the agent from that config, so the tool is no longer registered.

Then one message goes to the restored agent on a real model (OpenAI), which receives a
history with a call to a tool that is not in its tool list. A wrapper records what was
sent.

Wanted: the turn succeeds, the reply reaches the human, and it uses the earlier result.
If the provider refuses such a history, the design's fallback is an upgrade that turns
old calls into text.

Spike result (2026-12-06, akgentic-team 1.13.0, akgentic-agent 1.8.2, pydantic-ai 2.58.0,
OpenAI Responses API, gpt-5.2): passed. The real model got one request whose history held the
``lookup_order`` call and its return while only ``hire_members``, ``fire_members`` and
``read_mailbox`` were offered; it accepted it and answered from the old result ("My
lookup said order 42 is shipped."). So for OpenAI no upgrade is needed for a removed
tool; other providers are untested.

Needs ``OPENAI_API_KEY``, from the environment or from a ``.env`` file in the folder
that holds this checkout; skipped without one. One short paid turn (a few requests if
the structured output is retried). Run it with:

    pytest -m integration tests/integration/test_spike_tool_gone.py -p no:cacheprovider \
        -o addopts="" -s
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pykka
import pytest
import yaml
from akgentic.agent import AgentConfig, AgentMessage, BaseAgent, HumanProxy
from akgentic.core import AgentCard, EventSubscriber
from akgentic.core.actor_system_impl import ActorSystem
from akgentic.core.agent_config import BaseConfig
from akgentic.core.messages.message import Message
from akgentic.core.messages.orchestrator import SentMessage
from akgentic.llm import ModelConfig, PromptTemplate
from akgentic.tool.core.card import ToolCard
from dotenv import load_dotenv
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.wrapper import WrapperModel

from akgentic.team import TeamCard, TeamCardMember, TeamManager, YamlEventStore

AGENT_NAME = "@Clerk"
HUMAN_NAME = "@Human"
TOOL_NAME = "lookup_order"
LLM_MODEL = "gpt-5.2"
ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


class OrderLookupTool(ToolCard):
    """A test tool: looks up an order's status."""

    def get_tools(self) -> list[Callable[..., Any]]:
        def lookup_order(order_id: str) -> str:
            """Return the status of an order."""
            return f"Order {order_id}: shipped"

        return [lookup_order]


def _team_card() -> TeamCard:
    human = AgentCard(
        role="Human",
        description="Human user interface",
        skills=[],
        agent_class=HumanProxy,
        config=BaseConfig(name=HUMAN_NAME, role="Human"),
        routes_to=[AGENT_NAME],
    )
    clerk = AgentCard(
        role="Clerk",
        description="Answers questions about orders",
        skills=[],
        agent_class=BaseAgent,
        config=AgentConfig(
            name=AGENT_NAME,
            role="Clerk",
            prompt=PromptTemplate(template="You are an order clerk. Answer the human briefly."),
            model_cfg=ModelConfig(provider="openai", model=LLM_MODEL),
            tools=[OrderLookupTool()],
        ),
    )
    return TeamCard(
        name="spike-s4",
        description="One agent whose tool disappears between two turns",
        entry_point=TeamCardMember(card=human),
        members=[TeamCardMember(card=clerk)],
        message_types=[AgentMessage],
    )


# --- Models ------------------------------------------------------------------------


def _reply(info: AgentInfo, text: str) -> ModelResponse:
    """The agent's structured reply to the human, through the output tool if there is one."""
    args = {"messages": [{"message_type": "response", "message": text, "recipient": HUMAN_NAME}]}
    if info.output_tools:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])
    return ModelResponse(parts=[TextPart(content=json.dumps(args))])


def scripted_first_turn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call the tool once, then reply with what it returned."""
    returns = [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == TOOL_NAME
    ]
    if not returns:
        return ModelResponse(parts=[ToolCallPart(TOOL_NAME, {"order_id": "42"})])
    return _reply(info, f"I looked it up: {returns[-1].content}.")


class RecordingModel(WrapperModel):
    """Delegates to the real model; records each request's history and tool names."""

    def __init__(self, wrapped: Any) -> None:
        super().__init__(wrapped)
        self.lock = threading.Lock()
        self.requests: list[tuple[list[ModelMessage], list[str]]] = []

    def _record(self, messages: list[ModelMessage], params: Any) -> None:
        tools = [tool.name for tool in params.function_tools]
        with self.lock:
            self.requests.append((list(messages), tools))

    async def request(self, messages: Any, model_settings: Any, params: Any) -> Any:
        self._record(messages, params)
        return await super().request(messages, model_settings, params)

    @asynccontextmanager
    async def request_stream(
        self, messages: Any, model_settings: Any, params: Any, run_context: Any = None
    ) -> AsyncIterator[Any]:
        self._record(messages, params)
        async with super().request_stream(messages, model_settings, params, run_context) as s:
            yield s


class Models:
    """``create_model`` stand-in: the scripted model, or the real one once ``go_real``."""

    def __init__(self, real_create_model: Callable[..., Any]) -> None:
        self._real_create_model = real_create_model
        self.scripted = FunctionModel(scripted_first_turn)
        self.recording: RecordingModel | None = None

    def go_real(self) -> None:
        self._use_real = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, "_use_real", False):
            return self.scripted
        self.recording = RecordingModel(self._real_create_model(*args, **kwargs))
        return self.recording


@pytest.fixture()
def models(monkeypatch: pytest.MonkeyPatch) -> Iterator[Models]:
    load_dotenv(ENV_FILE)
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip(f"OPENAI_API_KEY not set in the environment or {ENV_FILE}")
    import akgentic.llm.agent as llm_agent

    stand_in = Models(llm_agent.create_model)
    # ReactAgent builds its model through this name; agents are actor threads in this
    # process, so the patch also reaches the agent the restore respawns.
    monkeypatch.setattr("akgentic.llm.agent.create_model", stand_in)
    yield stand_in
    pykka.ActorRegistry.stop_all()


# --- Observing the team ------------------------------------------------------------


class Replies(EventSubscriber):
    """Collects what the agent sends to the human, and every message type seen."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.to_human: list[str] = []
        self.kinds: list[str] = []

    def on_message(self, message: Message) -> None:
        with self.lock:
            self.kinds.append(type(message).__name__)
            if isinstance(message, SentMessage):
                sent = message.message
                if message.recipient.name == HUMAN_NAME and isinstance(sent, AgentMessage):
                    self.to_human.append(sent.content)

    def on_stop(self, *args: Any) -> None:
        """Nothing to do."""

    def count(self) -> int:
        with self.lock:
            return len(self.to_human)

    def wait(self, after: int, timeout: float = 90.0) -> list[str]:
        """Wait for a reply past index ``after``; return the replies after it."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if len(self.to_human) > after:
                    return self.to_human[after:]
            time.sleep(0.2)
        with self.lock:
            return self.to_human[after:]


# --- The upgrade edit --------------------------------------------------------------


def _drop_tool_from_start_message(team_dir: Path) -> None:
    """Upgrade-style edit: the agent's StartMessage config no longer has the tool."""
    events_path = team_dir / "events.yaml"
    with events_path.open() as f:
        docs = list(yaml.safe_load_all(f))
    dropped = 0
    for doc in docs:
        event = doc.get("event", {})
        if (
            str(event.get("__model__", "")).endswith(".StartMessage")
            and event.get("sender", {}).get("name") == AGENT_NAME
        ):
            tools = event["config"].get("tools", [])
            kept = [t for t in tools if not str(t.get("__model__", "")).endswith("OrderLookupTool")]
            dropped += len(tools) - len(kept)
            event["config"]["tools"] = kept
    assert dropped, "no StartMessage config carried the tool"
    with events_path.open("w") as f:
        yaml.safe_dump_all(docs, f, sort_keys=False, allow_unicode=True)


def _calls_in(messages: list[ModelMessage]) -> list[str]:
    return [
        part.tool_name
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def _returns_in(messages: list[ModelMessage]) -> list[str]:
    return [
        part.tool_name
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


@pytest.mark.integration
def test_restored_agent_answers_after_its_tool_is_gone(models: Models, tmp_path: Path) -> None:
    data_dir = tmp_path / "team-data"
    actor_system = ActorSystem()

    # First turn, scripted: the agent calls lookup_order and replies.
    replies = Replies()
    manager = TeamManager(
        actor_system=actor_system, event_store=YamlEventStore(data_dir), subscribers=[replies]
    )
    runtime = manager.create_team(_team_card())
    team_id = runtime.id
    runtime.send("What is the status of order 42?")
    first = replies.wait(0, timeout=30)
    assert first and "shipped" in first[0], (first, replies.kinds)
    manager.stop_team(team_id)
    assert TOOL_NAME in (data_dir / str(team_id) / "events.yaml").read_text()

    # The tool is gone; restore on the real model and ask about the earlier answer.
    _drop_tool_from_start_message(data_dir / str(team_id))
    models.go_real()
    replies = Replies()
    manager = TeamManager(
        actor_system=actor_system, event_store=YamlEventStore(data_dir), subscribers=[replies]
    )
    restored = manager.resume_team(team_id)
    time.sleep(0.5)
    before = replies.count()
    restored.send("Remind me: what did your lookup say about order 42? One sentence.")
    second = replies.wait(before)

    recording = models.recording
    assert recording is not None, "the restored agent never built a model"
    with recording.lock:
        requests = list(recording.requests)
    print(f"\n[S4] requests to the real model: {len(requests)}")
    for i, (messages, tools) in enumerate(requests):
        print(
            f"[S4]  request {i}: tools offered {tools}; "
            f"calls in history {_calls_in(messages)}; "
            f"returns in history {_returns_in(messages)}"
        )
    print(f"[S4] message types after restore: {sorted(set(replies.kinds))}")
    print(f"[S4] replies to the human: {second}")

    assert requests, "no request reached the real model"
    history, offered = requests[0]
    assert TOOL_NAME in _calls_in(history) and TOOL_NAME in _returns_in(history), (
        "the history sent to the real model lacks the old tool call or its return"
    )
    assert TOOL_NAME not in offered, (
        "the setup did not produce a history calling a tool that is not offered"
    )
    assert second, f"no reply reached the human; message types: {sorted(set(replies.kinds))}"
    assert "shipped" in second[-1].lower(), second
    manager.stop_team(team_id)
