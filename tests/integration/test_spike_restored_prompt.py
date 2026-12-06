"""Spike S1: which system prompt does a restored agent reason with?

Design: "Old teams on new code: upgrading stored documents in akgentic", spike S1.

A team with one ``BaseAgent`` runs on a token-free pydantic-ai ``FunctionModel`` that
records the system-prompt parts of every request. The team is created with prompt A,
sent one message, and stopped. The stored team is then edited the way an upgrade would
edit it, and restored.

Every case asserts the behaviour the design WANTS. A case the framework does not do yet
is a strict ``xfail`` naming the decision that will make it pass; when that lands the
case passes, strict turns that into a failure, and the marker has to be removed.

* ``untouched``: nothing edited. Wanted and today: A.
* ``config_only``: only the ``StartMessage`` config says B. Wanted: B, because the
  config is the source and the backstory a cache of it (D10). Today: A, because restore
  puts the snapshot's rendered backstory back over the one ``on_start`` rendered from the
  config (F-c). This is the ``xfail``.
* ``backstory_only``: only the snapshot's backstory says B. Wanted and today: B. Under
  D10 the stored config hash still matches, so the backstory is kept. Today this edit is
  the only way an upgrade can move an old team onto a new prompt.
* ``config_and_backstory``: both say B. Wanted and today: B.

Spike result (2026-12-06, akgentic-team 1.13.0, akgentic-agent 1.8.2, pydantic-ai 2.58.0):
3 passed, ``config_only`` xfailed. The snapshot's backstory alone decides the prompt.

Marked ``integration`` only because it lives with the suite that imports
``akgentic.agent``; it needs no network, key or service. Run it with:

    pytest -m integration tests/integration/test_spike_restored_prompt.py -p no:cacheprovider \
        -o addopts="" -v
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pykka
import pytest
import yaml
from akgentic.agent import AgentConfig, AgentMessage, BaseAgent, HumanProxy
from akgentic.core import AgentCard
from akgentic.core.actor_system_impl import ActorSystem
from akgentic.core.agent_config import BaseConfig
from akgentic.llm import ModelConfig, PromptTemplate
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from akgentic.team import TeamCard, TeamCardMember, TeamManager, YamlEventStore

PROMPT_A = "You are the spike agent. Your codeword is ALPHA."
PROMPT_B = "You are the spike agent. Your codeword is BRAVO."
AGENT_NAME = "@Spike"


class PromptRecorder:
    """FunctionModel target: records the system-prompt parts of every request."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: list[list[str]] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, SystemPromptPart)
        ]
        with self._lock:
            self.calls.append(parts)
        return ModelResponse(parts=[TextPart(content="noted")])

    def settle(self, after: int, quiet: float = 1.0, timeout: float = 30.0) -> list[list[str]]:
        """Wait for at least one request past index ``after``, then for the requests to stop.

        The agent expects structured output, so the plain-text reply is retried a few
        times per turn; a turn is therefore several requests. Returns every request made
        after ``after``.
        """
        deadline = time.monotonic() + timeout
        last_count, last_change = -1, time.monotonic()
        while time.monotonic() < deadline:
            with self._lock:
                count = len(self.calls)
            now = time.monotonic()
            if count != last_count:
                last_count, last_change = count, now
            elif count > after and now - last_change >= quiet:
                with self._lock:
                    return self.calls[after:]
            time.sleep(0.05)
        pytest.fail(f"model saw {len(self.calls)} requests, expected more than {after}")

    def count(self) -> int:
        with self._lock:
            return len(self.calls)


def _team_card() -> TeamCard:
    human = AgentCard(
        role="Human",
        description="Human user interface",
        skills=[],
        agent_class=HumanProxy,
        config=BaseConfig(name="@Human", role="Human"),
        routes_to=[AGENT_NAME],
    )
    spike = AgentCard(
        role="Spike",
        description="The agent whose prompt is observed",
        skills=[],
        agent_class=BaseAgent,
        config=AgentConfig(
            name=AGENT_NAME,
            role="Spike",
            prompt=PromptTemplate(template=PROMPT_A),
            model_cfg=ModelConfig(provider="openai", model="gpt-5.2"),
        ),
    )
    return TeamCard(
        name="spike-s1",
        description="One agent, prompt observed across a restore",
        entry_point=TeamCardMember(card=human),
        members=[TeamCardMember(card=spike)],
        message_types=[AgentMessage],
    )


def _replace_text(node: Any, old: str, new: str) -> tuple[Any, int]:
    """Replace ``old`` with ``new`` in every string under ``node``; count the hits."""
    if isinstance(node, str):
        return (node.replace(old, new), 1) if old in node else (node, 0)
    if isinstance(node, dict):
        hits = 0
        out: dict[Any, Any] = {}
        for key, value in node.items():
            out[key], n = _replace_text(value, old, new)
            hits += n
        return out, hits
    if isinstance(node, list):
        hits = 0
        items = []
        for value in node:
            item, n = _replace_text(value, old, new)
            items.append(item)
            hits += n
        return items, hits
    return node, 0


def _edit_start_message_config(team_dir: Path) -> None:
    """Upgrade-style edit: the agent's StartMessage config now carries prompt B."""
    events_path = team_dir / "events.yaml"
    with events_path.open() as f:
        docs = list(yaml.safe_load_all(f))
    hits = 0
    for doc in docs:
        event = doc.get("event", {})
        if (
            str(event.get("__model__", "")).endswith(".StartMessage")
            and event.get("sender", {}).get("name") == AGENT_NAME
        ):
            event["config"], n = _replace_text(event["config"], PROMPT_A, PROMPT_B)
            hits += n
    assert hits, "no StartMessage config carried prompt A"
    with events_path.open("w") as f:
        yaml.safe_dump_all(docs, f, sort_keys=False, allow_unicode=True)


def _edit_snapshot_backstory(team_dir: Path) -> None:
    """Upgrade-style edit: the agent's state snapshot now carries backstory B."""
    hits = 0
    for state_path in (team_dir / "states").glob("*.yaml"):
        with state_path.open() as f:
            doc = yaml.safe_load(f)
        state, n = _replace_text(doc.get("state", {}), PROMPT_A, PROMPT_B)
        if n:
            doc["state"] = state
            hits += n
            with state_path.open("w") as f:
                yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
    assert hits, "no state snapshot carried backstory A"


def _edit_both(team_dir: Path) -> None:
    _edit_start_message_config(team_dir)
    _edit_snapshot_backstory(team_dir)


NOT_YET_D10 = pytest.mark.xfail(
    strict=True,
    reason=(
        "D10 not implemented: restore puts the snapshot's backstory back, so a changed "
        "config never reaches the system prompt (F-c)"
    ),
)

# (edit applied to the stored team, codeword the model should see after restore)
VARIANTS = [
    pytest.param(None, "ALPHA", id="untouched"),
    pytest.param(_edit_start_message_config, "BRAVO", id="config_only", marks=NOT_YET_D10),
    pytest.param(_edit_snapshot_backstory, "BRAVO", id="backstory_only"),
    pytest.param(_edit_both, "BRAVO", id="config_and_backstory"),
]


@pytest.fixture()
def recorder(monkeypatch: pytest.MonkeyPatch) -> Iterator[PromptRecorder]:
    rec = PromptRecorder()
    model = FunctionModel(rec)
    # ReactAgent builds its model through this name at construction; agents are actor
    # threads in this process, so the patch also reaches agents spawned by the restore.
    monkeypatch.setattr("akgentic.llm.agent.create_model", lambda *args, **kwargs: model)
    yield rec
    pykka.ActorRegistry.stop_all()


def _codewords(parts: list[str]) -> set[str]:
    text = "\n".join(parts)
    return {word for word in ("ALPHA", "BRAVO") if word in text}


@pytest.mark.integration
@pytest.mark.parametrize(("edit", "expected"), VARIANTS)
def test_restored_agent_system_prompt(
    edit: Callable[[Path], None] | None,
    expected: str,
    recorder: PromptRecorder,
    tmp_path: Path,
) -> None:
    variant = edit.__name__ if edit else "untouched"
    data_dir = tmp_path / "team-data"
    actor_system = ActorSystem()

    # Create with prompt A, one turn, stop.
    manager = TeamManager(actor_system=actor_system, event_store=YamlEventStore(data_dir))
    runtime = manager.create_team(_team_card())
    team_id = runtime.id
    runtime.send("first turn")
    first_turn = recorder.settle(after=0)
    assert all(_codewords(parts) == {"ALPHA"} for parts in first_turn), first_turn
    manager.stop_team(team_id)

    # Edit the stored team the way an upgrade would, then restore from a fresh store.
    if edit is not None:
        edit(data_dir / str(team_id))
    manager = TeamManager(actor_system=actor_system, event_store=YamlEventStore(data_dir))
    restored = manager.resume_team(team_id)
    before = recorder.count()
    restored.send("second turn")
    second_turn = recorder.settle(after=before)

    print(f"\n[S1 {variant}] requests after restore: {len(second_turn)}; first: {second_turn[0]!r}")
    seen = [_codewords(parts) for parts in second_turn]
    assert all(words == {expected} for words in seen), (
        f"variant {variant}: expected {expected} in every request, saw {seen}: {second_turn!r}"
    )
    manager.stop_team(team_id)
