"""Spike S3: what restore does with a moved agent class, and with a moved config class.

Design: "Old teams on new code: upgrading stored documents in akgentic", spike S3.

A hierarchical team (lead; supervisor -> worker_a, worker_b) is created and stopped.
The stored team is then edited as if a class had moved since: every stored reference to
the class (``__actor_type__`` in addresses, ``__model__`` in configs, ``__type__`` in
agent cards) is changed to a path that no longer exists. Then the team is resumed.

Every test asserts the behaviour the design WANTS. A case the framework does not do yet
is a strict ``xfail`` naming the decision that will make it pass.

* A moved agent class makes the whole restore roll back (F-a): the team stays stopped
  with no actor left running, and the error names the agent, its id and the missing
  class path (D9a, ``AgentClassNotFoundError``).
* A moved config class ALSO rolls the whole restore back. The store skips the agent's
  ``StartMessage``, so the log has a gap and the restore refuses, naming the missing
  sequence number (D9b, ``EventLogIncompleteError``).
* With the class moved in the stored card only, the card no longer validates (F-i).
  The restore reports it as stored but unreadable, naming the role and the hash (D9c,
  ``AgentCardUnreadableError``; before, "No agent card stored"). Wanted, not today: the
  class path in the error too, which needs the store hook (D1).
* With the config class moved in the team's events only (the card still loads), the store
  skips that ``StartMessage``. Before D9b the restore dropped the agent and succeeded
  (F-b), re-parenting its children to the orchestrator with WARNINGs only. Now it
  checks that the loaded log is contiguous and refuses, naming the team and the missing
  sequence numbers (D9b, option 1 of akgentic-team#232).
* An upgrade that renames the stored paths back, rewriting only the ``__actor_type__``,
  ``__model__`` and ``__type__`` tags (what ``rename_class`` will do on read, D5),
  restores the whole team, children under their own parent.

Spike result (2026-12-06, akgentic-team 1.13.0, akgentic-core 1.5.15): 3 passed,
3 xfailed, each xfail failing on its own assertion. With D9a, D9b and the first half
of D9c built on this branch: 6 passed, 1 xfailed (the class path in the card error).

The rename is applied to the raw YAML before the restore, because the upgrader hook
(D1) does not exist yet; the effect on what the restore reads is the same.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pykka
import pytest
import yaml
from akgentic.core.actor_system_impl import ActorSystem

from akgentic.team import (
    AgentCardUnreadableError,
    TeamCard,
    TeamManager,
    TeamStatus,
    YamlEventStore,
)

from .conftest import RoutingAgent, RoutingConfig, get_actor_from_addr

MOVED_PREFIX = "akgentic_spike_moved"
TAGS = ("__actor_type__", "__model__", "__type__")


def _path(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _old_path(cls: type) -> str:
    """Where the class 'used to live': a module that does not exist."""
    return f"{MOVED_PREFIX}.{cls.__qualname__}"


def _rewrite(node: Any, old: str, new: str, keys: tuple[str, ...] | None) -> tuple[Any, int]:
    """Replace string values equal to ``old`` with ``new``; under ``keys`` only, if given."""
    if isinstance(node, dict):
        hits = 0
        out: dict[Any, Any] = {}
        for key, value in node.items():
            if isinstance(value, str) and value == old and (keys is None or key in keys):
                out[key], hits = new, hits + 1
            else:
                out[key], n = _rewrite(value, old, new, keys)
                hits += n
        return out, hits
    if isinstance(node, list):
        hits = 0
        items = []
        for value in node:
            item, n = _rewrite(value, old, new, keys)
            items.append(item)
            hits += n
        return items, hits
    return node, 0


def _rewrite_store(data_dir: Path, old: str, new: str, keys: tuple[str, ...] | None = None) -> int:
    """Apply ``_rewrite`` to every YAML document in the store; return the hit count."""
    total = 0
    for path in sorted(data_dir.rglob("*.yaml")):
        with path.open() as f:
            docs = list(yaml.safe_load_all(f))
        rewritten = []
        for doc in docs:
            doc, n = _rewrite(doc, old, new, keys)
            rewritten.append(doc)
            total += n
        if total:
            with path.open("w") as f:
                yaml.safe_dump_all(rewritten, f, sort_keys=False, allow_unicode=True)
    return total


def _move_class(data_dir: Path, cls: type) -> None:
    """The stored team was written when ``cls`` lived at ``_old_path(cls)``."""
    hits = _rewrite_store(data_dir, _path(cls), _old_path(cls))
    assert hits, f"no stored reference to {_path(cls)}"


def _rename_class(data_dir: Path, cls: type) -> int:
    """What a ``rename_class(old, new)`` upgrade does: rewrite the tags, nothing else."""
    return _rewrite_store(data_dir, _old_path(cls), _path(cls), keys=TAGS)


@pytest.fixture()
def stopped_team(
    hierarchical_team_card: TeamCard, tmp_path: Path
) -> Iterator[tuple[ActorSystem, Path, Any]]:
    """A hierarchical team, created and stopped; yields (actor system, data dir, team id)."""
    actor_system = ActorSystem()
    data_dir = tmp_path / "team-data"
    manager = TeamManager(actor_system=actor_system, event_store=YamlEventStore(data_dir))
    runtime = manager.create_team(hierarchical_team_card)
    time.sleep(0.2)
    manager.stop_team(runtime.id)
    yield actor_system, data_dir, runtime.id
    pykka.ActorRegistry.stop_all()


def _fresh_manager(actor_system: ActorSystem, data_dir: Path) -> TeamManager:
    return TeamManager(actor_system=actor_system, event_store=YamlEventStore(data_dir))


def _parent_name(addr: Any) -> str | None:
    parent = get_actor_from_addr(addr)._parent
    return None if parent is None else parent.name


# --- A moved agent class -------------------------------------------------------------


@pytest.mark.integration
def test_moved_agent_class_rolls_back_whole_team(stopped_team: tuple[Any, Path, Any]) -> None:
    actor_system, data_dir, team_id = stopped_team
    _move_class(data_dir, RoutingAgent)
    manager = _fresh_manager(actor_system, data_dir)
    live_before = len(pykka.ActorRegistry.get_all())

    with pytest.raises(Exception) as excinfo:
        manager.resume_team(team_id)

    print(f"\n[S3 agent class] {type(excinfo.value).__name__}: {excinfo.value}")
    process = manager.get_team(team_id)
    assert process is not None and process.status == TeamStatus.STOPPED
    assert len(pykka.ActorRegistry.get_all()) == live_before, "restore left actors running"


@pytest.mark.integration
def test_moved_agent_class_error_names_agent_and_path(
    stopped_team: tuple[Any, Path, Any],
) -> None:
    actor_system, data_dir, team_id = stopped_team
    _move_class(data_dir, RoutingAgent)

    with pytest.raises(Exception) as excinfo:
        _fresh_manager(actor_system, data_dir).resume_team(team_id)

    message = str(excinfo.value)
    print(f"\n[S3 agent class] {type(excinfo.value).__name__}: {message}")
    assert "supervisor" in message and _old_path(RoutingAgent) in message, message


# --- A moved config class ------------------------------------------------------------


@pytest.mark.integration
def test_moved_config_class_rolls_back_whole_team(stopped_team: tuple[Any, Path, Any]) -> None:
    actor_system, data_dir, team_id = stopped_team
    _move_class(data_dir, RoutingConfig)
    manager = _fresh_manager(actor_system, data_dir)
    live_before = len(pykka.ActorRegistry.get_all())

    with pytest.raises(Exception) as excinfo:
        manager.resume_team(team_id)

    print(f"\n[S3 config class] {type(excinfo.value).__name__}: {excinfo.value}")
    process = manager.get_team(team_id)
    assert process is not None and process.status == TeamStatus.STOPPED
    assert len(pykka.ActorRegistry.get_all()) == live_before, "restore left actors running"


def _move_class_in_cards_only(data_dir: Path, cls: type) -> None:
    """The card alone no longer validates; the events still do.

    With the class moved everywhere, the contiguity check (D9b) refuses first, naming
    the skipped ``StartMessage``. This isolates what the restore says about the card.
    """
    hits = _rewrite_store(data_dir / "agent_cards", _path(cls), _old_path(cls))
    assert hits, f"no stored card refers to {_path(cls)}"


@pytest.mark.integration
def test_unreadable_card_is_reported_as_unreadable(stopped_team: tuple[Any, Path, Any]) -> None:
    actor_system, data_dir, team_id = stopped_team
    _move_class_in_cards_only(data_dir, RoutingConfig)

    with pytest.raises(AgentCardUnreadableError) as excinfo:
        _fresh_manager(actor_system, data_dir).resume_team(team_id)

    message = str(excinfo.value)
    print(f"\n[S3 card only] {type(excinfo.value).__name__}: {message}")
    assert "'Supervisor'" in message and "stored but cannot be read" in message


@pytest.mark.integration
@pytest.mark.xfail(
    strict=True,
    reason=(
        "D9c, second half: the error names role and hash but not the class path; "
        "that needs the store hook (D1), which sees the raw card"
    ),
)
def test_unreadable_card_error_names_the_class_path(stopped_team: tuple[Any, Path, Any]) -> None:
    actor_system, data_dir, team_id = stopped_team
    _move_class_in_cards_only(data_dir, RoutingConfig)

    with pytest.raises(Exception) as excinfo:
        _fresh_manager(actor_system, data_dir).resume_team(team_id)

    message = str(excinfo.value)
    assert _old_path(RoutingConfig) in message, message


def _move_class_in_team_only(data_dir: Path, cls: type) -> None:
    """Move ``cls`` in the team's own documents, leaving the shared agent cards alone."""
    hits = sum(
        _rewrite_store(team_dir, _path(cls), _old_path(cls))
        for team_dir in data_dir.iterdir()
        if team_dir.is_dir() and team_dir.name != "agent_cards"
    )
    assert hits, f"no team document refers to {_path(cls)}"


@pytest.mark.integration
def test_restore_refuses_a_log_with_skipped_events(
    stopped_team: tuple[Any, Path, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """F-b in isolation: the config class is gone from the events, the card still loads.

    In a real move the card fails first (the test above); this case isolates what the
    restorer does with events the store had to skip. Wanted (D9b): the loaded log is not
    1..N, so the restore refuses and names the team and the missing sequence numbers.
    """
    actor_system, data_dir, team_id = stopped_team
    _move_class_in_team_only(data_dir, RoutingConfig)
    with (data_dir / str(team_id) / "events.yaml").open() as f:
        stored = {doc["sequence"] for doc in yaml.safe_load_all(f)}
    loaded = {event.sequence for event in YamlEventStore(data_dir).load_events(team_id)}
    missing = sorted(stored - loaded)
    assert missing, "the store skipped no event; the setup is wrong"
    manager = _fresh_manager(actor_system, data_dir)

    with caplog.at_level(logging.WARNING):
        try:
            runtime = manager.resume_team(team_id)
        except Exception as exc:  # noqa: BLE001 - any refusal is inspected below
            refusal: Exception | None = exc
        else:
            refusal = None
            # What happens today, for the spike record.
            parents = {name: _parent_name(addr) for name, addr in runtime.addrs.items()}
            warnings = [
                r.getMessage()[:160] for r in caplog.records if r.levelno == logging.WARNING
            ]
            print(f"\n[S3 events only] skipped sequences {missing}; restored anyway: {parents}")
            print(f"[S3 events only] warnings: {warnings}")

    assert refusal is not None, f"restored a log missing sequences {missing}"
    message = str(refusal)
    print(f"\n[S3 events only] {type(refusal).__name__}: {message}")
    assert str(team_id) in message, message
    assert all(str(seq) in message for seq in missing), (missing, message)
    process = manager.get_team(team_id)
    assert process is not None and process.status == TeamStatus.STOPPED


# --- The rename upgrade --------------------------------------------------------------


@pytest.mark.integration
def test_rename_upgrade_restores_moved_classes(stopped_team: tuple[Any, Path, Any]) -> None:
    actor_system, data_dir, team_id = stopped_team
    _move_class(data_dir, RoutingAgent)
    _move_class(data_dir, RoutingConfig)

    renamed = _rename_class(data_dir, RoutingAgent) + _rename_class(data_dir, RoutingConfig)
    runtime = _fresh_manager(actor_system, data_dir).resume_team(team_id)

    parents = {name: _parent_name(addr) for name, addr in runtime.addrs.items()}
    print(f"\n[S3 rename] {renamed} tags renamed; restored agents and parents: {parents}")
    assert set(runtime.addrs) == {"lead", "supervisor", "worker_a", "worker_b"}
    assert parents["worker_a"] == "supervisor" and parents["worker_b"] == "supervisor"
