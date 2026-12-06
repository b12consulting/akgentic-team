"""Spike S2: does an upgrade hook in the store reach every reader?

Design: "Old teams on new code: upgrading stored documents in akgentic", spike S2.

D1 puts an upgrader in front of every ``model_validate`` of a stored document. The hook
does not exist yet, so this spike prototypes it without touching ``src``: the YAML store
calls ``Process``, ``PersistedEvent``, ``AgentStateSnapshot`` and ``AgentCard`` only for
``model_validate`` (its annotations are deferred), so replacing those four names in
``akgentic.team.repositories.yaml`` with a stand-in that runs the upgrader first puts the
hook at exactly the store's validation points.

Every test asserts the behaviour the design WANTS; what is not built yet is a strict
``xfail`` naming the decision.

* Restore reads every kind of document (team, event, state, card) through the hook.
* An upgrade on read that renames moved classes restores the team, nothing on disk
  changes, and events written after the restore are in the current shape.
* ``copy_store`` from a store with the upgrader writes the upgraded shape, so the target
  restores without it (D7, compaction). Not today: the target stores an upgraded card
  under the hash of its new content, while the copied ``Process.agent_cards`` still
  points at the hash of the old content, so ``copy_store`` refuses the team.

Cards are content-addressed, so a store written by old code holds each card under the
hash of its OLD content, and ``team.yaml`` points at that hash. ``_written_by_old_code``
re-keys the card files and the refs after the move, or the fake old store would
point at hashes of the current shape and hide exactly that problem.

Spike result (2026-12-06, akgentic-team 1.13.0): 2 passed, 1 xfailed. Restore saw
team 1, event 24, state 1, card 4 documents through the hook; the rename changed 16
events and 2 cards, workers stayed under the supervisor, and the stored events were not
rewritten. ``copy_store`` failed the team with "card(s) ... do not resolve on the
target after copying".

akgentic-infra is not exercised here: its team service reads stored teams only through
``EventStore.load_events``, ``load_agent_states``, ``load_agent_state`` and
``list_teams`` (checked by reading akgentic-infra 1.17.0), so the hook reaches it by
construction.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pykka
import pytest
import yaml
from akgentic.core.actor_system_impl import ActorSystem
from akgentic.core.agent_card import AgentCard
from akgentic.core.messages.message import UserMessage

from akgentic.team import TeamCard, TeamManager, YamlEventStore
from akgentic.team.models import AgentStateSnapshot, PersistedEvent, Process
from akgentic.team.store_copy import copy_store

from .conftest import RoutingAgent, RoutingConfig, get_actor_from_addr
from .test_spike_moved_classes import TAGS, _move_class, _old_path, _path, _rewrite

Upgrade = Callable[[str, dict[str, Any]], dict[str, Any] | None]


class Upgrader:
    """Counts every stored document it sees, per kind; optionally renames class paths."""

    def __init__(self, renames: list[type] | None = None) -> None:
        self.seen: Counter[str] = Counter()
        self.changed: Counter[str] = Counter()
        self._renames = renames or []

    def __call__(self, kind: str, doc: dict[str, Any]) -> dict[str, Any] | None:
        self.seen[kind] += 1
        for cls in self._renames:
            doc, hits = _rewrite(doc, _old_path(cls), _path(cls), keys=TAGS)
            if hits:
                self.changed[kind] += 1
        return doc


class _Seam:
    """Stands in for a model class in the store's module: upgrade, then validate."""

    def __init__(self, model: Any, kind: str, upgrade: Upgrade) -> None:
        self._model, self._kind, self._upgrade = model, kind, upgrade

    def model_validate(self, obj: Any, *args: Any, **kwargs: Any) -> Any:
        doc = self._upgrade(self._kind, obj)
        if doc is None:
            msg = f"{self._kind} document dropped by an upgrade"
            raise ValueError(msg)
        return self._model.model_validate(doc, *args, **kwargs)


@pytest.fixture()
def install_seam(monkeypatch: pytest.MonkeyPatch) -> Callable[[Upgrade], None]:
    def install(upgrade: Upgrade) -> None:
        module = "akgentic.team.repositories.yaml"
        for name, model, kind in (
            ("Process", Process, "team"),
            ("PersistedEvent", PersistedEvent, "event"),
            ("AgentStateSnapshot", AgentStateSnapshot, "state"),
            ("AgentCard", AgentCard, "card"),
        ):
            monkeypatch.setattr(f"{module}.{name}", _Seam(model, kind, upgrade))

    return install


@pytest.fixture()
def stopped_team_with_state(
    hierarchical_team_card: TeamCard, tmp_path: Path
) -> Iterator[tuple[ActorSystem, Path, Any]]:
    """A hierarchical team that has run one message (so worker_a has a state), stopped."""
    actor_system = ActorSystem()
    data_dir = tmp_path / "team-data"
    manager = TeamManager(actor_system=actor_system, event_store=YamlEventStore(data_dir))
    runtime = manager.create_team(hierarchical_team_card)
    runtime.send(UserMessage(content="hello"))
    states = data_dir / str(runtime.id) / "states"
    deadline = time.monotonic() + 5
    while not any(states.glob("*.yaml")) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert any(states.glob("*.yaml")), "no agent state was written"
    manager.stop_team(runtime.id)
    yield actor_system, data_dir, runtime.id
    pykka.ActorRegistry.stop_all()


def _raw_card_hash(card: dict[str, Any]) -> str:
    """``hash_agent_card`` over a stored card dict, which may no longer validate."""
    payload = {k: v for k, v in card.items() if k != "can_be_hired"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _written_by_old_code(data_dir: Path, *classes: type) -> None:
    """Move ``classes`` and re-key the cards, as a store written by old code would be."""
    for cls in classes:
        _move_class(data_dir, cls)
    rekeyed: dict[str, str] = {}
    for path in sorted((data_dir / "agent_cards").glob("*.yaml")):
        new = _raw_card_hash(yaml.safe_load(path.read_text())["card"])
        if new != path.stem:
            rekeyed[path.stem] = new
            path.rename(path.with_name(f"{new}.yaml"))
    assert rekeyed, "no card changed content"
    for team_file in data_dir.glob("*/team.yaml"):
        text = team_file.read_text()
        for old, new in rekeyed.items():
            text = text.replace(old, new)
        team_file.write_text(text)


def _parents(runtime: Any) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name, addr in runtime.addrs.items():
        parent = get_actor_from_addr(addr)._parent
        out[name] = None if parent is None else parent.name
    return out


def _stored_text(data_dir: Path) -> str:
    return "\n".join(p.read_text() for p in sorted(data_dir.rglob("*.yaml")))


@pytest.mark.integration
def test_restore_reads_every_kind_through_the_seam(
    stopped_team_with_state: tuple[ActorSystem, Path, Any],
    install_seam: Callable[[Upgrade], None],
) -> None:
    actor_system, data_dir, team_id = stopped_team_with_state
    upgrader = Upgrader()
    install_seam(upgrader)

    store = YamlEventStore(data_dir)
    TeamManager(actor_system=actor_system, event_store=store).resume_team(team_id)

    print(f"\n[S2 restore] documents seen per kind: {dict(upgrader.seen)}")
    assert {"team", "event", "state", "card"} <= set(upgrader.seen), dict(upgrader.seen)


@pytest.mark.integration
def test_upgrade_on_read_restores_and_leaves_disk_alone(
    stopped_team_with_state: tuple[ActorSystem, Path, Any],
    install_seam: Callable[[Upgrade], None],
) -> None:
    actor_system, data_dir, team_id = stopped_team_with_state
    _written_by_old_code(data_dir, RoutingAgent, RoutingConfig)
    events_before = (data_dir / str(team_id) / "events.yaml").read_text()
    upgrader = Upgrader(renames=[RoutingAgent, RoutingConfig])
    install_seam(upgrader)

    store = YamlEventStore(data_dir)
    runtime = TeamManager(actor_system=actor_system, event_store=store).resume_team(team_id)
    runtime.send(UserMessage(content="after restore"))
    time.sleep(0.3)

    parents = _parents(runtime)
    print(f"\n[S2 upgrade] changed per kind: {dict(upgrader.changed)}; parents: {parents}")
    assert parents["worker_a"] == "supervisor" and parents["worker_b"] == "supervisor"

    events_after = (data_dir / str(team_id) / "events.yaml").read_text()
    assert events_after.startswith(events_before), "a stored event was rewritten"
    appended = events_after[len(events_before) :]
    assert appended, "no event was written after the restore"
    assert _old_path(RoutingAgent) not in appended, "a new event was written in the old shape"


@pytest.mark.integration
@pytest.mark.xfail(
    strict=True,
    reason=(
        "D7 needs card re-keying: the target stores an upgraded card under its new hash, "
        "the copied Process.agent_cards still points at the old one"
    ),
)
def test_copy_store_compacts_to_the_upgraded_shape(
    stopped_team_with_state: tuple[ActorSystem, Path, Any],
    install_seam: Callable[[Upgrade], None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor_system, data_dir, team_id = stopped_team_with_state
    _written_by_old_code(data_dir, RoutingAgent, RoutingConfig)
    install_seam(Upgrader(renames=[RoutingAgent, RoutingConfig]))
    target_dir = tmp_path / "compacted"

    report = copy_store(YamlEventStore(data_dir), YamlEventStore(target_dir))
    print(f"\n[S2 copy] {report}")
    assert not report.failed, report.failed

    # The compacted store needs no upgrader any more.
    monkeypatch.undo()
    assert _old_path(RoutingAgent) not in _stored_text(target_dir)
    manager = TeamManager(actor_system=actor_system, event_store=YamlEventStore(target_dir))
    runtime = manager.resume_team(team_id)
    assert _parents(runtime)["worker_a"] == "supervisor"
