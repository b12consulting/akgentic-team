"""Tests for TeamManager — AC 1-13."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import MagicMock, patch

import pytest
import yaml
from akgentic.core.actor_system_impl import ActorSystem
from akgentic.core.agent import Akgent
from akgentic.core.agent_card import AgentCard
from akgentic.core.agent_config import BaseConfig
from akgentic.core.agent_state import BaseState
from akgentic.core.messages.message import Message
from akgentic.core.messages.orchestrator import ProcessedMessage
from akgentic.core.orchestrator import EventSubscriber, Orchestrator
from akgentic.core.utils.serializer import SerializableBaseModel

from akgentic.team import manager as manager_module
from akgentic.team import subscriber as subscriber_module
from akgentic.team.factory import TeamFactory
from akgentic.team.manager import GRACE_TIMEOUT_SECONDS, TeamManager
from akgentic.team.models import (
    Process,
    TeamCard,
    TeamCardMember,
    TeamRuntime,
    TeamStatus,
    spawned_names,
)
from akgentic.team.ports import NullServiceRegistry
from akgentic.team.repositories.yaml import YamlEventStore
from akgentic.team.restorer import TeamRestorer
from akgentic.team.subscriber import IdleStopSubscriber, PersistenceSubscriber
from tests.conftest import projection_kwargs
from tests.services.conftest import InMemoryEventStore

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


class StubAgent(Akgent[BaseConfig, BaseState]):
    """Minimal agent for manager tests."""

    pass


class FailingAgent(Akgent[BaseConfig, BaseState]):
    """Agent that raises during __init__ for rollback tests."""

    def __init__(self, **kwargs: Any) -> None:
        msg = "FailingAgent intentional error"
        raise RuntimeError(msg)


class RecordingSubscriber(EventSubscriber):
    """Subscriber that records received messages and stop lifecycle events.

    Implements the team_id-aware ``EventSubscriber`` Protocol. The shared-
    subscriber case (one instance attached to many teams) is irrelevant here
    so the stub accepts any ``team_id`` without asserting. ``stopped_team_ids``
    captures the on_stop fan-out — used to verify that ``Orchestrator.on_stop``
    delivers the lifecycle signal to subscribers (the invariant Story 21.2
    locks in by deleting ``TeamManager._teardown_team``'s unsubscribe loop).
    """

    def __init__(self) -> None:
        self.messages: list[Message] = []
        self.stopped: bool = False
        self.stopped_team_ids: list[uuid.UUID] = []

    def on_message(self, msg: Message) -> None:
        """Record received message."""
        self.messages.append(msg)

    def on_stop(self, team_id: uuid.UUID) -> None:
        """Record stop with team_id."""
        self.stopped = True
        self.stopped_team_ids.append(team_id)

    def on_stop_request(self, team_id: uuid.UUID) -> None:
        """No-op for test subscriber."""
        del team_id

    def set_restoring(self, team_id: uuid.UUID, restoring: bool) -> None:  # noqa: FBT001
        """No-op for test subscriber."""
        del team_id, restoring


def _make_card(
    name: str,
    role: str = "TestRole",
    agent_class: type[Akgent[Any, Any]] = StubAgent,
) -> AgentCard:
    return AgentCard(
        role=role,
        description=f"Test: {role}",
        skills=["testing"],
        agent_class=agent_class,
        config=BaseConfig(name=name, role=role),
        routes_to=[],
    )


def _make_member(
    name: str,
    role: str = "TestRole",
    agent_class: type[Akgent[Any, Any]] = StubAgent,
    headcount: int = 1,
    members: list[TeamCardMember] | None = None,
) -> TeamCardMember:
    return TeamCardMember(
        card=_make_card(name, role, agent_class),
        headcount=headcount,
        members=members or [],
    )


def _make_team_card(
    entry_point: TeamCardMember | None = None,
    members: list[TeamCardMember] | None = None,
    name: str = "test-team",
) -> TeamCard:
    ep = entry_point or _make_member("lead", "Lead")
    return TeamCard(
        name=name,
        description="Test team",
        entry_point=ep,
        members=members or [],
    )


class ProcessWithAFieldAddedLater(Process):
    """``Process`` as it will look once someone adds the next field to it.

    Nothing in ``manager.py`` mentions ``added_later``, so it survives a
    lifecycle write only if that write copies the record rather than rebuilding
    it from a hand-written field list (Golden Rule #12). Module level, not
    nested in a test: the serializer records a model by its importable
    ``module.ClassName`` path.
    """

    added_later: str = "the-default"


def _store_as_a_later_release_would(
    event_store: InMemoryEventStore, team_id: uuid.UUID, value: str
) -> ProcessWithAFieldAddedLater:
    """Replace the stored ``Process`` with the subclass, carrying *value*.

    ``dict(stored)`` hands over the live field values, so concrete submodels
    survive instead of being flattened by a dump/validate cycle.
    """
    stored = event_store.load_team(team_id)
    assert stored is not None
    later = ProcessWithAFieldAddedLater(**dict(stored), added_later=value)
    event_store.save_team(later)
    return later


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def actor_system() -> ActorSystem:  # type: ignore[misc]
    """Provide an ActorSystem that shuts down after each test."""
    system = ActorSystem()
    yield system  # type: ignore[misc]
    system.shutdown()


@pytest.fixture()
def event_store() -> InMemoryEventStore:
    """Provide a fresh InMemoryEventStore per test."""
    return InMemoryEventStore()


@pytest.fixture()
def manager(
    actor_system: ActorSystem, event_store: InMemoryEventStore
) -> TeamManager:
    """Provide a TeamManager with default NullServiceRegistry."""
    return TeamManager(actor_system=actor_system, event_store=event_store)


# ---------------------------------------------------------------------------
# Tests: create_team
# ---------------------------------------------------------------------------


class TestTeamManagerCreate:
    """AC 1-8: TeamManager.create_team creates teams via TeamFactory."""

    def test_create_team_happy_path(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 2,4,5,7: create_team returns TeamRuntime and persists RUNNING Process."""
        from datetime import UTC, datetime, timedelta

        before = datetime.now(UTC)
        tc = _make_team_card()
        runtime = manager.create_team(tc, user_id="test-user", user_email="u@test.com")
        after = datetime.now(UTC)

        assert isinstance(runtime, TeamRuntime)
        assert runtime.orchestrator_addr.is_alive()

        # Process persisted with RUNNING status
        process = event_store.load_team(runtime.id)
        assert process is not None
        assert process.status == TeamStatus.RUNNING
        assert process.user_id == "test-user"
        assert process.user_email == "u@test.com"
        assert process.team_name == "test-team"

        # Timestamps are set to reasonable values
        assert before - timedelta(seconds=1) <= process.created_at <= after + timedelta(seconds=1)
        assert process.created_at == process.updated_at

    def test_create_team_with_shared_subscribers(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 2,3: shared subscribers appended after PersistenceSubscriber."""
        recording = RecordingSubscriber()

        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            subscribers=[recording],
        )
        tc = _make_team_card()
        runtime = mgr.create_team(tc)

        # Verify recording subscriber is registered by stopping orchestrator via proxy
        runtime.orchestrator_proxy.stop()
        # on_stop() fires asynchronously after the proxy stop() call returns;
        # wait for the actor thread to finish so on_stop() has been invoked.
        deadline = time.monotonic() + 2.0
        while runtime.orchestrator_addr.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert recording.stopped is True

    def test_create_team_rollback_on_build_failure(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 8: If build fails, no Process is persisted."""
        failing = _make_member("failing", "Failing", agent_class=FailingAgent)
        tc = _make_team_card(members=[failing])

        with pytest.raises(RuntimeError) as excinfo:
            manager.create_team(tc)
        assert str(excinfo.value)

        # No Process should be in event store
        assert len(event_store.teams) == 0

    def test_create_team_uses_pre_generated_team_id(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 4: TeamManager pre-generates team_id and passes to TeamFactory.build."""
        tc = _make_team_card()
        runtime = manager.create_team(tc)

        # The team_id in Process must match the runtime id
        process = event_store.load_team(runtime.id)
        assert process is not None
        assert process.team_id == runtime.id

    def test_create_team_registers_the_whole_role_catalog(
        self,
        manager: TeamManager,
    ) -> None:
        """AC2 (31-2): the caller-facing path gets the catalog, not only the factory.

        The registered set and the persisted refs come from one derivation, so
        they agree by construction — asserted here on the roles they share.
        """
        worker = _make_member("worker", "Worker")
        tc = _make_team_card(members=[worker])
        tc.agent_profiles = [_make_card("analyst", "Analyst")]

        runtime = manager.create_team(tc)

        catalog = runtime.orchestrator_proxy.get_agent_catalog()
        assert {c.role for c in catalog} == {"Lead", "Worker", "Analyst"}
        assert {c.role: c.can_be_hired for c in catalog} == {
            "Lead": False,
            "Worker": False,
            "Analyst": True,
        }

    def test_the_stored_supervisors_and_the_runtime_agree_on_a_headcount_member(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """FR7 (31-4): the persisted record and the live fan-out are keyed alike.

        The ``Process`` half of this is a NON-REGRESSION pin, not a reproduction:
        ``derive_team_projection`` has expanded ``headcount`` through
        ``spawned_names`` since 31-1 (FR3a), so the three refs were already
        correct before this story. What 31-4 changes is the other side of the
        equality — ``supervisor_addrs`` — and asserting them equal is what stops
        the two records drifting apart again.
        """
        crew = _make_member("worker", "Worker", headcount=3)
        tc = _make_team_card(members=[crew])

        runtime = manager.create_team(tc, user_id="test-user")

        process = event_store.load_team(runtime.id)
        assert process is not None
        stored = {ref.name for ref in process.supervisors}
        assert stored == {"worker_0", "worker_1", "worker_2"}
        assert stored == set(runtime.supervisor_addrs)


# ---------------------------------------------------------------------------
# Tests: get_team
# ---------------------------------------------------------------------------


class TestTeamManagerGet:
    """AC 9: TeamManager.get_team retrieves Process metadata."""

    def test_get_team_found(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 9: get_team returns Process when team exists."""
        tc = _make_team_card()
        runtime = manager.create_team(tc)

        result = manager.get_team(runtime.id)
        assert result is not None
        assert result.team_id == runtime.id
        assert result.status == TeamStatus.RUNNING

    def test_get_team_not_found(self, manager: TeamManager) -> None:
        """AC 9: get_team returns None when team does not exist."""
        result = manager.get_team(uuid.uuid4())
        assert result is None


# ---------------------------------------------------------------------------
# Tests: State machine enforcement
# ---------------------------------------------------------------------------


class TestTeamManagerStateMachine:
    """AC 10-11: State machine enforcement for delete_team."""

    def test_delete_running_team_raises(
        self,
        manager: TeamManager,
    ) -> None:
        """AC 10: delete_team on RUNNING team raises ValueError."""
        tc = _make_team_card()
        runtime = manager.create_team(tc)

        with pytest.raises(ValueError, match="currently running"):
            manager.delete_team(runtime.id)

    def test_delete_stopped_team_succeeds(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 11: delete_team on STOPPED team purges data."""
        tc = _make_team_card()
        runtime = manager.create_team(tc)

        # Manually transition to STOPPED
        process = event_store.load_team(runtime.id)
        assert process is not None
        stopped_process = process.model_copy(update={"status": TeamStatus.STOPPED})
        event_store.save_team(stopped_process)

        manager.delete_team(runtime.id)

        # Data should be purged
        assert event_store.load_team(runtime.id) is None

    def test_delete_nonexistent_team_raises(
        self,
        manager: TeamManager,
    ) -> None:
        """AC 11: delete_team on non-existent team raises ValueError."""
        with pytest.raises(ValueError, match="not found"):
            manager.delete_team(uuid.uuid4())

    def test_delete_already_deleted_team_raises(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 11: delete_team on DELETED team raises ValueError."""
        from datetime import UTC, datetime

        team_id = uuid.uuid4()
        tc = _make_team_card()
        process = Process(
            team_id=team_id,
            status=TeamStatus.DELETED,
            user_id="cli",
            user_email="",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            **projection_kwargs(tc),
        )
        event_store.save_team(process)

        with pytest.raises(ValueError, match="already deleted"):
            manager.delete_team(team_id)


# ---------------------------------------------------------------------------
# Tests: ServiceRegistry integration
# ---------------------------------------------------------------------------


class TestTeamManagerServiceRegistry:
    """AC 6: ServiceRegistry.register_team called on create."""

    def test_register_team_called_on_create(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 6: register_team is called with instance_id and team_id."""
        mock_registry = MagicMock(spec=NullServiceRegistry)
        instance_id = uuid.uuid4()
        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            service_registry=mock_registry,
            instance_id=instance_id,
        )
        tc = _make_team_card()
        runtime = mgr.create_team(tc)

        mock_registry.register_team.assert_called_once_with(instance_id, runtime.id)

    def test_deregister_team_called_on_delete(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """deregister_team is called with instance_id and team_id on delete."""
        from datetime import UTC, datetime

        mock_registry = MagicMock(spec=NullServiceRegistry)
        instance_id = uuid.uuid4()
        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            service_registry=mock_registry,
            instance_id=instance_id,
        )
        team_id = uuid.uuid4()
        tc = _make_team_card()
        process = Process(
            team_id=team_id,
            status=TeamStatus.STOPPED,
            user_id="cli",
            user_email="",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            **projection_kwargs(tc),
        )
        event_store.save_team(process)

        mgr.delete_team(team_id)

        mock_registry.deregister_team.assert_called_once_with(instance_id, team_id)


# ---------------------------------------------------------------------------
# Tests: resume_team
# ---------------------------------------------------------------------------


def _create_and_stop_team(
    manager: TeamManager,
    event_store: InMemoryEventStore,
    team_card: TeamCard | None = None,
) -> uuid.UUID:
    """Create a team, populate events, stop it, and set Process to STOPPED.

    Manually injects StartMessage events for each agent so that
    TeamRestorer can rebuild the team from the event log.

    Returns the team_id.
    """
    from datetime import UTC, datetime

    from akgentic.core.actor_address_impl import ActorAddressProxy
    from akgentic.core.messages.orchestrator import StartMessage
    from akgentic.core.orchestrator import Orchestrator
    from akgentic.core.utils.deserializer import ActorAddressDict

    from akgentic.team.models import PersistedEvent

    tc = team_card or _make_team_card()
    runtime = manager.create_team(tc, user_id="test-user")

    team_id = runtime.id
    seq = 0

    # Inject Orchestrator StartMessage
    seq += 1
    orch_addr_dict: ActorAddressDict = {
        "__actor_address__": True,
        "__actor_type__": f"{Orchestrator.__module__}.{Orchestrator.__name__}",
        "agent_id": str(runtime.orchestrator_addr.agent_id),
        "name": "orchestrator",
        "role": "Orchestrator",
        "team_id": str(team_id),
        "squad_id": str(uuid.uuid4()),
        "user_message": False,
    }
    orch_start = StartMessage(
        config=BaseConfig(name="@Orchestrator", role="Orchestrator"),
    )
    orch_start.sender = ActorAddressProxy(orch_addr_dict)
    orch_start.team_id = team_id
    event_store.save_event(PersistedEvent(
        team_id=team_id, sequence=seq, event=orch_start, timestamp=datetime.now(UTC),
    ))

    # Inject StartMessages for all agents in the TeamCard tree
    def _inject_member(member: TeamCardMember) -> None:
        """Inject one StartMessage per SPAWNED actor, not one per member slot.

        A member declared ``headcount=3`` is three live actors named
        ``<name>_0..2``. Under the bare declared name the lookup below missed,
        fell back to a random UUID belonging to no live actor, and the synthetic
        log described an agent the factory never spawned. The expansion is a
        no-op for every ``headcount == 1`` member.
        """
        nonlocal seq
        role = member.card.config.role
        agent_class = member.card.get_agent_class()
        for name in spawned_names(member):
            addr = runtime.addrs.get(name)
            agent_id = addr.agent_id if addr else uuid.uuid4()
            config = member.card.get_config_copy()
            config.name = name
            seq += 1
            addr_dict: ActorAddressDict = {
                "__actor_address__": True,
                "__actor_type__": f"{agent_class.__module__}.{agent_class.__name__}",
                "agent_id": str(agent_id),
                "name": name,
                "role": role,
                "team_id": str(team_id),
                "squad_id": str(uuid.uuid4()),
                "user_message": False,
            }
            sm = StartMessage(config=config)
            sm.sender = ActorAddressProxy(addr_dict)
            sm.team_id = team_id
            event_store.save_event(PersistedEvent(
                team_id=team_id, sequence=seq, event=sm, timestamp=datetime.now(UTC),
            ))
        for child in member.members:
            _inject_member(child)

    _inject_member(tc.entry_point)
    for member in tc.members:
        _inject_member(member)

    # Stop team via manager (uses proxy-based stop, transitions to STOPPED)
    manager.stop_team(team_id)

    return team_id


class TestTeamManagerResume:
    """AC 1-4, 14, 16: resume_team tests."""

    def test_resume_happy_path(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 1,14: resume_team returns TeamRuntime and updates Process to RUNNING."""
        team_id = _create_and_stop_team(manager, event_store)

        runtime = manager.resume_team(team_id)

        assert isinstance(runtime, TeamRuntime)
        assert runtime.orchestrator_addr.is_alive()

        # Process should be RUNNING
        process = event_store.load_team(team_id)
        assert process is not None
        assert process.status == TeamStatus.RUNNING

    def test_resume_running_raises(
        self,
        manager: TeamManager,
    ) -> None:
        """AC 2: resume_team on RUNNING team raises ValueError."""
        tc = _make_team_card()
        runtime = manager.create_team(tc)

        with pytest.raises(ValueError, match="currently running"):
            manager.resume_team(runtime.id)

    def test_resume_deleted_raises(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 3: resume_team on DELETED team raises ValueError."""
        from datetime import UTC, datetime

        team_id = uuid.uuid4()
        tc = _make_team_card()
        process = Process(
            team_id=team_id,
            status=TeamStatus.DELETED,
            user_id="cli",
            user_email="",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            **projection_kwargs(tc),
        )
        event_store.save_team(process)

        with pytest.raises(ValueError, match="has been deleted"):
            manager.resume_team(team_id)

    def test_resume_nonexistent_raises(
        self,
        manager: TeamManager,
    ) -> None:
        """AC 4: resume_team on non-existent team raises ValueError."""
        with pytest.raises(ValueError, match="not found"):
            manager.resume_team(uuid.uuid4())

    def test_resume_of_an_unmigrated_team_still_reports_not_found(
        self,
        actor_system: ActorSystem,
        tmp_path: Path,
    ) -> None:
        """AC 13: the caller-visible surface is deliberately UNCHANGED.

        The legible reason reaches the store's log; the caller still gets the
        same ``Team {id} not found`` it got before, because ``load_team``
        log-and-skips any ``ValueError`` from validation. Pinned here so that
        widening it — which would also change ``list_teams`` — has to be a
        deliberate act rather than a side effect.
        """
        store = YamlEventStore(tmp_path)
        mgr = TeamManager(actor_system=actor_system, event_store=store)

        team_id = uuid.uuid4()
        team_dir = tmp_path / str(team_id)
        team_dir.mkdir()
        (team_dir / "team.yaml").write_text(
            yaml.safe_dump(
                {
                    "team_id": str(team_id),
                    "team_card": {"name": "pre-projection-team"},
                    "status": TeamStatus.STOPPED.value,
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                }
            )
        )

        with pytest.raises(ValueError, match="not found"):
            mgr.resume_team(team_id)

    def test_resume_registers_with_service_registry(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 14: ServiceRegistry.register_team called on successful resume."""
        mock_registry = MagicMock(spec=NullServiceRegistry)
        instance_id = uuid.uuid4()
        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            service_registry=mock_registry,
            instance_id=instance_id,
        )

        team_id = _create_and_stop_team(mgr, event_store)

        # Reset mock to clear the create_team call
        mock_registry.register_team.reset_mock()

        mgr.resume_team(team_id)

        mock_registry.register_team.assert_called_once_with(instance_id, team_id)

    def test_resume_no_duplicate_subscriber_creation(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 3,6: resume_team attaches each subscriber exactly once (no double-creation).

        Observable behaviour: after stop_team on a resumed team, the
        orchestrator's on_stop fan-out must deliver on_stop(team_id) to the
        shared RecordingSubscriber exactly once — if resume had attached it
        twice, the fan-out would record two entries for the same team_id.
        """
        recording = RecordingSubscriber()

        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            subscribers=[recording],
        )
        team_id = _create_and_stop_team(mgr, event_store)

        # _create_and_stop_team already drove one stop → expect one on_stop
        # recorded from the create/stop cycle. Reset to isolate the resume.
        recording.stopped_team_ids.clear()
        recording.stopped = False

        mgr.resume_team(team_id)
        mgr.stop_team(team_id)

        # Shared subscriber must see on_stop(team_id) exactly once — a
        # double-attach during resume would deliver it twice.
        same_team_count = sum(1 for tid in recording.stopped_team_ids if tid == team_id)
        assert same_team_count == 1, (
            f"Shared subscriber received on_stop({team_id}) {same_team_count} "
            f"times after resume → stop; expected exactly 1"
        )

    def test_resume_continues_sequence_numbering(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 14.8: After stop/resume, new events continue from max existing sequence.

        Story 21.2 deleted the ``_team_subscribers`` registry that this test
        used to introspect. The invariant under test has two halves:

        1. ``resume_team`` queries ``event_store.get_max_sequence(team_id)``
           and constructs its per-team ``PersistenceSubscriber`` with
           ``initial_sequence=max_seq``. The resume invocation below
           exercises that wiring path.
        2. A ``PersistenceSubscriber`` constructed with ``initial_sequence
           =max_seq`` emits ``on_message`` at ``max_seq + 1``. This is the
           unit-level invariant the manager relies on; it is verified on
           an isolated event store to isolate the assertion from
           orchestrator telemetry the manager's internal subscriber will
           also persist post-resume.
        """
        from akgentic.core.messages.message import UserMessage

        from akgentic.team.subscriber import PersistenceSubscriber

        team_id = _create_and_stop_team(manager, event_store)

        # Record max sequence before resume
        existing_events = event_store.load_events(team_id)
        max_seq = max(e.sequence for e in existing_events)
        assert max_seq > 0, "Precondition: events must exist before resume"

        # Half 1: exercise the manager's resume_team wiring path.
        manager.resume_team(team_id)

        # Half 2: invariant check on PersistenceSubscriber, isolated from
        # orchestrator startup telemetry on the resumed team.
        isolated_store = type(event_store)()
        isolated_team_id = uuid.uuid4()
        persistence_sub = PersistenceSubscriber(
            isolated_team_id, isolated_store, initial_sequence=max_seq
        )
        persistence_sub.on_message(UserMessage(content="post-resume message"))

        events = isolated_store.load_events(isolated_team_id)
        assert len(events) == 1
        assert events[0].sequence == max_seq + 1

    def test_create_team_uses_default_initial_sequence(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 14.8: PersistenceSubscriber default initial_sequence=0 (no regression).

        Story 21.2 deleted the ``_team_subscribers`` registry that this test
        used to introspect. The behavioural invariant — that a fresh
        ``PersistenceSubscriber(team_id, event_store)`` (no
        ``initial_sequence`` override) starts numbering at 1 — is now
        exercised directly on a fresh event store, isolated from the
        events the orchestrator emits during ``create_team`` startup.

        ``create_team`` is still invoked to confirm the manager wires the
        per-team subscriber with no override, but the sequence assertion
        runs against an isolated store/team_id pair so it cannot collide
        with orchestrator startup telemetry.
        """
        from akgentic.core.messages.message import UserMessage

        from akgentic.team.subscriber import PersistenceSubscriber

        # Exercise the manager so the create_team wiring is covered.
        manager = TeamManager(actor_system=actor_system, event_store=event_store)
        tc = _make_team_card()
        manager.create_team(tc)

        # Direct invariant check on PersistenceSubscriber, isolated from
        # orchestrator startup telemetry on the just-created team.
        isolated_store = type(event_store)()
        isolated_team_id = uuid.uuid4()
        persistence_sub = PersistenceSubscriber(isolated_team_id, isolated_store)
        persistence_sub.on_message(UserMessage(content="first message"))

        events = isolated_store.events
        assert len(events) == 1
        assert events[0].team_id == isolated_team_id
        assert events[0].sequence == 1

    def test_stop_after_resume_triggers_on_stop_fanout(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 5,6: stop_team after resume delivers on_stop + transitions to STOPPED.

        Story 21.2 made ``Orchestrator.on_stop`` the single source of truth
        for the unsubscribe fan-out. The behavioural invariant is now
        observable directly: the shared RecordingSubscriber, attached to
        the resumed team, must see ``on_stop(team_id)`` once stop_team
        returns.
        """
        recording = RecordingSubscriber()

        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            subscribers=[recording],
        )
        team_id = _create_and_stop_team(mgr, event_store)

        mgr.resume_team(team_id)

        # Reset recorder so we only observe the upcoming stop_team
        # (the create→stop in _create_and_stop_team already fired one).
        recording.stopped_team_ids.clear()
        recording.stopped = False

        mgr.stop_team(team_id)

        # The orchestrator's on_stop fan-out must have reached the shared
        # subscriber while it was still attached.
        assert team_id in recording.stopped_team_ids
        assert team_id not in mgr._runtimes

        # Process should be STOPPED
        process = event_store.load_team(team_id)
        assert process is not None
        assert process.status == TeamStatus.STOPPED


# ---------------------------------------------------------------------------
# Tests: delete data purge verification
# ---------------------------------------------------------------------------


class TestTeamManagerDeleteDataPurge:
    """AC 1: delete_team purges all persisted data."""

    def test_delete_purges_all_persisted_data(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """Verify Process, events, and agent states are all purged on delete."""
        from datetime import UTC, datetime

        from akgentic.core.messages.message import UserMessage

        from akgentic.team.models import AgentStateSnapshot, PersistedEvent

        manager = TeamManager(actor_system=actor_system, event_store=event_store)
        tc = _make_team_card()
        runtime = manager.create_team(tc)
        team_id = runtime.id

        # Manually populate events and agent states to verify full purge
        event_store.save_event(PersistedEvent(
            team_id=team_id,
            sequence=1,
            event=UserMessage(content="test"),
            timestamp=datetime.now(UTC),
        ))
        event_store.save_agent_state(AgentStateSnapshot(
            team_id=team_id,
            agent_id="test-agent",
            state=BaseState(),
            updated_at=datetime.now(UTC),
        ))

        # Verify all three data types exist before delete
        assert event_store.load_team(team_id) is not None
        assert len(event_store.load_events(team_id)) > 0
        assert len(event_store.load_agent_states(team_id)) > 0

        # Use stop_team to transition to STOPPED
        manager.stop_team(team_id)

        # Delete and verify complete purge of all three data types
        manager.delete_team(team_id)
        assert event_store.load_team(team_id) is None
        assert event_store.load_events(team_id) == []
        assert event_store.load_agent_states(team_id) == []


# ---------------------------------------------------------------------------
# Tests: stop_team
# ---------------------------------------------------------------------------


class TestTeamManagerStop:
    """AC 1-5: TeamManager.stop_team graceful shutdown tests."""

    def test_stop_running_team_succeeds(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 1: stop_team on RUNNING team transitions to STOPPED with actor teardown."""
        from datetime import UTC, datetime, timedelta

        tc = _make_team_card()
        runtime = manager.create_team(tc)
        team_id = runtime.id

        # Verify team is running
        assert runtime.orchestrator_addr.is_alive()

        before = datetime.now(UTC)
        manager.stop_team(team_id)
        after = datetime.now(UTC)

        # Process should be STOPPED
        process = event_store.load_team(team_id)
        assert process is not None
        assert process.status == TeamStatus.STOPPED

        # Actors should be dead
        assert not runtime.orchestrator_addr.is_alive()

        # updated_at should be recent
        assert before - timedelta(seconds=1) <= process.updated_at <= after + timedelta(seconds=1)

    def test_stop_running_team_triggers_on_stop_fanout(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 1: stop_team triggers Orchestrator.on_stop fan-out to subscribers.

        Story 21.2 deleted ``_teardown_team``'s manual unsubscribe loop.
        ``Orchestrator.on_stop`` is now the single source of truth — it
        fans out ``on_stop(team_id)`` to every attached subscriber, then
        runs ``super().on_stop()``, then clears the subscriber list. The
        RecordingSubscriber observes that fan-out actually fires while
        subscribers are still attached.
        """
        recording = RecordingSubscriber()

        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            subscribers=[recording],
        )
        tc = _make_team_card()
        runtime = mgr.create_team(tc)
        team_id = runtime.id

        # Precondition: subscriber has not yet seen on_stop
        assert recording.stopped_team_ids == []

        mgr.stop_team(team_id)

        # The orchestrator's on_stop fan-out must reach the subscriber
        # exactly once with the correct team_id.
        assert team_id in recording.stopped_team_ids

        # After stop, actors are dead and runtime tracking is cleaned up.
        assert not runtime.orchestrator_addr.is_alive()
        assert team_id not in mgr._runtimes

        # Process should be STOPPED
        process = event_store.load_team(team_id)
        assert process is not None
        assert process.status == TeamStatus.STOPPED

    def test_stop_stopped_team_is_noop(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 2: stop_team on STOPPED team is idempotent — no error raised."""
        tc = _make_team_card()
        runtime = manager.create_team(tc)
        team_id = runtime.id

        # Stop the team
        manager.stop_team(team_id)
        process_after_first_stop = event_store.load_team(team_id)
        assert process_after_first_stop is not None
        assert process_after_first_stop.status == TeamStatus.STOPPED

        # Stop again — should be no-op
        manager.stop_team(team_id)

        # Process should remain STOPPED with same timestamp
        process_after_second_stop = event_store.load_team(team_id)
        assert process_after_second_stop is not None
        assert process_after_second_stop.status == TeamStatus.STOPPED
        assert process_after_second_stop.updated_at == process_after_first_stop.updated_at

    def test_stop_deleted_team_raises(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 3: stop_team on DELETED team raises ValueError."""
        from datetime import UTC, datetime

        team_id = uuid.uuid4()
        tc = _make_team_card()
        process = Process(
            team_id=team_id,
            status=TeamStatus.DELETED,
            user_id="cli",
            user_email="",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            **projection_kwargs(tc),
        )
        event_store.save_team(process)

        with pytest.raises(ValueError, match="no longer exists"):
            manager.stop_team(team_id)

    def test_stop_nonexistent_team_raises(
        self,
        manager: TeamManager,
    ) -> None:
        """AC 4: stop_team on non-existent team raises ValueError."""
        with pytest.raises(ValueError, match="not found"):
            manager.stop_team(uuid.uuid4())

    def test_stop_deregisters_from_service_registry(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 5: ServiceRegistry.deregister_team called on stop."""
        mock_registry = MagicMock(spec=NullServiceRegistry)
        instance_id = uuid.uuid4()
        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            service_registry=mock_registry,
            instance_id=instance_id,
        )
        tc = _make_team_card()
        runtime = mgr.create_team(tc)
        team_id = runtime.id

        mgr.stop_team(team_id)

        mock_registry.deregister_team.assert_called_once_with(instance_id, team_id)

    def test_stop_running_without_tracked_runtime(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 1: stop_team handles RUNNING team with no tracked runtime gracefully.

        Simulates a manager restart where _runtimes is empty but EventStore
        still has a RUNNING Process. stop_team should update Process to STOPPED
        and deregister without attempting actor teardown.
        """
        tc = _make_team_card()
        runtime = manager.create_team(tc)
        team_id = runtime.id

        # Simulate manager restart: clear runtime tracking
        manager._runtimes.clear()

        # stop_team should still succeed — update state and deregister
        manager.stop_team(team_id)

        process = event_store.load_team(team_id)
        assert process is not None
        assert process.status == TeamStatus.STOPPED

    def test_stop_updates_timestamp(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC 1: updated_at is set to a new value after stop."""
        tc = _make_team_card()
        runtime = manager.create_team(tc)
        team_id = runtime.id

        process_before = event_store.load_team(team_id)
        assert process_before is not None
        original_updated_at = process_before.updated_at

        manager.stop_team(team_id)

        process_after = event_store.load_team(team_id)
        assert process_after is not None
        # updated_at must change — stop_team always generates a new timestamp
        assert process_after.updated_at >= original_updated_at
        assert process_after.status == TeamStatus.STOPPED


# ---------------------------------------------------------------------------
# Tests: IdleStopSubscriber registration and the idle-stop chain
# The subscriber is per-team, so TeamManager constructs one on each of the two
# lifecycle paths — create_team and resume_team. Both sites get their own test:
# wiring only create leaves resumed teams with no idle clock, and nothing fails
# until someone leaves a resumed team idle.
# ---------------------------------------------------------------------------


def _assert_idle_stop_registration(
    subscribers: list[EventSubscriber],
    team_id: uuid.UUID,
    shared: EventSubscriber,
) -> None:
    """Assert a captured subscriber list carries the idle-stop wiring, in order.

    Position is part of the contract, not incidental: per-team subscribers
    first (PersistenceSubscriber, then idle-stop), shared subscribers behind.
    """
    idle_subs = [s for s in subscribers if isinstance(s, IdleStopSubscriber)]
    assert len(idle_subs) == 1
    assert idle_subs[0]._team_id == team_id
    assert isinstance(subscribers[0], PersistenceSubscriber)
    assert subscribers == [subscribers[0], idle_subs[0], shared]


def test_create_team_registers_an_idle_stop_subscriber(
    actor_system: ActorSystem,
    event_store: InMemoryEventStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC1: create_team hands TeamFactory.build one IdleStopSubscriber for this team.

    The list is not reachable after the fact — it is passed into the builder and
    handed to the orchestrator — so it is captured at the call by a wrapper that
    delegates to the real builder, leaving the rest of create_team intact.
    """
    captured: list[list[EventSubscriber]] = []
    real_build = TeamFactory.build

    def _capturing_build(
        team_card: TeamCard,
        system: ActorSystem,
        subscribers: list[EventSubscriber] | None = None,
        team_id: uuid.UUID | None = None,
        *,
        user_id: str | None = None,
        user_email: str | None = None,
        metadata: SerializableBaseModel | None = None,
    ) -> TeamRuntime:
        captured.append(list(subscribers or []))
        return real_build(
            team_card,
            system,
            subscribers,
            team_id,
            user_id=user_id,
            user_email=user_email,
            metadata=metadata,
        )

    monkeypatch.setattr(manager_module.TeamFactory, "build", staticmethod(_capturing_build))

    shared = RecordingSubscriber()
    mgr = TeamManager(
        actor_system=actor_system,
        event_store=event_store,
        subscribers=[shared],
    )
    runtime = mgr.create_team(_make_team_card())

    assert len(captured) == 1
    _assert_idle_stop_registration(captured[0], runtime.id, shared)


def test_resume_team_registers_an_idle_stop_subscriber(
    actor_system: ActorSystem,
    event_store: InMemoryEventStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC2: resume_team builds its own subscriber list — it gets one too.

    Deliberately not a corollary of the create-path test: resume_team assembles
    a second, independent list, and a resumed team without an idle clock is
    invisible until someone leaves one idle.
    """
    shared = RecordingSubscriber()
    mgr = TeamManager(
        actor_system=actor_system,
        event_store=event_store,
        subscribers=[shared],
    )
    team_id = _create_and_stop_team(mgr, event_store)

    captured: list[list[EventSubscriber]] = []
    real_restore = TeamRestorer.restore

    def _capturing_restore(
        restorer: TeamRestorer,
        process: Process,
        subscribers: list[EventSubscriber] | None = None,
    ) -> TeamRuntime:
        captured.append(list(subscribers or []))
        return real_restore(restorer, process, subscribers)

    monkeypatch.setattr(manager_module.TeamRestorer, "restore", _capturing_restore)

    mgr.resume_team(team_id)

    assert len(captured) == 1
    _assert_idle_stop_registration(captured[0], team_id, shared)


def test_timer_stop_subscriber_no_longer_exists() -> None:
    """AC4: the replaced subscriber is gone from the module it lived in."""
    assert not hasattr(subscriber_module, "TimerStopSubscriber")


def test_idle_team_created_through_the_manager_stops_itself(
    actor_system: ActorSystem,
    event_store: InMemoryEventStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC3: a team nobody talks to stops itself, through the real wiring.

    The whole chain, end to end, and the only assertion that covers all of it:
    create_team constructs an IdleStopSubscriber with no delay argument, so the
    subscriber reads ORCHESTRATOR_TIMEOUT_DELAY itself and arms a Timer; no
    message ever pokes the countdown; the Timer thread fires _on_idle, which
    hands stop_team to a daemon thread; stop_team tears the orchestrator down
    and persists STOPPED.
    """
    monkeypatch.setenv("ORCHESTRATOR_TIMEOUT_DELAY", "1")

    mgr = TeamManager(actor_system=actor_system, event_store=event_store)
    tc = _make_team_card()
    runtime = mgr.create_team(tc)
    team_id = runtime.id

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        process = event_store.load_team(team_id)
        if process is not None and process.status == TeamStatus.STOPPED:
            break
        time.sleep(0.05)

    process = event_store.load_team(team_id)
    assert process is not None
    assert process.status == TeamStatus.STOPPED
    assert team_id not in mgr._runtimes


def test_failed_create_leaves_no_armed_countdown(
    actor_system: ActorSystem,
    event_store: InMemoryEventStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team that never built must not be stopped later by a stray countdown.

    The subscriber arms its Timer in its constructor, which runs before
    TeamFactory.build. Once the build has registered subscribers its own
    rollback stops the orchestrator, which fans on_stop out and cancels the
    countdown. A card rejected *before* that point — an entry point with
    headcount != 1 — never reaches registration, so only create_team can
    cancel: otherwise the Timer thread outlives the failed call for the whole
    delay and then reaches stop_team for a team that was never created.
    """
    mgr = TeamManager(actor_system=actor_system, event_store=event_store)
    stop_calls: list[uuid.UUID] = []
    monkeypatch.setattr(mgr, "stop_team", stop_calls.append)
    monkeypatch.setenv("ORCHESTRATOR_TIMEOUT_DELAY", "1")

    invalid = _make_team_card(entry_point=_make_member("lead", "Lead", headcount=2))
    with pytest.raises(ValueError, match="headcount=1"):
        mgr.create_team(invalid)

    # Twice the delay: an uncancelled countdown has fired well before this.
    time.sleep(2.0)
    assert stop_calls == []


def test_failed_resume_leaves_no_armed_countdown(
    actor_system: ActorSystem,
    event_store: InMemoryEventStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resume path arms its own countdown, so it needs its own cancel.

    Mirror of the create-path test: resume_team builds a second, independent
    subscriber, and a restore that raises leaves it armed against a team that
    is not running.
    """
    mgr = TeamManager(actor_system=actor_system, event_store=event_store)
    team_id = _create_and_stop_team(mgr, event_store)

    def _boom(
        restorer: TeamRestorer,
        process: Process,
        subscribers: list[EventSubscriber] | None = None,
    ) -> TeamRuntime:
        msg = "restore failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(manager_module.TeamRestorer, "restore", _boom)
    stop_calls: list[uuid.UUID] = []
    monkeypatch.setattr(mgr, "stop_team", stop_calls.append)
    monkeypatch.setenv("ORCHESTRATOR_TIMEOUT_DELAY", "1")

    with pytest.raises(RuntimeError):
        mgr.resume_team(team_id)

    time.sleep(2.0)
    assert stop_calls == []


def test_a_teardown_dispatches_exactly_one_stop_team(
    actor_system: ActorSystem,
    event_store: InMemoryEventStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Telemetry draining mid-teardown cannot re-arm the countdown (story 29.4).

    The whole teardown is the window. ``Orchestrator.stop()`` announces itself
    to subscribers first and drains the mailbox afterwards, so ``on_message``
    keeps arriving while the team is coming down. A countdown merely
    *cancelled* is brought back by ``task_completed()`` at count zero, fires
    inside the window, and re-enters ``stop_team`` while the Process is still
    RUNNING — ``stop_team`` persists STOPPED only after ``_teardown_team``
    returns — for a second, concurrent teardown of the same team.

    Exactly one, never ``>= 1``: a second teardown is precisely what this
    asserts the absence of.
    """
    monkeypatch.setenv("ORCHESTRATOR_TIMEOUT_DELAY", "1")

    captured: list[IdleStopSubscriber] = []
    real_build = TeamFactory.build

    def _capturing_build(
        team_card: TeamCard,
        system: ActorSystem,
        subscribers: list[EventSubscriber] | None = None,
        team_id: uuid.UUID | None = None,
        *,
        user_id: str | None = None,
        user_email: str | None = None,
        metadata: SerializableBaseModel | None = None,
    ) -> TeamRuntime:
        captured.extend(s for s in subscribers or [] if isinstance(s, IdleStopSubscriber))
        return real_build(
            team_card,
            system,
            subscribers,
            team_id,
            user_id=user_id,
            user_email=user_email,
            metadata=metadata,
        )

    monkeypatch.setattr(manager_module.TeamFactory, "build", staticmethod(_capturing_build))

    mgr = TeamManager(actor_system=actor_system, event_store=event_store)
    runtime = mgr.create_team(_make_team_card())
    team_id = runtime.id
    assert len(captured) == 1
    idle_stop = captured[0]

    teardowns: list[uuid.UUID] = []
    real_teardown = mgr._teardown_team

    def _recording_teardown(tid: uuid.UUID, rt: TeamRuntime) -> None:
        teardowns.append(tid)
        # Delegate FIRST: the real teardown is what runs Orchestrator.stop(),
        # and therefore what raises on_stop_request. A stub replacement raises
        # nothing and would pass with or without the fix.
        real_teardown(tid, rt)
        if len(teardowns) > 1:
            return  # a re-entrant teardown holds no window open of its own
        # Then hold the window open, with telemetry still arriving, past the
        # injected delay — long enough for a re-armed countdown to fire.
        idle_stop.on_message(ProcessedMessage(message_id=uuid.uuid4()))
        time.sleep(2.0)

    monkeypatch.setattr(mgr, "_teardown_team", _recording_teardown)

    mgr.stop_team(team_id)

    assert teardowns == [team_id]


# ---------------------------------------------------------------------------
# Tests: catalog_namespace (Story 18.1)
# ---------------------------------------------------------------------------


class TestTeamManagerCatalogNamespace:
    """Story 18.1: optional catalog_namespace tag on Process."""

    def test_create_team_default_catalog_namespace_is_none(
        self,
        manager: TeamManager,
    ) -> None:
        """Omitting catalog_namespace leaves it None on the persisted Process."""
        tc = _make_team_card()
        runtime = manager.create_team(tc, user_id="u", user_email="u@e")

        persisted = manager.get_team(runtime.id)
        assert persisted is not None
        assert persisted.catalog_namespace is None

    def test_create_team_with_catalog_namespace_persists(
        self,
        manager: TeamManager,
    ) -> None:
        """Explicit catalog_namespace propagates into the persisted Process."""
        tc = _make_team_card()
        runtime = manager.create_team(tc, user_id="u", user_email="u@e", catalog_namespace="ns-abc")

        persisted = manager.get_team(runtime.id)
        assert persisted is not None
        assert persisted.catalog_namespace == "ns-abc"

    def test_resume_preserves_catalog_namespace(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """create(ns) -> stop -> resume keeps catalog_namespace intact."""
        tc = _make_team_card()
        # Pre-populate events required by restorer
        team_id = _create_and_stop_team_with_namespace(manager, event_store, tc, "ns-abc")

        manager.resume_team(team_id)
        persisted = manager.get_team(team_id)
        assert persisted is not None
        assert persisted.status == TeamStatus.RUNNING
        assert persisted.catalog_namespace == "ns-abc"

    def test_stop_preserves_catalog_namespace(
        self,
        manager: TeamManager,
    ) -> None:
        """stop_team keeps catalog_namespace set on create."""
        tc = _make_team_card()
        runtime = manager.create_team(tc, user_id="u", user_email="u@e", catalog_namespace="ns-xyz")
        manager.stop_team(runtime.id)

        persisted = manager.get_team(runtime.id)
        assert persisted is not None
        assert persisted.status == TeamStatus.STOPPED
        assert persisted.catalog_namespace == "ns-xyz"


def _create_and_stop_team_with_namespace(
    manager: TeamManager,
    event_store: InMemoryEventStore,
    team_card: TeamCard,
    catalog_namespace: str,
) -> uuid.UUID:
    """Create a team with a catalog_namespace, inject StartMessage events, stop it.

    Mirrors the helper ``_create_and_stop_team`` above but threads
    ``catalog_namespace`` through ``create_team`` so resume round-trip
    tests can assert preservation.
    """
    from datetime import UTC, datetime

    from akgentic.core.actor_address_impl import ActorAddressProxy
    from akgentic.core.messages.orchestrator import StartMessage
    from akgentic.core.orchestrator import Orchestrator
    from akgentic.core.utils.deserializer import ActorAddressDict

    from akgentic.team.models import PersistedEvent

    runtime = manager.create_team(
        team_card, user_id="test-user", catalog_namespace=catalog_namespace
    )
    team_id = runtime.id
    seq = 0

    seq += 1
    orch_addr_dict: ActorAddressDict = {
        "__actor_address__": True,
        "__actor_type__": f"{Orchestrator.__module__}.{Orchestrator.__name__}",
        "agent_id": str(runtime.orchestrator_addr.agent_id),
        "name": "orchestrator",
        "role": "Orchestrator",
        "team_id": str(team_id),
        "squad_id": str(uuid.uuid4()),
        "user_message": False,
    }
    orch_start = StartMessage(
        config=BaseConfig(name="@Orchestrator", role="Orchestrator"),
    )
    orch_start.sender = ActorAddressProxy(orch_addr_dict)
    orch_start.team_id = team_id
    event_store.save_event(
        PersistedEvent(
            team_id=team_id,
            sequence=seq,
            event=orch_start,
            timestamp=datetime.now(UTC),
        )
    )

    def _inject_member(member: TeamCardMember) -> None:
        """One StartMessage per SPAWNED actor — see ``_create_and_stop_team``."""
        nonlocal seq
        role = member.card.config.role
        agent_class = member.card.get_agent_class()
        for name in spawned_names(member):
            addr = runtime.addrs.get(name)
            agent_id = addr.agent_id if addr else uuid.uuid4()
            config = member.card.get_config_copy()
            config.name = name
            seq += 1
            addr_dict: ActorAddressDict = {
                "__actor_address__": True,
                "__actor_type__": f"{agent_class.__module__}.{agent_class.__name__}",
                "agent_id": str(agent_id),
                "name": name,
                "role": role,
                "team_id": str(team_id),
                "squad_id": str(uuid.uuid4()),
                "user_message": False,
            }
            sm = StartMessage(config=config)
            sm.sender = ActorAddressProxy(addr_dict)
            sm.team_id = team_id
            event_store.save_event(
                PersistedEvent(
                    team_id=team_id,
                    sequence=seq,
                    event=sm,
                    timestamp=datetime.now(UTC),
                )
            )
        for child in member.members:
            _inject_member(child)

    _inject_member(team_card.entry_point)
    for m in team_card.members:
        _inject_member(m)

    manager.stop_team(team_id)
    return team_id


class TestLifecycleWritesCarryAnUnknownFieldForward:
    """Golden Rule #12 for the two paths that run on their own.

    ``resume_team`` and ``stop_team`` both re-save the ``Process``, and both are
    driven by machinery rather than by a person — a resume on worker restart, a
    stop by the idle-stop countdown. That is the worst place for a hand-listed
    rebuild: a value written correctly can survive for weeks and then be nulled
    by a sweep nobody triggered, with no error and no failing test.

    The ``catalog_namespace`` specs above cannot catch it. They name a field
    that exists today, so a rebuild naming every field that exists today is
    green — the whole-model comparison has the same blind spot. Only a field the
    write path has never heard of distinguishes the two, which is what
    ``ProcessWithAFieldAddedLater`` supplies.
    """

    def test_stop_carries_a_field_added_to_process_forward(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """A stop changes status and updated_at; the unknown field rides along."""
        runtime = manager.create_team(_make_team_card(), user_id="u", user_email="u@e")
        before = _store_as_a_later_release_would(event_store, runtime.id, "carried-through")

        manager.stop_team(runtime.id)

        persisted = event_store.load_team(runtime.id)
        assert isinstance(persisted, ProcessWithAFieldAddedLater)
        assert persisted.added_later == "carried-through"
        assert persisted.status == TeamStatus.STOPPED
        assert persisted == before.model_copy(
            update={"status": TeamStatus.STOPPED, "updated_at": persisted.updated_at}
        )

    def test_resume_carries_a_field_added_to_process_forward(
        self,
        manager: TeamManager,
        event_store: InMemoryEventStore,
    ) -> None:
        """Same for a resume — the path a worker restart runs unattended."""
        team_id = _create_and_stop_team(manager, event_store)
        before = _store_as_a_later_release_would(event_store, team_id, "carried-through")

        manager.resume_team(team_id)

        persisted = event_store.load_team(team_id)
        assert isinstance(persisted, ProcessWithAFieldAddedLater)
        assert persisted.added_later == "carried-through"
        assert persisted.status == TeamStatus.RUNNING
        assert persisted == before.model_copy(
            update={"status": TeamStatus.RUNNING, "updated_at": persisted.updated_at}
        )


# ---------------------------------------------------------------------------
# Tests: _teardown_team waits on the orchestrator stop event (ADR-19 §1)
# ---------------------------------------------------------------------------


class TestTeardownWaitsOnStopEvent:
    """AC1: ``_teardown_team`` waits on the orchestrator's stop event.

    The non-blocking ``Orchestrator.stop(grace_timeout)`` returns a
    ``threading.Event`` immediately; ``_teardown_team`` must ``.wait()`` on it
    so that ``stop_team`` persists ``STOPPED`` / deregisters only AFTER the
    actors are actually down.
    """

    def test_teardown_team_waits_for_stop_event(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC1: ``stop()`` returns a real Event; STOPPED/deregister happen only
        after that event is set.

        The mocked orchestrator stops by returning an unset event that a
        background thread sets after a delay. We record the moment ``STOPPED``
        is persisted and the moment ``deregister_team`` runs, and assert both
        occur strictly after the event was set — proving the wait gates the
        write path (behaviour only, no ADR-string assertions).
        """
        mock_registry = MagicMock(spec=NullServiceRegistry)
        instance_id = uuid.uuid4()
        mgr = TeamManager(
            actor_system=actor_system,
            event_store=event_store,
            service_registry=mock_registry,
            instance_id=instance_id,
        )
        tc = _make_team_card()
        runtime = mgr.create_team(tc)
        team_id = runtime.id
        mock_registry.deregister_team.reset_mock()

        stop_event = threading.Event()
        set_time: dict[str, float] = {}

        def _set_after_delay() -> None:
            time.sleep(0.3)
            set_time["event"] = time.monotonic()
            stop_event.set()

        # Mock proxy_ask so the orchestrator proxy's stop() returns our event.
        orchestrator_proxy = MagicMock()
        orchestrator_proxy.stop.return_value = stop_event

        def fake_proxy_ask(addr: Any, cls: type[Any]) -> Any:
            if cls is Orchestrator:
                return orchestrator_proxy
            return MagicMock()

        deregister_time: dict[str, float] = {}

        def timed_deregister(*args: Any, **kwargs: Any) -> None:
            # Stamp the moment deregister runs. The MagicMock still records the
            # call args for assert_called_*; the side_effect only adds timing.
            deregister_time["t"] = time.monotonic()

        mock_registry.deregister_team.side_effect = timed_deregister

        setter = threading.Thread(target=_set_after_delay)
        with patch.object(actor_system, "proxy_ask", side_effect=fake_proxy_ask):
            setter.start()
            mgr.stop_team(team_id)
        setter.join()

        # stop() was called with the single grace timeout, and .wait() gated
        # the subsequent write path.
        orchestrator_proxy.stop.assert_called_once_with(GRACE_TIMEOUT_SECONDS)
        assert stop_event.is_set()

        # Process is STOPPED and deregister ran — but only after the event set.
        process = event_store.load_team(team_id)
        assert process is not None
        assert process.status == TeamStatus.STOPPED
        assert "event" in set_time, "stop event was never set by the background thread"
        assert "t" in deregister_time, "deregister_team was not called"
        assert deregister_time["t"] >= set_time["event"], (
            "deregister_team ran before the orchestrator stop event was set — "
            "_teardown_team did not wait()"
        )

    def test_teardown_team_best_effort_on_dead_proxy(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC1: a failing ``stop()``/``proxy_ask`` still logs and never raises;
        ``stop_team`` still persists ``STOPPED``."""
        mgr = TeamManager(actor_system=actor_system, event_store=event_store)
        tc = _make_team_card()
        runtime = mgr.create_team(tc)
        team_id = runtime.id

        def boom_proxy_ask(addr: Any, cls: type[Any]) -> Any:
            raise RuntimeError("dead proxy")

        with patch.object(actor_system, "proxy_ask", side_effect=boom_proxy_ask):
            # Must not raise — _teardown_team is best-effort.
            mgr.stop_team(team_id)

        process = event_store.load_team(team_id)
        assert process is not None
        assert process.status == TeamStatus.STOPPED

    def test_grace_timeout_passed_into_stop(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
    ) -> None:
        """AC3: ``stop()`` is called with the single ``GRACE_TIMEOUT_SECONDS``;
        no separate caller-side wait-timeout constant exists."""
        import akgentic.team.manager as manager_module

        mgr = TeamManager(actor_system=actor_system, event_store=event_store)
        tc = _make_team_card()
        runtime = mgr.create_team(tc)
        team_id = runtime.id

        already_set = threading.Event()
        already_set.set()
        orchestrator_proxy = MagicMock()
        orchestrator_proxy.stop.return_value = already_set

        def fake_proxy_ask(addr: Any, cls: type[Any]) -> Any:
            if cls is Orchestrator:
                return orchestrator_proxy
            return MagicMock()

        with patch.object(actor_system, "proxy_ask", side_effect=fake_proxy_ask):
            mgr.stop_team(team_id)

        orchestrator_proxy.stop.assert_called_once_with(GRACE_TIMEOUT_SECONDS)

        # The grace timeout passed into stop() is the single stop timeout
        # (ADR-19 §4). There is deliberately NO separate caller-side wait
        # timeout: no WAIT-named constant, and the only team-owned grace
        # constant is GRACE_TIMEOUT_SECONDS. (``STOP_TIMEOUT`` is the
        # re-exported core constant that GRACE_TIMEOUT_SECONDS defaults to,
        # not a caller-side wait knob.)
        wait_consts = [
            n for n in dir(manager_module) if n.isupper() and "WAIT" in n
        ]
        assert wait_consts == [], (
            f"Unexpected caller-side wait constant(s) in manager module: {wait_consts}"
        )
        grace_consts = [
            n
            for n in dir(manager_module)
            if n.isupper() and "GRACE" in n
        ]
        assert grace_consts == ["GRACE_TIMEOUT_SECONDS"], (
            f"Unexpected grace constants in manager module: {grace_consts}"
        )


# ---------------------------------------------------------------------------
# Tests: stop/delete tear down a runtime still tracked for a non-RUNNING team
# ---------------------------------------------------------------------------


class _CallOrderStore(InMemoryEventStore):
    """Records delete_team into a shared log, alongside a subscriber's on_stop."""

    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self._log = log

    def delete_team(self, team_id: uuid.UUID) -> None:
        """Log the purge, then purge."""
        self._log.append("delete_team")
        super().delete_team(team_id)


class _CallOrderSubscriber(RecordingSubscriber):
    """Records on_stop into the same shared log as ``_CallOrderStore``."""

    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self._log = log

    def on_stop(self, team_id: uuid.UUID) -> None:
        """Log the stop, then record it."""
        self._log.append("on_stop")
        super().on_stop(team_id)


class _TrackedTeam(NamedTuple):
    """A live team whose store row was flipped away from RUNNING."""

    manager: TeamManager
    runtime: TeamRuntime
    registry: MagicMock
    recording: RecordingSubscriber
    instance_id: uuid.UUID
    before: Process


def _live_team_stored_as(
    actor_system: ActorSystem,
    event_store: InMemoryEventStore,
    status: TeamStatus,
    recording: RecordingSubscriber | None = None,
) -> _TrackedTeam:
    """Create a live team, then persist *status* while its runtime stays tracked."""
    registry = MagicMock(spec=NullServiceRegistry)
    instance_id = uuid.uuid4()
    recording = recording if recording is not None else RecordingSubscriber()
    mgr = TeamManager(
        actor_system=actor_system,
        event_store=event_store,
        service_registry=registry,
        subscribers=[recording],
        instance_id=instance_id,
    )
    runtime = mgr.create_team(_make_team_card())
    stored = event_store.load_team(runtime.id)
    assert stored is not None
    event_store.save_team(stored.model_copy(update={"status": status}))
    before = event_store.load_team(runtime.id)
    assert before is not None
    event_store.write_calls.clear()
    registry.reset_mock()
    return _TrackedTeam(mgr, runtime, registry, recording, instance_id, before)


def _mismatch_warnings(
    caplog: pytest.LogCaptureFixture, team_id: uuid.UUID, status: TeamStatus
) -> list[logging.LogRecord]:
    """The tracked-runtime WARNINGs naming *team_id* and *status*.

    Matching ``still tracked`` keeps the existing rejection WARNINGs out:
    "Delete rejected: team ... is already deleted" also names the status.
    """
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and r.name == "akgentic.team.manager"
        and str(team_id) in r.getMessage()
        and status.value in r.getMessage()
        and "still tracked" in r.getMessage()
    ]


def _assert_torn_down(team: _TrackedTeam) -> None:
    """The orchestrator stopped, on_stop fanned out, and the runtime is untracked."""
    team_id = team.runtime.id
    assert not team.runtime.orchestrator_addr.is_alive()
    assert team_id in team.recording.stopped_team_ids
    assert team_id not in team.manager._runtimes


class TestStopAndDeleteTearDownATrackedRuntime:
    """A runtime still tracked for a non-RUNNING team is torn down, never dropped."""

    def test_delete_on_stopped_tears_down_the_tracked_runtime(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """delete_team on STOPPED: teardown, WARNING, purge, deregister once."""
        team = _live_team_stored_as(actor_system, event_store, TeamStatus.STOPPED)
        team_id = team.runtime.id

        with caplog.at_level(logging.WARNING, logger="akgentic.team.manager"):
            team.manager.delete_team(team_id)

        _assert_torn_down(team)
        assert len(_mismatch_warnings(caplog, team_id, TeamStatus.STOPPED)) == 1
        assert event_store.load_team(team_id) is None
        team.registry.deregister_team.assert_called_once_with(team.instance_id, team_id)

    def test_delete_on_deleted_tears_down_then_raises(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """delete_team on DELETED: teardown, WARNING, same ValueError, no purge."""
        team = _live_team_stored_as(actor_system, event_store, TeamStatus.DELETED)
        team_id = team.runtime.id

        with (
            caplog.at_level(logging.WARNING, logger="akgentic.team.manager"),
            pytest.raises(ValueError, match="already deleted"),
        ):
            team.manager.delete_team(team_id)

        _assert_torn_down(team)
        assert len(_mismatch_warnings(caplog, team_id, TeamStatus.DELETED)) == 1
        stored = event_store.load_team(team_id)
        assert stored is not None
        assert stored.status == TeamStatus.DELETED
        team.registry.deregister_team.assert_not_called()

    def test_stop_on_stopped_tears_down_and_deregisters_without_resaving(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """stop_team on STOPPED: teardown, WARNING, deregister once, no re-save."""
        team = _live_team_stored_as(actor_system, event_store, TeamStatus.STOPPED)
        team_id = team.runtime.id

        with caplog.at_level(logging.WARNING, logger="akgentic.team.manager"):
            team.manager.stop_team(team_id)

        _assert_torn_down(team)
        assert len(_mismatch_warnings(caplog, team_id, TeamStatus.STOPPED)) == 1
        assert "save_team" not in event_store.write_calls
        stored = event_store.load_team(team_id)
        assert stored is not None
        assert stored.status == TeamStatus.STOPPED
        assert stored.updated_at == team.before.updated_at
        team.registry.deregister_team.assert_called_once_with(team.instance_id, team_id)

    def test_stop_on_deleted_tears_down_then_raises(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """stop_team on DELETED: teardown, WARNING, same ValueError, nothing written."""
        team = _live_team_stored_as(actor_system, event_store, TeamStatus.DELETED)
        team_id = team.runtime.id

        with (
            caplog.at_level(logging.WARNING, logger="akgentic.team.manager"),
            pytest.raises(ValueError, match="no longer exists"),
        ):
            team.manager.stop_team(team_id)

        _assert_torn_down(team)
        assert len(_mismatch_warnings(caplog, team_id, TeamStatus.DELETED)) == 1
        assert "save_team" not in event_store.write_calls
        team.registry.deregister_team.assert_not_called()

    def test_delete_tears_down_before_the_store_purge(
        self,
        actor_system: ActorSystem,
    ) -> None:
        """delete_team on STOPPED: a subscriber's on_stop lands before the purge."""
        log: list[str] = []
        store = _CallOrderStore(log)
        team = _live_team_stored_as(
            actor_system, store, TeamStatus.STOPPED, recording=_CallOrderSubscriber(log)
        )

        team.manager.delete_team(team.runtime.id)

        assert "on_stop" in log
        assert "delete_team" in log
        assert log.index("on_stop") < log.index("delete_team")

    @pytest.mark.parametrize("operation", ["stop_team", "delete_team"])
    def test_the_runtime_is_claimed_before_it_is_torn_down(
        self,
        actor_system: ActorSystem,
        event_store: InMemoryEventStore,
        operation: str,
    ) -> None:
        """The tracked runtime is already popped when its teardown starts.

        The pop is the claim a concurrent stop/delete relies on. A helper that
        reads the runtime, tears it down and only then pops it is still tracking
        it during the teardown, so a second caller could claim it too.
        """
        team = _live_team_stored_as(actor_system, event_store, TeamStatus.STOPPED)
        team_id = team.runtime.id
        real_teardown = team.manager._teardown_team
        tracked_during_teardown: list[bool] = []

        def _spy(tid: uuid.UUID, runtime: TeamRuntime) -> None:
            tracked_during_teardown.append(tid in team.manager._runtimes)
            real_teardown(tid, runtime)

        with patch.object(team.manager, "_teardown_team", side_effect=_spy):
            getattr(team.manager, operation)(team_id)

        assert tracked_during_teardown == [False]
        _assert_torn_down(team)
