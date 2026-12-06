"""TeamRestorer: rebuild teams from EventStore data for crash recovery."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from akgentic.core.actor_address import ActorAddress
from akgentic.core.actor_address_impl import ActorAddressProxy
from akgentic.core.actor_system_impl import ActorSystem
from akgentic.core.agent import Akgent
from akgentic.core.messages.message import Message
from akgentic.core.messages.orchestrator import (
    EventMessage,
    NotificationMessage,
    SentMessage,
    StartMessage,
    StopMessage,
)
from akgentic.core.orchestrator import STOP_TIMEOUT, EventSubscriber, Orchestrator
from akgentic.core.utils.deserializer import import_class
from akgentic.team.models import (
    AgentStateSnapshot,
    PersistedEvent,
    Process,
    TeamRuntime,
)
from akgentic.team.ports import EventStore
from akgentic.team.projection import resolve_agent_cards

logger = logging.getLogger(__name__)

# Role string used by ToolActor agents (PlanningTool, KnowledgeGraphTool, Sandbox).
# Duplicated here because akgentic-team MUST NOT import from akgentic-tool.
_TOOL_ACTOR_ROLE = "ToolActor"

# Grace period passed into the non-blocking ``Orchestrator.stop(grace_timeout)``
# on the rollback path (ADR-19 §3). Defaulted to core's ``STOP_TIMEOUT``; the
# returned event is ``.wait()``-ed with no caller-side timeout because core's
# backstop guarantees it is set within ~this many seconds.
GRACE_TIMEOUT_SECONDS = STOP_TIMEOUT

# How many missing sequence numbers an EventLogIncompleteError lists by number.
_MAX_LISTED_SEQUENCES = 20


class EventLogIncompleteError(RuntimeError):
    """Raised when a team's event log is not contiguous, so it cannot be restored.

    Sequence numbers are assigned ``+1`` per event from 1, so a complete log is
    exactly ``1..N``. A missing number is an event the store skipped because it no
    longer validates, or one that was never written. Rebuilding from such a log
    produces a different team from the one that was stopped: an agent left out, a
    stopped agent back, a gap in the history. So the restore refuses (D9b of the
    design "Old teams on new code"; option 1 of akgentic-team#232).

    Reads for display stay tolerant: only the restore checks. An operator who has
    looked at the gap can restore anyway with
    ``TeamManager.resume_team(team_id, allow_incomplete_log=True)``.

    Deliberately NOT a ``ValueError`` or ``LookupError``, for the reasons
    ``EventLogUnreadableError`` gives.

    Attributes:
        team_id: The team whose log is incomplete.
        missing: Every missing sequence number, ascending.
    """

    def __init__(self, team_id: uuid.UUID, missing: list[int], last: int) -> None:
        self.team_id = team_id
        self.missing = missing
        super().__init__(
            f"Cannot restore team {team_id}: its event log is missing "
            f"{_describe_sequences(missing)} of 1..{last}. Each missing event was "
            "skipped by the store because it no longer validates (see the store's "
            "WARNING log), or was never written. Restoring would rebuild a different "
            "team. To restore anyway: resume_team(team_id, allow_incomplete_log=True)"
        )


class AgentClassNotFoundError(ImportError):
    """Raised when a restored agent's class can no longer be imported.

    Subclasses ``ImportError`` so callers already catching the bare import error
    keep working; the message adds what the bare one lacks: which agent, its id,
    and the stored class path (D9a).
    """


def _describe_sequences(missing: list[int]) -> str:
    """``sequence 3`` / ``sequences 3, 7`` / the first 20 and a count of the rest."""
    noun = "sequence" if len(missing) == 1 else "sequences"
    listed = ", ".join(str(seq) for seq in missing[:_MAX_LISTED_SEQUENCES])
    rest = len(missing) - _MAX_LISTED_SEQUENCES
    return f"{noun} {listed}" + (f" and {rest} more" if rest > 0 else "")


def _missing_sequences(events: list[PersistedEvent], stored_last: int) -> tuple[list[int], int]:
    """Return the sequence numbers absent from ``1..N``, and ``N``.

    ``N`` is the larger of the highest loaded sequence and ``stored_last``, the
    store's own ``get_max_sequence``. Taking it from the store as well catches a
    skipped LAST event, which the loaded events alone cannot show: the Mongo and
    Postgres stores answer from the raw rows, including ones that no longer
    validate. The YAML store derives it from the loaded events, so there a skipped
    last event stays invisible.
    """
    present = {event.sequence for event in events}
    last = max(max(present, default=0), stored_last)
    return [seq for seq in range(1, last + 1) if seq not in present], last


@dataclass
class _RebuildResult:
    """Internal result container for the agent-rebuild phase."""

    orchestrator_addr: ActorAddress
    orchestrator_proxy: Orchestrator
    addrs: dict[str, ActorAddress] = field(default_factory=dict)
    # Snapshot lookup built in phase 2d, keyed by str(agent UUID) with legacy
    # name keys. Threaded into Phase 3 so each restored agent's state can be
    # re-emitted onto the event stream after its StartMessage (ADR-020 §3).
    state_map: dict[str, AgentStateSnapshot] = field(default_factory=dict)


class TeamRestorer:
    """Rebuild a team from persisted EventStore data.

    Executes a 3-phase restore protocol:
      1. Load persisted events and agent state snapshots from EventStore.
      2. Rebuild agents from the event log (Orchestrator first, then others).
      3. Replay all events through the orchestrator to reconstruct state.

    TeamRestorer is a plain Python class (not Pydantic) with injected
    dependencies, following the same pattern as TeamManager and TeamFactory.
    """

    def __init__(
        self,
        actor_system: ActorSystem,
        event_store: EventStore,
    ) -> None:
        """Initialize the restorer with injected dependencies.

        Args:
            actor_system: The actor system to host rebuilt actors.
            event_store: Persistence backend containing events and states.
        """
        self._actor_system = actor_system
        self._event_store = event_store

    def restore(
        self,
        process: Process,
        subscribers: list[EventSubscriber] | None = None,
        *,
        allow_incomplete_log: bool = False,
    ) -> TeamRuntime:
        """Execute the 3-phase restore protocol.

        Args:
            process: The Process record of the STOPPED team to restore.
            subscribers: Pre-instantiated subscribers to register with the
                orchestrator. Created by TeamManager (includes PersistenceSubscriber
                and shared subscribers). No subscriber creation happens inside
                the restorer.
            allow_incomplete_log: Restore even if the event log is not contiguous.
                Off by default: the restore then refuses with
                ``EventLogIncompleteError``. On, it logs an ERROR naming the
                missing sequence numbers and every agent that later events refer
                to but whose ``StartMessage`` is missing, and continues.

        Returns:
            A TeamRuntime for the rebuilt team.

        Raises:
            EventLogIncompleteError: If the event log is not contiguous and
                ``allow_incomplete_log`` is off. Raised before any actor is spawned.
            AgentClassNotFoundError: If an agent's stored class cannot be imported.
            Exception: If any phase fails, all spawned actors are torn down
                and the original exception is re-raised.
        """
        team_id = process.team_id
        spawned_addrs: list[ActorAddress] = []

        try:
            # Phase 1: Load persisted data
            events, agent_states = self._load_persisted_data(team_id)
            self._check_contiguous(team_id, events, allow_incomplete_log=allow_incomplete_log)

            # Phase 2: Rebuild agents from event log
            result = self._rebuild_agents(
                process, events, agent_states, spawned_addrs, subscribers or []
            )

            # Build address map: agent_id → live ActorAddress
            addr_map: dict[uuid.UUID, ActorAddress] = {
                result.orchestrator_addr.agent_id: result.orchestrator_addr,
            }
            for addr in result.addrs.values():
                addr_map[addr.agent_id] = addr

            # Phase 3: Replay events with proxy resolution
            self._replay_events(
                team_id,
                result.orchestrator_proxy,
                events,
                addr_map,
                result.state_map,
            )

            # Build and return TeamRuntime
            runtime = self._build_team_runtime(
                process,
                result.orchestrator_addr,
                result.addrs,
                addr_map,
            )

            logger.info("Team %s restored successfully", team_id)
            return runtime

        except Exception:
            # Rollback: stop all spawned actors in reverse order via proxy API.
            # The orchestrator (created first, so ``spawned_addrs[0]``) is stopped
            # last and uses the non-blocking ``Orchestrator.stop(grace).wait()``
            # (akgentic-core ADR-012) so rollback does not return while a live
            # orchestrator (subscribers attached, event stream open) lingers;
            # agent entries keep the unchanged blocking ``Akgent.stop()``
            # (ADR-19 §3).
            orchestrator_addr = spawned_addrs[0] if spawned_addrs else None
            for addr in reversed(spawned_addrs):
                try:
                    if addr == orchestrator_addr:
                        self._actor_system.proxy_ask(addr, Orchestrator).stop(
                            GRACE_TIMEOUT_SECONDS
                        ).wait()
                    else:
                        self._actor_system.proxy_ask(addr, Akgent).stop()
                except Exception:
                    logger.warning("Failed to stop actor during rollback: %s", addr)
            raise

    def _load_persisted_data(
        self, team_id: uuid.UUID
    ) -> tuple[list[PersistedEvent], list[AgentStateSnapshot]]:
        """Phase 1: Load and sort persisted events and agent state snapshots.

        Args:
            team_id: The team identifier to load data for.

        Returns:
            A tuple of (sorted events, agent state snapshots).
        """
        logger.info("Restoring team %s: phase 1 -- loading persisted data", team_id)
        events = self._event_store.load_events(team_id)
        events.sort(key=lambda e: e.sequence)
        agent_states = self._event_store.load_agent_states(team_id)
        return events, agent_states

    def _check_contiguous(
        self, team_id: uuid.UUID, events: list[PersistedEvent], *, allow_incomplete_log: bool
    ) -> None:
        """Refuse a log that is not ``1..N``, or log the gap loudly when allowed to.

        Args:
            team_id: The team being restored.
            events: The events phase 1 loaded.
            allow_incomplete_log: Log at ERROR and continue instead of raising.

        Raises:
            EventLogIncompleteError: If sequence numbers are missing and
                ``allow_incomplete_log`` is off.
        """
        stored_last = self._event_store.get_max_sequence(team_id)
        missing, last = _missing_sequences(events, stored_last)
        if not missing:
            return
        if not allow_incomplete_log:
            raise EventLogIncompleteError(team_id, missing, last)
        started = {
            pe.event.sender.agent_id
            for pe in events
            if isinstance(pe.event, StartMessage) and pe.event.sender is not None
        }
        unstarted = sorted(
            {
                pe.event.sender.name
                for pe in events
                if pe.event.sender is not None and pe.event.sender.agent_id not in started
            }
        )
        logger.error(
            "Restoring team %s from an incomplete event log (allow_incomplete_log): "
            "missing %s of 1..%d. Agents referenced by later events whose StartMessage "
            "is missing, and which will not be restored: %s",
            team_id,
            _describe_sequences(missing),
            last,
            ", ".join(unstarted) or "none",
        )

    def _determine_live_agents(
        self, events: list[PersistedEvent]
    ) -> tuple[StartMessage | None, list[StartMessage]]:
        """Filter events to determine live agents and separate orchestrator start.

        Scans StartMessage/StopMessage events to find agents that were started
        but not subsequently stopped. Separates the orchestrator StartMessage
        from regular agent StartMessages.

        Args:
            events: Sorted persisted events to scan.

        Returns:
            A tuple of (orchestrator_start, agent_starts) where orchestrator_start
            may be None if no orchestrator was found.
        """
        start_messages: list[StartMessage] = []
        stopped_agent_ids: set[uuid.UUID] = set()

        for pe in events:
            if isinstance(pe.event, StartMessage) and pe.event.sender is not None:
                start_messages.append(pe.event)
            elif isinstance(pe.event, StopMessage) and pe.event.sender is not None:
                stopped_agent_ids.add(pe.event.sender.agent_id)

        live_starts = [
            sm
            for sm in start_messages
            if sm.sender is not None and sm.sender.agent_id not in stopped_agent_ids
        ]

        orchestrator_class_name = f"{Orchestrator.__module__}.{Orchestrator.__name__}"
        orchestrator_start: StartMessage | None = None
        agent_starts: list[StartMessage] = []

        for sm in live_starts:
            if sm.sender is None:  # pragma: no cover – filtered earlier
                continue
            sender_type = sm.sender.serialize().get("__actor_type__", "")
            if sender_type == orchestrator_class_name:
                orchestrator_start = sm
            else:
                agent_starts.append(sm)

        return orchestrator_start, agent_starts

    def _create_orchestrator(
        self,
        orchestrator_start: StartMessage,
        team_id: uuid.UUID,
        spawned_addrs: list[ActorAddress],
        *,
        user_id: str | None,
        user_email: str | None,
    ) -> tuple[ActorAddress, Orchestrator]:
        """Create the orchestrator actor from its persisted StartMessage.

        Args:
            orchestrator_start: The StartMessage for the orchestrator.
            team_id: The team identifier.
            spawned_addrs: Shared list for rollback tracking.
            user_id: Identifier of the user the team belongs to, read back from
                the persisted ``Process``. Set on the orchestrator so that
                ``Akgent.createActor`` propagates it to every agent spawned
                during the restore — the create path's identity, recovered.
                Required and keyword-only on purpose: the defect this closes was
                an identity that defaulted away unnoticed, and a default here
                would let the next caller reintroduce it in silence.
            user_email: Email of the same user, propagated the same way.

        Returns:
            A tuple of (orchestrator_addr, orchestrator_proxy).

        Raises:
            ValueError: If the orchestrator StartMessage has no sender.
        """
        if orchestrator_start.sender is None:  # pragma: no cover
            msg = f"Orchestrator StartMessage has no sender for team {team_id}"
            raise ValueError(msg)

        # Pass the persisted config through, exactly as _spawn_agents does for every
        # other agent. Synthesising one here dropped every field it did not name --
        # squad_id above all -- and ActorAddressImpl caches squad_id/name/role from
        # config at construction, so the wrong values froze into every address the
        # orchestrator appeared in. model_copy() (naming nothing) keeps everything;
        # the copy matters because createActor mutates the config it is handed, and
        # the persisted object is replayed as an event moments later.
        orchestrator_addr = self._actor_system.createActor(
            Orchestrator,
            restoring=True,
            agent_id=orchestrator_start.sender.agent_id,
            team_id=team_id,
            user_id=user_id,
            user_email=user_email,
            config=orchestrator_start.config.model_copy(),
        )
        spawned_addrs.append(orchestrator_addr)

        orchestrator_proxy: Orchestrator = self._actor_system.proxy_ask(
            orchestrator_addr, Orchestrator
        )
        return orchestrator_addr, orchestrator_proxy

    def _spawn_agents(
        self,
        agent_starts: list[StartMessage],
        orchestrator_addr: ActorAddress,
        spawned_addrs: list[ActorAddress],
    ) -> dict[str, ActorAddress]:
        """Spawn non-orchestrator agents using parent-resolution from StartMessage.

        For each agent, resolves its parent from ``StartMessage.parent.agent_id``
        using a local ``uuid -> ActorAddress`` lookup seeded with the orchestrator.
        The agent is spawned through its resolved parent via ``createActor()``,
        preserving the original hierarchy (supervisors own their children).

        If the parent's ``agent_id`` is not found in the already-spawned addresses
        (orphan case), the agent falls back to spawning through the orchestrator.

        Args:
            agent_starts: StartMessages for agents to rebuild, sorted by sequence
                so that parents appear before their children.
            orchestrator_addr: Address of the restored orchestrator (used as seed
                and orphan fallback).
            spawned_addrs: Shared list for rollback tracking.

        Returns:
            A dict mapping agent names to their actor addresses.
        """
        addrs: dict[str, ActorAddress] = {}
        uuid_addrs: dict[uuid.UUID, ActorAddress] = {
            orchestrator_addr.agent_id: orchestrator_addr,
        }

        for sm in agent_starts:
            if sm.sender is None:  # pragma: no cover – filtered earlier
                continue
            sender_type = sm.sender.serialize().get("__actor_type__", "")
            agent_name = sm.sender.name
            original_agent_id = sm.sender.agent_id
            try:
                agent_class: type[Akgent[Any, Any]] = import_class(sender_type)
            except (ImportError, AttributeError) as exc:
                msg = (
                    f"Cannot restore agent '{agent_name}' ({original_agent_id}): its "
                    f"class {sender_type} cannot be imported ({exc}). If the class "
                    "moved or was removed, ship an upgrade that renames or tombstones it"
                )
                raise AgentClassNotFoundError(msg) from exc

            config = sm.config.model_copy()

            parent_addr = self._resolve_parent(sm, uuid_addrs, orchestrator_addr, agent_name)

            parent_proxy: Akgent[Any, Any] = self._actor_system.proxy_ask(parent_addr, Akgent)
            addr = parent_proxy.createActor(
                agent_class,
                agent_id=original_agent_id,
                config=config,
            )
            if addr is None:
                msg = f"Failed to spawn agent '{agent_name}' during restore"
                raise RuntimeError(msg)
            spawned_addrs.append(addr)
            addrs[agent_name] = addr
            uuid_addrs[addr.agent_id] = addr

        return addrs

    @staticmethod
    def _resolve_parent(
        sm: StartMessage,
        uuid_addrs: dict[uuid.UUID, ActorAddress],
        orchestrator_addr: ActorAddress,
        agent_name: str,
    ) -> ActorAddress:
        """Resolve the parent address for a StartMessage.

        Returns the live address of the parent if found in ``uuid_addrs``,
        otherwise falls back to the orchestrator.

        Args:
            sm: The StartMessage containing the optional parent reference.
            uuid_addrs: UUID-keyed lookup of already-spawned addresses.
            orchestrator_addr: Fallback address when parent is unknown.
            agent_name: Agent name for logging context.

        Returns:
            The resolved parent ActorAddress.
        """
        if sm.parent is not None:
            resolved = uuid_addrs.get(sm.parent.agent_id)
            if resolved is not None:
                return resolved
            logger.warning(
                "Parent %s not found for agent '%s'; falling back to orchestrator",
                sm.parent.agent_id,
                agent_name,
            )
        return orchestrator_addr

    def _filter_event_messages(
        self,
        events: list[PersistedEvent],
        agent_id: uuid.UUID,
    ) -> list[EventMessage]:
        """Filter persisted events to extract EventMessage instances for an agent.

        Returns only ``EventMessage`` instances whose ``sender.agent_id`` matches
        the given ``agent_id``, preserving sequence order. The ``isinstance``
        filter below is what guarantees the element type, so the annotation
        states it rather than widening to the base class.

        The restorer passes ALL matching EventMessage objects to the agent; the
        downstream chain (BaseAgent -> ReactAgent -> ContextManager) handles
        filtering for LlmMessageEvent payloads and rebuilding the context.

        See ADR-009, Part 3, Layer 4.
        """
        return [
            pe.event
            for pe in events
            if isinstance(pe.event, EventMessage)
            and pe.event.sender is not None
            and pe.event.sender.agent_id == agent_id
        ]

    def _rebuild_agents(
        self,
        process: Process,
        events: list[PersistedEvent],
        agent_states: list[AgentStateSnapshot],
        spawned_addrs: list[ActorAddress],
        subscribers: list[EventSubscriber],
    ) -> _RebuildResult:
        """Phase 2: Rebuild agents from the event log.

        Steps 2a-2g:
          a. Determine live agents (StartMessage/StopMessage filtering)
          b. Rebuild Orchestrator first, carrying the owning user's identity
             from the Process so every agent respawned below it inherits it
          b-bis. Repopulate the orchestrator's team metadata from the Process
          c. Spawn remaining agents through resolved parents
          d. Restore agent states from snapshots
          e. Restore LLM contexts from persisted EventMessages
          f. Register hireable agent profiles with orchestrator
          g. Register subscribers (last — so they only receive events during
             Phase 3 replay, ensuring event stream parity with freshly
             started teams; see ADR-014)

        Args:
            process: The Process record containing the team card.
            events: Sorted persisted events from Phase 1.
            agent_states: Agent state snapshots from Phase 1.
            spawned_addrs: Shared list for rollback tracking; spawned actors
                are appended here so the caller can clean up on failure.
            subscribers: Pre-instantiated subscribers to register with the
                orchestrator. Passed from restore() caller.

        Returns:
            A _RebuildResult containing orchestrator address, proxy,
            and agent address map.
        """
        team_id = process.team_id
        logger.info("Restoring team %s: phase 2 -- rebuilding agents", team_id)

        # 2a. Determine live agents
        orchestrator_start, agent_starts = self._determine_live_agents(events)

        # 2a-bis. Sort: ToolActor role first, stable order within groups.
        # ToolActors must exist before regular agents are spawned, because
        # agent tool initialization (observer()) looks up ToolActors via
        # orchestrator.get_team_member(). Without this, observer() creates
        # a new empty ToolActor instead of reusing the persisted one.
        # Python's sort is stable, so relative order within each group
        # (ToolActors among themselves, regular agents among themselves)
        # is preserved -- this is critical for parent-before-child ordering.
        # See ADR-010.
        agent_starts.sort(key=lambda sm: sm.config.role != _TOOL_ACTOR_ROLE)

        # Two different faults, two different messages. "No orchestrator" used
        # to be the answer to both, so an event store that handed back an empty
        # list — which it did for any log it could not parse — sent the operator
        # looking at the orchestrator for a fault in persistence. The store now
        # raises rather than returning [] for an unreadable log, but an empty
        # list remains reachable (a team directory with no events.yaml), and it
        # still deserves to be named for what it is.
        if not events:
            msg = f"No events found for team {team_id}: the event log is empty"
            raise ValueError(msg)

        if orchestrator_start is None:
            msg = f"No Orchestrator StartMessage found for team {team_id}"
            raise ValueError(msg)

        # 2b. Rebuild Orchestrator first
        orchestrator_addr, orchestrator_proxy = self._create_orchestrator(
            orchestrator_start,
            team_id,
            spawned_addrs,
            user_id=process.user_id,
            user_email=process.user_email,
        )

        # 2b-bis. Repopulate the team metadata from the Process — the database is
        # the source of truth, the actor only ever a cache. Metadata is
        # deliberately not a BaseState field, so the snapshot replay at 2d that
        # recovers everything else recovers nothing here; omitting this push is a
        # silent regression in which the team resumes correctly in every other
        # respect while get_metadata() returns None. It also heals a write whose
        # best-effort push to the previously live orchestrator failed. Done
        # before 2c so agents spawned during restore can already consult it, and
        # as a direct proxy call (like 2f) rather than an event, so it does not
        # disturb the event-stream parity 2g protects. See ADR-24 §D8.
        if process.metadata is not None:
            orchestrator_proxy.set_metadata(process.metadata)

        # 2c. Spawn remaining agents through resolved parents
        addrs = self._spawn_agents(agent_starts, orchestrator_addr, spawned_addrs)

        # 2d. Restore agent states. Prefer the agent UUID (ADR-020 §Amendment): snapshots
        # persist agent_id=str(sender.agent_id), and a restored agent keeps its original
        # UUID (see _spawn_agents / _create_orchestrator), so the live address UUID is the
        # exact key. Fall back to the agent NAME for legacy (pre-Epic-23) snapshots, whose
        # agent_id holds the name -- this restores their state deterministically on every
        # restore (the UUID match still wins for current/new snapshots).
        state_map: dict[str, AgentStateSnapshot] = {snap.agent_id: snap for snap in agent_states}
        for agent_name, addr in addrs.items():
            snap = state_map.get(str(addr.agent_id)) or state_map.get(agent_name)
            if snap is not None:
                proxy: Akgent[Any, Any] = self._actor_system.proxy_ask(addr, Akgent)
                proxy.init_state(snap.state)

        # 2e. Restore LLM context from persisted events
        for agent_name, addr in addrs.items():
            agent_events = self._filter_event_messages(events, addr.agent_id)
            if agent_events:
                proxy_llm: Akgent[Any, Any] = self._actor_system.proxy_ask(addr, Akgent)
                proxy_llm.init_llm_context(agent_events)

        # 2f. Register the team's resolved agent cards with the orchestrator.
        # The WHOLE card set, not just the hireable subset the old
        # `team_card.agent_profiles` registration carried, so the orchestrator
        # can describe every colleague. That widening is the intended change
        # (ADR-26 §Decision 5, FR2/FR11), not a regression.
        #
        # It is NOT hireability-neutral today, and that is worth stating
        # plainly rather than assuming. Each resolved card carries its ref's
        # `can_be_hired`, but NOTHING in the framework reads that flag: the
        # hire path picks any card whose role matches out of
        # `Orchestrator.get_agent_catalog()`, and `get_available_roles()`
        # advertises every registered role. So until a hire guard exists, a
        # restored team's already-live members become hirable by role and the
        # model can spawn duplicates of them — exactly what the registration
        # this replaced was narrow in order to avoid. The guard belongs to
        # `akgentic-tool` / `akgentic-core` (Golden Rule 4 bars fixing it
        # here); tracked as `backlog.md` row 17. Story 31-2 repeats this
        # widening on the create path, which is when it stops being restore-only.
        #
        # Resolved in ONE batch load through the single resolution site. A
        # per-role read would return exactly this, which is why the call count
        # rather than the result is what a test has to pin.
        if process.agent_cards:
            orchestrator_proxy.register_agent_profiles(
                resolve_agent_cards(process.agent_cards, self._event_store)
            )

        # 2g. Register subscribers last — ensures they only receive events
        # during Phase 3 replay, matching fresh-team event stream (ADR-014).
        for sub in subscribers:
            orchestrator_proxy.subscribe(sub)

        return _RebuildResult(
            orchestrator_addr=orchestrator_addr,
            orchestrator_proxy=orchestrator_proxy,
            addrs=addrs,
            state_map=state_map,
        )

    def _replay_events(
        self,
        team_id: uuid.UUID,
        orchestrator_proxy: Orchestrator,
        events: list[PersistedEvent],
        addr_map: dict[uuid.UUID, ActorAddress],
        state_map: dict[str, AgentStateSnapshot],
    ) -> None:
        """Phase 3: Replay all persisted events through the orchestrator.

        Resolves ``ActorAddressProxy`` instances in events to live addresses
        before replay so that ``get_team()`` returns live ``ActorAddressImpl``
        refs instead of stale proxies. Resolution is PARTIAL by design: an agent
        fired during the team's life is not rebuilt, so its address has no live
        counterpart and stays a proxy. Anything this method does per event must
        therefore tolerate a dead sender -- see the ``addr_map`` gate below.

        After each replayed ``StartMessage``, re-emits the sender agent's state
        snapshot onto the event stream via ``Akgent.notify_state_change`` so a
        restored team's stream carries agent state exactly like a fresh team
        (ADR-020 §3). Subscribers are attached by now (phase 2g), so this reaches
        the stream; the orchestrator fans it out without appending to the event
        log, and the caller's ``restoring=True`` guard keeps it out of the
        snapshot store.

        The caller is responsible for toggling PersistenceSubscriber.set_restoring()
        before and after calling restore().

        Args:
            team_id: The team identifier (used for logging context).
            orchestrator_proxy: Proxy to the restored orchestrator actor.
            events: Sorted persisted events to replay.
            addr_map: Mapping of agent_id to live ActorAddress for proxy resolution.
            state_map: Snapshot lookup (str(agent UUID) preferred, name fallback)
                built in phase 2d; used to re-emit state after each StartMessage.
        """
        logger.info("Restoring team %s: phase 3 -- replaying %d events", team_id, len(events))

        self._resolve_event_addresses(events, addr_map)

        for pe in events:
            orchestrator_proxy.restore_message(pe.event)

            # Re-emit the agent's state right after its StartMessage so the
            # restored stream matches a fresh team's (ADR-020 §3).
            #
            # Only for agents that were actually rebuilt. Phase 3 replays EVERY
            # StartMessage, including those of agents fired during the team's
            # life -- those are excluded from the respawn set by
            # _determine_live_agents, so their sender never resolves and stays
            # an unresolvable ActorAddressProxy. Their snapshot nonetheless
            # survives in the state store (firing an agent does not delete it),
            # so the state_map lookup hits and proxy_ask is handed a dead
            # address. addr_map is the live set; gate on it.
            if (
                isinstance(pe.event, StartMessage)
                and pe.event.sender is not None
                and pe.event.sender.agent_id in addr_map
            ):
                self._reemit_state(pe.event.sender, state_map)

        orchestrator_proxy.end_restoration()

    def _reemit_state(
        self,
        sender: ActorAddress,
        state_map: dict[str, AgentStateSnapshot],
    ) -> None:
        """Re-emit a restored agent's state onto the event stream.

        Resolves the snapshot for ``sender`` (UUID-preferred, name fallback --
        mirroring phase 2d) and, if found, notifies the live agent's state change
        so the resulting ``StateChangedMessage`` (keyed by the agent UUID) reaches
        attached subscribers. A sender with no matching snapshot (e.g. the
        orchestrator's StartMessage) is a no-op.

        ``sender`` is a live address here: ``_resolve_event_addresses`` ran at
        the top of ``_replay_events``, and the caller gates this call on the
        sender being present in ``addr_map`` -- a fired agent's sender resolves
        to nothing and must not reach here.

        Args:
            sender: The live address of the replayed StartMessage's sender.
            state_map: Snapshot lookup keyed by str(agent UUID) with legacy names.
        """
        snap = state_map.get(str(sender.agent_id)) or state_map.get(sender.name)
        if snap is not None:
            proxy: Akgent[Any, Any] = self._actor_system.proxy_ask(sender, Akgent)
            proxy.notify_state_change(snap.state)

    def _resolve_event_addresses(
        self,
        events: list[PersistedEvent],
        addr_map: dict[uuid.UUID, ActorAddress],
    ) -> None:
        """Replace ActorAddressProxy with live addresses in all events.

        Walks each event's address fields and swaps proxies for live
        ``ActorAddressImpl`` refs using the addr_map built from Phase 2.

        Not every proxy is replaced: addr_map holds only the agents that were
        rebuilt, so a fired agent's address survives as an ``ActorAddressProxy``
        and its replayed events still carry it. Callers must not assume a
        post-resolution address is live.

        Args:
            events: Persisted events to resolve in-place.
            addr_map: Mapping of agent_id to live ActorAddress.
        """
        for pe in events:
            self._resolve_message_addresses(pe.event, addr_map)

    def _resolve_message_addresses(
        self,
        msg: Message,
        addr_map: dict[uuid.UUID, ActorAddress],
    ) -> None:
        """Replace proxy addresses in a single message with live addresses.

        Handles the ``sender`` field common to all messages, plus
        type-specific fields: ``SentMessage.recipient``, ``SentMessage.message``,
        ``StartMessage.parent``, ``NotificationMessage.current_message``.

        The last branch matches the ``NotificationMessage`` base class, so every
        subclass -- ``ErrorMessage``, ``WarningMessage``, and any sibling added
        later -- is covered without a new branch here.

        Args:
            msg: The message to resolve addresses in (mutated in-place).
            addr_map: Mapping of agent_id to live ActorAddress.
        """
        msg.sender = self._resolve_addr(msg.sender, addr_map)

        if isinstance(msg, SentMessage):
            msg.recipient = self._resolve_addr(msg.recipient, addr_map) or msg.recipient
            self._resolve_message_addresses(msg.message, addr_map)
        elif isinstance(msg, StartMessage):
            msg.parent = self._resolve_addr(msg.parent, addr_map)
        elif isinstance(msg, NotificationMessage) and msg.current_message is not None:
            self._resolve_message_addresses(msg.current_message, addr_map)

    @staticmethod
    def _resolve_addr(
        addr: ActorAddress | None,
        addr_map: dict[uuid.UUID, ActorAddress],
    ) -> ActorAddress | None:
        """Resolve a single proxy address to its live counterpart.

        Args:
            addr: The address to resolve (may be None or already live).
            addr_map: Mapping of agent_id to live ActorAddress.

        Returns:
            The live address if the input was a proxy with a known mapping,
            or the original address unchanged. Unchanged is the normal outcome
            for an agent fired during the team's life: it is absent from
            addr_map because it was deliberately not rebuilt, and the returned
            proxy cannot be sent to.
        """
        if addr is not None and isinstance(addr, ActorAddressProxy):
            return addr_map.get(addr.agent_id, addr)
        return addr

    def _build_team_runtime(
        self,
        process: Process,
        orchestrator_addr: ActorAddress,
        addrs: dict[str, ActorAddress],
        addr_map: dict[uuid.UUID, ActorAddress],
    ) -> TeamRuntime:
        """Construct a TeamRuntime from restored components.

        Every value comes off the stored structural projection — the record of
        what was actually spawned — rather than off a nested ``TeamCard``
        (ADR-26 §Decision 6). The supervisor names on ``process.supervisors``
        are already the spawned ones: ``derive_team_projection`` expands
        ``headcount`` when it builds each ref, so there is no expansion step
        left here to forget.

        Args:
            process: The persisted team record, carrying the projection.
            orchestrator_addr: Address of the restored orchestrator.
            addrs: Map of agent names to their actor addresses.
            addr_map: Pre-built mapping of agent_id to live ActorAddress
                for send_to() safety-net proxy resolution.

        Returns:
            A fully constructed TeamRuntime.

        Raises:
            ValueError: If the entry point agent is not found in addrs.
        """
        entry_name = process.entry_point.name

        entry_addr = addrs.get(entry_name)
        if entry_addr is None:
            msg = f"Entry point agent '{entry_name}' not found after restore"
            raise ValueError(msg)

        # A supervisor absent from addrs was fired during the team's life: its
        # StopMessage is in the log, so it is deliberately not respawned. Skip
        # it rather than failing — that is what keeps such a team resumable.
        supervisor_addrs: dict[str, ActorAddress] = {}
        for ref in process.supervisors:
            if ref.name in addrs:
                supervisor_addrs[ref.name] = addrs[ref.name]

        runtime = TeamRuntime(
            id=process.team_id,
            team_name=process.team_name,
            message_types=list(process.message_types),
            actor_system=self._actor_system,
            orchestrator_addr=orchestrator_addr,
            entry_addr=entry_addr,
            supervisor_addrs=supervisor_addrs,
            addrs=addrs,
        )

        # Reuse addr_map for send_to() safety-net proxy resolution
        runtime._addr_map = addr_map

        return runtime
