"""Port protocols: EventStore, ServiceRegistry, and NullServiceRegistry default."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from akgentic.core.agent_card import AgentCard
from akgentic.team.models import (
    AgentCardEntry,
    AgentStateSnapshot,
    DescriptionOrigin,
    PersistedEvent,
    Process,
    TeamStatus,
)


class EventNotFoundError(LookupError):
    """Raised when ``load_events(after_event_id=...)`` cannot resolve the anchor.

    Subclasses ``LookupError`` — never ``ValueError`` — so the corrupted-document
    handlers in the YAML and Mongo backends cannot swallow a stale cursor.
    """


class EventLogUnreadableError(RuntimeError):
    """Raised when a team's stored event log exists but cannot be parsed.

    Deliberately NOT a ``ValueError``: the corrupted-document handlers in the
    backends — ``_load_team_data``, ``_validate_team_data``, ``load_agent_states``,
    ``load_agent_cards``, and the per-document skip inside ``load_events``
    itself — all catch ``ValueError``, so a ``ValueError`` here would be
    swallowed on the very path it exists to fail loudly on.

    Deliberately NOT an ``EventNotFoundError`` or any other ``LookupError``
    either: the infra read path reads ``EventNotFoundError`` as "your cursor is
    stale, resync from the top". An unreadable log answering with that type
    would send a client into a resync loop against a log that will never parse.

    "The file is absent" and "the file will not parse" are different facts and
    must not share an answer. An absent log is an empty log — ``[]`` with no
    cursor, ``EventNotFoundError`` with one. A log that will not parse is this.
    """


class AgentCardNotFoundError(LookupError):
    """Raised when an ``AgentCardRef``'s hash resolves to no card in the store.

    Subclasses ``LookupError`` — never ``ValueError`` — for exactly the reason
    ``EventNotFoundError`` does: the corrupted-document handlers in the YAML and
    Mongo backends catch ``ValueError``, so a ``ValueError`` here would be
    swallowed on the very path it exists to fail loudly on. A team that cannot
    resolve one of its cards must refuse to restore, never restore with agents
    the orchestrator cannot describe (ADR-26 §Decision 5, FR14).

    The message names **both** the role and the hash. The store knows only the
    hash — the role comes from the ``AgentCardRef``, which is why this is raised
    by :func:`akgentic.team.projection.resolve_agent_cards` and never by a
    backend.
    """


class AgentCardUnreadableError(AgentCardNotFoundError):
    """Raised when the store holds an ``AgentCardRef``'s card but cannot read it.

    The store skips a card that no longer validates — most often because a class
    it names has moved or been removed — so it looks absent to the resolver.
    :func:`akgentic.team.projection.resolve_agent_cards` tells the two apart with
    ``list_agent_card_entries``, which enumerates blobs without validating them,
    and raises this instead of "No agent card stored" (D9c of the design "Old
    teams on new code").

    A subclass of ``AgentCardNotFoundError``, so every handler that catches that
    still catches this. The message names the role and the hash; the store's
    ERROR log names the cause.
    """


class EventStore(Protocol):
    """Typed persistence surface for team event sourcing.

    Implementations provide durable storage for events, team process state,
    and agent state snapshots. The concrete implementations (YamlEventStore,
    MongoEventStore, NagraEventStore) declare it as an explicit base, so mypy
    checks each method's signature at the class definition and a missing
    member makes the class abstract instead of passing silently.
    """

    def save_event(self, event: PersistedEvent) -> None:
        """Persist a single domain event.

        Called by PersistenceSubscriber on each event received from the orchestrator.
        """
        ...

    def load_events(
        self, team_id: uuid.UUID, after_event_id: uuid.UUID | None = None
    ) -> list[PersistedEvent]:
        """Load persisted events for a team, ordered by ``sequence`` ASC.

        Args:
            team_id: Team whose events to load.
            after_event_id: If provided, return only events persisted *after*
                the event whose ``event.id`` matches — exclusive of the anchor
                itself. If ``None`` (default), return the full log, which is
                what TeamRestorer replays on resume.

        Raises:
            EventNotFoundError: If ``after_event_id`` is not an event of this
                team. A stale cursor MUST fail loudly, never silently degrade
                into a full-log return.
            EventLogUnreadableError: If the team HAS a stored event log and it
                cannot be parsed. On **both** paths — with a cursor and without
                one. A log that will not parse MUST NOT be reported as zero
                events: the no-cursor path is what ``TeamRestorer`` replays on
                resume, so ``[]`` there turns a storage fault into "this team
                has no orchestrator", which is a message about the wrong
                subsystem. An **absent** log is a different fact and keeps its
                answer: ``[]`` with no cursor, ``EventNotFoundError`` with one.

        Implementations MUST resolve the anchor to its ``sequence`` and push a
        ``sequence > N`` range filter down to the backend (SQL WHERE, Mongo find
        filter, list slice) rather than load-all-then-filter in Python — the
        infra read path calls this per client poll.

        See ADR-21 §1 for the additive, backwards-compatible Protocol change.
        """
        ...

    def save_team(self, process: Process) -> None:
        """Persist the current team process snapshot.

        Called by PersistenceSubscriber to checkpoint team state.
        """
        ...

    def update_team_description(
        self,
        team_id: uuid.UUID,
        description: str | None,
        origin: DescriptionOrigin,
    ) -> Process | None:
        """Write ``team_description`` and its owner in ONE conditional, field-level write.

        The **only** method in this package that *sets* ``description_origin``
        (``save_team`` re-persists whatever value a loaded ``Process`` already
        carries, which is why its whole-document replace remains a narrow
        hazard and must never be used to change these fields). Two processes
        write the description — a server endpoint on
        behalf of a user (``USER``) and a worker-side generator (``AUTO``) — and
        ``save_team`` cannot arbitrate between them: it is a whole-document
        replace after a read on every backend, so the later writer wins whatever
        it read. The ownership guard is therefore the write's **own filter**,
        evaluated by the backend inside the write (Mongo ``$ne``, Postgres
        ``IS DISTINCT FROM``, YAML raw-dict check immediately before its atomic
        rewrite), never a check in the caller and never a read-then-replace.

        **Three keys only.** Exactly ``team_description``, ``description_origin``
        and ``updated_at`` are written, always together, so ``description_origin``
        can never describe a value it did not accompany. No backend serialises
        the whole ``Process`` from memory on this path, so a concurrent change to
        any other field — a ``status`` flip by another process, a key this
        version of the model has never heard of — is never overwritten. That is
        what ``save_team`` cannot promise and why this method exists.

        **No trim, no cap, no validation of the string.** The store writes what
        it is handed, byte for byte, whitespace included. The 500-character cap
        and any trimming belong to the caller (the endpoint rejects, the
        generator truncates).

        **No status check.** A ``DELETED`` team is written like any other; 404 /
        409 belong to the caller, which resolves the ``Process`` first. A status
        check here "for safety" would make the server-side write race the
        worker again.

        Contract — every row holds on every backend:

        1. ``origin=USER`` on an existing team: the three keys are written,
           ``description_origin`` becomes ``USER``, ``updated_at`` moves, every
           other field is untouched. Returns the stored ``Process``.
        2. ``origin=AUTO`` when the stored origin is ``auto`` **or the key is
           absent** (a document written before the field): written exactly as
           row 1 with ``description_origin == AUTO``. ``AUTO`` is not a latch —
           a second ``AUTO`` write replaces the first.
        3. ``origin=AUTO`` against a ``USER``-owned record: **nothing is
           written**, not even ``updated_at``. Returns the stored ``Process``
           unchanged.
        4. ``description=None`` clears the description under the rules above.
           A ``USER`` clear is a durable choice: the latch does **not** reset on
           ``None``, so a later ``AUTO`` write is still a no-op.
        5. Unknown ``team_id``: returns ``None``. The write is an update, never
           an upsert — no document is created.
        6. ``DELETED`` team: written as any other, ``status`` untouched.
        7. Field-level: a top-level key the current model does not know
           survives the write on every backend.

        A no-match on a conditional backend is ambiguous — absent team, or
        filter rejected it — so an implementation MUST follow a no-match with
        :meth:`load_team` and return its answer (``None`` or the stored
        ``Process``), never ``None`` alone. A stored document that does not
        validate after the write follows the :meth:`load_team` convention:
        logged at ERROR naming the ``team_id``, ``None`` returned.

        Args:
            team_id: The team to write.
            description: The new description, or ``None`` to clear it. Stored
                verbatim.
            origin: Who is writing. ``USER`` always lands and latches;
                ``AUTO`` lands only while the stored origin is not ``user``.

        Returns:
            The stored ``Process`` after the call — updated, or unchanged when
            the ``AUTO`` guard rejected the write — or ``None`` when no team
            with that id exists or its document will not validate.
        """
        ...

    def load_team(self, team_id: uuid.UUID) -> Process | None:
        """Load a team process snapshot by ID.

        Called by TeamManager to retrieve team state. Returns None if no
        snapshot exists for the given team ID.

        **An unloadable document also returns ``None``**, logged at ERROR and
        naming the ``team_id``. Implementations MUST NOT let a validation
        failure escape: a stored document that does not validate — corrupted,
        or written before a model change, such as the pre-projection shape
        ``Process.reject_unmigrated_document`` refuses — is a skipped document,
        not an exception. Callers see the same "no snapshot" answer either way,
        and the log line is what the operator acts on.

        This was silent here until story 31-5, which is exactly how the three
        backends came to diverge on it unnoticed.
        """
        ...

    def delete_team(self, team_id: uuid.UUID) -> None:
        """Purge or retire a team, as fixed by the store's ``DeleteMode``.

        The mode is chosen when the store is built and never per call.

        * ``DeleteMode.HARD`` (the default) purges the team's ``Process``, every
          event and every agent state. It purges a team whose stored status is
          already ``DELETED`` too: that is how a retired record is removed.
        * ``DeleteMode.SOFT`` retires the team: it sets ``status`` to
          ``DELETED`` and ``updated_at`` to now, in one field-level write, and
          leaves every other stored key, every event and every agent state as
          they were. On an unknown team it is a no-op that creates nothing; on
          a team already ``DELETED`` it is a no-op that leaves the stored
          document, ``updated_at`` included, untouched.

        No mode ever deletes agent cards: they are shared across teams (FR13).
        An unknown team is a no-op under either mode. Called by TeamManager, by
        the server and by ``ak-team delete``.
        """
        ...

    def save_agent_state(self, snapshot: AgentStateSnapshot) -> None:
        """Persist an agent state snapshot.

        Called by PersistenceSubscriber to checkpoint individual agent state.
        """
        ...

    def list_teams(
        self,
        user_id: str | None = None,
        status: TeamStatus | None = None,
        metadata: Mapping[str, list[str]] | None = None,
    ) -> list[Process]:
        """Load team process snapshots.

        Args:
            user_id: If provided, return only snapshots whose ``Process.user_id``
                matches. If ``None`` (default), do not filter on the owner.
            status: If provided, return only snapshots whose ``Process.status``
                matches; ``status=DELETED`` is how retired teams are reached.
                If ``None`` (default), every status **except** ``DELETED`` is
                returned, under either ``DeleteMode``: a deployment switched
                from ``SOFT`` back to ``HARD`` must not resurface the teams it
                retired. A ``DELETED`` record written by ``save_team`` is hidden
                the same way.
            metadata: Mapping of indexed field name to a list of **prefix
                terms**. Each term is rendered to a flattened ``"key|value"``
                form via :func:`akgentic.team.metadata.make_index_entry` — the
                same helper the write path derived the stored index with — and a
                snapshot matches when one of its ``Process.metadata_indexes``
                entries *starts with* that rendered term. The direction is
                always stored-starts-with-term, never the reverse, so a crafted
                term cannot span two entries.

                Matching is therefore an **anchored prefix**, not equality:
                ``{"tenant": ["aze"]}`` reaches a team storing ``tenant|azefr``.
                It is also **case-insensitive without a case-insensitive query**,
                because ``make_index_entry`` casefolds the value half on both
                sides — a term of ``AZE``, ``aze`` or ``AzE`` renders
                identically. Only fields the metadata model marks indexed are
                matchable; an unindexed field never reaches the index and so
                matches nothing.

                Terms for ONE key **OR**-combine; DISTINCT keys **AND**-combine.
                That is ordinary faceted search — same field ORs, different
                fields AND — and it is what repeating a query parameter means
                everywhere else. ``{"tenant": ["acme", "contoso"]}`` returns the
                teams matching *either* prefix, while
                ``{"tenant": ["acme"], "case_ref": ["C-"]}`` returns only teams
                matching *both* keys. Two terms on one key could not usefully
                AND: under prefix matching either one is a prefix of the other,
                making it redundant, or the pair is unsatisfiable.

                An **empty term contributes no constraint** for its key, because
                ``"k|"`` would otherwise prefix-match every entry under that key
                — and under a disjunction that *widens* the answer to everything
                rather than merely failing to narrow it. ``{}``,
                ``{"tenant": []}``, ``{"tenant": [""]}`` and ``None`` are
                therefore all equivalent, and an implementation MUST put no
                metadata term on its query at all in those cases. A key whose
                terms all render away contributes NO term — neither an empty
                disjunction nor an empty conjunction, which backends variously
                reject outright or read as "match nothing".

                A bare ``str`` value raises ``TypeError`` rather than filtering
                on one term per character.

        Every filter is an independent term and they combine as a conjunction:
        ``user_id`` or ``metadata`` left at ``None`` constrains nothing, the
        ``status`` default excludes only ``DELETED``, and adding a filter can
        only narrow the result set, never widen it. In particular ``user_id`` scoping
        is applied server-side and is NEVER weakened by ``metadata`` — metadata
        is caller-supplied and non-secret, so it must not become a way to reach
        another owner's teams.

        **An unloadable document is skipped, never raised**, logged at WARNING
        or above and naming the ``team_id`` — the id is the only thing that
        lets an operator find the offending document. WARNING is the floor, not
        the exact level: the YAML backend reports its skips at ERROR on both
        read paths, which is louder rather than divergent. One corrupted or
        unmigrated document must not empty the listing for every team in the
        store — the blast radius of failing loud here is a whole fleet, and it
        is tier-independent. The counterpart of the same rule on
        :meth:`load_team`.

        Results MUST be identical whatever strategy an implementation uses;
        where the filter runs is a performance property, not a semantic one.
        Beyond that, implementations MUST push each filter down to the backend
        (SQL WHERE, Mongo find filter, directory-walk skip) wherever the backend
        allows it, rather than load-all-then-filter in Python — the infra boot
        path lists RUNNING teams across the whole store. A backend that cannot
        yet express a term says so at the filter and keeps the terms it can
        express pushed down; ``user_id`` scoping is the one term that is always
        applied server-side, because it is a trust boundary rather than an
        optimisation.

        Raises:
            TypeError: If a ``metadata`` value is a bare ``str`` instead of a
                list of terms.

        See ADR-23 §1 and ADR-24 §D5 for the additive, backwards-compatible
        Protocol changes, and ADR-28 for the move from equality to prefix.
        """
        ...

    def get_max_sequence(self, team_id: uuid.UUID) -> int:
        """Return the highest event sequence number for a team.

        Used by TeamManager.resume_team() to initialize PersistenceSubscriber
        so that new events continue monotonically after restore. Returns 0 if
        no events exist for the given team.

        Implementations backed by a database (e.g. MongoDB) SHOULD use an
        efficient query (e.g. ``find().sort("sequence", -1).limit(1)``)
        rather than loading all events into memory.
        """
        ...

    def load_agent_states(self, team_id: uuid.UUID) -> list[AgentStateSnapshot]:
        """Load all agent state snapshots for a team.

        Called by TeamRestorer to restore agent states during team resumption.
        """
        ...

    def load_agent_state(
        self, team_id: uuid.UUID, agent_id: uuid.UUID
    ) -> AgentStateSnapshot | None:
        """Load one agent's state snapshot through a point read on ``(team_id, agent_id)``.

        Returns ``None`` when the team holds no snapshot for that agent. It never
        returns another team's snapshot, whatever ``agent_id`` holds. A stored
        snapshot that does not validate is logged at ``WARNING`` naming the agent
        and the team and returns ``None`` — never raises — as ``load_agent_states``
        skips it.

        ``agent_id`` is the agent's UUID; backends key the lookup on
        ``str(agent_id)``, the form ``save_agent_state`` stores. Legacy snapshots
        keyed by display name (``@Manager``) have no UUID that maps to them: they
        are reachable only through ``load_agent_states``, and self-heal to a UUID
        key on the agent's next state change.
        """
        ...

    def save_agent_cards(self, cards: list[AgentCard]) -> None:
        """Persist agent cards into the content-addressed card store.

        Called by ``TeamManager.create_team`` with the whole card set of a team,
        **before** the ``Process`` that references it — a stored ``Process`` must
        never point at a blob that is not there (FR13).

        The contract every backend honours:

        * **Keyed by content hash.** The key is
          :func:`akgentic.team.projection.hash_agent_card` of the card, and
          nothing else. The store is shared across teams: a card reached by ten
          teams is one blob.
        * **Idempotent by content.** Saving the same card twice, or from two
          different teams, leaves ONE stored blob. An empty list is a no-op that
          touches no storage.
        * **Stored in normalised form.** ``can_be_hired`` is excluded from the
          hash, so the bytes are stored with the flag back at its default, via
          :func:`akgentic.team.projection.storable_agent_card`. Excluding the
          flag from the *hash* is necessary but not sufficient: without also
          normalising the *bytes*, two teams differing only in hireability write
          the same key with different content and last-write-wins silently
          decides what every other team reads back. Hireability is carried by
          the ``Process``'s ``AgentCardRef`` alone.
        * **Immutable.** A blob at a hash is the bytes that hash names, forever.
          A re-save rewrites the same *card* bytes; it never appends and never
          mutates a card in place. Editing a catalog entry produces a *new* card
          with a *new* hash, which is what leaves every existing team pointing at
          exactly what it was built from (ADR-26 §Consequences, NFR2). The
          **envelope** around the card is not rewritten either: it carries
          exactly one field, written once on insert (see below).
        * **Stamped once, on insert.** The stored envelope carries a
          ``first_seen_at`` timestamp, written when the blob is first inserted
          and NEVER on a re-save — not from a second save of the same card, and
          not from a second team reaching the same content. Last-written would
          make a blob shared by an active fleet perpetually young and therefore
          never reclaimable. A blob stored before this field existed carries no
          stamp, and re-saving it does not add one; it enumerates as ``None``.
          Read it back through :meth:`list_agent_card_entries`.
        * **Never deleted.** NO ``EventStore`` method removes a card,
          ``delete_team`` included. Another team may share it, no refcount is
          introduced, cards are small, and garbage collection is out of scope
          **for this package** (FR13). What the stamp above changes is that a
          consumer now has enough to perform it safely from outside: the reverse
          sweep in ``akgentic-infra`` (ADR-042 §9) computes the reference set
          across live teams and reclaims only what nothing claims.

        Args:
            cards: The cards to persist. Order is irrelevant; duplicates are
                harmless. An empty list is a no-op.
        """
        ...

    def load_agent_cards(self, hashes: list[str]) -> dict[str, AgentCard]:
        """Resolve card hashes to cards, in ONE round trip.

        Args:
            hashes: The content hashes to resolve. An empty list returns ``{}``
                without a backend round trip.

        Returns:
            A mapping keyed by hash holding an entry for every hash the store
            holds, and NO entry for one it does not. A miss is an absent key,
            never a raise: the store knows the hash but not the role, and the
            role is half of what FR14's failure has to name. That failure is
            owned by :func:`akgentic.team.projection.resolve_agent_cards`,
            which raises ``AgentCardNotFoundError``.

        Implementations MUST resolve the whole batch in ONE backend query
        (Mongo ``$in``, SQL ``IN``, one directory read) rather than one per
        hash — resolving a team's card set per role is the N+1 this store
        exists to prevent, and it is invisible in the result.

        A card the backend holds but cannot parse is skipped the way corrupted
        team and state documents already are — logged, absent from the mapping —
        so it surfaces as FR14's loud failure at resolution rather than as an
        exception escaping the store.
        """
        ...

    def list_agent_card_entries(self) -> list[AgentCardEntry]:
        """Enumerate every blob the card store holds, in ONE round trip.

        The counterpart of :meth:`load_agent_cards`, which resolves hashes a
        caller already knows. This one answers *what does the store hold* — the
        question the reverse sweep in ``akgentic-infra`` (ADR-042 §9) asks
        before it computes a reference set across live teams and reclaims what
        nothing claims.

        Returns:
            One :class:`~akgentic.team.models.AgentCardEntry` per stored blob,
            in unspecified order, and ``[]`` when the store holds none.

        Implementations MUST answer in ONE backend round trip — a ``find`` with
        a projection, a two-column ``SELECT``, one directory listing — and MUST
        NOT read or deserialise card bytes. A store with fifty thousand blobs
        must not validate fifty thousand cards to say what it holds, and a blob
        whose card no longer parses must still be enumerated: it is exactly the
        kind of blob a sweep exists to reclaim.

        ``first_seen_at`` is tz-aware UTC and is written **on insert only** (see
        :meth:`save_agent_cards`), so it is the blob's age and not its last
        write. ``None`` means the store does not KNOW the blob's age — every
        blob written before the stamp existed reads ``None``, and it is never
        faked with an epoch or a ``datetime.min``. A consumer MUST treat unknown
        as **too young to reclaim**: reading it as "ancient, therefore safe"
        makes the sweep's first run condemn every pre-existing blob in one pass.
        That rule is documented here and enforced by the consumer; this package
        only promises never to lie about what it knows.
        """
        ...


@runtime_checkable
class ServiceRegistry(Protocol):
    """Service discovery port for multi-worker deployments.

    Tracks which worker instances are active and which teams are hosted
    on each instance. Implementations satisfy this protocol via structural
    subtyping. In single-process mode, use NullServiceRegistry.
    """

    def register_instance(self, instance_id: uuid.UUID) -> None:
        """Register a worker instance as active."""
        ...

    def deregister_instance(self, instance_id: uuid.UUID) -> None:
        """Remove a worker instance from the active set."""
        ...

    def register_team(self, instance_id: uuid.UUID, team_id: uuid.UUID) -> None:
        """Associate a team with a worker instance."""
        ...

    def deregister_team(self, instance_id: uuid.UUID, team_id: uuid.UUID) -> None:
        """Disassociate a team from a worker instance."""
        ...

    def find_team(self, team_id: uuid.UUID) -> uuid.UUID | None:
        """Find the worker instance hosting a team.

        Returns the instance UUID if found, None otherwise.
        """
        ...

    def get_active_instances(self) -> list[uuid.UUID]:
        """Return all currently active worker instance IDs."""
        ...


class NullServiceRegistry:
    """No-op service registry for single-process mode.

    Satisfies the ServiceRegistry protocol via structural subtyping without
    inheriting from it. All mutating methods are no-ops; queries return
    empty results.
    """

    def register_instance(self, instance_id: uuid.UUID) -> None:
        """No-op: single-process mode has no instance tracking."""
        pass

    def deregister_instance(self, instance_id: uuid.UUID) -> None:
        """No-op: single-process mode has no instance tracking."""
        pass

    def register_team(self, instance_id: uuid.UUID, team_id: uuid.UUID) -> None:
        """No-op: single-process mode has no team-to-instance mapping."""
        pass

    def deregister_team(self, instance_id: uuid.UUID, team_id: uuid.UUID) -> None:
        """No-op: single-process mode has no team-to-instance mapping."""
        pass

    def find_team(self, team_id: uuid.UUID) -> uuid.UUID | None:
        """Always returns None: no team routing in single-process mode."""
        return None

    def get_active_instances(self) -> list[uuid.UUID]:
        """Always returns empty list: no instance tracking in single-process mode."""
        return []
