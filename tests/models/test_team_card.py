"""Tests for TeamCard and TeamCardMember models."""

from __future__ import annotations

import pytest
from akgentic.core.agent_card import AgentCard
from akgentic.core.agent_config import BaseConfig
from akgentic.core.messages import UserMessage
from pydantic import ValidationError

from akgentic.team.models import TeamCard, TeamCardMember
from akgentic.team.projection import derive_team_projection

from .conftest import AcmeTeamMetadata, make_agent_card, make_team_card


class TestTeamCardMember:
    """Tests for the TeamCardMember model."""

    def test_construction_with_defaults(self) -> None:
        """TeamCardMember with only card uses default headcount=1 and empty members."""
        card = make_agent_card(name="worker", role="Worker")
        member = TeamCardMember(card=card)
        assert member.card.config.name == "worker"
        assert member.headcount == 1
        assert member.members == []

    def test_construction_with_explicit_headcount(self) -> None:
        """TeamCardMember accepts an explicit headcount value."""
        card = make_agent_card(name="pool-agent", role="PoolAgent")
        member = TeamCardMember(card=card, headcount=5)
        assert member.headcount == 5

    def test_nested_members(self) -> None:
        """TeamCardMember can contain nested members (self-referential)."""
        child = TeamCardMember(card=make_agent_card(name="child", role="Child"))
        parent = TeamCardMember(
            card=make_agent_card(name="parent", role="Parent"),
            members=[child],
        )
        assert len(parent.members) == 1
        assert parent.members[0].card.config.name == "child"


class TestTeamCard:
    """Tests for the TeamCard model."""

    def test_agent_cards_returns_flat_index(self) -> None:
        """agent_cards property returns dict keyed by config name."""
        team = make_team_card(
            entry_point_name="lead",
            entry_point_role="Lead",
            member_names=["dev", "qa"],
            member_roles=["Developer", "QA"],
        )
        cards = team.agent_cards
        assert isinstance(cards, dict)
        assert set(cards.keys()) == {"lead", "dev", "qa"}
        assert all(isinstance(v, AgentCard) for v in cards.values())

    def test_agent_cards_includes_nested_members(self) -> None:
        """agent_cards flattens nested member trees."""
        grandchild = TeamCardMember(
            card=make_agent_card(name="gc", role="GrandChild"),
        )
        child = TeamCardMember(
            card=make_agent_card(name="child", role="Child"),
            members=[grandchild],
        )
        entry = TeamCardMember(
            card=make_agent_card(name="root", role="Root"),
        )
        team = TeamCard(
            name="nested-team",
            description="A nested team",
            entry_point=entry,
            members=[child],
        )
        cards = team.agent_cards
        assert set(cards.keys()) == {"root", "child", "gc"}

    def test_supervisors_returns_first_layer_members(self) -> None:
        """supervisors property returns first-layer members only."""
        worker = TeamCardMember(card=make_agent_card(name="worker", role="Worker"))
        supervisor = TeamCardMember(
            card=make_agent_card(name="sup", role="Supervisor"),
            members=[worker],
        )
        entry = TeamCardMember(card=make_agent_card(name="entry", role="Entry"))
        team = TeamCard(
            name="sup-team",
            description="Team with supervisor",
            entry_point=entry,
            members=[supervisor],
        )
        sups = team.supervisors
        sup_names = {s.config.name for s in sups}
        assert "entry" not in sup_names  # entry point is sender, not supervisor
        assert "sup" in sup_names        # first-layer member
        assert len(sups) == 1

    def test_supervisors_empty_when_no_members(self) -> None:
        """supervisors is empty when members list is empty."""
        team = TeamCard(
            name="solo-team",
            description="Just the entry point",
            entry_point=TeamCardMember(
                card=make_agent_card(name="solo", role="Solo"),
            ),
            members=[],
        )
        assert len(team.supervisors) == 0

    def test_empty_members_list(self) -> None:
        """TeamCard with only entry_point and no members works correctly."""
        team = TeamCard(
            name="solo-team",
            description="Just the entry point",
            entry_point=TeamCardMember(
                card=make_agent_card(name="solo", role="Solo"),
            ),
            members=[],
        )
        assert set(team.agent_cards.keys()) == {"solo"}
        # Entry point without subordinates is not a supervisor
        assert len(team.supervisors) == 0

    def test_message_types_default_empty(self) -> None:
        """message_types defaults to an empty list."""
        team = make_team_card()
        assert team.message_types == []

    def test_welcome_message_defaults_to_none(self) -> None:
        """welcome_message defaults to None when omitted (backward compatible)."""
        team = make_team_card()
        assert team.welcome_message is None

    def test_welcome_message_accepts_a_string(self) -> None:
        """welcome_message accepts an explicit greeting string."""
        entry = TeamCardMember(card=make_agent_card(name="entry", role="Entry"))
        team = TeamCard(entry_point=entry, welcome_message="Welcome aboard!")
        assert team.welcome_message == "Welcome aboard!"

    def test_welcome_message_round_trip(self) -> None:
        """welcome_message survives a model_dump / model_validate round-trip."""
        entry = TeamCardMember(card=make_agent_card(name="entry", role="Entry"))
        team = TeamCard(entry_point=entry, welcome_message="Hello team")
        restored = TeamCard.model_validate(team.model_dump())
        assert restored.welcome_message == "Hello team"

    def test_agent_cards_raises_on_duplicate_config_name(self) -> None:
        """agent_cards raises ValueError when two members share config.name."""
        entry = TeamCardMember(card=make_agent_card(name="entry", role="Entry"))
        dupe1 = TeamCardMember(card=make_agent_card(name="dupe", role="Role1"))
        dupe2 = TeamCardMember(card=make_agent_card(name="dupe", role="Role2"))
        team = TeamCard(
            name="dupe-team",
            description="Duplicate names",
            entry_point=entry,
            members=[dupe1, dupe2],
        )
        with pytest.raises(ValueError, match="Duplicate config name 'dupe'"):
            team.agent_cards

    def test_supervisors_excludes_entry_point_without_subordinates(self) -> None:
        """Entry point with no members is NOT in supervisors (use entry_proxy instead)."""
        entry = TeamCardMember(card=make_agent_card(name="proxy", role="Proxy"))
        worker = TeamCardMember(card=make_agent_card(name="worker", role="Worker"))
        team = TeamCard(
            name="flat-team",
            description="Flat team with leaf entry point",
            entry_point=entry,
            members=[worker],
        )
        sups = team.supervisors
        sup_names = [s.config.name for s in sups]
        assert "proxy" not in sup_names

    def test_supervisors_excludes_entry_point_even_with_subordinates(self) -> None:
        """Entry point is ALWAYS excluded from supervisors -- it is the sender."""
        child = TeamCardMember(card=make_agent_card(name="child", role="Child"))
        entry = TeamCardMember(
            card=make_agent_card(name="boss", role="Boss"),
            members=[child],
        )
        team = TeamCard(
            name="entry-sup-team",
            description="Entry point supervises",
            entry_point=entry,
            members=[],
        )
        sups = team.supervisors
        assert len(sups) == 0
        sup_names = {s.config.name for s in sups}
        assert "boss" not in sup_names

    def test_supervisors_returns_all_first_layer_members_regardless_of_subordinates(
        self,
    ) -> None:
        """ALL first-layer members are supervisors, regardless of whether they have children."""
        worker = TeamCardMember(card=make_agent_card(name="worker", role="Worker"))
        mid_sup = TeamCardMember(
            card=make_agent_card(name="mid", role="MiddleSup"),
            members=[worker],
        )
        leaf = TeamCardMember(card=make_agent_card(name="leaf", role="Leaf"))
        entry = TeamCardMember(card=make_agent_card(name="lead", role="Lead"))
        team = TeamCard(
            name="mixed-team",
            description="Entry point + member supervisor + leaf member",
            entry_point=entry,
            members=[mid_sup, leaf],
        )
        sups = team.supervisors
        sup_names = {s.config.name for s in sups}
        assert "lead" not in sup_names  # entry point always excluded
        assert "mid" in sup_names       # first-layer member with children
        assert "leaf" in sup_names      # first-layer member without children
        assert len(sups) == 2

    def test_supervisors_excludes_deep_hierarchy(self) -> None:
        """Only first-layer members are supervisors, not deeper nested ones."""
        assistant = TeamCardMember(card=make_agent_card(name="asst", role="Assistant"))
        manager = TeamCardMember(
            card=make_agent_card(name="manager", role="Manager"),
            members=[assistant],
        )
        director = TeamCardMember(
            card=make_agent_card(name="director", role="Director"),
            members=[manager],
        )
        entry = TeamCardMember(card=make_agent_card(name="proxy", role="Proxy"))
        team = TeamCard(
            name="deep-team",
            description="Deep hierarchy",
            entry_point=entry,
            members=[director],
        )
        sups = team.supervisors
        sup_names = {s.config.name for s in sups}
        assert sup_names == {"director"}
        assert "manager" not in sup_names
        assert "asst" not in sup_names

    def test_supervisors_multi_member(self) -> None:
        """Multiple first-layer members are all supervisors."""
        entry = TeamCardMember(card=make_agent_card(name="proxy", role="Proxy"))
        m1 = TeamCardMember(card=make_agent_card(name="m1", role="M1"))
        m2 = TeamCardMember(card=make_agent_card(name="m2", role="M2"))
        m3 = TeamCardMember(card=make_agent_card(name="m3", role="M3"))
        team = TeamCard(
            name="multi-team",
            description="Multi supervisor team",
            entry_point=entry,
            members=[m1, m2, m3],
        )
        sups = team.supervisors
        sup_names = {s.config.name for s in sups}
        assert sup_names == {"m1", "m2", "m3"}
        assert len(sups) == 3


class TestTeamCardSerialization:
    """Tests for serialization round-trip of TeamCard and TeamCardMember."""

    def test_team_card_member_round_trip(self) -> None:
        """TeamCardMember survives model_dump/model_validate round-trip."""
        card = make_agent_card(name="rt-agent", role="RoundTrip")
        member = TeamCardMember(card=card, headcount=3)
        dumped = member.model_dump()
        restored = TeamCardMember.model_validate(dumped)
        assert restored.card.config.name == "rt-agent"
        assert restored.headcount == 3
        assert restored.members == []

    def test_team_card_round_trip(self) -> None:
        """TeamCard survives model_dump/model_validate round-trip."""
        team = make_team_card(
            name="rt-team",
            member_names=["x", "y"],
            member_roles=["X", "Y"],
        )
        dumped = team.model_dump()
        restored = TeamCard.model_validate(dumped)
        assert restored.name == "rt-team"
        assert len(restored.agent_cards) == len(team.agent_cards)
        assert set(restored.agent_cards.keys()) == set(team.agent_cards.keys())

    def test_nested_tree_round_trip(self) -> None:
        """3+ level deep nested tree preserves data through serialization."""
        l3 = TeamCardMember(card=make_agent_card(name="l3", role="L3"))
        l2 = TeamCardMember(
            card=make_agent_card(name="l2", role="L2"),
            members=[l3],
        )
        l1 = TeamCardMember(
            card=make_agent_card(name="l1", role="L1"),
            members=[l2],
        )
        entry = TeamCardMember(card=make_agent_card(name="root", role="Root"))
        team = TeamCard(
            name="deep-team",
            description="Deep nesting",
            entry_point=entry,
            members=[l1],
        )
        dumped = team.model_dump()
        restored = TeamCard.model_validate(dumped)
        assert set(restored.agent_cards.keys()) == {"root", "l1", "l2", "l3"}
        # Verify supervisors preserved (first-layer members only)
        sup_names = {s.config.name for s in restored.supervisors}
        assert sup_names == {"l1"}

    def test_single_member_team_round_trip(self) -> None:
        """Entry-point only team serializes and deserializes correctly."""
        team = TeamCard(
            name="singleton",
            description="Single agent team",
            entry_point=TeamCardMember(
                card=make_agent_card(name="only", role="Only"),
            ),
            members=[],
        )
        dumped = team.model_dump()
        restored = TeamCard.model_validate(dumped)
        assert restored.name == "singleton"
        assert set(restored.agent_cards.keys()) == {"only"}

    def test_metadata_type_defaults_to_none(self) -> None:
        """A card that declares no metadata schema has metadata_type None."""
        assert make_team_card().metadata_type is None

    def test_metadata_type_default_round_trips_unchanged(self) -> None:
        """A card without metadata_type survives the round-trip still None."""
        restored = TeamCard.model_validate(make_team_card().model_dump())
        assert restored.metadata_type is None

    def test_metadata_type_reloads_as_the_concrete_class(self) -> None:
        """The declared schema reloads as the class object, not a dict or a path."""
        team = TeamCard(
            entry_point=TeamCardMember(card=make_agent_card(name="entry", role="Entry")),
            metadata_type=AcmeTeamMetadata,
        )
        restored = TeamCard.model_validate(team.model_dump())
        assert restored.metadata_type is AcmeTeamMetadata

    def test_reloaded_metadata_type_can_validate_a_payload(self) -> None:
        """The point of reloading the class: the caller can validate against it."""
        team = TeamCard(
            entry_point=TeamCardMember(card=make_agent_card(name="entry", role="Entry")),
            metadata_type=AcmeTeamMetadata,
        )
        restored = TeamCard.model_validate(team.model_dump())
        assert restored.metadata_type is not None
        value = restored.metadata_type.model_validate({"tenant": "contoso"})
        assert value.tenant == "contoso"

    def test_team_card_takes_no_type_parameters(self) -> None:
        """TeamCard is a plain model, never Generic[...].

        A parameterised TeamCard[X] is a Pydantic-generated class with no stable
        importable dotted path, which breaks the tagged-dict round-trip every
        stored copy of this card depends on — a catalog entry, the CLI's YAML.
        """
        assert TeamCard.__pydantic_generic_metadata__["parameters"] == ()
        assert TeamCard.__pydantic_generic_metadata__["origin"] is None

    def test_message_types_round_trip(self) -> None:
        """message_types with actual type references survive round-trip."""
        team = TeamCard(
            name="typed-team",
            description="Team with message types",
            entry_point=TeamCardMember(
                card=make_agent_card(name="entry", role="Entry"),
            ),
            members=[],
            message_types=[UserMessage],
        )
        dumped = team.model_dump()
        restored = TeamCard.model_validate(dumped)
        assert len(restored.message_types) == 1
        assert restored.message_types[0] is UserMessage

    def test_message_types_accepts_only_message_subclasses(self) -> None:
        """The team builds the first class from a client's text, so it must be a ``Message``."""
        with pytest.raises(ValidationError, match="subclass of Message"):
            TeamCard(
                entry_point=TeamCardMember(card=make_agent_card(name="entry", role="Entry")),
                message_types=[AgentCard],  # type: ignore[list-item]
            )


class TestTeamCardFlagsProfilesHireable:
    """Every ``agent_profiles`` card is set hireable on validation, on a copy."""

    def test_a_profile_built_not_hireable_comes_out_hireable(self) -> None:
        profile = make_agent_card(name="analyst", role="Analyst")
        assert profile.can_be_hired is False

        tc = make_team_card(profiles=[profile])

        assert tc.agent_profiles[0].can_be_hired is True

    def test_the_callers_card_is_untouched_and_the_entry_is_a_copy(self) -> None:
        """The catalog may hand one ``AgentCard`` object to several teams."""
        profile = make_agent_card(name="analyst", role="Analyst")

        tc = make_team_card(profiles=[profile])

        assert profile.can_be_hired is False
        assert tc.agent_profiles[0] is not profile

    def test_a_profile_already_hireable_keeps_its_identity(self) -> None:
        profile = make_agent_card(name="analyst", role="Analyst").model_copy(
            update={"can_be_hired": True}
        )

        tc = make_team_card(profiles=[profile])

        assert tc.agent_profiles[0] is profile

    def test_every_profile_is_flagged_and_the_order_is_kept(self) -> None:
        profiles = [
            make_agent_card(name="analyst", role="Analyst"),
            make_agent_card(name="scribe", role="Scribe").model_copy(update={"can_be_hired": True}),
        ]

        tc = make_team_card(profiles=profiles)

        assert [(c.role, c.can_be_hired) for c in tc.agent_profiles] == [
            ("Analyst", True),
            ("Scribe", True),
        ]

    def test_model_validate_from_a_dump_flags_the_profiles(self) -> None:
        """The catalog and CLI YAML path: a dump validated back reads ``True``."""
        tc = make_team_card(profiles=[make_agent_card(name="analyst", role="Analyst")])
        dumped = tc.model_dump()
        dumped["agent_profiles"][0]["can_be_hired"] = False

        restored = TeamCard.model_validate(dumped)

        assert restored.agent_profiles[0].can_be_hired is True

    def test_member_cards_are_not_flagged(self) -> None:
        """Only ``agent_profiles`` is set; a member card keeps its own flag."""
        tc = make_team_card(
            member_names=["worker"],
            member_roles=["Worker"],
            profiles=[make_agent_card(name="analyst", role="Analyst")],
        )

        assert all(c.can_be_hired is False for c in tc.agent_cards.values())

    def test_the_flagged_copy_keeps_a_field_agent_card_does_not_declare(self) -> None:
        """Golden Rule 12: the copy is derived, never rebuilt field by field.

        A rebuild naming every ``AgentCard`` field today would pass every other
        test here and drop the field ``akgentic-core`` adds tomorrow.

        Mutation-verified: an enumerated ``AgentCard(...)`` in place of the
        ``model_copy`` turns this red.
        """
        profile = _CardWithExtraField(
            description="Test agent: Analyst",
            agent_class="tests.fixtures.MockAgent",
            config=BaseConfig(name="analyst", role="Analyst"),
        )
        assert profile.can_be_hired is False

        tc = make_team_card(profiles=[profile])

        flagged = tc.agent_profiles[0]
        assert isinstance(flagged, _CardWithExtraField)
        assert flagged.extra_field == "sentinel"
        assert flagged.can_be_hired is True

    def test_a_team_built_without_profiles_does_not_report_them_as_set(self) -> None:
        """The validator writes ``agent_profiles`` only when it flags a card.

        An unconditional write marks the field as set, so ``exclude_unset``
        dumps and ``model_fields_set`` would report profiles nobody passed.
        """
        tc = TeamCard(
            name="bare-team",
            description="No profiles",
            entry_point=TeamCardMember(card=make_agent_card(name="lead", role="Lead")),
        )

        assert "agent_profiles" not in tc.model_fields_set
        assert tc.agent_profiles == []

    def test_already_hireable_profiles_are_kept_as_given(self) -> None:
        profiles = [
            make_agent_card(name="analyst", role="Analyst").model_copy(
                update={"can_be_hired": True}
            ),
            make_agent_card(name="scribe", role="Scribe").model_copy(update={"can_be_hired": True}),
        ]

        tc = make_team_card(profiles=profiles)

        assert len(tc.agent_profiles) == len(profiles)
        assert all(kept is given for kept, given in zip(tc.agent_profiles, profiles, strict=True))


class TestTeamCardHoldsOneCardPerRole:
    """A role names one card across the entry point, the tree and ``agent_profiles``.

    "Different" is a different ``hash_agent_card``, which leaves out
    ``can_be_hired``. Conflicts are passed at construction or through
    ``model_validate``: assignment and ``model_copy`` skip validation.
    """

    @staticmethod
    def _assert_refused(error: pytest.ExceptionInfo[ValidationError], *names: str) -> None:
        """Read the validator's own message, not ``str(error)``, which echoes the input."""
        message = error.value.errors()[0]["msg"]
        for name in names:
            assert f"'{name}'" in message, f"{name!r} missing from: {message}"

    @pytest.mark.parametrize(
        ("first_hireable", "second_hireable"),
        [(False, False), (True, False)],
        ids=["flags-agree", "flags-differ"],
    )
    def test_two_members_of_one_role_with_different_cards_are_refused(
        self, first_hireable: bool, second_hireable: bool
    ) -> None:
        first = make_agent_card(name="writer", role="Writer").model_copy(
            update={"can_be_hired": first_hireable}
        )
        second = make_agent_card(name="ghost", role="Writer").model_copy(
            update={"can_be_hired": second_hireable}
        )

        with pytest.raises(ValidationError) as error:
            TeamCard(
                entry_point=TeamCardMember(card=make_agent_card(name="lead", role="Lead")),
                members=[TeamCardMember(card=first), TeamCardMember(card=second)],
            )

        self._assert_refused(error, "Writer", "writer", "ghost")

    def test_a_member_and_a_differing_profile_of_one_role_are_refused(self) -> None:
        with pytest.raises(ValidationError) as error:
            make_team_card(
                member_names=["writer"],
                member_roles=["Writer"],
                profiles=[make_agent_card(name="ghost", role="Writer")],
            )

        self._assert_refused(error, "Writer", "writer", "ghost")

    def test_two_differing_profiles_of_one_role_are_refused(self) -> None:
        with pytest.raises(ValidationError) as error:
            make_team_card(
                profiles=[
                    make_agent_card(name="writer", role="Writer"),
                    make_agent_card(name="ghost", role="Writer"),
                ],
            )

        self._assert_refused(error, "Writer", "writer", "ghost")

    def test_the_entry_point_and_a_differing_member_of_its_role_are_refused(self) -> None:
        with pytest.raises(ValidationError) as error:
            make_team_card(member_names=["deputy"], member_roles=["Lead"])

        self._assert_refused(error, "Lead", "lead", "deputy")

    def test_a_grandchild_and_a_differing_top_level_member_are_refused(self) -> None:
        grandchild = TeamCardMember(card=make_agent_card(name="junior", role="Writer"))
        writer = TeamCardMember(card=make_agent_card(name="writer", role="Writer"))
        analyst = TeamCardMember(
            card=make_agent_card(name="analyst", role="Analyst"),
            members=[
                TeamCardMember(
                    card=make_agent_card(name="editor", role="Editor"),
                    members=[grandchild],
                )
            ],
        )

        with pytest.raises(ValidationError) as error:
            TeamCard(
                entry_point=TeamCardMember(card=make_agent_card(name="lead", role="Lead")),
                members=[analyst, writer],
            )

        self._assert_refused(error, "Writer", "junior", "writer")

    def test_model_validate_of_a_dump_carrying_the_conflict_is_refused(self) -> None:
        """The catalog and CLI YAML path."""
        tc = make_team_card(
            member_names=["writer"],
            member_roles=["Writer"],
            profiles=[make_agent_card(name="writer", role="Writer")],
        )
        dumped = tc.model_dump()
        dumped["agent_profiles"][0] = make_agent_card(name="ghost", role="Writer").model_dump()

        with pytest.raises(ValidationError) as error:
            TeamCard.model_validate(dumped)

        self._assert_refused(error, "Writer", "writer", "ghost")

    @pytest.mark.parametrize("member_hireable", [False, True], ids=["member-false", "member-true"])
    @pytest.mark.parametrize("profile_hireable", [False, True], ids=["built-false", "built-true"])
    def test_the_same_card_as_member_and_profile_passes_and_is_hireable(
        self, profile_hireable: bool, member_hireable: bool
    ) -> None:
        """Every flag combination: the hash leaves ``can_be_hired`` out."""
        member = make_agent_card(name="writer", role="Writer").model_copy(
            update={"can_be_hired": member_hireable}
        )
        profile = make_agent_card(name="writer", role="Writer").model_copy(
            update={"can_be_hired": profile_hireable}
        )

        tc = TeamCard(
            entry_point=TeamCardMember(card=make_agent_card(name="lead", role="Lead")),
            members=[TeamCardMember(card=member)],
            agent_profiles=[profile],
        )

        projection = derive_team_projection(tc)
        writer_ref = next(ref for ref in projection.agent_cards if ref.role == "Writer")
        writer_card = next(card for card in projection.cards if card.role == "Writer")
        assert writer_ref.can_be_hired is True
        assert writer_card.can_be_hired is True

    def test_the_same_card_twice_in_the_profiles_passes(self) -> None:
        tc = make_team_card(
            profiles=[
                make_agent_card(name="writer", role="Writer"),
                make_agent_card(name="writer", role="Writer"),
            ],
        )

        assert [card.config.name for card in tc.agent_profiles] == ["writer", "writer"]

    def test_headcount_three_on_one_member_passes(self) -> None:
        tc = TeamCard(
            entry_point=TeamCardMember(card=make_agent_card(name="lead", role="Lead")),
            members=[
                TeamCardMember(card=make_agent_card(name="worker", role="Worker"), headcount=3)
            ],
        )

        projection = derive_team_projection(tc)

        assert [ref.name for ref in projection.supervisors] == [
            "worker_0",
            "worker_1",
            "worker_2",
        ]
        assert [ref.role for ref in projection.agent_cards] == ["Lead", "Worker"]


class _CardWithExtraField(AgentCard):
    """An ``AgentCard`` carrying a field the base class does not declare."""

    extra_field: str = "sentinel"
