"""Built-in anchor DomainResearchProfile catalog with zero hardcoded personal IDs (INV-006..007)."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from augur.connectors import CapacitiesDraftMode
from augur.domain import MutationPosture
from jezz.guards import IdentifierStr, jezz_callable

from meridian.domain.schemas import (
    DomainProfileKind,
    DomainResearchProfile,
    DomainRubricCriterion,
)

SOFTWARE_ADVISORY_PROFILE: Final[DomainResearchProfile] = DomainResearchProfile(
    profile_id="software_advisory",
    kind=DomainProfileKind.SOFTWARE_ADVISORY,
    title="Software Architecture & Security Advisory Research",
    description=(
        "Evidence-backed CVE/GHSA advisory, dependency risk, and systems architecture research "
        "grounded in developer syndication feeds, Firefox bookmarks, and Capacities notes."
    ),
    session_ceiling=MutationPosture.DRAFT_ONLY,
    allowed_connector_ids=("feeds", "firefox", "bibliographic", "capacities"),
    allowed_capability_names=(
        "feeds_fetch_items",
        "feeds_search_items",
        "firefox_search_places",
        "firefox_list_open_tabs",
        "bibliographic_lookup_work",
        "bibliographic_search_works",
        "capacities_list_spaces",
        "capacities_list_structures",
        "capacities_search_objects",
        "capacities_read_objects",
        "capacities_publish_draft",
    ),
    synthesizer_model="google:gemini-3.8-flash",
    falsifier_model="anthropic:claude-sonnet-4-6",
    corpus_namespace="meridian_software_advisory",
    max_sources=5,
    timeout_sec=30,
    agent_timeout_sec=120,
    default_capacities_mode=CapacitiesDraftMode.DAILY_NOTE_APPEND,
    rubric_criteria=(
        DomainRubricCriterion(
            criterion_id="advisory_provenance_and_consensus",
            description=(
                "Requires at least one falsification-supported software advisory claim with "
                "verified artifact provenance and zero refuted claims."
            ),
            min_supported_claims=1,
            min_distinct_artifacts=1,
            min_confidence=0.65,
            require_zero_refuted_claims=True,
            min_independent_root_witnesses=1,
            require_preserved_scope_modifiers=True,
        ),
    ),
)

PERSONAL_SYNTHESIS_PROFILE: Final[DomainResearchProfile] = DomainResearchProfile(
    profile_id="personal_synthesis",
    kind=DomainProfileKind.PERSONAL_SYNTHESIS,
    title="Cross-Context Personal Knowledge Synthesis",
    description=(
        "Cross-context synthesis across Firefox places/tabs, Discord channels, Proton Bridge "
        "mail threads, and Capacities spaces under DRAFT_ONLY session posture."
    ),
    session_ceiling=MutationPosture.DRAFT_ONLY,
    allowed_connector_ids=("firefox", "discord", "proton_bridge", "capacities"),
    allowed_capability_names=(
        "firefox_search_places",
        "firefox_list_open_tabs",
        "discord_read_channel_messages",
        "discord_search_channel_messages",
        "proton_list_messages",
        "proton_search_messages",
        "capacities_list_spaces",
        "capacities_list_structures",
        "capacities_search_objects",
        "capacities_read_objects",
        "capacities_publish_draft",
    ),
    synthesizer_model="google:gemini-3.8-flash",
    falsifier_model="anthropic:claude-sonnet-4-6",
    corpus_namespace="meridian_personal_synthesis",
    max_sources=5,
    timeout_sec=30,
    agent_timeout_sec=120,
    default_capacities_mode=CapacitiesDraftMode.DAILY_NOTE_APPEND,
    rubric_criteria=(
        DomainRubricCriterion(
            criterion_id="cross_context_provenance_integrity",
            description=(
                "Requires supported cross-context synthesis claims backed by archived "
                "provenance spans with zero refuted claims."
            ),
            min_supported_claims=1,
            min_distinct_artifacts=1,
            min_confidence=0.6,
            require_zero_refuted_claims=True,
            min_independent_root_witnesses=1,
            require_preserved_scope_modifiers=True,
        ),
    ),
)

MEDIA_FEEDS_PROFILE: Final[DomainResearchProfile] = DomainResearchProfile(
    profile_id="media_feeds",
    kind=DomainProfileKind.MEDIA_FEEDS,
    title="Podcast, Media, & Syndication Feed Synthesis",
    description=(
        "Long-form podcast episode and RSS/Atom/JSONFeed synthesis uniting PocketCasts "
        "listening state with syndication feeds and optional Capacities show-note drafts."
    ),
    session_ceiling=MutationPosture.DRAFT_ONLY,
    allowed_connector_ids=("feeds", "pocketcasts", "bibliographic", "capacities"),
    allowed_capability_names=(
        "feeds_fetch_items",
        "feeds_search_items",
        "pocketcasts_list_subscriptions",
        "pocketcasts_list_episodes",
        "bibliographic_lookup_work",
        "bibliographic_search_works",
        "capacities_list_spaces",
        "capacities_list_structures",
        "capacities_search_objects",
        "capacities_read_objects",
        "capacities_publish_draft",
    ),
    synthesizer_model="google:gemini-3.8-flash",
    falsifier_model="anthropic:claude-sonnet-4-6",
    corpus_namespace="meridian_media_feeds",
    max_sources=5,
    timeout_sec=30,
    agent_timeout_sec=120,
    default_capacities_mode=CapacitiesDraftMode.DAILY_NOTE_APPEND,
    rubric_criteria=(
        DomainRubricCriterion(
            criterion_id="media_episode_provenance_grounding",
            description=(
                "Requires supported episode or feed takeaways anchored to non-empty archived "
                "provenance spans with zero refuted claims."
            ),
            min_supported_claims=1,
            min_distinct_artifacts=1,
            min_confidence=0.6,
            require_zero_refuted_claims=True,
            min_independent_root_witnesses=1,
            require_preserved_scope_modifiers=True,
        ),
    ),
)

SCIENTIFIC_LITERATURE_PROFILE: Final[DomainResearchProfile] = DomainResearchProfile(
    profile_id="scientific_literature",
    kind=DomainProfileKind.SCIENTIFIC_LITERATURE,
    title="Scientific Literature & Primary Registry Verification",
    description=(
        "Primary scholarly literature synthesis verifying DOIs, arXiv preprints, and PubMed "
        "citations against Crossref, OpenAlex, arXiv, and PubMed with OA/abstract promotion."
    ),
    session_ceiling=MutationPosture.DRAFT_ONLY,
    allowed_connector_ids=("bibliographic", "feeds", "capacities"),
    allowed_capability_names=(
        "bibliographic_lookup_work",
        "bibliographic_search_works",
        "feeds_fetch_items",
        "feeds_search_items",
        "capacities_list_spaces",
        "capacities_list_structures",
        "capacities_search_objects",
        "capacities_read_objects",
        "capacities_publish_draft",
    ),
    synthesizer_model="google:gemini-3.8-flash",
    falsifier_model="anthropic:claude-sonnet-4-6",
    corpus_namespace="meridian_scientific_literature",
    max_sources=5,
    timeout_sec=30,
    agent_timeout_sec=120,
    default_capacities_mode=CapacitiesDraftMode.DAILY_NOTE_APPEND,
    rubric_criteria=(
        DomainRubricCriterion(
            criterion_id="primary_literature_citation_integrity",
            description=(
                "Requires supported claims grounded in primary or official-abstract artifacts "
                "with zero refuted claims and zero unverified secondary citations."
            ),
            min_supported_claims=1,
            min_distinct_artifacts=1,
            min_confidence=0.65,
            require_zero_refuted_claims=True,
            require_zero_unverified_secondary_citations=True,
            min_independent_root_witnesses=1,
            require_preserved_scope_modifiers=True,
        ),
    ),
)

_BUILTIN_PROFILES_TUPLE: Final[tuple[DomainResearchProfile, ...]] = (
    SOFTWARE_ADVISORY_PROFILE,
    PERSONAL_SYNTHESIS_PROFILE,
    MEDIA_FEEDS_PROFILE,
    SCIENTIFIC_LITERATURE_PROFILE,
)

_BUILTIN_PROFILES_BY_ID: Final[Mapping[str, DomainResearchProfile]] = MappingProxyType(
    {profile.profile_id: profile for profile in _BUILTIN_PROFILES_TUPLE}
)


@jezz_callable
def list_builtin_profiles() -> tuple[DomainResearchProfile, ...]:
    """Return the four canonical anchor ``DomainResearchProfile`` definitions."""
    return _BUILTIN_PROFILES_TUPLE


@jezz_callable
def get_builtin_profile(profile_id: IdentifierStr) -> DomainResearchProfile:
    """Resolve a built-in ``DomainResearchProfile`` by ``profile_id`` or raise ``ValueError``."""
    resolved = _BUILTIN_PROFILES_BY_ID.get(profile_id.strip())
    if resolved is None:
        available = ", ".join(_BUILTIN_PROFILES_BY_ID)
        msg = (
            f"Unknown Meridian DomainResearchProfile '{profile_id}'; "
            f"available profiles: {available}."
        )
        raise ValueError(msg)
    return resolved
