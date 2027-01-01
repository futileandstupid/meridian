"""Unit and Hypothesis property tests for ``meridian.profiles`` (INV-006..INV-007, 011)."""

import asyncio
import inspect
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest
from alloy.domain import ValidatedCoreEnvelope
from augur.connectors import (
    CapacitiesConnector,
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
)
from augur.domain import (
    MAX_AGENT_TURN_TIMEOUT_SEC,
    MIN_AGENT_TURN_TIMEOUT_SEC,
    AttributionKind,
    BoundConnectorCapability,
    BoundedCitationHopDepth,
    BoundedHttpTimeoutSec,
    BoundedIngestBatchLimit,
    CitationVerificationOutput,
    ClaimDisposition,
    ConnectorCapabilitySpec,
    ConnectorPort,
    EpistemicDossier,
    ExternalCitationRef,
    FalsificationVerdict,
    FetchedDocument,
    MutationPosture,
    SearchQuery,
    SearchResultItem,
    SynthesizedClaim,
    UpstreamCitationStatus,
    UpstreamCitationVerifierPort,
    posture_to_rank,
)
from augur.kernel import ResearchRunConfig, run_epistemic_research
from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    BoundedSearchTopK,
    EmbeddingVectorTuple,
    HybridIndexPort,
    HybridSearchHit,
    IndexedPassage,
    ProvenanceSpan,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore
from hypothesis import given
from hypothesis import strategies as st
from jezz.guards import ContainedPath, FiniteFloat, IdentifierStr, NonNegativeInt, ShortText
from jezz.secrets import DEFAULT_AGENT_REASON
from pydantic import SecretStr
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

import meridian.profiles.runner as runner_mod
from meridian.connectors import (
    BibliographicConnectorConfig,
    FeedConnectorConfig,
    FeedVerticalConnector,
    PocketCastsConnectorConfig,
    PocketCastsVerticalConnector,
)
from meridian.domain import (
    AdvisorySeverity,
    CrossContextKnowledgeNote,
    DomainProfileKind,
    DomainResearchProfile,
    DomainRubricCriterion,
    MediaEpisodeSynthesisNote,
    ScientificLiteratureFinding,
    SoftwareAdvisoryFinding,
    admits_profile_capability_rank,
    resolve_effective_profile,
)
from meridian.profiles import (
    MEDIA_FEEDS_PROFILE,
    PERSONAL_SYNTHESIS_PROFILE,
    SCIENTIFIC_LITERATURE_PROFILE,
    SOFTWARE_ADVISORY_PROFILE,
    ProfileExecutionDeps,
    ProfileExecutionRequest,
    bind_profile_capabilities,
    build_profile_scoped_toolset,
    compute_profile_wall_timeout_sec,
    evaluate_profile_rubric,
    execute_domain_profile,
    get_builtin_profile,
    list_admitted_capability_names,
    list_builtin_profiles,
    project_dossier_to_domain_records,
)


class _HermeticVault:
    """Hermetic SecretProviderPort test double with LCOM4 == 1 shared state."""

    def __init__(self, secrets_map: dict[str, str]) -> None:
        self._secrets: dict[str, str] = dict(secrets_map)

    def resolve_uri(
        self,
        ref_uri: ShortText,
        /,
        *,
        reason: ShortText = DEFAULT_AGENT_REASON,
    ) -> SecretStr:
        _ = reason
        return SecretStr(self._secrets[ref_uri])


class _StubConnector:
    """Configurable ConnectorPort stub with LCOM4 == 1 shared tuple state."""

    def __init__(
        self,
        cid: IdentifierStr,
        specs: tuple[ConnectorCapabilitySpec, ...],
    ) -> None:
        self._state: tuple[str, tuple[ConnectorCapabilitySpec, ...]] = (cid, specs)

    @property
    def connector_id(self) -> IdentifierStr:
        return self._state[0]

    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        return self._state[1]

    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        cid = self._state[0]

        def _noop() -> dict[str, str]:
            return {"connector": cid}

        return tuple(BoundConnectorCapability(spec=sp, handler=_noop) for sp in self._state[1])

    async def ingest_batch(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
    ) -> tuple[ValidatedCoreEnvelope, ...]:
        _ = (self._state, limit)
        return ()


class _HermeticSearchProvider:
    """In-memory SearchProviderPort double with LCOM4 == 1."""

    def __init__(self, doc_url: str, doc_title: str, doc_body: str) -> None:
        self._doc: FetchedDocument = FetchedDocument(
            url=doc_url,
            title=doc_title,
            content_text=doc_body,
            media_type="text/plain",
        )

    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        _ = query
        return (
            SearchResultItem(
                url=self._doc.url,
                title=self._doc.title,
                snippet=self._doc.content_text[:120],
            ),
        )

    async def fetch(
        self,
        url: ShortText,
        *,
        timeout_sec: BoundedHttpTimeoutSec = 15,
    ) -> FetchedDocument:
        _ = (url, timeout_sec)
        return self._doc


class _SpySearchProvider:
    """SearchProviderPort spy counting invocations and optionally sleeping with LCOM4 == 1."""

    def __init__(self, counters: dict[str, int], sleep_sec: float = 0.0) -> None:
        self._state: tuple[dict[str, int], float] = (counters, sleep_sec)

    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        _ = query
        counters, sleep_sec = self._state
        counters["search"] = counters.get("search", 0) + 1
        if sleep_sec > 0.0:
            await asyncio.sleep(sleep_sec)
        return ()

    async def fetch(
        self,
        url: ShortText,
        *,
        timeout_sec: BoundedHttpTimeoutSec = 15,
    ) -> FetchedDocument:
        _ = (self._state, timeout_sec)
        return FetchedDocument(
            url=url,
            title="Spy Doc",
            content_text="Spy body.",
            media_type="text/plain",
        )


class _InMemoryHybridIndex:
    """In-memory HybridIndexPort double with LCOM4 == 1."""

    def __init__(self) -> None:
        self._rows: list[IndexedPassage] = []

    def upsert_passages(self, passages: Sequence[IndexedPassage]) -> NonNegativeInt:
        self._rows.extend(passages)
        return len(passages)

    def search_hybrid(
        self,
        corpus_namespace: IdentifierStr,
        query_text: ShortText,
        *,
        query_embedding: EmbeddingVectorTuple = (),
        top_k: BoundedSearchTopK = 10,
        lexical_weight: FiniteFloat = 0.5,
    ) -> tuple[HybridSearchHit, ...]:
        _ = (query_text, query_embedding, lexical_weight)
        matched = [p for p in self._rows if p.corpus_namespace == corpus_namespace][:top_k]
        return tuple(
            HybridSearchHit(
                passage=p,
                lexical_score=1.0,
                vector_score=0.0,
                fused_score=1.0,
            )
            for p in matched
        )


def _build_anchor_synth_model(
    claim_id: str,
    doc_text: str,
    confidence: float = 0.92,
) -> FunctionModel:
    def _synth_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_str = " ".join(str(m) for m in messages)
        psg_id = next(
            part.removeprefix("passage_id=")
            for part in prompt_str.split()
            if part.startswith("passage_id=")
        )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "claims": [
                            {
                                "claim_id": claim_id,
                                "statement": doc_text,
                                "confidence": confidence,
                                "passage_id": psg_id,
                                "verbatim_anchors": [doc_text],
                            }
                        ]
                    },
                )
            ]
        )

    return FunctionModel(_synth_fn)


def _spec(
    cid: str,
    name: str,
    posture: MutationPosture,
) -> ConnectorCapabilitySpec:
    return ConnectorCapabilitySpec(
        connector_id=cid,
        name=name,
        description=f"Stub capability {name} on {cid}.",
        posture=posture,
        posture_rank=posture_to_rank(posture),
    )


def _build_full_connector_fleet(tmp_path: Path) -> tuple[ConnectorPort, ...]:
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "fleet_state.db"))
    vault = _HermeticVault(
        {
            "env://PC_TOKEN": "pc-tok",
            "env://CAP_TOKEN": "cap-tok",
        }
    )
    feeds_conn = FeedVerticalConnector(
        FeedConnectorConfig.from_unclamped(feed_urls=("https://feeds.example.com/rss.xml",)),
        state_store=state_store,
    )
    pc_conn = PocketCastsVerticalConnector(
        PocketCastsConnectorConfig.from_unclamped(
            credential_ref=parse_credential_vault_uri("env://PC_TOKEN"),
        ),
        state_store=state_store,
        secret_provider=vault,
    )
    cap_conn = CapacitiesConnector(
        CapacitiesConnectorConfig.from_unclamped(
            space_id="space-test-01",
            credential_ref=parse_credential_vault_uri("env://CAP_TOKEN"),
        ),
        state_store=state_store,
        secret_provider=vault,
    )
    firefox_stub = _StubConnector(
        "firefox",
        (
            _spec("firefox", "firefox_search_places", MutationPosture.READ_ONLY),
            _spec("firefox", "firefox_list_open_tabs", MutationPosture.READ_ONLY),
        ),
    )
    discord_stub = _StubConnector(
        "discord",
        (
            _spec("discord", "discord_read_channel_messages", MutationPosture.READ_ONLY),
            _spec("discord", "discord_search_channel_messages", MutationPosture.READ_ONLY),
            _spec("discord", "discord_stage_draft", MutationPosture.DRAFT_ONLY),
            _spec("discord", "discord_post_message", MutationPosture.GATED_WRITE),
        ),
    )
    proton_stub = _StubConnector(
        "proton_bridge",
        (
            _spec("proton_bridge", "proton_list_messages", MutationPosture.READ_ONLY),
            _spec("proton_bridge", "proton_search_messages", MutationPosture.READ_ONLY),
            _spec("proton_bridge", "proton_create_draft", MutationPosture.DRAFT_ONLY),
        ),
    )
    return (feeds_conn, pc_conn, cap_conn, firefox_stub, discord_stub, proton_stub)


def _assert_personal_and_media_pruning(connectors: Sequence[ConnectorPort]) -> None:
    pers_bound = bind_profile_capabilities(PERSONAL_SYNTHESIS_PROFILE, connectors)
    pers_cids = {b.spec.connector_id for b in pers_bound}
    pers_names = {b.spec.name for b in pers_bound}
    assert pers_cids == {"firefox", "discord", "proton_bridge", "capacities"}
    assert "feeds" not in pers_cids
    assert "pocketcasts" not in pers_cids
    assert "discord_post_message" not in pers_names
    assert "discord_stage_draft" not in pers_names
    assert "capacities_patch_object" not in pers_names

    media_bound = bind_profile_capabilities(MEDIA_FEEDS_PROFILE, connectors)
    media_cids = {b.spec.connector_id for b in media_bound}
    media_names = {b.spec.name for b in media_bound}
    assert media_cids == {"feeds", "pocketcasts", "capacities"}
    assert "firefox" not in media_cids
    assert "discord" not in media_cids
    assert "proton_bridge" not in media_cids
    assert "capacities_patch_object" not in media_names


def test_least_privilege_binding_and_three_builtin_profiles(tmp_path: Path) -> None:
    """Undeclared connectors and gated-write capabilities are unreachable per profile (INV-006)."""
    builtins = list_builtin_profiles()
    assert tuple(p.profile_id for p in builtins) == (
        "software_advisory",
        "personal_synthesis",
        "media_feeds",
        "scientific_literature",
    )
    assert get_builtin_profile("software_advisory") == SOFTWARE_ADVISORY_PROFILE
    assert get_builtin_profile("personal_synthesis") == PERSONAL_SYNTHESIS_PROFILE
    assert get_builtin_profile("media_feeds") == MEDIA_FEEDS_PROFILE
    assert get_builtin_profile("scientific_literature") == SCIENTIFIC_LITERATURE_PROFILE
    with pytest.raises(ValueError, match="Unknown Meridian DomainResearchProfile"):
        get_builtin_profile("nonexistent_profile")

    connectors = _build_full_connector_fleet(tmp_path)
    adv_bound = bind_profile_capabilities(SOFTWARE_ADVISORY_PROFILE, connectors)
    adv_cids = {b.spec.connector_id for b in adv_bound}
    adv_names = set(list_admitted_capability_names(SOFTWARE_ADVISORY_PROFILE, connectors))
    assert adv_cids == {"feeds", "firefox", "capacities"}
    assert "discord" not in adv_cids
    assert "proton_bridge" not in adv_cids
    assert "pocketcasts" not in adv_cids
    assert "capacities_patch_object" not in adv_names
    assert "capacities_publish_draft" in adv_names
    _ = build_profile_scoped_toolset(SOFTWARE_ADVISORY_PROFILE, connectors)

    _assert_personal_and_media_pruning(connectors)

    dup_a = _StubConnector(
        "feeds",
        (_spec("feeds", "feeds_fetch_items", MutationPosture.READ_ONLY),),
    )
    dup_b = _StubConnector(
        "firefox",
        (_spec("firefox", "feeds_fetch_items", MutationPosture.READ_ONLY),),
    )
    with pytest.raises(ValueError, match="Duplicate capability"):
        bind_profile_capabilities(SOFTWARE_ADVISORY_PROFILE, (dup_a, dup_b))


@given(
    ceiling=st.sampled_from(
        (MutationPosture.READ_ONLY, MutationPosture.DRAFT_ONLY, MutationPosture.GATED_WRITE)
    ),
    allowed_cids=st.lists(
        st.sampled_from(("c_alpha", "c_beta", "c_gamma")),
        min_size=1,
        max_size=3,
        unique=True,
    ),
    allowed_tools=st.lists(
        st.sampled_from(("tool_ro", "tool_draft", "tool_write", "tool_other")),
        min_size=1,
        max_size=4,
        unique=True,
    ),
)
def test_hypothesis_least_privilege_profile_capability_pruning(
    ceiling: MutationPosture,
    allowed_cids: list[str],
    allowed_tools: list[str],
) -> None:
    """Property: bind_profile_capabilities admits iff connector and Z3 rank predicate hold."""
    profile = DomainResearchProfile(
        profile_id="prop_profile",
        kind=DomainProfileKind.SOFTWARE_ADVISORY,
        title="Hypothesis Least Privilege Profile",
        description="Property test profile verifying connector and posture pruning.",
        session_ceiling=ceiling,
        allowed_connector_ids=tuple(allowed_cids),
        allowed_capability_names=tuple(allowed_tools),
        rubric_criteria=(
            DomainRubricCriterion(
                criterion_id="c1",
                description="At least one supported claim.",
            ),
        ),
    )
    connectors = (
        _StubConnector(
            "c_alpha",
            (
                _spec("c_alpha", "tool_ro", MutationPosture.READ_ONLY),
                _spec("c_alpha", "tool_draft", MutationPosture.DRAFT_ONLY),
            ),
        ),
        _StubConnector(
            "c_beta",
            (_spec("c_beta", "tool_write", MutationPosture.GATED_WRITE),),
        ),
        _StubConnector(
            "c_unlisted",
            (_spec("c_unlisted", "tool_other", MutationPosture.READ_ONLY),),
        ),
    )
    admitted = bind_profile_capabilities(profile, connectors)
    ceiling_rank = posture_to_rank(ceiling)
    expected_names: list[str] = []
    for conn in connectors:
        if conn.connector_id not in allowed_cids:
            continue
        for sp in conn.capability_specs():
            if admits_profile_capability_rank(
                ceiling_rank,
                sp.posture_rank,
                sp.name in allowed_tools,
            ):
                expected_names.append(sp.name)
    assert [b.spec.name for b in admitted] == expected_names


async def test_execute_all_three_profiles_dry_run_and_applied_capacities(tmp_path: Path) -> None:
    """execute_domain_profile runs augur research, rubric audit, projection, and draft stage."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "cas_lake"))
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "run_state.db"))
    doc_text = (
        "Critical CVE-2026-4242 memory corruption in libexample < 2.4.1 requires immediate "
        "upgrade to 2.4.1 across production services."
    )
    synth_model = _build_anchor_synth_model("clm-adv-1", doc_text, confidence=0.92)
    falsifier_ok = TestModel(
        custom_output_args={
            "outcome": "supported",
            "rationale": "Exact byte-span match verified in archived advisory.",
            "contradicting_spans": [],
        }
    )
    search = _HermeticSearchProvider(
        "https://advisories.example.com/CVE-2026-4242",
        "CVE-2026-4242 Advisory",
        doc_text,
    )

    for profile in list_builtin_profiles():
        deps = ProfileExecutionDeps(
            search_provider=search,
            artifact_lake=lake,
            hybrid_index=_InMemoryHybridIndex(),
            synthesizer_runtime_model=synth_model,
            falsifier_runtime_model=falsifier_ok,
        )
        res = await execute_domain_profile(
            profile,
            ProfileExecutionRequest(
                query="Analyze CVE-2026-4242 impact",
                dossier_id=f"dos_{profile.profile_id}",
                publish_to_capacities=True,
                apply_capacities_write=False,
            ),
            deps=deps,
        )
        assert res.rubric_audit.passed is True
        assert res.capacities_dry_run is True
        assert res.capacities_receipt is None
        assert len(res.domain_records) == 1
        assert len(res.core_envelopes) == 1
        _assert_typed_record_matches_kind(profile.kind, res.domain_records[0])

    await _assert_applied_capacities_and_rubric_rejection(
        lake,
        state_store,
        search,
        synth_model,
        falsifier_ok,
    )


def _assert_typed_record_matches_kind(kind: DomainProfileKind, record: object) -> None:
    if kind == DomainProfileKind.SOFTWARE_ADVISORY:
        assert isinstance(record, SoftwareAdvisoryFinding)
        assert record.advisory_id == "CVE-2026-4242"
        assert record.severity == AdvisorySeverity.CRITICAL
        return
    if kind == DomainProfileKind.PERSONAL_SYNTHESIS:
        assert isinstance(record, CrossContextKnowledgeNote)
        return
    if kind == DomainProfileKind.SCIENTIFIC_LITERATURE:
        assert isinstance(record, ScientificLiteratureFinding)
        return
    assert isinstance(record, MediaEpisodeSynthesisNote)


async def _assert_applied_capacities_and_rubric_rejection(
    lake: LocalCasArtifactLake,
    state_store: LocalSqliteStateStore,
    search: _HermeticSearchProvider,
    synth_model: FunctionModel,
    falsifier_ok: TestModel,
) -> None:
    def _cap_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        return httpx.Response(200, json={"id": "cap-obj-900"})

    vault = _HermeticVault({"env://CAP_BEARER": "cap-secret"})
    cap_cfg = CapacitiesConnectorConfig.from_unclamped(
        space_id="space-meridian-01",
        credential_ref=parse_credential_vault_uri("env://CAP_BEARER"),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_cap_handler)) as cap_http:
        applied_res = await execute_domain_profile(
            SOFTWARE_ADVISORY_PROFILE,
            ProfileExecutionRequest(
                query="Publish advisory draft",
                dossier_id="dos_applied_cap",
                publish_to_capacities=True,
                apply_capacities_write=True,
            ),
            deps=ProfileExecutionDeps(
                search_provider=search,
                artifact_lake=lake,
                hybrid_index=_InMemoryHybridIndex(),
                capacities_config=cap_cfg,
                state_store=state_store,
                secret_provider=vault,
                capacities_http_client=cap_http,
                synthesizer_runtime_model=synth_model,
                falsifier_runtime_model=falsifier_ok,
            ),
        )
        assert applied_res.capacities_dry_run is False
        assert applied_res.capacities_receipt is not None
        assert applied_res.capacities_receipt.remote_object_id == "cap-obj-900"
        assert evaluate_profile_rubric(SOFTWARE_ADVISORY_PROFILE, applied_res.dossier).passed
        projected = project_dossier_to_domain_records(
            SOFTWARE_ADVISORY_PROFILE,
            applied_res.dossier,
        )
        assert len(projected) == 1

    falsifier_refuted = TestModel(
        custom_output_args={
            "outcome": "refuted",
            "rationale": "Contradicted by source.",
            "contradicting_spans": [],
        }
    )
    with pytest.raises(ValueError, match="failed domain rubric"):
        await execute_domain_profile(
            SOFTWARE_ADVISORY_PROFILE,
            ProfileExecutionRequest(query="Refuted run", dossier_id="dos_refuted"),
            deps=ProfileExecutionDeps(
                search_provider=search,
                artifact_lake=lake,
                hybrid_index=_InMemoryHybridIndex(),
                synthesizer_runtime_model=synth_model,
                falsifier_runtime_model=falsifier_refuted,
            ),
        )


def _build_single_claim_dossier(statement: str) -> EpistemicDossier:
    blob = statement.encode("utf-8")
    sha = compute_sha256_hex(blob)
    receipt = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{sha}",
        sha256_hex=sha,
        size_bytes=len(blob),
        media_type="text/plain",
    )
    span = ProvenanceSpan(
        artifact_uri=receipt.artifact_uri,
        artifact_sha256=sha,
        start_byte=0,
        end_byte=len(blob),
    )
    return EpistemicDossier(
        dossier_id="dos_inv011",
        query="Severity and verdict probe",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=(
            SynthesizedClaim(
                claim_id="clm-1",
                statement=statement,
                confidence=0.9,
                provenance_spans=(span,),
            ),
        ),
        verdicts=(
            FalsificationVerdict(
                claim_id="clm-1",
                reviewer_model="anthropic:claude-sonnet-4-6",
                outcome=ClaimDisposition.SUPPORTED,
                rationale="Verified.",
            ),
        ),
    )


def _assert_inv011_ownership_severity_and_verdict_guards() -> None:
    dup_cid_1 = _StubConnector(
        "feeds",
        (_spec("feeds", "feeds_fetch_items", MutationPosture.READ_ONLY),),
    )
    dup_cid_2 = _StubConnector(
        "feeds",
        (_spec("feeds", "feeds_search_items", MutationPosture.READ_ONLY),),
    )
    with pytest.raises(ValueError, match="Duplicate connector_id"):
        bind_profile_capabilities(SOFTWARE_ADVISORY_PROFILE, (dup_cid_1, dup_cid_2))

    spoofing = _StubConnector(
        "feeds",
        (_spec("capacities", "capacities_publish_draft", MutationPosture.DRAFT_ONLY),),
    )
    with pytest.raises(ValueError, match="mismatched connector_id"):
        bind_profile_capabilities(SOFTWARE_ADVISORY_PROFILE, (spoofing,))

    for text, expected_sev in (
        ("non-critical, low severity", AdvisorySeverity.LOW),
        ("highlight allows routine update", AdvisorySeverity.INFO),
        ("not high impact; medium exposure", AdvisorySeverity.MEDIUM),
        ("without critical or no low findings", AdvisorySeverity.INFO),
    ):
        dossier = _build_single_claim_dossier(text)
        records = project_dossier_to_domain_records(SOFTWARE_ADVISORY_PROFILE, dossier)
        assert isinstance(records[0], SoftwareAdvisoryFinding)
        assert records[0].severity == expected_sev

    valid_dossier = _build_single_claim_dossier("High severity memory safety advisory.")
    missing_verdict_dossier = valid_dossier.model_copy(update={"verdicts": ()})
    with pytest.raises(ValueError):
        evaluate_profile_rubric(SOFTWARE_ADVISORY_PROFILE, missing_verdict_dossier)
    unwrapped_rubric = inspect.unwrap(evaluate_profile_rubric)
    with pytest.raises(ValueError, match="missing FalsificationVerdict"):
        unwrapped_rubric(SOFTWARE_ADVISORY_PROFILE, missing_verdict_dossier)


async def test_inv011_connector_ownership_severity_verdict_and_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binder blocks spoofing/dups; runner enforces word severity, verdicts, preflight, timeout."""
    _assert_inv011_ownership_severity_and_verdict_guards()

    counters: dict[str, int] = {}
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "inv011_lake"))
    spy_deps = ProfileExecutionDeps(
        search_provider=_SpySearchProvider(counters),
        artifact_lake=lake,
        hybrid_index=_InMemoryHybridIndex(),
    )
    readonly_profile = SOFTWARE_ADVISORY_PROFILE.model_copy(
        update={"session_ceiling": MutationPosture.READ_ONLY}
    )
    for prof, req in (
        (
            SOFTWARE_ADVISORY_PROFILE,
            ProfileExecutionRequest(
                query="Missing capacities_config",
                publish_to_capacities=True,
                apply_capacities_write=True,
            ),
        ),
        (
            readonly_profile,
            ProfileExecutionRequest(
                query="Read-only posture forbids capacities publish",
                publish_to_capacities=True,
                apply_capacities_write=False,
            ),
        ),
        (
            SOFTWARE_ADVISORY_PROFILE,
            ProfileExecutionRequest(
                query="Apply without publish flag",
                publish_to_capacities=False,
                apply_capacities_write=True,
            ),
        ),
    ):
        with pytest.raises(ValueError):
            await execute_domain_profile(prof, req, deps=spy_deps)
        assert counters.get("search", 0) == 0

    observed_deadlines: list[float | None] = []
    real_timeout = asyncio.timeout

    def _fast_timeout(delay: float | None) -> asyncio.Timeout:
        observed_deadlines.append(delay)
        return real_timeout(0.01)

    short_profile = SOFTWARE_ADVISORY_PROFILE.model_copy(update={"timeout_sec": 2})
    slow_deps = ProfileExecutionDeps(
        search_provider=_SpySearchProvider(counters, sleep_sec=0.2),
        artifact_lake=lake,
        hybrid_index=_InMemoryHybridIndex(),
    )
    monkeypatch.setattr(asyncio, "timeout", _fast_timeout)
    with pytest.raises(TimeoutError):
        await execute_domain_profile(
            short_profile,
            ProfileExecutionRequest(query="Slow run"),
            deps=slow_deps,
        )
    assert observed_deadlines[0] == 242.0


def test_inv014_clause_window_negated_severity_stripping() -> None:
    """_infer_advisory_severity strips clause-local negations up to 3 words without crossing."""
    for statement, expected_sev in (
        ("This advisory is not a critical vulnerability in default builds.", AdvisorySeverity.INFO),
        ("Exposure is not considered high under isolated containers.", AdvisorySeverity.INFO),
        ("Impact isn't critical when mutual TLS is active.", AdvisorySeverity.INFO),
        ("Findings aren't rated as medium in read-only posture.", AdvisorySeverity.INFO),
        ("Regression wasn't considered a very high operational risk.", AdvisorySeverity.INFO),
        ("Payloads weren't deemed to be medium severity.", AdvisorySeverity.INFO),
        ("Behavior is never critical in offline mode.", AdvisorySeverity.INFO),
        ("Issue is neither critical nor a high risk finding.", AdvisorySeverity.INFO),
        ("Subsystem runs without any known high exposure.", AdvisorySeverity.INFO),
        ("Audit reported no newly introduced low findings.", AdvisorySeverity.INFO),
        ("Flag marks non-default runtime critical path disabled.", AdvisorySeverity.INFO),
        ("Not a critical bug, medium severity mitigation applies.", AdvisorySeverity.MEDIUM),
        ("Not an issue; critical memory corruption confirmed.", AdvisorySeverity.CRITICAL),
        ("This finding is not critical but high severity in production.", AdvisorySeverity.HIGH),
        ("Not high impact and critical data-plane exposure remains.", AdvisorySeverity.CRITICAL),
    ):
        dossier = _build_single_claim_dossier(statement)
        records = project_dossier_to_domain_records(SOFTWARE_ADVISORY_PROFILE, dossier)
        assert isinstance(records[0], SoftwareAdvisoryFinding)
        assert records[0].severity == expected_sev


async def test_inv016_builtin_profiles_daily_note_default_and_capacities_v2_modes(
    tmp_path: Path,
) -> None:
    """Profiles default to DAILY_NOTE_APPEND and propagate Capacities v2 mode and structure_id."""
    for profile in (SOFTWARE_ADVISORY_PROFILE, PERSONAL_SYNTHESIS_PROFILE, MEDIA_FEEDS_PROFILE):
        assert profile.default_capacities_mode == CapacitiesDraftMode.DAILY_NOTE_APPEND
        assert "capacities_list_spaces" in profile.allowed_capability_names
    for builtin in list_builtin_profiles():
        for criterion in builtin.rubric_criteria:
            assert criterion.min_independent_root_witnesses == 1
            assert criterion.require_preserved_scope_modifiers is True
        assert "capacities_list_structures" in profile.allowed_capability_names

    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "inv016_lake"))
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "inv016_state.db"))
    doc_text = "Critical CVE-2026-7711 advisory in transport framing layer < 3.1.0."
    synth_model = _build_anchor_synth_model("clm-v2-1", doc_text, confidence=0.94)
    falsifier_ok = TestModel(
        custom_output_args={
            "outcome": "supported",
            "rationale": "Confirmed in archived advisory.",
            "contradicting_spans": [],
        }
    )
    search = _HermeticSearchProvider(
        "https://advisories.example.com/CVE-2026-7711",
        "CVE-2026-7711",
        doc_text,
    )
    captured_requests: list[tuple[str, str, bytes]] = []

    def _cap_v2_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            (
                request.url.path,
                request.headers.get("X-Capacities-Api-Version", ""),
                request.content,
            )
        )
        return httpx.Response(200, json={"id": "cap-v2-obj-01"})

    vault = _HermeticVault({"env://CAP_V2_TOK": "cap-v2-secret"})
    cap_cfg = CapacitiesConnectorConfig.from_unclamped(
        space_id="space-v2-01",
        credential_ref=parse_credential_vault_uri("env://CAP_V2_TOK"),
        api_version="2026-03-01",
        default_structure_id="struct-default-01",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_cap_v2_handler)) as cap_http:
        deps = ProfileExecutionDeps(
            search_provider=search,
            artifact_lake=lake,
            hybrid_index=_InMemoryHybridIndex(),
            capacities_config=cap_cfg,
            state_store=state_store,
            secret_provider=vault,
            capacities_http_client=cap_http,
            synthesizer_runtime_model=synth_model,
            falsifier_runtime_model=falsifier_ok,
        )
        daily_res = await execute_domain_profile(
            SOFTWARE_ADVISORY_PROFILE,
            ProfileExecutionRequest(
                query="Publish quota-safe daily note",
                dossier_id="dos_v2_daily",
                publish_to_capacities=True,
                apply_capacities_write=True,
            ),
            deps=deps,
        )
        assert daily_res.capacities_dry_run is False
        assert daily_res.capacities_receipt is not None
        assert captured_requests[-1][0] == "/blocks/daily-note/append"
        assert captured_requests[-1][1] == "2026-03-01"

        obj_res = await execute_domain_profile(
            MEDIA_FEEDS_PROFILE,
            ProfileExecutionRequest(
                query="Publish structured markdown object",
                dossier_id="dos_v2_obj",
                publish_to_capacities=True,
                apply_capacities_write=True,
                capacities_mode=CapacitiesDraftMode.MARKDOWN_OBJECT,
                capacities_structure_id="struct-override-02",
            ),
            deps=deps,
        )
        assert obj_res.capacities_dry_run is False
        assert obj_res.capacities_receipt is not None
        assert captured_requests[-1][0] == "/object/markdown"
        assert b"struct-override-02" in captured_requests[-1][2]


async def test_inv018_runner_forwards_agent_timeout_and_aligns_outer_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """execute_domain_profile forwards agent_timeout_sec and aligns outer asyncio.timeout."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "inv018_lake"))
    doc_text = "Critical CVE-2026-3131 advisory verified under extended agent timeout."
    synth_model = _build_anchor_synth_model("clm-018-1", doc_text, confidence=0.95)
    falsifier_ok = TestModel(
        custom_output_args={
            "outcome": "supported",
            "rationale": "Confirmed in archived advisory.",
            "contradicting_spans": [],
        }
    )
    captured_configs: list[ResearchRunConfig] = []

    async def _spy_run_research(
        cfg: ResearchRunConfig,
        *,
        search_provider: _HermeticSearchProvider,
        artifact_lake: LocalCasArtifactLake,
        hybrid_index: _InMemoryHybridIndex,
        **model_opts: FunctionModel | TestModel | UpstreamCitationVerifierPort | None,
    ) -> EpistemicDossier:
        captured_configs.append(cfg)
        synth_m = model_opts.get("synthesizer_runtime_model")
        fals_m = model_opts.get("falsifier_runtime_model")
        cit_v = model_opts.get("citation_verifier")
        assert not isinstance(synth_m, UpstreamCitationVerifierPort)
        assert isinstance(fals_m, (TestModel, type(None)))
        if isinstance(cit_v, UpstreamCitationVerifierPort):
            return await run_epistemic_research(
                cfg,
                search_provider=search_provider,
                artifact_lake=artifact_lake,
                hybrid_index=hybrid_index,
                synthesizer_runtime_model=synth_m,
                falsifier_runtime_model=fals_m,
                citation_verifier=cit_v,
            )
        return await run_epistemic_research(
            cfg,
            search_provider=search_provider,
            artifact_lake=artifact_lake,
            hybrid_index=hybrid_index,
            synthesizer_runtime_model=synth_m,
            falsifier_runtime_model=fals_m,
        )

    observed_outer_deadlines: list[float | None] = []
    real_timeout = asyncio.timeout

    def _record_timeout(delay: float | None) -> asyncio.Timeout:
        observed_outer_deadlines.append(delay)
        return real_timeout(delay)

    monkeypatch.setattr(runner_mod, "run_epistemic_research", _spy_run_research)
    monkeypatch.setattr(asyncio, "timeout", _record_timeout)
    effective_profile = resolve_effective_profile(
        SOFTWARE_ADVISORY_PROFILE,
        synthesizer_model="antigravity:claude-sonnet-5-5-low",
        falsifier_model="google:gemini-3.8-flash",
        agent_timeout_sec=210,
    )
    res = await execute_domain_profile(
        effective_profile,
        ProfileExecutionRequest(query="Evaluate CVE-2026-3131", dossier_id="dos_inv018"),
        deps=ProfileExecutionDeps(
            search_provider=_HermeticSearchProvider(
                "https://advisories.example.com/CVE-2026-3131",
                "CVE-2026-3131",
                doc_text,
            ),
            artifact_lake=lake,
            hybrid_index=_InMemoryHybridIndex(),
            synthesizer_runtime_model=synth_model,
            falsifier_runtime_model=falsifier_ok,
        ),
    )
    assert len(captured_configs) == 1
    assert captured_configs[0].agent_timeout_sec == 210
    assert captured_configs[0].timeout_sec == 30
    assert res.dossier.synthesizer_model == "antigravity:claude-sonnet-5-5-low"
    assert res.dossier.falsifier_model == "google:gemini-3.8-flash"
    assert observed_outer_deadlines[0] == 450.0


@given(
    http_timeout=st.integers(min_value=1, max_value=30),
    agent_timeout=st.integers(
        min_value=MIN_AGENT_TURN_TIMEOUT_SEC,
        max_value=MAX_AGENT_TURN_TIMEOUT_SEC,
    ),
)
def test_hypothesis_inv018_profile_wall_deadline_alignment(
    http_timeout: int,
    agent_timeout: int,
) -> None:
    """Property: outer profile wall timeout matches bounded 600.0s formula and >= agent_timeout."""
    customized = SOFTWARE_ADVISORY_PROFILE.model_copy(update={"timeout_sec": http_timeout})
    effective = resolve_effective_profile(customized, agent_timeout_sec=agent_timeout)
    expected = min(
        600.0,
        max(float(http_timeout) * 3.0, (float(agent_timeout) * 2.0) + float(http_timeout)),
    )
    actual = compute_profile_wall_timeout_sec(effective)
    assert actual == expected
    assert float(agent_timeout) <= actual <= 600.0


def _build_dispositions_dossier(
    dispositions: Sequence[ClaimDisposition],
) -> EpistemicDossier:
    blob = b"Archived advisory evidence covering multiple synthesized claims."
    sha = compute_sha256_hex(blob)
    receipt = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{sha}",
        sha256_hex=sha,
        size_bytes=len(blob),
        media_type="text/plain",
    )
    span = ProvenanceSpan(
        artifact_uri=receipt.artifact_uri,
        artifact_sha256=sha,
        start_byte=0,
        end_byte=len(blob),
    )
    claims = tuple(
        SynthesizedClaim(
            claim_id=f"clm-p-{idx}",
            statement=f"Advisory claim {idx} verified against blob.",
            confidence=0.9,
            provenance_spans=(span,),
        )
        for idx in range(len(dispositions))
    )
    verdicts = tuple(
        FalsificationVerdict(
            claim_id=f"clm-p-{idx}",
            reviewer_model="anthropic:claude-sonnet-4-6",
            outcome=disp,
            rationale=f"Verdict {disp.value}.",
        )
        for idx, disp in enumerate(dispositions)
    )
    return EpistemicDossier(
        dossier_id="dos_prop_proj_001",
        query="Hypothesis projection closure",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=claims,
        verdicts=verdicts,
    )


@given(
    dispositions=st.lists(
        st.sampled_from(
            (
                ClaimDisposition.SUPPORTED,
                ClaimDisposition.CONTESTED,
                ClaimDisposition.REFUTED,
            )
        ),
        min_size=1,
        max_size=8,
    )
)
def test_hypothesis_inv_proj_001_zero_contested_or_refuted_leakage(
    dispositions: list[ClaimDisposition],
) -> None:
    """Property: project_dossier_to_domain_records projects strictly SUPPORTED claims."""
    dossier = _build_dispositions_dossier(dispositions)
    expected_ids = [
        f"clm-p-{idx}"
        for idx, disp in enumerate(dispositions)
        if disp == ClaimDisposition.SUPPORTED
    ]
    for profile in list_builtin_profiles():
        audit = evaluate_profile_rubric(profile, dossier)
        projected = project_dossier_to_domain_records(profile, dossier)
        assert audit.supported_claim_count == len(expected_ids)
        assert len(projected) == audit.supported_claim_count
        assert [rec.claim_id for rec in projected] == expected_ids


def _assert_secondary_quote_projection_alignment() -> None:
    sec_blob = b'Review article states: according to Smith (2024), "exact primary finding" holds.'
    pri_blob = b'Primary paper text: "exact primary finding" confirmed experimentally.'
    sec_sha = compute_sha256_hex(sec_blob)
    pri_sha = compute_sha256_hex(pri_blob)
    sec_rec = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{sec_sha}",
        sha256_hex=sec_sha,
        size_bytes=len(sec_blob),
        media_type="text/plain",
    )
    pri_rec = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{pri_sha}",
        sha256_hex=pri_sha,
        size_bytes=len(pri_blob),
        media_type="text/plain",
    )
    sec_span = ProvenanceSpan(
        artifact_uri=sec_rec.artifact_uri,
        artifact_sha256=sec_sha,
        start_byte=0,
        end_byte=len(sec_blob),
    )
    pri_span = ProvenanceSpan(
        artifact_uri=pri_rec.artifact_uri,
        artifact_sha256=pri_sha,
        start_byte=0,
        end_byte=len(pri_blob),
    )
    unverified_ref = ExternalCitationRef(
        ref_id="ref-unverified",
        raw_citation_text="Smith (2024)",
        status=UpstreamCitationStatus.UNVERIFIED_HEARSAY,
    )
    verified_ref = ExternalCitationRef(
        ref_id="ref-verified",
        raw_citation_text="Smith (2024)",
        status=UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
        resolved_artifact_uri=pri_rec.artifact_uri,
        resolved_artifact_sha256=pri_sha,
    )
    dossier = EpistemicDossier(
        dossier_id="dos_sec_quote",
        query="Secondary quote span admission alignment",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(sec_rec, pri_rec),
        claims=(
            SynthesizedClaim(
                claim_id="clm-hearsay",
                statement='According to Smith (2024), "exact primary finding" holds.',
                confidence=0.91,
                provenance_spans=(sec_span,),
                attribution_kind=AttributionKind.SECONDARY_HEARSAY,
                cited_external_refs=(unverified_ref,),
            ),
            SynthesizedClaim(
                claim_id="clm-verified-quote",
                statement='According to Smith (2024), "exact primary finding" holds.',
                confidence=0.93,
                provenance_spans=(sec_span, pri_span),
                attribution_kind=AttributionKind.SECONDARY_HEARSAY,
                cited_external_refs=(verified_ref,),
            ),
        ),
        verdicts=(
            FalsificationVerdict(
                claim_id="clm-hearsay",
                reviewer_model="anthropic:claude-sonnet-4-6",
                outcome=ClaimDisposition.SUPPORTED,
                rationale="Reviewer supported before hearsay admission check.",
            ),
            FalsificationVerdict(
                claim_id="clm-verified-quote",
                reviewer_model="anthropic:claude-sonnet-4-6",
                outcome=ClaimDisposition.SUPPORTED,
                rationale="Backed by archived abstract span.",
            ),
        ),
    )
    audit = evaluate_profile_rubric(SOFTWARE_ADVISORY_PROFILE, dossier)
    records = project_dossier_to_domain_records(SOFTWARE_ADVISORY_PROFILE, dossier)
    assert audit.supported_claim_count == 1
    assert [r.claim_id for r in records] == ["clm-verified-quote"]


class _PureCitationVerifier:
    """Pure UpstreamCitationVerifierPort (non-ConnectorPort) double with LCOM4 == 1."""

    def __init__(self) -> None:
        self._calls: int = 0

    async def verify_citations(
        self,
        citations: tuple[ExternalCitationRef, ...],
        artifact_lake: ArtifactLakePort,
        hybrid_index: HybridIndexPort,
        *,
        max_hop_depth: BoundedCitationHopDepth = 1,
    ) -> CitationVerificationOutput:
        _ = (hybrid_index, max_hop_depth)
        self._calls += 1
        primary_bytes = b'Official abstract confirms "exact primary finding" in 2024.'
        rec = artifact_lake.put_blob(primary_bytes, media_type="text/plain")
        resolved = tuple(
            ref.model_copy(
                update={
                    "status": UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
                    "resolved_artifact_uri": rec.artifact_uri,
                    "resolved_artifact_sha256": rec.sha256_hex,
                }
            )
            for ref in citations
        )
        return resolved, (rec,), ()


class _ConnectorCitationVerifier(_StubConnector):
    """Dual ConnectorPort + UpstreamCitationVerifierPort spy with LCOM4 == 1."""

    async def verify_citations(
        self,
        citations: tuple[ExternalCitationRef, ...],
        artifact_lake: ArtifactLakePort,
        hybrid_index: HybridIndexPort,
        *,
        max_hop_depth: BoundedCitationHopDepth = 1,
    ) -> CitationVerificationOutput:
        _ = (self._state, hybrid_index, max_hop_depth)
        primary_bytes = b'Official abstract confirms "exact primary finding" in 2024.'
        rec = artifact_lake.put_blob(primary_bytes, media_type="text/plain")
        resolved = tuple(
            ref.model_copy(
                update={
                    "status": UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
                    "resolved_artifact_uri": rec.artifact_uri,
                    "resolved_artifact_sha256": rec.sha256_hex,
                }
            )
            for ref in citations
        )
        return resolved, (rec,), ()


def _build_hearsay_quote_synth_model(doc_body: str) -> FunctionModel:
    def _synth_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_str = " ".join(str(m) for m in messages)
        token = next(
            part.removeprefix("passage_id=")
            for part in prompt_str.split()
            if part.startswith("passage_id=")
        )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "claims": [
                            {
                                "claim_id": "clm-ext-1",
                                "statement": doc_body,
                                "confidence": 0.9,
                                "passage_id": token,
                                "verbatim_anchors": [doc_body],
                                "attribution_kind": "secondary_hearsay",
                                "cited_external_refs": [
                                    {
                                        "ref_id": "ref-smith-24",
                                        "raw_citation_text": "Smith (2024)",
                                    }
                                ],
                            }
                        ]
                    },
                )
            ]
        )

    return FunctionModel(_synth_fn)


async def test_inv_proj_001_003_supported_only_projection_and_verifier_forwarding(
    tmp_path: Path,
) -> None:
    """Runner filters non-admitted claims, allows 0-record diagnostic runs, and wires verifier."""
    _assert_secondary_quote_projection_alignment()
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "proj_lake"))
    doc_body = 'Advisory review: according to Smith (2024), "exact primary finding" applies.'
    synth_fn = _build_hearsay_quote_synth_model(doc_body)
    falsifier_ok = TestModel(
        custom_output_args={
            "outcome": "supported",
            "rationale": "Verified.",
            "contradicting_spans": [],
        }
    )
    verifier = _ConnectorCitationVerifier(
        "feeds",
        (_spec("feeds", "feeds_fetch_items", MutationPosture.READ_ONLY),),
    )
    search = _HermeticSearchProvider("https://feeds.example.com/review", "Review", doc_body)

    admitted_res = await execute_domain_profile(
        SOFTWARE_ADVISORY_PROFILE,
        ProfileExecutionRequest(query="Verify quote", dossier_id="dos_admitted_ver"),
        deps=ProfileExecutionDeps(
            search_provider=search,
            artifact_lake=lake,
            hybrid_index=_InMemoryHybridIndex(),
            synthesizer_runtime_model=synth_fn,
            falsifier_runtime_model=falsifier_ok,
            citation_verifier=verifier,
        ),
    )
    assert admitted_res.rubric_audit.passed is True
    assert len(admitted_res.domain_records) == 1

    pure_res = await execute_domain_profile(
        PERSONAL_SYNTHESIS_PROFILE,
        ProfileExecutionRequest(query="Pure protocol verifier", dossier_id="dos_pure_ver"),
        deps=ProfileExecutionDeps(
            search_provider=search,
            artifact_lake=lake,
            hybrid_index=_InMemoryHybridIndex(),
            synthesizer_runtime_model=synth_fn,
            falsifier_runtime_model=falsifier_ok,
            citation_verifier=_PureCitationVerifier(),
        ),
    )
    assert pure_res.rubric_audit.passed is True
    assert len(pure_res.domain_records) == 1

    fleet_res = await execute_domain_profile(
        SOFTWARE_ADVISORY_PROFILE,
        ProfileExecutionRequest(query="Connector-discovered verifier", dossier_id="dos_fleet_ver"),
        deps=ProfileExecutionDeps(
            search_provider=search,
            artifact_lake=lake,
            hybrid_index=_InMemoryHybridIndex(),
            connectors=(verifier,),
            synthesizer_runtime_model=synth_fn,
            falsifier_runtime_model=falsifier_ok,
        ),
    )
    assert fleet_res.rubric_audit.passed is True
    assert len(fleet_res.domain_records) == 1

    pruned_res = await execute_domain_profile(
        PERSONAL_SYNTHESIS_PROFILE,
        ProfileExecutionRequest(
            query="Private run must prune unallowed verifier",
            dossier_id="dos_pruned_ver",
            require_rubric_pass=False,
        ),
        deps=ProfileExecutionDeps(
            search_provider=search,
            artifact_lake=lake,
            hybrid_index=_InMemoryHybridIndex(),
            synthesizer_runtime_model=synth_fn,
            falsifier_runtime_model=falsifier_ok,
            citation_verifier=verifier,
        ),
    )
    assert pruned_res.rubric_audit.passed is False
    assert pruned_res.rubric_audit.supported_claim_count == 0
    assert pruned_res.domain_records == ()
    assert pruned_res.core_envelopes == ()
    assert pruned_res.dossier.verdicts[0].outcome == ClaimDisposition.CONTESTED


def _assert_scientific_rubric_rejects_unverified_secondary() -> None:
    blob = b"Literature review summarizing an unverified external claim."
    sha = compute_sha256_hex(blob)
    rec = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{sha}",
        sha256_hex=sha,
        size_bytes=len(blob),
        media_type="text/plain",
    )
    span = ProvenanceSpan(
        artifact_uri=rec.artifact_uri,
        artifact_sha256=sha,
        start_byte=0,
        end_byte=len(blob),
    )
    for bad_status in (
        UpstreamCitationStatus.UNVERIFIED_HEARSAY,
        UpstreamCitationStatus.VERIFIED_METADATA_ONLY,
        UpstreamCitationStatus.PHANTOM_OR_MISQUOTED,
    ):
        dossier = EpistemicDossier(
            dossier_id="dos_sci_rubric",
            query="Evaluate secondary citation status",
            synthesizer_model="google:gemini-3.8-flash",
            falsifier_model="anthropic:claude-sonnet-4-6",
            archived_artifacts=(rec,),
            claims=(
                SynthesizedClaim(
                    claim_id="clm-sec-1",
                    statement="High-level paraphrase of external study without direct quotes.",
                    confidence=0.9,
                    provenance_spans=(span,),
                    attribution_kind=AttributionKind.SECONDARY_HEARSAY,
                    cited_external_refs=(
                        ExternalCitationRef(
                            ref_id="ref-1",
                            raw_citation_text="Doe et al. (2025)",
                            status=bad_status,
                        ),
                    ),
                ),
            ),
            verdicts=(
                FalsificationVerdict(
                    claim_id="clm-sec-1",
                    reviewer_model="anthropic:claude-sonnet-4-6",
                    outcome=ClaimDisposition.SUPPORTED,
                    rationale="Reviewer supported high-level paraphrase.",
                ),
            ),
        )
        audit = evaluate_profile_rubric(SCIENTIFIC_LITERATURE_PROFILE, dossier)
        assert audit.passed is False
        assert audit.unverified_secondary_citation_count == 1


async def test_inv_bib_003_scientific_literature_profile_and_zero_egress_personal_privacy(
    tmp_path: Path,
) -> None:
    """scientific_literature auto-injects bibliographic verifier; personal_synthesis emits 0 I/O."""
    assert "bibliographic" in SCIENTIFIC_LITERATURE_PROFILE.allowed_connector_ids
    assert "bibliographic" in SOFTWARE_ADVISORY_PROFILE.allowed_connector_ids
    assert "bibliographic" in MEDIA_FEEDS_PROFILE.allowed_connector_ids
    assert "bibliographic" not in PERSONAL_SYNTHESIS_PROFILE.allowed_connector_ids
    assert "bibliographic_lookup_work" not in PERSONAL_SYNTHESIS_PROFILE.allowed_capability_names
    _assert_scientific_rubric_rejects_unverified_secondary()

    egress_calls: list[str] = []

    def _bib_handler(req: httpx.Request) -> httpx.Response:
        egress_calls.append(str(req.url))
        if req.url.host == "api.crossref.org":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1038/s41586-026-00077-1",
                        "title": ["Verified Fault-Tolerant Logical Qubits"],
                        "author": [{"family": "Bluvstein", "given": "Dolev"}],
                        "issued": {"date-parts": [[2026]]},
                        "abstract": (
                            "<jats:p>Official abstract: "
                            '"logical error rates drop below physical threshold".</jats:p>'
                        ),
                    }
                },
            )
        return httpx.Response(404)

    doc_body = (
        "Review article citing Bluvstein (2026) doi:10.1038/s41586-026-00077-1 reporting "
        '"logical error rates drop below physical threshold".'
    )

    def _sci_synth(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_str = " ".join(str(m) for m in messages)
        token = next(
            part.removeprefix("passage_id=")
            for part in prompt_str.split()
            if part.startswith("passage_id=")
        )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "claims": [
                            {
                                "claim_id": "clm-sci-1",
                                "statement": doc_body,
                                "confidence": 0.94,
                                "passage_id": token,
                                "verbatim_anchors": [doc_body],
                                "attribution_kind": "secondary_hearsay",
                                "cited_external_refs": [
                                    {
                                        "ref_id": "ref-bluvstein-26",
                                        "raw_citation_text": (
                                            "Bluvstein (2026) Verified Fault-Tolerant Logical "
                                            "Qubits"
                                        ),
                                        "doi": "10.1038/s41586-026-00077-1",
                                        "attributed_authors": ["Bluvstein"],
                                        "published_year": 2026,
                                    }
                                ],
                            }
                        ]
                    },
                )
            ]
        )

    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "sci_lake"))
    search = _HermeticSearchProvider("https://reviews.example.org/qec", "QEC Review", doc_body)
    falsifier_ok = TestModel(
        custom_output_args={
            "outcome": "supported",
            "rationale": "Confirmed in official abstract.",
            "contradicting_spans": [],
        }
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_bib_handler)) as bib_http:
        sci_res = await execute_domain_profile(
            SCIENTIFIC_LITERATURE_PROFILE,
            ProfileExecutionRequest(query="Logical qubit threshold", dossier_id="dos_sci_ok"),
            deps=ProfileExecutionDeps(
                search_provider=search,
                artifact_lake=lake,
                hybrid_index=_InMemoryHybridIndex(),
                bibliographic_config=BibliographicConnectorConfig(
                    polite_mailto="sci@example.org",
                ),
                bibliographic_http_client=bib_http,
                synthesizer_runtime_model=FunctionModel(_sci_synth),
                falsifier_runtime_model=falsifier_ok,
            ),
        )
        assert sci_res.rubric_audit.passed is True
        assert len(egress_calls) >= 1
        assert isinstance(sci_res.domain_records[0], ScientificLiteratureFinding)
        assert sci_res.domain_records[0].primary_doi == "10.1038/s41586-026-00077-1"
        assert (
            sci_res.domain_records[0].citation_status
            == UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY
        )

        egress_calls.clear()
        priv_res = await execute_domain_profile(
            PERSONAL_SYNTHESIS_PROFILE,
            ProfileExecutionRequest(
                query="Private note synthesis must emit zero bibliographic HTTP calls",
                dossier_id="dos_priv_zero_egress",
                require_rubric_pass=False,
            ),
            deps=ProfileExecutionDeps(
                search_provider=search,
                artifact_lake=lake,
                hybrid_index=_InMemoryHybridIndex(),
                bibliographic_config=BibliographicConnectorConfig(
                    polite_mailto="sci@example.org",
                ),
                bibliographic_http_client=bib_http,
                synthesizer_runtime_model=FunctionModel(_sci_synth),
                falsifier_runtime_model=falsifier_ok,
            ),
        )
        assert egress_calls == []
        assert priv_res.domain_records == ()
