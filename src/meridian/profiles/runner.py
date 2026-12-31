"""Domain research profile runner, rubric verifier, & projector (INV-006..007, 011, 014, 016)."""

import asyncio
import re
from dataclasses import dataclass
from typing import Annotated, Final

from alloy.domain import UtcIsoTimestampStr
from augur.connectors import (
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
    CapacitiesDraftPublishReceipt,
    publish_dossier_to_capacities,
)
from augur.domain import (
    AttributionKind,
    ClaimDisposition,
    ConnectorPort,
    EpistemicDossier,
    SearchProviderPort,
    SynthesizedClaim,
    UpstreamCitationStatus,
    UpstreamCitationVerifierPort,
    admits_claim_for_projection,
    claim_disposition_to_rank,
    posture_to_rank,
)
from augur.kernel import (
    ResearchRunConfig,
    has_verified_primary_or_abstract_claim_span,
    is_secondary_direct_quote_claim,
    run_epistemic_research,
)
from bedrock.domain import ArtifactLakePort, HybridIndexPort
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    FiniteFloat,
    IdentifierStr,
    InstanceGuard,
    ShortText,
    jezz_callable,
)
from jezz.secrets import GuardedSecretProvider
from pydantic import BaseModel, BeforeValidator, Field

from meridian.connectors.bibliographic import (
    BibliographicConnectorConfig,
    BibliographicRegistryConnector,
)
from meridian.connectors.feeds import GuardedAsyncHttpClient, GuardedStateStore
from meridian.domain.bounds import admits_profile_capability_rank
from meridian.domain.schemas import (
    DEFAULT_SYNTHESIS_VALIDATED_AT,
    AdvisorySeverity,
    CrossContextKnowledgeNote,
    DomainProfileKind,
    DomainProfileRunResult,
    DomainResearchProfile,
    DomainRubricAuditReport,
    DomainRubricCriterion,
    DomainRubricCriterionResult,
    DomainTypedRecord,
    MediaEpisodeSynthesisNote,
    ScientificLiteratureFinding,
    SoftwareAdvisoryFinding,
    project_domain_record_to_envelope,
)
from meridian.profiles.binder import (
    GuardedConnectorPort,
    bind_profile_capabilities,
    build_profile_scoped_toolset,
)

type GuardedSearchProvider = Annotated[SearchProviderPort, InstanceGuard(SearchProviderPort)]
type GuardedArtifactLake = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type GuardedHybridIndex = Annotated[HybridIndexPort, InstanceGuard(HybridIndexPort)]
type GuardedCitationVerifier = Annotated[
    UpstreamCitationVerifierPort,
    InstanceGuard(UpstreamCitationVerifierPort),
]
type BoundedProfileWallTimeoutSec = Annotated[FiniteFloat, Field(ge=1.0, le=600.0)]

_MAX_PROFILE_WALL_TIMEOUT_SEC: Final[float] = 600.0


def _coerce_draft_mode(value: object) -> object:
    if isinstance(value, str) and not isinstance(value, CapacitiesDraftMode):
        return CapacitiesDraftMode(value)
    return value


type WireDraftMode = Annotated[CapacitiesDraftMode, BeforeValidator(_coerce_draft_mode)]

_ADVISORY_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:CVE-\d{4}-\d{4,7}|GHSA-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4})\b",
    flags=re.IGNORECASE,
)
_NEGATED_SEVERITY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:not|non|no|nor|never|neither|without|"
    r"isn['\u2019]t|aren['\u2019]t|wasn['\u2019]t|weren['\u2019]t)"
    r"[\s-]+(?:(?!(?:critical|high|medium|low|but|however|yet|although|though|whereas)\b)"
    r"[a-z0-9'\u2019]+[\s-]+){0,3}(?:critical|high|medium|low)\b",
    flags=re.IGNORECASE,
)
_SEVERITY_WORD_PATTERNS: Final[tuple[tuple[re.Pattern[str], AdvisorySeverity], ...]] = (
    (re.compile(r"\bcritical\b", flags=re.IGNORECASE), AdvisorySeverity.CRITICAL),
    (re.compile(r"\bhigh\b", flags=re.IGNORECASE), AdvisorySeverity.HIGH),
    (re.compile(r"\bmedium\b", flags=re.IGNORECASE), AdvisorySeverity.MEDIUM),
    (re.compile(r"\blow\b", flags=re.IGNORECASE), AdvisorySeverity.LOW),
)


class ProfileExecutionRequest(BaseModel):
    """Execution parameters for ``execute_domain_profile`` defaulting Capacities to dry-run."""

    model_config = STRICT_FROZEN_CONFIG

    query: ShortText
    dossier_id: IdentifierStr = "meridian-run-01"
    publish_to_capacities: bool = False
    apply_capacities_write: bool = False
    capacities_mode: WireDraftMode | None = None
    capacities_structure_id: IdentifierStr | None = None
    require_rubric_pass: bool = True
    validated_at: UtcIsoTimestampStr = DEFAULT_SYNTHESIS_VALIDATED_AT


class ProfileExecutionDeps(BaseModel):
    """Injected hexagonal ports and optional Capacities/model overrides for profile execution."""

    model_config = STRICT_FROZEN_CONFIG

    search_provider: GuardedSearchProvider
    artifact_lake: GuardedArtifactLake
    hybrid_index: GuardedHybridIndex
    connectors: Annotated[
        tuple[GuardedConnectorPort, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()
    capacities_config: CapacitiesConnectorConfig | None = None
    state_store: GuardedStateStore | None = None
    secret_provider: GuardedSecretProvider | None = Field(default=None, repr=False)
    capacities_http_client: GuardedAsyncHttpClient | None = None
    synthesizer_runtime_model: GuardedProviderModel | None = None
    falsifier_runtime_model: GuardedProviderModel | None = None
    citation_verifier: GuardedCitationVerifier | None = None
    bibliographic_config: BibliographicConnectorConfig | None = None
    bibliographic_http_client: GuardedAsyncHttpClient | None = None


_UNVERIFIED_SECONDARY_STATUSES: Final[frozenset[UpstreamCitationStatus]] = frozenset(
    {
        UpstreamCitationStatus.UNVERIFIED_HEARSAY,
        UpstreamCitationStatus.VERIFIED_METADATA_ONLY,
        UpstreamCitationStatus.PHANTOM_OR_MISQUOTED,
    }
)


def _claim_has_unverified_secondary_citation(claim: SynthesizedClaim) -> bool:
    if any(ref.status in _UNVERIFIED_SECONDARY_STATUSES for ref in claim.cited_external_refs):
        return True
    return (
        claim.attribution_kind == AttributionKind.SECONDARY_HEARSAY
        and not claim.cited_external_refs
    )


@dataclass(frozen=True)
class _RubricEvalCounts:
    refuted_count: int
    distinct_artifact_count: int
    unverified_secondary_count: int
    combined_text: str


def _evaluate_single_criterion(
    criterion: DomainRubricCriterion,
    supported_claims: list[SynthesizedClaim],
    counts: _RubricEvalCounts,
) -> DomainRubricCriterionResult:
    qualifying = [c for c in supported_claims if c.confidence >= criterion.min_confidence]
    failures: list[str] = []
    if len(qualifying) < criterion.min_supported_claims:
        failures.append(
            f"qualifying_supported={len(qualifying)} < {criterion.min_supported_claims}"
        )
    if counts.distinct_artifact_count < criterion.min_distinct_artifacts:
        failures.append(
            f"distinct_artifacts={counts.distinct_artifact_count} < "
            f"{criterion.min_distinct_artifacts}"
        )
    if criterion.require_zero_refuted_claims and counts.refuted_count > 0:
        failures.append(f"refuted_claims={counts.refuted_count} > 0")
    if (
        criterion.require_zero_unverified_secondary_citations
        and counts.unverified_secondary_count > 0
    ):
        failures.append(f"unverified_secondary_citations={counts.unverified_secondary_count} > 0")
    missing_kw = [
        kw for kw in criterion.required_keywords if kw.lower() not in counts.combined_text
    ]
    if missing_kw:
        failures.append(f"missing_keywords={','.join(missing_kw)}")

    if not failures:
        detail = (
            f"Passed: {len(qualifying)} supported claim(s), "
            f"{counts.distinct_artifact_count} distinct artifact(s), "
            f"{counts.refuted_count} refuted."
        )
        return DomainRubricCriterionResult(
            criterion_id=criterion.criterion_id,
            passed=True,
            detail=detail[:1024],
            require_zero_refuted_claims=criterion.require_zero_refuted_claims,
            require_zero_unverified_secondary_citations=(
                criterion.require_zero_unverified_secondary_citations
            ),
        )
    return DomainRubricCriterionResult(
        criterion_id=criterion.criterion_id,
        passed=False,
        detail=("Failed: " + "; ".join(failures))[:1024],
        require_zero_refuted_claims=criterion.require_zero_refuted_claims,
        require_zero_unverified_secondary_citations=(
            criterion.require_zero_unverified_secondary_citations
        ),
    )


def _is_claim_admitted_for_projection(
    claim: SynthesizedClaim,
    outcome: ClaimDisposition,
) -> bool:
    return admits_claim_for_projection(
        claim_disposition_to_rank(outcome),
        is_secondary_direct_quote_claim(claim),
        has_verified_primary_or_abstract_claim_span(claim),
    )


def _partition_verdict_claims(
    dossier: EpistemicDossier,
) -> tuple[list[SynthesizedClaim], list[SynthesizedClaim]]:
    verdict_by_claim = {v.claim_id: v for v in dossier.verdicts}
    supported: list[SynthesizedClaim] = []
    refuted: list[SynthesizedClaim] = []
    for claim in dossier.claims:
        verdict = verdict_by_claim.get(claim.claim_id)
        if verdict is None:
            msg = (
                f"EpistemicDossier '{dossier.dossier_id}' is missing FalsificationVerdict "
                f"for claim_id '{claim.claim_id}' (INV-011)."
            )
            raise ValueError(msg)
        if _is_claim_admitted_for_projection(claim, verdict.outcome):
            supported.append(claim)
        elif verdict.outcome == ClaimDisposition.REFUTED:
            refuted.append(claim)
    return supported, refuted


@jezz_callable
def evaluate_profile_rubric(
    profile: DomainResearchProfile,
    dossier: EpistemicDossier,
) -> DomainRubricAuditReport:
    """Audit ``dossier`` claims, falsification verdicts, and artifacts against ``profile``."""
    supported, refuted = _partition_verdict_claims(dossier)
    distinct_artifacts = {s.artifact_uri for c in dossier.claims for s in c.provenance_spans}
    combined_text = " ".join(c.statement.lower() for c in dossier.claims)
    unverified_sec = sum(1 for c in supported if _claim_has_unverified_secondary_citation(c))
    counts = _RubricEvalCounts(
        refuted_count=len(refuted),
        distinct_artifact_count=len(distinct_artifacts),
        unverified_secondary_count=unverified_sec,
        combined_text=combined_text,
    )
    results = tuple(
        _evaluate_single_criterion(crit, supported, counts) for crit in profile.rubric_criteria
    )
    return DomainRubricAuditReport(
        profile_id=profile.profile_id,
        passed=all(item.passed for item in results),
        supported_claim_count=len(supported),
        refuted_claim_count=len(refuted),
        distinct_artifact_count=len(distinct_artifacts),
        unverified_secondary_citation_count=unverified_sec,
        criterion_results=results,
    )


def _infer_advisory_severity(statement: str) -> AdvisorySeverity:
    sanitized = _NEGATED_SEVERITY_RE.sub(" ", statement)
    for pattern, sev in _SEVERITY_WORD_PATTERNS:
        if pattern.search(sanitized) is not None:
            return sev
    return AdvisorySeverity.INFO


def _extract_advisory_identifier(statement: str) -> IdentifierStr:
    match = _ADVISORY_ID_RE.search(statement)
    if match is None:
        return "ADVISORY-GENERAL"
    raw_token = match.group(0)
    if raw_token.upper().startswith("CVE-"):
        return raw_token.upper()
    return "GHSA-" + raw_token[5:].lower()


def _build_scientific_finding_record(
    dossier: EpistemicDossier,
    claim: SynthesizedClaim,
    idx: int,
) -> ScientificLiteratureFinding:
    primary_doi: str | None = None
    arxiv_id: str | None = None
    status = UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT
    for ref in claim.cited_external_refs:
        if primary_doi is None and ref.doi is not None:
            primary_doi = ref.doi
        if arxiv_id is None and ref.arxiv_id is not None:
            arxiv_id = ref.arxiv_id
        if ref.status in {
            UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT,
            UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
        }:
            status = ref.status
            break
    return ScientificLiteratureFinding(
        finding_id=f"{dossier.dossier_id}_lit_{idx}",
        claim_id=claim.claim_id,
        primary_doi=primary_doi,
        arxiv_id=arxiv_id,
        citation_status=status,
        summary=claim.statement,
        confidence=claim.confidence,
        provenance_spans=claim.provenance_spans,
    )


def _project_single_claim_record(
    profile: DomainResearchProfile,
    dossier: EpistemicDossier,
    claim: SynthesizedClaim,
    idx: int,
) -> DomainTypedRecord:
    if profile.kind == DomainProfileKind.SOFTWARE_ADVISORY:
        return SoftwareAdvisoryFinding(
            finding_id=f"{dossier.dossier_id}_finding_{idx}",
            claim_id=claim.claim_id,
            advisory_id=_extract_advisory_identifier(claim.statement),
            package_or_component=profile.corpus_namespace,
            severity=_infer_advisory_severity(claim.statement),
            summary=claim.statement,
            confidence=claim.confidence,
            provenance_spans=claim.provenance_spans,
        )
    if profile.kind == DomainProfileKind.SCIENTIFIC_LITERATURE:
        return _build_scientific_finding_record(dossier, claim, idx)
    if profile.kind == DomainProfileKind.PERSONAL_SYNTHESIS:
        return CrossContextKnowledgeNote(
            note_id=f"{dossier.dossier_id}_note_{idx}",
            claim_id=claim.claim_id,
            title=f"[{profile.title[:64]}] {dossier.query[:120]}",
            synthesis_body=claim.statement,
            context_sources=profile.allowed_connector_ids,
            tags=("meridian-draft", profile.profile_id),
            confidence=claim.confidence,
            provenance_spans=claim.provenance_spans,
        )
    return MediaEpisodeSynthesisNote(
        episode_note_id=f"{dossier.dossier_id}_media_{idx}",
        claim_id=claim.claim_id,
        feed_or_show_title=profile.title[:200],
        episode_title=dossier.query[:200],
        key_takeaway=claim.statement,
        confidence=claim.confidence,
        provenance_spans=claim.provenance_spans,
    )


@jezz_callable
def project_dossier_to_domain_records(
    profile: DomainResearchProfile,
    dossier: EpistemicDossier,
) -> tuple[DomainTypedRecord, ...]:
    """Project admitted ``ClaimDisposition.SUPPORTED`` dossier claims onto typed records."""
    admitted_claims, _ = _partition_verdict_claims(dossier)
    return tuple(
        _project_single_claim_record(profile, dossier, claim, idx)
        for idx, claim in enumerate(admitted_claims)
    )


def _resolve_publish_mode_and_structure(
    profile: DomainResearchProfile,
    request: ProfileExecutionRequest,
    capacities_config: CapacitiesConnectorConfig,
) -> tuple[CapacitiesDraftMode, IdentifierStr | None]:
    mode = (
        request.capacities_mode
        if request.capacities_mode is not None
        else profile.default_capacities_mode
    )
    structure_id = (
        request.capacities_structure_id
        if request.capacities_structure_id is not None
        else capacities_config.default_structure_id
    )
    if mode == CapacitiesDraftMode.MARKDOWN_OBJECT and not (
        structure_id is not None and structure_id.strip()
    ):
        msg = (
            "Applied CapacitiesDraftMode.MARKDOWN_OBJECT publication requires "
            "'capacities_structure_id' or 'default_structure_id' (INV-016)."
        )
        raise ValueError(msg)
    return mode, structure_id


def _preflight_capacities_publish(
    profile: DomainResearchProfile,
    request: ProfileExecutionRequest,
    deps: ProfileExecutionDeps,
) -> None:
    if request.apply_capacities_write and not request.publish_to_capacities:
        msg = (
            "ProfileExecutionRequest with apply_capacities_write=True requires "
            "publish_to_capacities=True (INV-011)."
        )
        raise ValueError(msg)
    if not request.publish_to_capacities:
        return
    can_publish = "capacities" in profile.allowed_connector_ids and admits_profile_capability_rank(
        posture_to_rank(profile.session_ceiling),
        1,
        "capacities_publish_draft" in profile.allowed_capability_names,
    )
    if not can_publish:
        msg = (
            f"Profile '{profile.profile_id}' posture/allowlist forbids Capacities draft "
            "publication (INV-006, INV-011)."
        )
        raise ValueError(msg)
    if not request.apply_capacities_write:
        return
    if deps.capacities_config is None or deps.state_store is None:
        msg = (
            "Applied Capacities draft publication requires 'capacities_config' and "
            "'state_store' in ProfileExecutionDeps (INV-011)."
        )
        raise ValueError(msg)
    _ = _resolve_publish_mode_and_structure(profile, request, deps.capacities_config)


async def _maybe_publish_capacities_draft(
    profile: DomainResearchProfile,
    dossier: EpistemicDossier,
    request: ProfileExecutionRequest,
    deps: ProfileExecutionDeps,
) -> tuple[bool, CapacitiesDraftPublishReceipt | None]:
    if not (request.publish_to_capacities and request.apply_capacities_write):
        return True, None
    if deps.capacities_config is None or deps.state_store is None:
        msg = (
            "Applied Capacities draft publication requires 'capacities_config' and "
            "'state_store' in ProfileExecutionDeps (INV-011)."
        )
        raise ValueError(msg)
    target_mode, structure_id = _resolve_publish_mode_and_structure(
        profile,
        request,
        deps.capacities_config,
    )
    receipt = await publish_dossier_to_capacities(
        dossier,
        deps.capacities_config,
        state_store=deps.state_store,
        secret_provider=deps.secret_provider,
        target_mode=target_mode,
        structure_id=structure_id,
        http_client=deps.capacities_http_client,
    )
    return False, receipt


def _resolve_permitted_citation_verifier(
    profile: DomainResearchProfile,
    deps: ProfileExecutionDeps,
) -> UpstreamCitationVerifierPort | None:
    ceiling_rank = posture_to_rank(profile.session_ceiling)
    allowed_cids = frozenset(profile.allowed_connector_ids)
    if deps.citation_verifier is not None:
        verifier = deps.citation_verifier
        is_allowed = (
            verifier.connector_id in allowed_cids if isinstance(verifier, ConnectorPort) else True
        )
        return verifier if admits_profile_capability_rank(ceiling_rank, 0, is_allowed) else None
    for conn in deps.connectors:
        if isinstance(conn, UpstreamCitationVerifierPort) and admits_profile_capability_rank(
            ceiling_rank,
            0,
            conn.connector_id in allowed_cids,
        ):
            return conn
    if admits_profile_capability_rank(ceiling_rank, 0, "bibliographic" in allowed_cids):
        base_cfg = (
            deps.bibliographic_config
            if deps.bibliographic_config is not None
            else BibliographicConnectorConfig(
                corpus_namespace=profile.corpus_namespace,
                timeout_sec=profile.timeout_sec,
            )
        )
        eff_cfg = base_cfg.model_copy(update={"corpus_namespace": profile.corpus_namespace})
        return BibliographicRegistryConnector(
            eff_cfg,
            http_client=deps.bibliographic_http_client,
        )
    return None


async def _invoke_augur_research(
    run_cfg: ResearchRunConfig,
    deps: ProfileExecutionDeps,
    active_verifier: UpstreamCitationVerifierPort | None,
) -> EpistemicDossier:
    if active_verifier is not None:
        return await run_epistemic_research(
            run_cfg,
            search_provider=deps.search_provider,
            artifact_lake=deps.artifact_lake,
            hybrid_index=deps.hybrid_index,
            synthesizer_runtime_model=deps.synthesizer_runtime_model,
            falsifier_runtime_model=deps.falsifier_runtime_model,
            citation_verifier=active_verifier,
        )
    return await run_epistemic_research(
        run_cfg,
        search_provider=deps.search_provider,
        artifact_lake=deps.artifact_lake,
        hybrid_index=deps.hybrid_index,
        synthesizer_runtime_model=deps.synthesizer_runtime_model,
        falsifier_runtime_model=deps.falsifier_runtime_model,
    )


async def _run_and_project_domain_profile(
    profile: DomainResearchProfile,
    request: ProfileExecutionRequest,
    deps: ProfileExecutionDeps,
) -> DomainProfileRunResult:
    run_cfg = ResearchRunConfig(
        dossier_id=request.dossier_id,
        query=request.query,
        synthesizer_model=profile.synthesizer_model,
        falsifier_model=profile.falsifier_model,
        corpus_namespace=profile.corpus_namespace,
        max_sources=profile.max_sources,
        timeout_sec=profile.timeout_sec,
        agent_timeout_sec=profile.agent_timeout_sec,
    )
    active_verifier = _resolve_permitted_citation_verifier(profile, deps)
    dossier = await _invoke_augur_research(run_cfg, deps, active_verifier)
    rubric_audit = evaluate_profile_rubric(profile, dossier)
    if request.require_rubric_pass and not rubric_audit.passed:
        failed_ids = ", ".join(
            r.criterion_id for r in rubric_audit.criterion_results if not r.passed
        )
        msg = (
            f"Profile '{profile.profile_id}' failed domain rubric audit "
            f"(failed criteria: {failed_ids}) (INV-007)."
        )
        raise ValueError(msg)

    domain_records = project_dossier_to_domain_records(profile, dossier)
    envelopes = tuple(
        project_domain_record_to_envelope(
            rec,
            profile_kind=profile.kind,
            validated_at=request.validated_at,
        )
        for rec in domain_records
    )
    dry_run, cap_receipt = await _maybe_publish_capacities_draft(profile, dossier, request, deps)
    return DomainProfileRunResult(
        profile_id=profile.profile_id,
        profile_kind=profile.kind,
        dossier=dossier,
        domain_records=domain_records,
        core_envelopes=envelopes,
        rubric_audit=rubric_audit,
        capacities_dry_run=dry_run,
        capacities_receipt=cap_receipt,
    )


@jezz_callable
def compute_profile_wall_timeout_sec(
    profile: DomainResearchProfile,
) -> BoundedProfileWallTimeoutSec:
    """Compute bounded outer wall-clock deadline from HTTP and agent-turn timeouts (INV-018)."""
    http_budget = float(profile.timeout_sec) * 3.0
    agent_budget = (float(profile.agent_timeout_sec) * 2.0) + float(profile.timeout_sec)
    return min(_MAX_PROFILE_WALL_TIMEOUT_SEC, max(http_budget, agent_budget))


@jezz_callable
async def execute_domain_profile(
    profile: DomainResearchProfile,
    request: ProfileExecutionRequest,
    *,
    deps: ProfileExecutionDeps,
) -> DomainProfileRunResult:
    """Execute least-privilege ``augur`` research, rubric verification, and typed projection."""
    async with asyncio.timeout(compute_profile_wall_timeout_sec(profile)):
        _preflight_capacities_publish(profile, request, deps)
        if deps.connectors:
            _ = bind_profile_capabilities(profile, deps.connectors)
            _ = build_profile_scoped_toolset(profile, deps.connectors)
        return await _run_and_project_domain_profile(profile, request, deps)
