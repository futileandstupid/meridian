"""Frozen Pydantic v2 domain research profile, rubric, and typed output schemas (INV-003, 009)."""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Self

from alloy.domain import (
    AlloyFieldMeta,
    CoreRecord,
    DatasetContract,
    UtcIsoTimestampStr,
    ValidatedCoreEnvelope,
    compile_dataset_contract,
    encode_jcs_arbitrary,
    frame_raw_wire,
    ingest_wire_with_model,
)
from augur.compiler import CorpusCorrelationReport
from augur.connectors import CapacitiesDraftMode, CapacitiesDraftPublishReceipt
from augur.domain import (
    BoundedAgentTurnTimeoutSec,
    CapabilityToolName,
    ClaimDisposition,
    CompiledDocumentGraph,
    ConfidenceScore,
    EpistemicDossier,
    FactNode,
    MutationPosture,
    UpstreamCitationStatus,
    WireUpstreamCitationStatus,
    are_distinct_model_families,
    classify_model_family,
    fact_subtype_to_rank,
)
from bedrock.domain import ArtifactWriteReceipt, ProvenanceSpan, Sha256HexStr
from conduit.domain import SanitizedUrlStr
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    IdentifierStr,
    NonEmptyStr,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
)
from pydantic import AfterValidator, BaseModel, Field, PlainSerializer, model_validator

from meridian.domain.bounds import BoundedHttpTimeoutSec

type NonEmptyProvenanceSpans = Annotated[
    tuple[ProvenanceSpan, ...],
    WIRE_TUPLE_VALIDATOR,
    Field(min_length=1, max_length=128),
]
type BoundedProfileMaxSources = Annotated[int, Field(ge=1, le=25)]

DEFAULT_SYNTHESIS_VALIDATED_AT: Final[str] = "2026-12-16T00:00:00.000Z"


class DomainProfileKind(StrEnum):
    """Canonical Stage 5 anchor research profile archetypes."""

    SOFTWARE_ADVISORY = "software_advisory"
    PERSONAL_SYNTHESIS = "personal_synthesis"
    MEDIA_FEEDS = "media_feeds"
    SCIENTIFIC_LITERATURE = "scientific_literature"


class AdvisorySeverity(StrEnum):
    """Severity classification for software architecture and security advisory findings."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class DomainRubricCriterion(BaseModel):
    """Quantitative falsification and provenance rubric criterion bound to a research profile."""

    model_config = STRICT_FROZEN_CONFIG

    criterion_id: IdentifierStr
    description: ShortText
    min_supported_claims: PositiveInt = 1
    min_distinct_artifacts: PositiveInt = 1
    min_confidence: ConfidenceScore = 0.6
    require_zero_refuted_claims: bool = True
    require_zero_unverified_secondary_citations: bool = False
    min_independent_root_witnesses: PositiveInt = 1
    require_preserved_scope_modifiers: bool = True
    required_keywords: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=32),
    ] = ()


class DomainRubricCriterionResult(BaseModel):
    """Pass/fail evaluation outcome for a single ``DomainRubricCriterion``."""

    model_config = STRICT_FROZEN_CONFIG

    criterion_id: IdentifierStr
    passed: bool
    detail: ShortText
    require_zero_refuted_claims: bool = True
    require_zero_unverified_secondary_citations: bool = False


def _assert_rubric_report_count_consistency(report: DomainRubricAuditReport) -> None:
    if report.passed and report.supported_claim_count < 1:
        msg = (
            "DomainRubricAuditReport.passed=True requires supported_claim_count >= 1 "
            f"(got {report.supported_claim_count}) (INV-009)."
        )
        raise ValueError(msg)
    if report.passed and report.distinct_artifact_count < 1:
        msg = (
            "DomainRubricAuditReport.passed=True requires distinct_artifact_count >= 1 "
            f"(got {report.distinct_artifact_count}) (INV-009)."
        )
        raise ValueError(msg)
    if report.refuted_claim_count > 0 and any(
        item.passed and item.require_zero_refuted_claims for item in report.criterion_results
    ):
        msg = (
            f"DomainRubricAuditReport with refuted_claim_count={report.refuted_claim_count} "
            "cannot mark a zero-refutation criterion as passed (INV-009)."
        )
        raise ValueError(msg)
    if report.unverified_secondary_citation_count > 0 and any(
        item.passed and item.require_zero_unverified_secondary_citations
        for item in report.criterion_results
    ):
        msg = (
            "DomainRubricAuditReport with "
            f"unverified_secondary_citation_count={report.unverified_secondary_citation_count} "
            "cannot mark a zero-unverified-secondary-citations criterion as passed (INV-BIB-003)."
        )
        raise ValueError(msg)


class DomainRubricAuditReport(BaseModel):
    """Aggregated rubric audit report across all criteria of a ``DomainResearchProfile``."""

    model_config = STRICT_FROZEN_CONFIG

    profile_id: IdentifierStr
    passed: bool
    supported_claim_count: NonNegativeInt
    refuted_claim_count: NonNegativeInt
    distinct_artifact_count: NonNegativeInt
    unverified_secondary_citation_count: NonNegativeInt = 0
    criterion_results: Annotated[
        tuple[DomainRubricCriterionResult, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=64),
    ]

    @model_validator(mode="after")
    def _verify_aggregate_pass_consistency(self) -> Self:
        expected_pass = all(item.passed for item in self.criterion_results)
        if self.passed != expected_pass:
            msg = (
                f"DomainRubricAuditReport.passed ({self.passed}) mismatches criterion outcomes "
                f"(expected {expected_pass})."
            )
            raise ValueError(msg)
        _assert_rubric_report_count_consistency(self)
        return self


def _require_unique_non_blank(values: Sequence[str], field_label: str) -> None:
    cleaned = [val.strip() for val in values]
    if any(not item for item in cleaned):
        msg = f"DomainResearchProfile '{field_label}' cannot contain blank entries."
        raise ValueError(msg)
    if any(entry != stripped for entry, stripped in zip(values, cleaned, strict=True)):
        msg = (
            f"DomainResearchProfile '{field_label}' cannot contain leading or trailing "
            "whitespace (INV-009)."
        )
        raise ValueError(msg)
    if len(set(cleaned)) != len(cleaned):
        msg = f"DomainResearchProfile '{field_label}' contains duplicate entries."
        raise ValueError(msg)


class DomainResearchProfile(BaseModel):
    """Least-privilege declarative research profile with cross-family model & rubric contracts."""

    model_config = STRICT_FROZEN_CONFIG

    profile_id: IdentifierStr
    kind: DomainProfileKind
    title: ShortText
    description: ShortText
    session_ceiling: MutationPosture
    allowed_connector_ids: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=32),
    ]
    allowed_capability_names: Annotated[
        tuple[CapabilityToolName, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=128),
    ]
    synthesizer_model: IdentifierStr = "google:gemini-3.8-flash"
    falsifier_model: IdentifierStr = "anthropic:claude-sonnet-4-6"
    corpus_namespace: IdentifierStr = "meridian_research"
    max_sources: BoundedProfileMaxSources = 5
    timeout_sec: BoundedHttpTimeoutSec = 30
    agent_timeout_sec: BoundedAgentTurnTimeoutSec = 120
    default_capacities_mode: CapacitiesDraftMode = CapacitiesDraftMode.MARKDOWN_OBJECT
    rubric_criteria: Annotated[
        tuple[DomainRubricCriterion, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=32),
    ]

    @model_validator(mode="after")
    def _enforce_allowlists_and_distinct_families(self) -> Self:
        _require_unique_non_blank(self.allowed_connector_ids, "allowed_connector_ids")
        _require_unique_non_blank(self.allowed_capability_names, "allowed_capability_names")
        _require_unique_non_blank(
            [criterion.criterion_id for criterion in self.rubric_criteria],
            "rubric_criteria.criterion_id",
        )
        if not are_distinct_model_families(self.synthesizer_model, self.falsifier_model):
            synth_fam = classify_model_family(self.synthesizer_model)
            fals_fam = classify_model_family(self.falsifier_model)
            msg = (
                f"DomainResearchProfile '{self.profile_id}' requires distinct synthesizer and "
                f"falsifier model families (got '{synth_fam}' vs '{fals_fam}') (INV-003)."
            )
            raise ValueError(msg)
        return self


@jezz_callable
def resolve_effective_profile(
    profile: DomainResearchProfile,
    *,
    synthesizer_model: IdentifierStr | None = None,
    falsifier_model: IdentifierStr | None = None,
    agent_timeout_sec: BoundedAgentTurnTimeoutSec | None = None,
) -> DomainResearchProfile:
    """Re-validate ``profile`` with resolved model and agent-turn timeout overrides (INV-017)."""
    eff_synth = synthesizer_model if synthesizer_model is not None else profile.synthesizer_model
    eff_fals = falsifier_model if falsifier_model is not None else profile.falsifier_model
    eff_agent_timeout = (
        agent_timeout_sec if agent_timeout_sec is not None else profile.agent_timeout_sec
    )
    return DomainResearchProfile(
        profile_id=profile.profile_id,
        kind=profile.kind,
        title=profile.title,
        description=profile.description,
        session_ceiling=profile.session_ceiling,
        allowed_connector_ids=profile.allowed_connector_ids,
        allowed_capability_names=profile.allowed_capability_names,
        synthesizer_model=eff_synth,
        falsifier_model=eff_fals,
        corpus_namespace=profile.corpus_namespace,
        max_sources=profile.max_sources,
        timeout_sec=profile.timeout_sec,
        agent_timeout_sec=eff_agent_timeout,
        default_capacities_mode=profile.default_capacities_mode,
        rubric_criteria=profile.rubric_criteria,
    )


def _enforce_non_empty_provenance_spans(
    spans: Sequence[ProvenanceSpan],
    record_label: str,
) -> None:
    for span in spans:
        if span.end_byte <= span.start_byte:
            msg = (
                f"{record_label} requires non-empty ProvenanceSpan byte range "
                f"(got [{span.start_byte}, {span.end_byte})) (INV-003)."
            )
            raise ValueError(msg)


class SoftwareAdvisoryFinding(BaseModel):
    """Typed software architecture, CVE/GHSA advisory, or dependency finding (INV-003)."""

    model_config = STRICT_FROZEN_CONFIG

    finding_id: IdentifierStr
    claim_id: IdentifierStr
    advisory_id: IdentifierStr = "ADVISORY-GENERAL"
    package_or_component: IdentifierStr
    affected_version_range: ShortText = "*"
    severity: AdvisorySeverity = AdvisorySeverity.INFO
    summary: NonEmptyStr
    remediation: BoundedText = ""
    confidence: ConfidenceScore = 1.0
    provenance_spans: NonEmptyProvenanceSpans

    @model_validator(mode="after")
    def _verify_non_empty_spans(self) -> Self:
        _enforce_non_empty_provenance_spans(
            self.provenance_spans,
            f"SoftwareAdvisoryFinding '{self.finding_id}'",
        )
        return self


class CrossContextKnowledgeNote(BaseModel):
    """Typed cross-context synthesis note across browser, chat, mail, and Capacities (INV-003)."""

    model_config = STRICT_FROZEN_CONFIG

    note_id: IdentifierStr
    claim_id: IdentifierStr
    title: ShortText
    synthesis_body: NonEmptyStr
    context_sources: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=16),
    ]
    tags: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=32),
    ] = ("meridian-draft",)
    confidence: ConfidenceScore = 1.0
    provenance_spans: NonEmptyProvenanceSpans

    @model_validator(mode="after")
    def _verify_non_empty_spans(self) -> Self:
        _require_unique_non_blank(self.context_sources, "context_sources")
        _enforce_non_empty_provenance_spans(
            self.provenance_spans,
            f"CrossContextKnowledgeNote '{self.note_id}'",
        )
        return self


class MediaEpisodeSynthesisNote(BaseModel):
    """Typed podcast, long-form media, and RSS/PocketCasts synthesis show-note (INV-003)."""

    model_config = STRICT_FROZEN_CONFIG

    episode_note_id: IdentifierStr
    claim_id: IdentifierStr
    feed_or_show_title: ShortText
    episode_title: ShortText
    episode_url: SanitizedUrlStr | None = None
    key_takeaway: NonEmptyStr
    confidence: ConfidenceScore = 1.0
    provenance_spans: NonEmptyProvenanceSpans

    @model_validator(mode="after")
    def _verify_non_empty_spans(self) -> Self:
        _enforce_non_empty_provenance_spans(
            self.provenance_spans,
            f"MediaEpisodeSynthesisNote '{self.episode_note_id}'",
        )
        return self


class ScientificLiteratureFinding(BaseModel):
    """Typed primary/open-access/abstract-verified scientific literature finding (INV-BIB-003)."""

    model_config = STRICT_FROZEN_CONFIG

    finding_id: IdentifierStr
    claim_id: IdentifierStr
    primary_doi: ShortText | None = None
    arxiv_id: ShortText | None = None
    citation_status: WireUpstreamCitationStatus = UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT
    summary: NonEmptyStr
    confidence: ConfidenceScore = 1.0
    provenance_spans: NonEmptyProvenanceSpans

    @model_validator(mode="after")
    def _verify_non_empty_spans(self) -> Self:
        _enforce_non_empty_provenance_spans(
            self.provenance_spans,
            f"ScientificLiteratureFinding '{self.finding_id}'",
        )
        return self


type DomainTypedRecord = (
    SoftwareAdvisoryFinding
    | CrossContextKnowledgeNote
    | MediaEpisodeSynthesisNote
    | ScientificLiteratureFinding
)


class DomainSynthesisCoreRecord(CoreRecord):
    """Canonical Alloy CoreRecord projection for verified Meridian domain synthesis outputs."""

    __event_source__: ClassVar[str] = "meridian_profiles"
    __event_discriminator__: ClassVar[str] = "domain_synthesis_record"
    __schema_version__: ClassVar[str] = "1-0-0"

    record_id: Annotated[
        IdentifierStr,
        AlloyFieldMeta(correlation_namespace="meridian_record"),
    ]
    claim_id: Annotated[
        IdentifierStr,
        AlloyFieldMeta(correlation_namespace="augur_claim"),
    ]
    profile_kind: DomainProfileKind
    primary_artifact_sha256: Sha256HexStr
    summary_text: Annotated[
        BoundedText,
        AlloyFieldMeta(check_qa_sentinel=False),
    ]


DOMAIN_SYNTHESIS_CONTRACT: Final[DatasetContract] = compile_dataset_contract(
    DomainSynthesisCoreRecord
)

_EXPECTED_RECORD_TYPE_BY_KIND: Final[Mapping[DomainProfileKind, type[BaseModel]]] = (
    MappingProxyType(
        {
            DomainProfileKind.SOFTWARE_ADVISORY: SoftwareAdvisoryFinding,
            DomainProfileKind.PERSONAL_SYNTHESIS: CrossContextKnowledgeNote,
            DomainProfileKind.MEDIA_FEEDS: MediaEpisodeSynthesisNote,
            DomainProfileKind.SCIENTIFIC_LITERATURE: ScientificLiteratureFinding,
        }
    )
)


def _extract_record_identity_and_summary(record: DomainTypedRecord) -> tuple[str, str]:
    if isinstance(record, SoftwareAdvisoryFinding):
        return record.finding_id, record.summary[:65_536]
    if isinstance(record, ScientificLiteratureFinding):
        return record.finding_id, record.summary[:65_536]
    if isinstance(record, CrossContextKnowledgeNote):
        return record.note_id, record.synthesis_body[:65_536]
    return record.episode_note_id, record.key_takeaway[:65_536]


@jezz_callable
def project_domain_record_to_envelope(
    record: DomainTypedRecord,
    *,
    profile_kind: DomainProfileKind,
    validated_at: UtcIsoTimestampStr = DEFAULT_SYNTHESIS_VALIDATED_AT,
) -> ValidatedCoreEnvelope:
    """Normalize a typed domain output record through Alloy's Tier-1/Tier-2 CoreEvent airlock."""
    expected_cls = _EXPECTED_RECORD_TYPE_BY_KIND[profile_kind]
    if not isinstance(record, expected_cls):
        msg = (
            f"Record type '{type(record).__name__}' mismatches profile_kind '{profile_kind}' "
            f"(expected '{expected_cls.__name__}')."
        )
        raise ValueError(msg)
    record_id, summary_text = _extract_record_identity_and_summary(record)
    primary_sha = record.provenance_spans[0].artifact_sha256
    wire = encode_jcs_arbitrary(
        {
            "record_id": record_id,
            "claim_id": record.claim_id,
            "profile_kind": profile_kind.value,
            "primary_artifact_sha256": primary_sha,
            "summary_text": summary_text,
            "source_event_at": validated_at,
        }
    )
    frame = frame_raw_wire(
        event_source=DomainSynthesisCoreRecord.__event_source__,
        event_discriminator=DomainSynthesisCoreRecord.__event_discriminator__,
        raw_payload=wire,
        ingested_at=validated_at,
    )
    disposition = ingest_wire_with_model(
        frame,
        DomainSynthesisCoreRecord,
        validated_at,
        contract=DOMAIN_SYNTHESIS_CONTRACT,
    )
    if not isinstance(disposition, ValidatedCoreEnvelope):
        msg = f"Domain record '{record_id}' failed Alloy CoreRecord airlock validation."
        raise ValueError(msg)
    return disposition


def _verify_record_against_dossier(
    record: DomainTypedRecord,
    expected_cls: type[BaseModel],
    verdicts_by_claim: Mapping[str, ClaimDisposition],
    artifacts_by_uri: Mapping[str, ArtifactWriteReceipt],
) -> None:
    if not isinstance(record, expected_cls):
        msg = (
            f"DomainProfileRunResult expected '{expected_cls.__name__}' record, "
            f"got '{type(record).__name__}'."
        )
        raise ValueError(msg)
    record_id, _ = _extract_record_identity_and_summary(record)
    outcome = verdicts_by_claim.get(record.claim_id)
    if outcome is None:
        msg = f"Domain record '{record_id}' cites unknown dossier claim_id '{record.claim_id}'."
        raise ValueError(msg)
    if outcome != ClaimDisposition.SUPPORTED:
        msg = (
            f"Domain record '{record_id}' cites non-supported dossier claim_id "
            f"'{record.claim_id}' (outcome='{outcome}') (INV-PROJ-002)."
        )
        raise ValueError(msg)
    for span in record.provenance_spans:
        archived = artifacts_by_uri.get(span.artifact_uri)
        if archived is None:
            msg = (
                f"Domain record '{record_id}' cites unarchived artifact URI "
                f"'{span.artifact_uri}' (INV-003)."
            )
            raise ValueError(msg)
        if span.artifact_sha256 != archived.sha256_hex:
            msg = (
                f"Domain record '{record_id}' SHA-256 mismatch for '{span.artifact_uri}': "
                f"span={span.artifact_sha256}, archived={archived.sha256_hex}."
            )
            raise ValueError(msg)
        if span.end_byte > archived.size_bytes:
            msg = (
                f"Domain record '{record_id}' ProvenanceSpan end_byte ({span.end_byte}) "
                f"exceeds archived size ({archived.size_bytes})."
            )
            raise ValueError(msg)


def _assert_run_result_record_cardinality(result: DomainProfileRunResult) -> None:
    if result.rubric_audit.passed and not result.domain_records:
        msg = (
            "DomainProfileRunResult with rubric_audit.passed=True requires at least one "
            "projected domain record (INV-PROJ-002)."
        )
        raise ValueError(msg)
    if len(result.domain_records) != result.rubric_audit.supported_claim_count:
        msg = (
            f"DomainProfileRunResult len(domain_records) ({len(result.domain_records)}) "
            "mismatches rubric_audit.supported_claim_count "
            f"({result.rubric_audit.supported_claim_count}) (INV-PROJ-002)."
        )
        raise ValueError(msg)


class DomainProfileRunResult(BaseModel):
    """Sealed domain research run uniting EpistemicDossier, typed records, rubric, and draft."""

    model_config = STRICT_FROZEN_CONFIG

    profile_id: IdentifierStr
    profile_kind: DomainProfileKind
    dossier: EpistemicDossier
    domain_records: Annotated[
        tuple[DomainTypedRecord, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    core_envelopes: Annotated[
        tuple[ValidatedCoreEnvelope, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    rubric_audit: DomainRubricAuditReport
    capacities_dry_run: bool = True
    capacities_receipt: CapacitiesDraftPublishReceipt | None = None

    @model_validator(mode="after")
    def _enforce_provenance_closure_and_receipt_posture(self) -> Self:
        if self.rubric_audit.profile_id != self.profile_id:
            msg = (
                f"DomainProfileRunResult profile_id '{self.profile_id}' mismatches "
                f"rubric_audit.profile_id '{self.rubric_audit.profile_id}'."
            )
            raise ValueError(msg)
        if self.capacities_dry_run and self.capacities_receipt is not None:
            msg = "DomainProfileRunResult with capacities_dry_run=True forbids capacities_receipt."
            raise ValueError(msg)
        _assert_run_result_record_cardinality(self)
        expected_cls = _EXPECTED_RECORD_TYPE_BY_KIND[self.profile_kind]
        claim_ids = {claim.claim_id for claim in self.dossier.claims}
        verdicts_by_claim = {
            v.claim_id: v.outcome for v in self.dossier.verdicts if v.claim_id in claim_ids
        }
        artifacts_by_uri = {art.artifact_uri: art for art in self.dossier.archived_artifacts}
        for record in self.domain_records:
            _verify_record_against_dossier(
                record,
                expected_cls,
                verdicts_by_claim,
                artifacts_by_uri,
            )
        return self


type FactScopeClausesTuple = Annotated[
    tuple[ShortText, ...],
    WIRE_TUPLE_VALIDATOR,
    Field(max_length=64),
]


def _freeze_inherited_scopes_map(
    entries: Mapping[IdentifierStr, FactScopeClausesTuple],
) -> Mapping[IdentifierStr, FactScopeClausesTuple]:
    return MappingProxyType(dict(entries))


def _empty_inherited_scopes_map() -> Mapping[IdentifierStr, FactScopeClausesTuple]:
    return MappingProxyType({})


def _serialize_inherited_scopes_map(
    entries: Mapping[IdentifierStr, FactScopeClausesTuple],
) -> dict[str, list[str]]:
    return {key: list(clauses) for key, clauses in entries.items()}


type InheritedScopesByFactMap = Annotated[
    Mapping[IdentifierStr, FactScopeClausesTuple],
    Field(max_length=1024),
    AfterValidator(_freeze_inherited_scopes_map),
    PlainSerializer(
        _serialize_inherited_scopes_map,
        return_type=dict[str, list[str]],
        when_used="json",
    ),
]


class ProfileDocumentOutlineResult(BaseModel):
    """Sealed profile-scoped document graph compilation and zero-LLM outline result."""

    model_config = STRICT_FROZEN_CONFIG

    profile_id: IdentifierStr
    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr
    subgraph_receipt: ArtifactWriteReceipt
    compiled_graph: CompiledDocumentGraph
    rendered_outline: BoundedText

    @model_validator(mode="after")
    def _verify_graph_namespace_and_digest_closure(self) -> Self:
        if self.compiled_graph.graph_namespace != self.graph_namespace:
            msg = (
                f"ProfileDocumentOutlineResult graph_namespace '{self.graph_namespace}' "
                f"mismatches compiled_graph.graph_namespace "
                f"'{self.compiled_graph.graph_namespace}' (INV-MRD-GRAPH-001)."
            )
            raise ValueError(msg)
        if self.compiled_graph.doc_sha256 != self.doc_sha256:
            msg = (
                f"ProfileDocumentOutlineResult doc_sha256 '{self.doc_sha256}' mismatches "
                f"compiled_graph.doc_sha256 '{self.compiled_graph.doc_sha256}'."
            )
            raise ValueError(msg)
        return self


def _verify_correlation_result_closure(result: ProfileCorpusCorrelationResult) -> None:
    if result.correlation_report.graph_namespace != result.graph_namespace:
        msg = (
            f"ProfileCorpusCorrelationResult graph_namespace '{result.graph_namespace}' "
            f"mismatches correlation_report.graph_namespace "
            f"'{result.correlation_report.graph_namespace}'."
        )
        raise ValueError(msg)
    if result.rubric_passed and len(result.admitted_facts) < 1:
        msg = (
            "ProfileCorpusCorrelationResult with rubric_passed=True requires at least one "
            "admitted FactNode (INV-MRD-GRAPH-002)."
        )
        raise ValueError(msg)
    if len(result.domain_records) != len(result.admitted_facts):
        msg = (
            f"ProfileCorpusCorrelationResult len(domain_records) "
            f"({len(result.domain_records)}) mismatches len(admitted_facts) "
            f"({len(result.admitted_facts)}) (INV-MRD-GRAPH-002)."
        )
        raise ValueError(msg)
    if result.core_envelopes and len(result.core_envelopes) != len(result.domain_records):
        msg = (
            f"ProfileCorpusCorrelationResult len(core_envelopes) "
            f"({len(result.core_envelopes)}) mismatches len(domain_records) "
            f"({len(result.domain_records)})."
        )
        raise ValueError(msg)


def _verify_admitted_facts_and_records(result: ProfileCorpusCorrelationResult) -> None:
    for fact in result.admitted_facts:
        if fact_subtype_to_rank(fact.subtype) <= 1:
            msg = (
                f"ProfileCorpusCorrelationResult admitted_facts prohibits contested or "
                f"refuted FactNode '{fact.node_id}' (subtype='{fact.subtype}') "
                "(INV-MRD-GRAPH-002)."
            )
            raise ValueError(msg)
    expected_cls = _EXPECTED_RECORD_TYPE_BY_KIND[result.profile_kind]
    for record in result.domain_records:
        if not isinstance(record, expected_cls):
            msg = (
                f"ProfileCorpusCorrelationResult expected '{expected_cls.__name__}' record "
                f"for '{result.profile_kind}', got '{type(record).__name__}'."
            )
            raise ValueError(msg)


class ProfileCorpusCorrelationResult(BaseModel):
    """Sealed profile-scoped cross-document FactNode correlation and typed record bundle."""

    model_config = STRICT_FROZEN_CONFIG

    profile_id: IdentifierStr
    profile_kind: DomainProfileKind
    graph_namespace: IdentifierStr
    correlation_report: CorpusCorrelationReport
    admitted_facts: Annotated[
        tuple[FactNode, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=1024),
    ] = ()
    inherited_scopes_by_fact: InheritedScopesByFactMap = Field(
        default_factory=_empty_inherited_scopes_map,
    )
    domain_records: Annotated[
        tuple[DomainTypedRecord, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=1024),
    ] = ()
    core_envelopes: Annotated[
        tuple[ValidatedCoreEnvelope, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=1024),
    ] = ()
    rubric_passed: bool

    @model_validator(mode="after")
    def _enforce_rubric_and_record_cardinality(self) -> Self:
        _verify_correlation_result_closure(self)
        _verify_admitted_facts_and_records(self)
        return self
