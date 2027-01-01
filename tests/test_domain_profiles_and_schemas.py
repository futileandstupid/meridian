"""Unit and Hypothesis property tests for ``meridian.domain.schemas`` (INV-001..INV-003, 009)."""

import ast
from pathlib import Path

import pytest
from augur.connectors import CapacitiesDraftMode, CapacitiesDraftPublishReceipt
from augur.domain import (
    MAX_AGENT_TURN_TIMEOUT_SEC,
    MIN_AGENT_TURN_TIMEOUT_SEC,
    ClaimDisposition,
    EpistemicDossier,
    FalsificationVerdict,
    MutationPosture,
    SynthesizedClaim,
    UpstreamCitationStatus,
)
from bedrock.domain import ArtifactWriteReceipt, ProvenanceSpan, compute_sha256_hex
from hypothesis import given
from hypothesis import strategies as st
from jezz.guards import ContainedPath
from pydantic import ValidationError

from meridian.domain import resolve_effective_profile
from meridian.domain.schemas import (
    AdvisorySeverity,
    CrossContextKnowledgeNote,
    DomainProfileKind,
    DomainProfileRunResult,
    DomainResearchProfile,
    DomainRubricAuditReport,
    DomainRubricCriterion,
    DomainRubricCriterionResult,
    DomainSynthesisCoreRecord,
    MediaEpisodeSynthesisNote,
    ProfileCorpusCorrelationResult,
    ProfileDocumentOutlineResult,
    ScientificLiteratureFinding,
    SoftwareAdvisoryFinding,
    project_domain_record_to_envelope,
)
from meridian.profiles import list_builtin_profiles

_FORBIDDEN_DOMAIN_IMPORT_ROOTS: frozenset[str] = frozenset({"httpx", "xml", "mcp"})


def _build_fixture_dossier() -> tuple[EpistemicDossier, ProvenanceSpan]:
    raw_blob = b"CVE-2026-4242 affects example-lib <2.1.0; upgrade to 2.1.0 immediately."
    digest = compute_sha256_hex(raw_blob)
    receipt = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{digest}",
        sha256_hex=digest,
        size_bytes=len(raw_blob),
        media_type="text/plain",
    )
    span = ProvenanceSpan(
        artifact_uri=receipt.artifact_uri,
        artifact_sha256=digest,
        start_byte=0,
        end_byte=len(raw_blob),
    )
    claim = SynthesizedClaim(
        claim_id="CLM-01",
        statement="CVE-2026-4242 requires upgrading example-lib to 2.1.0.",
        confidence=0.95,
        provenance_spans=(span,),
    )
    verdict = FalsificationVerdict(
        claim_id="CLM-01",
        reviewer_model="anthropic:claude-sonnet-4-6",
        outcome=ClaimDisposition.SUPPORTED,
        rationale="Archived advisory text directly confirms affected range and fix.",
    )
    dossier = EpistemicDossier(
        dossier_id="DOS-DOMAIN-01",
        query="Evaluate CVE-2026-4242 impact on example-lib",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=(claim,),
        verdicts=(verdict,),
    )
    return dossier, span


def _build_default_criterion() -> DomainRubricCriterion:
    return DomainRubricCriterion(
        criterion_id="RUB-01",
        description="Require at least one high-confidence supported claim with zero refutations.",
        min_supported_claims=1,
        min_distinct_artifacts=1,
        min_confidence=0.7,
        require_zero_refuted_claims=True,
    )


def test_domain_compartment_has_zero_httpx_xml_or_mcp_imports() -> None:
    """meridian.domain remains pure and never imports httpx, xml, or mcp."""
    repo_root = Path(__file__).resolve().parents[1]
    domain_dir = ContainedPath.from_parts(repo_root, "src/meridian/domain").resolved_path
    py_files = sorted(domain_dir.glob("*.py"))
    assert len(py_files) >= 3
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".", maxsplit=1)[0] for alias in node.names}
                assert roots.isdisjoint(_FORBIDDEN_DOMAIN_IMPORT_ROOTS)
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                root = node.module.split(".", maxsplit=1)[0]
                assert root not in _FORBIDDEN_DOMAIN_IMPORT_ROOTS


def test_domain_research_profile_invariants_and_typed_outputs() -> None:
    """DomainResearchProfile enforces allowlists, distinct model families, and span closure."""
    dossier, span = _build_fixture_dossier()
    criterion = _build_default_criterion()

    profile = DomainResearchProfile(
        profile_id="software_advisory",
        kind=DomainProfileKind.SOFTWARE_ADVISORY,
        title="Software Architecture & Security Advisory Research",
        description="Evaluates CVEs, GHSA advisories, and dependency breaking changes.",
        session_ceiling=MutationPosture.READ_ONLY,
        allowed_connector_ids=("feeds", "capacities"),
        allowed_capability_names=("feeds_fetch_items", "capacities_search_objects"),
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        rubric_criteria=(criterion,),
    )
    assert profile.kind == DomainProfileKind.SOFTWARE_ADVISORY
    assert profile.default_capacities_mode == CapacitiesDraftMode.MARKDOWN_OBJECT

    with pytest.raises(ValidationError):
        DomainResearchProfile(
            profile_id="empty_connectors",
            kind=DomainProfileKind.SOFTWARE_ADVISORY,
            title="Invalid Profile",
            description="Empty connector allowlist must fail.",
            session_ceiling=MutationPosture.READ_ONLY,
            allowed_connector_ids=(),
            allowed_capability_names=("feeds_fetch_items",),
            rubric_criteria=(criterion,),
        )

    with pytest.raises(ValidationError):
        DomainResearchProfile(
            profile_id="empty_capabilities",
            kind=DomainProfileKind.SOFTWARE_ADVISORY,
            title="Invalid Profile",
            description="Empty capability allowlist must fail.",
            session_ceiling=MutationPosture.READ_ONLY,
            allowed_connector_ids=("feeds",),
            allowed_capability_names=(),
            rubric_criteria=(criterion,),
        )

    with pytest.raises(ValidationError):
        DomainResearchProfile(
            profile_id="dup_connectors",
            kind=DomainProfileKind.SOFTWARE_ADVISORY,
            title="Duplicate Connector Profile",
            description="Duplicate connector IDs must fail.",
            session_ceiling=MutationPosture.READ_ONLY,
            allowed_connector_ids=("feeds", "feeds"),
            allowed_capability_names=("feeds_fetch_items",),
            rubric_criteria=(criterion,),
        )

    finding = SoftwareAdvisoryFinding(
        finding_id="ADV-01",
        claim_id="CLM-01",
        advisory_id="CVE-2026-4242",
        package_or_component="example-lib",
        affected_version_range="<2.1.0",
        severity=AdvisorySeverity.HIGH,
        summary="Upgrade example-lib to 2.1.0.",
        remediation="Pin example-lib>=2.1.0 in pyproject.toml.",
        confidence=0.95,
        provenance_spans=(span,),
    )
    envelope = project_domain_record_to_envelope(
        finding,
        profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
    )
    rehydrated = DomainSynthesisCoreRecord.from_core_event(envelope.core_event)
    assert rehydrated.record_id == "ADV-01"
    assert rehydrated.profile_kind == DomainProfileKind.SOFTWARE_ADVISORY

    audit = DomainRubricAuditReport(
        profile_id="software_advisory",
        passed=True,
        supported_claim_count=1,
        refuted_claim_count=0,
        distinct_artifact_count=1,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="RUB-01",
                passed=True,
                detail="1 supported claim >= 1 required.",
            ),
        ),
    )
    run_result = DomainProfileRunResult(
        profile_id="software_advisory",
        profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
        dossier=dossier,
        domain_records=(finding,),
        core_envelopes=(envelope,),
        rubric_audit=audit,
    )
    assert run_result.rubric_audit.passed is True
    assert run_result.capacities_receipt is None

    unarchived_span = ProvenanceSpan(
        artifact_uri="cas://sha256/" + ("a" * 64),
        artifact_sha256="a" * 64,
        start_byte=0,
        end_byte=12,
    )
    bad_finding = SoftwareAdvisoryFinding(
        finding_id="ADV-BAD",
        claim_id="CLM-01",
        package_or_component="example-lib",
        summary="Cites unarchived artifact.",
        provenance_spans=(unarchived_span,),
    )
    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="software_advisory",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            dossier=dossier,
            domain_records=(bad_finding,),
            rubric_audit=audit,
        )


def test_personal_and_media_typed_outputs_and_closure_guards() -> None:
    """CrossContextKnowledgeNote, MediaEpisodeSynthesisNote, and audit invariants hold."""
    dossier, span = _build_fixture_dossier()

    note = CrossContextKnowledgeNote(
        note_id="NOTE-01",
        claim_id="CLM-01",
        title="Security Upgrade Follow-Up",
        synthesis_body="Cross-referenced browser tab and team thread on example-lib 2.1.0.",
        context_sources=("firefox", "discord"),
        provenance_spans=(span,),
    )
    note_env = project_domain_record_to_envelope(
        note,
        profile_kind=DomainProfileKind.PERSONAL_SYNTHESIS,
    )
    assert note_env.core_event.event_source == "meridian_profiles"

    episode_note = MediaEpisodeSynthesisNote(
        episode_note_id="MED-01",
        claim_id="CLM-01",
        feed_or_show_title="Systems Security Weekly",
        episode_title="Episode 88: CVE-2026-4242 Postmortem",
        episode_url="https://podcast.example.com/episodes/88",
        key_takeaway="Upgrade example-lib to 2.1.0 to close CVE-2026-4242.",
        provenance_spans=(span,),
    )
    ep_env = project_domain_record_to_envelope(
        episode_note,
        profile_kind=DomainProfileKind.MEDIA_FEEDS,
    )
    assert ep_env.core_event.event_discriminator == "domain_synthesis_record"

    audit = DomainRubricAuditReport(
        profile_id="media_feeds",
        passed=True,
        supported_claim_count=1,
        refuted_claim_count=0,
        distinct_artifact_count=1,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="RUB-MED-01",
                passed=True,
                detail="All media synthesis criteria satisfied.",
            ),
        ),
    )
    receipt = CapacitiesDraftPublishReceipt(
        correlation_key="cap_draft_dos_domain_01",
        space_id="space_demo",
        remote_object_id="obj_99",
        endpoint_used="/object/markdown",
        deduplicated=False,
        cas_version=1,
    )
    applied_result = DomainProfileRunResult(
        profile_id="media_feeds",
        profile_kind=DomainProfileKind.MEDIA_FEEDS,
        dossier=dossier,
        domain_records=(episode_note,),
        core_envelopes=(ep_env,),
        rubric_audit=audit,
        capacities_dry_run=False,
        capacities_receipt=receipt,
    )
    assert applied_result.capacities_receipt == receipt

    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="media_feeds",
            profile_kind=DomainProfileKind.MEDIA_FEEDS,
            dossier=dossier,
            domain_records=(note,),
            rubric_audit=audit,
        )

    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="media_feeds",
            profile_kind=DomainProfileKind.MEDIA_FEEDS,
            dossier=dossier,
            domain_records=(episode_note,),
            rubric_audit=audit,
            capacities_dry_run=True,
            capacities_receipt=receipt,
        )

    with pytest.raises(ValidationError):
        DomainRubricAuditReport(
            profile_id="media_feeds",
            passed=True,
            supported_claim_count=0,
            refuted_claim_count=1,
            distinct_artifact_count=1,
            criterion_results=(
                DomainRubricCriterionResult(
                    criterion_id="RUB-MED-01",
                    passed=False,
                    detail="Refuted claim present.",
                ),
            ),
        )


def test_negative_closure_and_envelope_projection_guards() -> None:
    """Blank allowlists, mismatched claim/SHA/bounds, and wrong profile kinds fail closed."""
    dossier, span = _build_fixture_dossier()
    criterion = _build_default_criterion()
    audit = DomainRubricAuditReport(
        profile_id="software_advisory",
        passed=True,
        supported_claim_count=1,
        refuted_claim_count=0,
        distinct_artifact_count=1,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="RUB-01",
                passed=True,
                detail="Passed.",
            ),
        ),
    )

    with pytest.raises(ValidationError):
        DomainResearchProfile(
            profile_id="blank_conn",
            kind=DomainProfileKind.SOFTWARE_ADVISORY,
            title="Blank Connector",
            description="Whitespace-only connector ID must fail.",
            session_ceiling=MutationPosture.READ_ONLY,
            allowed_connector_ids=("   ",),
            allowed_capability_names=("feeds_fetch_items",),
            rubric_criteria=(criterion,),
        )

    finding = SoftwareAdvisoryFinding(
        finding_id="ADV-02",
        claim_id="CLM-01",
        package_or_component="example-lib",
        summary="Valid finding.",
        provenance_spans=(span,),
    )
    with pytest.raises(ValueError, match="mismatches profile_kind"):
        project_domain_record_to_envelope(
            finding,
            profile_kind=DomainProfileKind.MEDIA_FEEDS,
        )

    unknown_claim_finding = SoftwareAdvisoryFinding(
        finding_id="ADV-UNKNOWN-CLM",
        claim_id="CLM-999",
        package_or_component="example-lib",
        summary="Unknown claim ID.",
        provenance_spans=(span,),
    )
    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="software_advisory",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            dossier=dossier,
            domain_records=(unknown_claim_finding,),
            rubric_audit=audit,
        )

    wrong_sha_span = ProvenanceSpan(
        artifact_uri=span.artifact_uri,
        artifact_sha256="c" * 64,
        start_byte=0,
        end_byte=10,
    )
    wrong_sha_finding = SoftwareAdvisoryFinding(
        finding_id="ADV-BAD-SHA",
        claim_id="CLM-01",
        package_or_component="example-lib",
        summary="Mismatched SHA-256.",
        provenance_spans=(wrong_sha_span,),
    )
    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="software_advisory",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            dossier=dossier,
            domain_records=(wrong_sha_finding,),
            rubric_audit=audit,
        )

    oob_span = ProvenanceSpan(
        artifact_uri=span.artifact_uri,
        artifact_sha256=span.artifact_sha256,
        start_byte=0,
        end_byte=span.end_byte + 100,
    )
    oob_finding = SoftwareAdvisoryFinding(
        finding_id="ADV-OOB",
        claim_id="CLM-01",
        package_or_component="example-lib",
        summary="Out-of-bounds span.",
        provenance_spans=(oob_span,),
    )
    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="software_advisory",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            dossier=dossier,
            domain_records=(oob_finding,),
            rubric_audit=audit,
        )

    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="mismatched_profile",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            dossier=dossier,
            domain_records=(finding,),
            rubric_audit=audit,
        )


def _assert_inv009_rubric_count_guards() -> None:
    passed_crit = DomainRubricCriterionResult(
        criterion_id="RUB-01",
        passed=True,
        detail="Criterion claimed pass.",
    )
    for bad_supported, bad_refuted, bad_artifacts in (
        (0, 0, 1),
        (1, 0, 0),
        (1, 1, 1),
    ):
        with pytest.raises(ValidationError):
            DomainRubricAuditReport(
                profile_id="software_advisory",
                passed=True,
                supported_claim_count=bad_supported,
                refuted_claim_count=bad_refuted,
                distinct_artifact_count=bad_artifacts,
                criterion_results=(passed_crit,),
            )

    failed_other = DomainRubricCriterionResult(
        criterion_id="RUB-02",
        passed=False,
        detail="Missing keyword.",
    )
    with pytest.raises(ValidationError):
        DomainRubricAuditReport(
            profile_id="software_advisory",
            passed=False,
            supported_claim_count=1,
            refuted_claim_count=1,
            distinct_artifact_count=1,
            criterion_results=(passed_crit, failed_other),
        )

    tolerant_crit = DomainRubricCriterionResult(
        criterion_id="RUB-TOL",
        passed=True,
        detail="Refutations explicitly permitted.",
        require_zero_refuted_claims=False,
    )
    tolerant_audit = DomainRubricAuditReport(
        profile_id="software_advisory",
        passed=True,
        supported_claim_count=2,
        refuted_claim_count=1,
        distinct_artifact_count=1,
        criterion_results=(tolerant_crit,),
    )
    assert tolerant_audit.passed is True


def test_inv009_allowlist_whitespace_and_rubric_count_consistency() -> None:
    """Allowlist entries reject padding whitespace and passed rubrics enforce claim counts."""
    _dossier, span = _build_fixture_dossier()
    criterion = _build_default_criterion()
    for padded_connectors, padded_caps, padded_crit_id in (
        (("feeds ",), ("feeds_fetch_items",), "RUB-01"),
        ((" feeds",), ("feeds_fetch_items",), "RUB-01"),
        (("feeds",), ("feeds_fetch_items\t",), "RUB-01"),
        (("feeds",), ("feeds_fetch_items",), " RUB-01"),
    ):
        bad_crit = criterion.model_copy(update={"criterion_id": padded_crit_id})
        with pytest.raises(ValidationError):
            DomainResearchProfile(
                profile_id="padded_profile",
                kind=DomainProfileKind.SOFTWARE_ADVISORY,
                title="Padded Allowlist Profile",
                description="Leading/trailing whitespace must be rejected.",
                session_ceiling=MutationPosture.READ_ONLY,
                allowed_connector_ids=padded_connectors,
                allowed_capability_names=padded_caps,
                rubric_criteria=(bad_crit,),
            )

    with pytest.raises(ValidationError):
        CrossContextKnowledgeNote(
            note_id="NOTE-PAD",
            claim_id="CLM-01",
            title="Padded Context Source",
            synthesis_body="Body text.",
            context_sources=("firefox ",),
            provenance_spans=(span,),
        )

    _assert_inv009_rubric_count_guards()


@given(
    same_family_pair=st.sampled_from(
        (
            ("google:gemini-3.8-flash", "google-vertex:gemini-3.8-pro"),
            ("anthropic:claude-sonnet-4-6", "anthropic:claude-opus-4-6"),
            ("openai:gpt-5", "openai-responses:o4-mini"),
        )
    ),
    zero_width_offset=st.integers(min_value=0, max_value=64),
)
def test_hypothesis_profile_rejects_same_vendor_and_empty_provenance_spans(
    same_family_pair: tuple[str, str],
    zero_width_offset: int,
) -> None:
    """Property: same-vendor synthesizer/falsifier pairs and zero-width spans always fail."""
    synth_model, fals_model = same_family_pair
    criterion = _build_default_criterion()
    with pytest.raises(ValidationError):
        DomainResearchProfile(
            profile_id="same_vendor",
            kind=DomainProfileKind.SOFTWARE_ADVISORY,
            title="Same Vendor Profile",
            description="Must reject non-distinct model families.",
            session_ceiling=MutationPosture.READ_ONLY,
            allowed_connector_ids=("feeds",),
            allowed_capability_names=("feeds_fetch_items",),
            synthesizer_model=synth_model,
            falsifier_model=fals_model,
            rubric_criteria=(criterion,),
        )

    empty_span = ProvenanceSpan(
        artifact_uri="cas://sha256/" + ("b" * 64),
        artifact_sha256="b" * 64,
        start_byte=zero_width_offset,
        end_byte=zero_width_offset,
    )
    with pytest.raises(ValidationError):
        SoftwareAdvisoryFinding(
            finding_id="ADV-EMPTY-SPAN",
            claim_id="CLM-01",
            package_or_component="example-lib",
            summary="Empty byte span must fail.",
            provenance_spans=(empty_span,),
        )


def test_inv015_inv016_s3_provenance_and_builtin_daily_note_defaults() -> None:
    """Built-in profiles default to DAILY_NOTE_APPEND and DomainProfileRunResult closes on s3://."""
    profiles = list_builtin_profiles()
    assert len(profiles) == 4
    for profile in profiles:
        assert profile.default_capacities_mode == CapacitiesDraftMode.DAILY_NOTE_APPEND
        assert "capacities_list_spaces" in profile.allowed_capability_names
        assert "capacities_list_structures" in profile.allowed_capability_names

    raw_blob = b"S3 archived CVE-2026-8888 advisory payload for provenance closure."
    digest = compute_sha256_hex(raw_blob)
    s3_uri = f"s3://meridian-sor-lake/bedrock/sha256/{digest[:2]}/{digest}"
    s3_receipt = ArtifactWriteReceipt(
        artifact_uri=s3_uri,
        sha256_hex=digest,
        size_bytes=len(raw_blob),
        media_type="text/plain",
    )
    s3_span = ProvenanceSpan(
        artifact_uri=s3_uri,
        artifact_sha256=digest,
        start_byte=0,
        end_byte=len(raw_blob),
    )
    dossier = EpistemicDossier(
        dossier_id="DOS-S3-01",
        query="Verify s3:// provenance span closure",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(s3_receipt,),
        claims=(
            SynthesizedClaim(
                claim_id="CLM-S3-01",
                statement="CVE-2026-8888 mitigated in release 2.0.0.",
                confidence=0.93,
                provenance_spans=(s3_span,),
            ),
        ),
        verdicts=(
            FalsificationVerdict(
                claim_id="CLM-S3-01",
                reviewer_model="anthropic:claude-sonnet-4-6",
                outcome=ClaimDisposition.SUPPORTED,
                rationale="Verified against S3 artifact blob.",
            ),
        ),
    )
    finding = SoftwareAdvisoryFinding(
        finding_id="ADV-S3-01",
        claim_id="CLM-S3-01",
        advisory_id="CVE-2026-8888",
        package_or_component="meridian_software_advisory",
        severity=AdvisorySeverity.HIGH,
        summary="CVE-2026-8888 mitigated in release 2.0.0.",
        confidence=0.93,
        provenance_spans=(s3_span,),
    )
    audit = DomainRubricAuditReport(
        profile_id="software_advisory",
        passed=True,
        supported_claim_count=1,
        refuted_claim_count=0,
        distinct_artifact_count=1,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="advisory_provenance_and_consensus",
                passed=True,
                detail="Passed S3 provenance audit.",
            ),
        ),
    )
    res = DomainProfileRunResult(
        profile_id="software_advisory",
        profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
        dossier=dossier,
        domain_records=(finding,),
        rubric_audit=audit,
    )
    assert res.domain_records[0].provenance_spans[0].artifact_uri == s3_uri


def test_inv017_inv018_resolve_effective_profile_and_agent_timeout_bounds() -> None:
    """DomainResearchProfile bounds agent_timeout_sec and enforces INV-003 overrides."""
    builtins = list_builtin_profiles()
    for builtin in builtins:
        assert builtin.timeout_sec == 30
        assert builtin.agent_timeout_sec == 120

    base = builtins[0]
    unchanged = resolve_effective_profile(base)
    assert unchanged == base

    overridden = resolve_effective_profile(
        base,
        synthesizer_model="antigravity:claude-sonnet-5-5-low",
        falsifier_model="google:gemini-3.8-flash",
        agent_timeout_sec=240,
    )
    assert overridden.synthesizer_model == "antigravity:claude-sonnet-5-5-low"
    assert overridden.falsifier_model == "google:gemini-3.8-flash"
    assert overridden.agent_timeout_sec == 240
    assert overridden.timeout_sec == 30

    for bad_agent_timeout in (
        0,
        MIN_AGENT_TURN_TIMEOUT_SEC - 1,
        MAX_AGENT_TURN_TIMEOUT_SEC + 1,
        601,
    ):
        with pytest.raises(ValidationError):
            resolve_effective_profile(base, agent_timeout_sec=bad_agent_timeout)

    for bad_synth, bad_fals in (
        ("google:gemini-3.8-flash", "google:gemini-3.8-pro"),
        ("antigravity:gemini-3.8-flash", "google:gemini-3.8-pro"),
        ("antigravity:claude-sonnet-5-5-low", "anthropic:claude-sonnet-4-6"),
        (None, "antigravity:gemini-3.8-flash"),
    ):
        with pytest.raises(ValueError, match="distinct synthesizer and falsifier model families"):
            resolve_effective_profile(
                base,
                synthesizer_model=bad_synth,
                falsifier_model=bad_fals,
            )


@given(
    distinct_pair=st.sampled_from(
        (
            ("antigravity:claude-sonnet-5-5-low", "google:gemini-3.8-flash"),
            ("openai:gpt-5", "google-vertex:gemini-3.8-pro"),
            ("mistral:mistral-large-latest", "anthropic:claude-sonnet-4-6"),
            ("google:gemini-3.8-flash", "antigravity:claude-sonnet-5-5-low"),
        )
    ),
    same_pair=st.sampled_from(
        (
            ("antigravity:gemini-3.8-flash", "google:gemini-3.8-flash"),
            ("google:gemini-3.8-flash", "google-gla:gemini-3.8-pro"),
            ("antigravity:claude-sonnet-5-5-low", "anthropic:claude-opus-4-6"),
            ("openai:gpt-5", "openai-responses:o4-mini"),
        )
    ),
    agent_timeout=st.integers(
        min_value=MIN_AGENT_TURN_TIMEOUT_SEC,
        max_value=MAX_AGENT_TURN_TIMEOUT_SEC,
    ),
)
def test_hypothesis_inv017_resolve_effective_profile_cross_family_and_timeout(
    distinct_pair: tuple[str, str],
    same_pair: tuple[str, str],
    agent_timeout: int,
) -> None:
    """Property: resolve_effective_profile admits distinct families and rejects same-family."""
    base = list_builtin_profiles()[0]
    ok_synth, ok_fals = distinct_pair
    resolved = resolve_effective_profile(
        base,
        synthesizer_model=ok_synth,
        falsifier_model=ok_fals,
        agent_timeout_sec=agent_timeout,
    )
    assert resolved.synthesizer_model == ok_synth
    assert resolved.falsifier_model == ok_fals
    assert resolved.agent_timeout_sec == agent_timeout
    assert 1 <= resolved.timeout_sec <= 30

    bad_synth, bad_fals = same_pair
    with pytest.raises(ValueError):
        resolve_effective_profile(
            base,
            synthesizer_model=bad_synth,
            falsifier_model=bad_fals,
            agent_timeout_sec=agent_timeout,
        )


def _build_mixed_verdict_dossier(
    outcomes: tuple[tuple[str, ClaimDisposition], ...],
) -> tuple[EpistemicDossier, ProvenanceSpan]:
    raw_blob = b"Archived multi-claim advisory text for INV-PROJ-002 closure tests."
    digest = compute_sha256_hex(raw_blob)
    receipt = ArtifactWriteReceipt(
        artifact_uri=f"cas://sha256/{digest}",
        sha256_hex=digest,
        size_bytes=len(raw_blob),
        media_type="text/plain",
    )
    span = ProvenanceSpan(
        artifact_uri=receipt.artifact_uri,
        artifact_sha256=digest,
        start_byte=0,
        end_byte=len(raw_blob),
    )
    claims = tuple(
        SynthesizedClaim(
            claim_id=cid,
            statement=f"Statement for {cid} grounded in advisory.",
            confidence=0.9,
            provenance_spans=(span,),
        )
        for cid, _ in outcomes
    )
    verdicts = tuple(
        FalsificationVerdict(
            claim_id=cid,
            reviewer_model="anthropic:claude-sonnet-4-6",
            outcome=disp,
            rationale=f"Outcome {disp.value} for {cid}.",
        )
        for cid, disp in outcomes
    )
    dossier = EpistemicDossier(
        dossier_id="DOS-PROJ-002",
        query="Verify INV-PROJ-002 run result closure",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=claims,
        verdicts=verdicts,
    )
    return dossier, span


def _assert_inv_proj_002_verdict_and_count_rejections(
    mixed_dossier: EpistemicDossier,
    span: ProvenanceSpan,
) -> None:
    sup_finding = SoftwareAdvisoryFinding(
        finding_id="ADV-SUP",
        claim_id="CLM-SUP",
        package_or_component="example-lib",
        summary="Supported claim finding.",
        provenance_spans=(span,),
    )
    passed_audit = DomainRubricAuditReport(
        profile_id="software_advisory",
        passed=True,
        supported_claim_count=1,
        refuted_claim_count=0,
        distinct_artifact_count=1,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="RUB-01",
                passed=True,
                detail="1 supported claim.",
                require_zero_refuted_claims=False,
            ),
        ),
    )
    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="software_advisory",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            dossier=mixed_dossier,
            domain_records=(),
            rubric_audit=passed_audit,
        )

    mismatch_count_audit = DomainRubricAuditReport(
        profile_id="software_advisory",
        passed=False,
        supported_claim_count=2,
        refuted_claim_count=1,
        distinct_artifact_count=1,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="RUB-01",
                passed=False,
                detail="Refuted claim present.",
            ),
        ),
    )
    with pytest.raises(ValidationError):
        DomainProfileRunResult(
            profile_id="software_advisory",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            dossier=mixed_dossier,
            domain_records=(sup_finding,),
            rubric_audit=mismatch_count_audit,
        )

    failed_one_sup_audit = DomainRubricAuditReport(
        profile_id="software_advisory",
        passed=False,
        supported_claim_count=1,
        refuted_claim_count=1,
        distinct_artifact_count=1,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="RUB-01",
                passed=False,
                detail="Refuted claim blocked pass.",
            ),
        ),
    )
    for bad_cid in ("CLM-CON", "CLM-REF"):
        leaked = SoftwareAdvisoryFinding(
            finding_id=f"ADV-{bad_cid}",
            claim_id=bad_cid,
            package_or_component="example-lib",
            summary="Non-supported claim must never enter domain_records.",
            provenance_spans=(span,),
        )
        with pytest.raises(ValidationError):
            DomainProfileRunResult(
                profile_id="software_advisory",
                profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
                dossier=mixed_dossier,
                domain_records=(leaked,),
                rubric_audit=failed_one_sup_audit,
            )


def test_inv_proj_002_domain_run_result_zero_supported_and_verdict_closure() -> None:
    """DomainProfileRunResult allows empty diagnostic records and enforces SUPPORTED closure."""
    zero_sup_dossier, span = _build_mixed_verdict_dossier(
        (
            ("CLM-CON", ClaimDisposition.CONTESTED),
            ("CLM-REF", ClaimDisposition.REFUTED),
        )
    )
    zero_sup_audit = DomainRubricAuditReport(
        profile_id="software_advisory",
        passed=False,
        supported_claim_count=0,
        refuted_claim_count=1,
        distinct_artifact_count=1,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="RUB-01",
                passed=False,
                detail="Zero supported claims.",
            ),
        ),
    )
    diag_result = DomainProfileRunResult(
        profile_id="software_advisory",
        profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
        dossier=zero_sup_dossier,
        domain_records=(),
        core_envelopes=(),
        rubric_audit=zero_sup_audit,
    )
    assert diag_result.domain_records == ()
    assert diag_result.core_envelopes == ()
    assert len(diag_result.dossier.claims) == 2

    mixed_dossier, mixed_span = _build_mixed_verdict_dossier(
        (
            ("CLM-SUP", ClaimDisposition.SUPPORTED),
            ("CLM-CON", ClaimDisposition.CONTESTED),
            ("CLM-REF", ClaimDisposition.REFUTED),
        )
    )
    _assert_inv_proj_002_verdict_and_count_rejections(mixed_dossier, mixed_span)
    _ = span


def test_inv_bib_003_scientific_literature_schema_and_rubric_report() -> None:
    """ScientificLiteratureFinding projects to Alloy envelope and enforces secondary rubric."""
    dossier, span = _build_fixture_dossier()
    lit_finding = ScientificLiteratureFinding(
        finding_id="LIT-01",
        claim_id="CLM-01",
        primary_doi="10.1038/s41586-026-00001-1",
        arxiv_id="2405.12345",
        citation_status=UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT,
        summary="Open-access full text confirms primary experimental measurement.",
        confidence=0.96,
        provenance_spans=(span,),
    )
    env = project_domain_record_to_envelope(
        lit_finding,
        profile_kind=DomainProfileKind.SCIENTIFIC_LITERATURE,
    )
    rehydrated = DomainSynthesisCoreRecord.from_core_event(env.core_event)
    assert rehydrated.record_id == "LIT-01"
    assert rehydrated.profile_kind == DomainProfileKind.SCIENTIFIC_LITERATURE

    crit = DomainRubricCriterion(
        criterion_id="RUB-LIT-01",
        description="Require zero unverified secondary citations.",
        require_zero_unverified_secondary_citations=True,
    )
    assert crit.require_zero_unverified_secondary_citations is True

    valid_audit = DomainRubricAuditReport(
        profile_id="scientific_literature",
        passed=True,
        supported_claim_count=1,
        refuted_claim_count=0,
        distinct_artifact_count=1,
        unverified_secondary_citation_count=0,
        criterion_results=(
            DomainRubricCriterionResult(
                criterion_id="RUB-LIT-01",
                passed=True,
                detail="All secondary citations verified.",
                require_zero_unverified_secondary_citations=True,
            ),
        ),
    )
    run_res = DomainProfileRunResult(
        profile_id="scientific_literature",
        profile_kind=DomainProfileKind.SCIENTIFIC_LITERATURE,
        dossier=dossier,
        domain_records=(lit_finding,),
        core_envelopes=(env,),
        rubric_audit=valid_audit,
    )
    round_tripped = DomainProfileRunResult.model_validate_json(run_res.model_dump_json())
    assert isinstance(round_tripped.domain_records[0], ScientificLiteratureFinding)
    assert round_tripped.domain_records[0].primary_doi == "10.1038/s41586-026-00001-1"

    with pytest.raises(ValidationError):
        DomainRubricAuditReport(
            profile_id="scientific_literature",
            passed=True,
            supported_claim_count=1,
            refuted_claim_count=0,
            distinct_artifact_count=1,
            unverified_secondary_citation_count=1,
            criterion_results=(
                DomainRubricCriterionResult(
                    criterion_id="RUB-LIT-01",
                    passed=True,
                    detail="Contradictory pass with unverified secondary citation.",
                    require_zero_unverified_secondary_citations=True,
                ),
            ),
        )


def test_profile_graph_outline_and_correlation_schemas() -> None:
    """ProfileDocumentOutlineResult and ProfileCorpusCorrelationResult enforce closure laws."""
    from augur.compiler import CorpusCorrelationReport
    from augur.domain import (
        ArtifactSourceClass,
        CompiledDocumentGraph,
        FactNode,
        FactSubtype,
        SectionNode,
        derive_graph_node_id,
    )

    default_crit = _build_default_criterion()
    assert default_crit.min_independent_root_witnesses == 1
    assert default_crit.require_preserved_scope_modifiers is True
    with pytest.raises(ValidationError):
        DomainRubricCriterion(
            criterion_id="RUB-BAD-WITNESS",
            description="Zero root witnesses must fail.",
            min_independent_root_witnesses=0,
        )

    dossier, span = _build_fixture_dossier()
    receipt = dossier.archived_artifacts[0]
    root_sec = SectionNode(
        node_id=derive_graph_node_id(
            kind="section",
            subtype="document_root",
            canonical_key="0:0:root",
            doc_sha256=receipt.sha256_hex,
        ),
        doc_sha256=receipt.sha256_hex,
        subtype="document_root",
        heading="Advisory Root",
        depth=0,
        ordinal=0,
        artifact_class=ArtifactSourceClass.NORMATIVE_STANDARD,
        provenance_spans=(span,),
    )
    compiled = CompiledDocumentGraph(
        graph_namespace="meridian_software_advisory",
        doc_sha256=receipt.sha256_hex,
        nodes=(root_sec,),
    )
    outline_res = ProfileDocumentOutlineResult(
        profile_id="software_advisory",
        graph_namespace="meridian_software_advisory",
        doc_sha256=receipt.sha256_hex,
        subgraph_receipt=receipt,
        compiled_graph=compiled,
        rendered_outline="# Advisory Root [section:document_root]",
    )
    assert (
        ProfileDocumentOutlineResult.model_validate_json(outline_res.model_dump_json()).doc_sha256
        == receipt.sha256_hex
    )
    with pytest.raises(ValidationError):
        ProfileDocumentOutlineResult(
            profile_id="software_advisory",
            graph_namespace="wrong_namespace",
            doc_sha256=receipt.sha256_hex,
            subgraph_receipt=receipt,
            compiled_graph=compiled,
            rendered_outline="# Advisory Root",
        )

    fact = FactNode(
        node_id=derive_graph_node_id(
            kind="fact",
            subtype="vetted_consensus",
            canonical_key="fact_01",
            doc_sha256=None,
        ),
        subtype=FactSubtype.VETTED_CONSENSUS,
        canonical_outline="CVE-2026-4242 requires upgrading example-lib to 2.1.0.",
        independent_root_witness_count=2,
        supporting_artifact_count=2,
        vetting_rationale="Corroborated across two advisories.",
        provenance_spans=(span,),
    )
    finding = SoftwareAdvisoryFinding(
        finding_id="ADV-FACT-01",
        claim_id=fact.node_id,
        package_or_component="example-lib",
        summary="CVE-2026-4242 requires upgrading example-lib to 2.1.0.",
        provenance_spans=(span,),
    )
    env = project_domain_record_to_envelope(
        finding,
        profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
    )
    corr_report = CorpusCorrelationReport(
        graph_namespace="meridian_software_advisory",
        correlated_doc_count=2,
        overlay_version=1,
        promoted_facts=(fact,),
    )
    corr_res = ProfileCorpusCorrelationResult(
        profile_id="software_advisory",
        profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
        graph_namespace="meridian_software_advisory",
        correlation_report=corr_report,
        admitted_facts=(fact,),
        inherited_scopes_by_fact={fact.node_id: ("[scope:limitation: < 2.1.0]",)},
        domain_records=(finding,),
        core_envelopes=(env,),
        rubric_passed=True,
    )
    round_corr = ProfileCorpusCorrelationResult.model_validate_json(corr_res.model_dump_json())
    assert round_corr.inherited_scopes_by_fact[fact.node_id] == ("[scope:limitation: < 2.1.0]",)

    with pytest.raises(ValidationError):
        ProfileCorpusCorrelationResult(
            profile_id="software_advisory",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            graph_namespace="meridian_software_advisory",
            correlation_report=corr_report,
            admitted_facts=(),
            domain_records=(),
            rubric_passed=True,
        )
    with pytest.raises(ValidationError):
        ProfileCorpusCorrelationResult(
            profile_id="software_advisory",
            profile_kind=DomainProfileKind.SOFTWARE_ADVISORY,
            graph_namespace="meridian_software_advisory",
            correlation_report=corr_report,
            admitted_facts=(fact,),
            domain_records=(),
            rubric_passed=False,
        )
