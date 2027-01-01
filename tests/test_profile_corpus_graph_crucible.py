"""Hermetic 5-document crucible and Hypothesis SCOPED_BY suite (INV-MRD-GRAPH-001..003)."""

import io
import json
from pathlib import Path

import httpx
import pytest
from augur.compiler import (
    CorpusCorrelationReport,
    DeterministicRuleClusterAdjudicator,
)
from augur.domain import (
    EdgeKind,
    FactNode,
    FactSubtype,
    ScopeNode,
    ScopeSubtypeLiteral,
    derive_graph_node_id,
)
from bedrock.aws import AwsDynamoS3CorpusGraph
from bedrock.domain import ProvenanceSpan, compute_sha256_hex
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteCorpusGraph, LocalSqliteStateStore
from hypothesis import given
from hypothesis import strategies as st
from jezz.guards import ContainedPath, read_bounded_text
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult

from meridian.connectors import BibliographicConnectorConfig, BibliographicRegistryConnector
from meridian.domain import (
    CrossContextKnowledgeNote,
    DomainProfileKind,
    DomainRubricCriterion,
    DomainSynthesisCoreRecord,
    MediaEpisodeSynthesisNote,
    ProfileCorpusCorrelationResult,
    ProfileDocumentOutlineResult,
    ScientificLiteratureFinding,
    SoftwareAdvisoryFinding,
)
from meridian.gateway import (
    MeridianCliDependencies,
    MeridianMcpDependencies,
    atomic_write_contained_text,
    build_meridian_mcp_server,
    resolve_meridian_bedrock_ports,
    run_meridian_cli,
)
from meridian.profiles import (
    MEDIA_FEEDS_PROFILE,
    PERSONAL_SYNTHESIS_PROFILE,
    SCIENTIFIC_LITERATURE_PROFILE,
    SOFTWARE_ADVISORY_PROFILE,
    ProfileGraphDeps,
    compile_profile_document,
    correlate_profile_corpus,
    inspect_profile_document_outline,
    list_builtin_profiles,
    project_fact_to_domain_record,
)

_BEDROCK_MANIFEST_TOML: str = (
    'schema_version = "1.0"\n'
    'aws_region = "us-east-1"\n'
    "timeout_sec = 12\n\n"
    "[lake]\n"
    'bucket_name = "meridian-graph-lake"\n'
    'key_prefix = "meridian"\n'
    "enforce_public_access_block = true\n"
    "enforce_versioning = true\n"
    'sse_algorithm = "AES256"\n\n'
    "[state]\n"
    'table_name = "meridian_graph_state"\n'
    'billing_mode = "PAY_PER_REQUEST"\n'
    "deletion_protection = true\n\n"
    "[index]\n"
    'storage_uri = "s3://meridian-graph-lake/lancedb"\n'
    'table_name = "meridian_passages"\n'
)


def _read_crucible_fixture(filename: str) -> bytes:
    fixtures_root = ContainedPath.from_parts(
        Path(__file__).resolve().parent,
        "fixtures/crucible",
    ).resolved_path
    file_cp = ContainedPath.from_parts(fixtures_root, filename)
    return read_bounded_text(file_cp).encode("utf-8")


def _build_local_graph_deps(tmp_path: Path, subdir: str) -> ProfileGraphDeps:
    base = ContainedPath.from_parts(tmp_path, subdir).resolved_path
    lake = LocalCasArtifactLake(ContainedPath.from_parts(base, "lake"))
    state_db = ContainedPath.from_parts(base, "state.db")
    state = LocalSqliteStateStore(state_db)
    graph = LocalSqliteCorpusGraph(state_db, lake)
    index = LanceHybridIndex(ContainedPath.from_parts(base, "lance"), artifact_lake=lake)
    return ProfileGraphDeps(
        artifact_lake=lake,
        state_store=state,
        corpus_graph=graph,
        hybrid_index=index,
    )


async def _assert_doc01_media_feeds_compilation(tmp_path: Path) -> None:
    deps = _build_local_graph_deps(tmp_path, "doc01_media")
    raw = _read_crucible_fixture("doc01_corvette_z06_lt6.md")
    compiled_res = await compile_profile_document(
        MEDIA_FEEDS_PROFILE,
        raw,
        deps=deps,
        title_hint="Corvette Z06 LT6 Technical Dossier",
    )
    assert compiled_res.profile_id == "media_feeds"
    assert compiled_res.graph_namespace == "meridian_media_feeds"
    for token in ("670 hp", "460 lb-ft", "8600 rpm", "1.2g", "[scope:"):
        assert token in compiled_res.rendered_outline

    offline_outline = inspect_profile_document_outline(
        MEDIA_FEEDS_PROFILE,
        compiled_res.doc_sha256,
        corpus_graph=deps.corpus_graph,
    )
    assert offline_outline == compiled_res.rendered_outline

    corr_res = await correlate_profile_corpus(
        MEDIA_FEEDS_PROFILE,
        (compiled_res.doc_sha256,),
        deps=deps,
    )
    assert corr_res.rubric_passed is True
    assert len(corr_res.domain_records) == len(corr_res.admitted_facts)
    assert len(corr_res.core_envelopes) == len(corr_res.domain_records)
    notes = [r for r in corr_res.domain_records if isinstance(r, MediaEpisodeSynthesisNote)]
    assert len(notes) == len(corr_res.domain_records)
    assert any("[scope:" in n.key_takeaway for n in notes)


async def _assert_doc02_and_doc04_profile_compilations(tmp_path: Path) -> None:
    deps_adv = _build_local_graph_deps(tmp_path, "doc02_adv")
    res_doc2 = await compile_profile_document(
        SOFTWARE_ADVISORY_PROFILE,
        _read_crucible_fixture("doc02_rfc9000_quic.txt"),
        deps=deps_adv,
        title_hint="RFC 9000 QUIC",
    )
    assert res_doc2.graph_namespace == "meridian_software_advisory"
    assert "QUIC" in res_doc2.rendered_outline
    corr_doc2 = await correlate_profile_corpus(
        SOFTWARE_ADVISORY_PROFILE,
        (res_doc2.doc_sha256,),
        deps=deps_adv,
    )
    assert corr_doc2.rubric_passed is True
    adv_records = [r for r in corr_doc2.domain_records if isinstance(r, SoftwareAdvisoryFinding)]
    assert len(adv_records) == len(corr_doc2.admitted_facts)
    assert any("[scope:" in r.summary for r in adv_records)

    deps_sci = _build_local_graph_deps(tmp_path, "doc04_sci")
    res_doc4 = await compile_profile_document(
        SCIENTIFIC_LITERATURE_PROFILE,
        _read_crucible_fixture("doc04_arxiv_2605_07723_hallucinated_citations.md"),
        deps=deps_sci,
        title_hint="arXiv:2605.07723",
    )
    assert "128,193" in res_doc4.rendered_outline
    assert "46%" in res_doc4.rendered_outline
    corr_doc4 = await correlate_profile_corpus(
        SCIENTIFIC_LITERATURE_PROFILE,
        (res_doc4.doc_sha256,),
        deps=deps_sci,
    )
    assert corr_doc4.rubric_passed is True
    sci_records = [
        r for r in corr_doc4.domain_records if isinstance(r, ScientificLiteratureFinding)
    ]
    assert len(sci_records) == len(corr_doc4.admitted_facts)
    assert any(r.arxiv_id == "2605.07723" for r in sci_records)
    assert any(r.primary_doi == "10.1038/s41586-026-11457-9" for r in sci_records)
    assert any("[scope:" in r.summary for r in sci_records)


async def test_crucible_doc01_doc02_doc04_compile_outline_and_typed_records(
    tmp_path: Path,
) -> None:
    """DOC-01, DOC-02, and DOC-04 compile outlines and typed records across domain profiles."""
    await _assert_doc01_media_feeds_compilation(tmp_path)
    await _assert_doc02_and_doc04_profile_compilations(tmp_path)
    with pytest.raises(ValueError, match="not found"):
        inspect_profile_document_outline(
            MEDIA_FEEDS_PROFILE,
            "a" * 64,
            corpus_graph=_build_local_graph_deps(tmp_path, "empty_graph").corpus_graph,
        )


async def test_personal_synthesis_zero_bibliographic_egress_with_http_trap(
    tmp_path: Path,
) -> None:
    """personal_synthesis emits zero outbound HTTP calls even with a bibliographic HTTP trap."""
    trap_hits: list[str] = []

    def _trap_handler(request: httpx.Request) -> httpx.Response:
        trap_hits.append(str(request.url))
        msg = f"Unexpected outbound bibliographic request: {request.url}"
        raise AssertionError(msg)

    base_deps = _build_local_graph_deps(tmp_path, "personal_zero_egress")
    bib_cfg = BibliographicConnectorConfig(polite_mailto="trap@example.org")
    async with httpx.AsyncClient(transport=httpx.MockTransport(_trap_handler)) as trap_http:
        bib_conn = BibliographicRegistryConnector(bib_cfg, http_client=trap_http)
        deps = base_deps.model_copy(
            update={
                "connectors": (bib_conn,),
                "bibliographic_config": bib_cfg,
                "bibliographic_http_client": trap_http,
            }
        )
        doc4_res = await compile_profile_document(
            PERSONAL_SYNTHESIS_PROFILE,
            _read_crucible_fixture("doc04_arxiv_2605_07723_hallucinated_citations.md"),
            deps=deps,
        )
        corr_res = await correlate_profile_corpus(
            PERSONAL_SYNTHESIS_PROFILE,
            (doc4_res.doc_sha256,),
            deps=deps,
        )
        assert trap_hits == []
        assert corr_res.rubric_passed is True
        notes = [r for r in corr_res.domain_records if isinstance(r, CrossContextKnowledgeNote)]
        assert len(notes) == len(corr_res.admitted_facts)
        assert "bibliographic" not in notes[0].context_sources


def _assert_doc03_doc05_fusion_undercut_and_scopes(
    corr: ProfileCorpusCorrelationResult,
) -> None:
    rep: CorpusCorrelationReport = corr.correlation_report
    same_edges = [e for e in rep.overlay_edges if e.edge_kind == EdgeKind.SAME_ENTITY_AS]
    assert len(same_edges) >= 4
    undercut_edges = [
        e
        for e in rep.overlay_edges
        if e.edge_kind in {EdgeKind.UNDERCUTS_WARRANT, EdgeKind.REBUTS_CLAIM}
    ]
    assert len(undercut_edges) >= 1

    contested = [f for f in rep.promoted_facts if f.subtype == FactSubtype.CONTESTED_DISPUTE]
    assert len(contested) >= 1
    assert any(
        "<50%" in f.canonical_outline.lower() or "49%" in f.canonical_outline.lower()
        for f in contested
    )
    admitted_ids = {f.node_id for f in corr.admitted_facts}
    for c_fact in contested:
        assert c_fact.node_id not in admitted_ids
        c_scopes = corr.inherited_scopes_by_fact.get(c_fact.node_id, ())
        assert any(
            "appropriations" in sc.lower() or "facts and circumstances" in sc.lower()
            for sc in c_scopes
        )


async def test_crucible_five_document_profiles_and_doc03_doc05_correlation(
    tmp_path: Path,
) -> None:
    """DOC-03 <-> DOC-05 fuses entities, contracts shared citations, and undercuts <50% rule."""
    deps = _build_local_graph_deps(tmp_path, "doc03_doc05_crucible")
    doc3 = await compile_profile_document(
        SOFTWARE_ADVISORY_PROFILE,
        _read_crucible_fixture("doc03_propublica_501c4_dark_money.md"),
        deps=deps,
    )
    doc5 = await compile_profile_document(
        SOFTWARE_ADVISORY_PROFILE,
        _read_crucible_fixture("doc05_crs_r40183_501c4_campaign_activity.md"),
        deps=deps,
    )
    corr = await correlate_profile_corpus(
        SOFTWARE_ADVISORY_PROFILE,
        (doc3.doc_sha256, doc5.doc_sha256),
        deps=deps,
        adjudicator=DeterministicRuleClusterAdjudicator(),
    )
    assert corr.rubric_passed is True
    assert len(corr.admitted_facts) >= 1
    assert len(corr.domain_records) == len(corr.admitted_facts)
    assert len(corr.core_envelopes) == len(corr.domain_records)
    _assert_doc03_doc05_fusion_undercut_and_scopes(corr)

    strict_two_witness_profile = SOFTWARE_ADVISORY_PROFILE.model_copy(
        update={
            "rubric_criteria": (
                DomainRubricCriterion(
                    criterion_id="two_independent_witnesses",
                    description="Require at least two independent contracted root witnesses.",
                    min_independent_root_witnesses=2,
                    require_preserved_scope_modifiers=True,
                ),
            )
        }
    )
    corr_two = await correlate_profile_corpus(
        strict_two_witness_profile,
        (doc3.doc_sha256, doc5.doc_sha256),
        deps=deps,
        adjudicator=DeterministicRuleClusterAdjudicator(),
    )
    assert corr_two.rubric_passed is True
    assert all(f.subtype == FactSubtype.VETTED_CONSENSUS for f in corr_two.admitted_facts)
    assert any("form 990" in f.canonical_outline.lower() for f in corr_two.admitted_facts)

    with pytest.raises(ValueError, match="rubric"):
        await correlate_profile_corpus(
            strict_two_witness_profile,
            (doc3.doc_sha256,),
            deps=deps,
        )
    diag_single = await correlate_profile_corpus(
        strict_two_witness_profile,
        (doc3.doc_sha256,),
        deps=deps,
        require_rubric_pass=False,
    )
    assert diag_single.rubric_passed is False
    assert diag_single.admitted_facts == ()
    assert diag_single.domain_records == ()


async def test_gateway_bedrock_graph_ports_cli_and_mcp_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway wires CorpusGraphPort locally/AWS and exposes compile/outline/correlate CLI & MCP."""
    ws = ContainedPath.from_parts(tmp_path, "gw_graph_ws").resolved_path
    offline_ports = resolve_meridian_bedrock_ports(ws)
    assert isinstance(offline_ports.corpus_graph, LocalSqliteCorpusGraph)

    atomic_write_contained_text(
        ContainedPath.from_parts(ws, "bedrock.toml"),
        _BEDROCK_MANIFEST_TOML,
    )
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr("lancedb.connect", lambda _uri, **_kw: object())
        aws_ports = resolve_meridian_bedrock_ports(ws, cli_manifest_rel="bedrock.toml")
        assert isinstance(aws_ports.corpus_graph, AwsDynamoS3CorpusGraph)

    doc1_cp = ContainedPath.from_parts(ws, "docs/doc01.md")
    atomic_write_contained_text(
        doc1_cp,
        _read_crucible_fixture("doc01_corvette_z06_lt6.md").decode("utf-8"),
    )
    out_cmp, err_cmp = io.StringIO(), io.StringIO()
    rc_cmp = run_meridian_cli(
        ("compile-document", "--profile", "media_feeds", "--input", "docs/doc01.md"),
        stdout=out_cmp,
        stderr=err_cmp,
        workspace_root=ws,
        deps=MeridianCliDependencies(),
    )
    assert rc_cmp == 0, err_cmp.getvalue()
    parsed_cmp = ProfileDocumentOutlineResult.model_validate_json(out_cmp.getvalue())
    assert "670 hp" in parsed_cmp.rendered_outline

    await _assert_cli_and_mcp_outline_and_correlation(ws, parsed_cmp.doc_sha256)


async def _assert_cli_and_mcp_outline_and_correlation(ws: Path, doc_sha256: str) -> None:
    out_json, err_json = io.StringIO(), io.StringIO()
    rc_json = run_meridian_cli(
        ("inspect-outline", "--profile", "media_feeds", "--doc-sha256", doc_sha256),
        stdout=out_json,
        stderr=err_json,
        workspace_root=ws,
    )
    assert rc_json == 0 and "670 hp" in out_json.getvalue()

    out_md, err_md = io.StringIO(), io.StringIO()
    rc_md = run_meridian_cli(
        (
            "inspect-outline",
            "--profile",
            "media_feeds",
            "--doc-sha256",
            doc_sha256,
            "--format",
            "markdown",
        ),
        stdout=out_md,
        stderr=err_md,
        workspace_root=ws,
    )
    assert rc_md == 0 and "670 hp" in out_md.getvalue()

    out_cor, err_cor = io.StringIO(), io.StringIO()
    rc_cor = run_meridian_cli(
        ("correlate-corpus", "--profile", "media_feeds", "--doc-sha256", doc_sha256),
        stdout=out_cor,
        stderr=err_cor,
        workspace_root=ws,
    )
    assert rc_cor == 0, err_cor.getvalue()
    parsed_cor = ProfileCorpusCorrelationResult.model_validate_json(out_cor.getvalue())
    assert parsed_cor.rubric_passed is True

    out_esc, err_esc = io.StringIO(), io.StringIO()
    rc_esc = run_meridian_cli(
        ("compile-document", "--profile", "media_feeds", "--input", "../escape.md"),
        stdout=out_esc,
        stderr=err_esc,
        workspace_root=ws,
    )
    assert rc_esc == 1 and "meridian error:" in err_esc.getvalue()

    server = build_meridian_mcp_server(ws, runtime_deps=MeridianMcpDependencies())
    tool_names = {t.name for t in await server.list_tools()}
    assert {
        "meridian_compile_document",
        "meridian_inspect_outline",
        "meridian_correlate_profile_corpus",
    }.issubset(tool_names)

    mcp_cmp = await server.call_tool(
        "meridian_compile_document",
        {"profile_id": "media_feeds", "input_path": "docs/doc01.md"},
    )
    assert isinstance(mcp_cmp, CallToolResult)
    mcp_inline = await server.call_tool(
        "meridian_compile_document",
        {
            "profile_id": "media_feeds",
            "content_text": "# Inline\n\n## Findings\n\nThe LT6 V8 delivers 670 hp @ 8400 rpm.",
        },
    )
    assert isinstance(mcp_inline, CallToolResult)
    with pytest.raises(ToolError):
        await server.call_tool("meridian_compile_document", {"profile_id": "media_feeds"})
    mcp_out = await server.call_tool(
        "meridian_inspect_outline",
        {"profile_id": "media_feeds", "doc_sha256": doc_sha256},
    )
    assert isinstance(mcp_out, CallToolResult)
    mcp_cor = await server.call_tool(
        "meridian_correlate_profile_corpus",
        {"profile_id": "media_feeds", "doc_sha256s": [doc_sha256]},
    )
    assert isinstance(mcp_cor, CallToolResult)
    mcp_cor_parsed = ProfileCorpusCorrelationResult.model_validate_json(
        json.dumps(mcp_cor.structured_content)
    )
    assert mcp_cor_parsed.rubric_passed is True

    with pytest.raises(ToolError):
        await server.call_tool(
            "meridian_inspect_outline",
            {"profile_id": "media_feeds", "doc_sha256": "b" * 64},
        )


@given(
    profile_idx=st.integers(min_value=0, max_value=3),
    scope_specs=st.lists(
        st.tuples(
            st.sampled_from(
                (
                    "precondition_if",
                    "exception_unless",
                    "limitation",
                    "methodological_warrant",
                    "statistical_bound",
                )
            ),
            st.text(
                alphabet="abcdefghijklmnopqrstuvwxyz0123456789 -_",
                min_size=8,
                max_size=48,
            ).filter(lambda s: len(s.strip()) >= 6),
        ),
        min_size=1,
        max_size=4,
        unique_by=lambda pair: (pair[0], pair[1].strip()),
    ),
)
def test_hypothesis_scoped_by_preservation_across_all_profile_kinds(
    profile_idx: int,
    scope_specs: list[tuple[ScopeSubtypeLiteral, str]],
) -> None:
    """Property: every DomainProfileKind embeds all inherited SCOPED_BY tags into envelopes."""
    profile = list_builtin_profiles()[profile_idx]
    doc_sha = compute_sha256_hex(b"hypothesis-scoped-fact-payload")
    span = ProvenanceSpan(
        artifact_uri=f"cas://sha256/{doc_sha}",
        artifact_sha256=doc_sha,
        start_byte=0,
        end_byte=30,
    )
    fact = FactNode(
        node_id=derive_graph_node_id(
            kind="fact",
            subtype="vetted_consensus",
            canonical_key="hyp_fact_01",
            doc_sha256=None,
        ),
        subtype=FactSubtype.VETTED_CONSENSUS,
        canonical_outline="Verified CVE-2026-4040 boundary finding across primary sources.",
        independent_root_witness_count=2,
        supporting_artifact_count=2,
        vetting_rationale="Corroborated across two independent root witnesses.",
        provenance_spans=(span,),
    )
    scopes = tuple(
        ScopeNode(
            node_id=derive_graph_node_id(
                kind="scope",
                subtype=sub,
                canonical_key=f"sc_{i}_{clause.strip()}",
                doc_sha256=doc_sha,
            ),
            doc_sha256=doc_sha,
            subtype=sub,
            constraint_outline=clause.strip(),
            provenance_spans=(span,),
        )
        for i, (sub, clause) in enumerate(scope_specs)
    )
    record, envelope, scope_tags = project_fact_to_domain_record(
        profile,
        fact,
        scopes,
        record_index=0,
    )
    rehydrated = DomainSynthesisCoreRecord.from_core_event(envelope.core_event)
    assert rehydrated.profile_kind == DomainProfileKind(profile.kind)
    assert len(scope_tags) == len(scopes)
    for sub, raw_clause in scope_specs:
        expected_tag = f"[scope:{sub}: {raw_clause.strip()}]"
        assert expected_tag in scope_tags
        assert expected_tag in rehydrated.summary_text
    assert record.claim_id == fact.node_id
