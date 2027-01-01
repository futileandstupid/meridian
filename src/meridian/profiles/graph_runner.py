"""Profile-scoped corpus graph compiler, outline inspector, and FactNode correlator."""

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final

from alloy.domain import UtcIsoTimestampStr, ValidatedCoreEnvelope
from augur.compiler import (
    BoundedBlockingTopK,
    ClusterAdjudicatorPort,
    CorpusCorrelationReport,
    CorpusCorrelatorConfig,
    DeterministicRuleClusterAdjudicator,
    DeterministicRuleWindowExtractor,
    WindowExtractionPort,
    compile_and_persist_document,
    contract_root_witnesses,
    correlate_corpus_graphs,
)
from augur.domain import (
    CompiledDocumentGraph,
    ConfidenceScore,
    EdgeKind,
    FactNode,
    FactSubtype,
    ReferentNode,
    ScopeNode,
    UpstreamCitationStatus,
    VertexBlockingIndexPort,
    WireArtifactSourceClass,
    fact_subtype_to_rank,
    hydrate_document_graph,
    hydrate_graph_node,
    posture_to_rank,
    render_document_outline,
)
from bedrock.domain import (
    ArtifactLakePort,
    BoundedBlobBytes,
    CorpusGraphPort,
    HybridIndexPort,
    Sha256HexStr,
)
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    IdentifierStr,
    InstanceGuard,
    NonEmptyStr,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field

from meridian.connectors import (
    BibliographicConnectorConfig,
    GuardedAsyncHttpClient,
    GuardedStateStore,
)
from meridian.domain import (
    DEFAULT_SYNTHESIS_VALIDATED_AT,
    AdvisorySeverity,
    CrossContextKnowledgeNote,
    DomainProfileKind,
    DomainResearchProfile,
    DomainRubricCriterion,
    DomainTypedRecord,
    MediaEpisodeSynthesisNote,
    ProfileCorpusCorrelationResult,
    ProfileDocumentOutlineResult,
    ScientificLiteratureFinding,
    SoftwareAdvisoryFinding,
    admits_fact_under_profile_rubric,
    admits_profile_capability_rank,
    project_domain_record_to_envelope,
)
from meridian.profiles.binder import (
    GuardedConnectorPort,
    bind_profile_capabilities,
    build_profile_scoped_toolset,
)
from meridian.profiles.runner import compute_profile_wall_timeout_sec

type GuardedArtifactLake = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type GuardedCorpusGraph = Annotated[CorpusGraphPort, InstanceGuard(CorpusGraphPort)]
type GuardedHybridIndex = Annotated[HybridIndexPort, InstanceGuard(HybridIndexPort)]
type GuardedBlockingIndex = Annotated[
    VertexBlockingIndexPort,
    InstanceGuard(VertexBlockingIndexPort),
]
type GuardedWindowExtractor = Annotated[WindowExtractionPort, InstanceGuard(WindowExtractionPort)]
type GuardedClusterAdjudicator = Annotated[
    ClusterAdjudicatorPort,
    InstanceGuard(ClusterAdjudicatorPort),
]
type DocSha256Seq = Annotated[Sequence[Sha256HexStr], Field(min_length=1, max_length=256)]
type ScopeNodeSeq = Annotated[Sequence[ScopeNode], Field(max_length=64)]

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
_SEVERITY_PATTERNS: Final[tuple[tuple[re.Pattern[str], AdvisorySeverity], ...]] = (
    (re.compile(r"\bcritical\b", flags=re.IGNORECASE), AdvisorySeverity.CRITICAL),
    (re.compile(r"\bhigh\b", flags=re.IGNORECASE), AdvisorySeverity.HIGH),
    (re.compile(r"\bmedium\b", flags=re.IGNORECASE), AdvisorySeverity.MEDIUM),
    (re.compile(r"\blow\b", flags=re.IGNORECASE), AdvisorySeverity.LOW),
)
_INLINE_DOI_RE: Final[re.Pattern[str]] = re.compile(r"\b(10\.\d{4,9}/[A-Za-z0-9._;/:+-]+)")
_INLINE_ARXIV_RE: Final[re.Pattern[str]] = re.compile(
    r"\barXiv:(\d{4}\.\d{4,5}(?:v\d+)?)\b",
    flags=re.IGNORECASE,
)


class ProfileGraphDeps(BaseModel):
    """Injected hexagonal bedrock, corpus-graph, and connector ports for profile graph workflows."""

    model_config = STRICT_FROZEN_CONFIG

    artifact_lake: GuardedArtifactLake
    state_store: GuardedStateStore
    corpus_graph: GuardedCorpusGraph
    hybrid_index: GuardedHybridIndex | None = None
    blocking_index: GuardedBlockingIndex | None = None
    connectors: Annotated[
        tuple[GuardedConnectorPort, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()
    bibliographic_config: BibliographicConnectorConfig | None = None
    bibliographic_http_client: GuardedAsyncHttpClient | None = None
    validated_at: UtcIsoTimestampStr = DEFAULT_SYNTHESIS_VALIDATED_AT
    top_k_candidates: BoundedBlockingTopK = 10


@dataclass(frozen=True)
class _HydratedSubgraphIndex:
    """Indexed ScopeNodes, statement scope/referent links, and fused citation edges."""

    scopes_by_id: Mapping[str, ScopeNode]
    stmt_scope_ids: Mapping[str, frozenset[str]]
    stmt_ref_identifiers: Mapping[str, tuple[str, ...]]
    fused_citation_pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _ResolvedFactVetting:
    """Resolved inherited ScopeNodes, contracted root witnesses, and dropped-scope flag."""

    fact: FactNode
    inherited_scopes: tuple[ScopeNode, ...]
    scope_tags: tuple[ShortText, ...]
    effective_root_witnesses: int
    dropped_upstream_scopes: bool
    referent_identifiers: tuple[str, ...]


def _enforce_profile_graph_posture_and_egress(
    profile: DomainResearchProfile,
    deps: ProfileGraphDeps,
) -> None:
    ceiling_rank = posture_to_rank(profile.session_ceiling)
    if not admits_profile_capability_rank(ceiling_rank, 0, True):
        msg = f"Profile '{profile.profile_id}' session ceiling forbids READ_ONLY corpus graph ops."
        raise ValueError(msg)
    if not deps.connectors:
        return
    admitted = bind_profile_capabilities(profile, deps.connectors)
    _ = build_profile_scoped_toolset(profile, deps.connectors)
    if "bibliographic" not in profile.allowed_connector_ids and any(
        bound.spec.connector_id == "bibliographic" for bound in admitted
    ):
        msg = (
            f"Profile '{profile.profile_id}' violated bibliographic egress isolation "
            "(INV-MRD-GRAPH-001)."
        )
        raise ValueError(msg)


def _resolve_blocking_index(deps: ProfileGraphDeps) -> VertexBlockingIndexPort | None:
    if deps.blocking_index is not None:
        return deps.blocking_index
    if isinstance(deps.hybrid_index, VertexBlockingIndexPort):
        return deps.hybrid_index
    return None


@jezz_callable
async def compile_profile_document(
    profile: DomainResearchProfile,
    content_bytes: BoundedBlobBytes,
    *,
    deps: ProfileGraphDeps,
    artifact_class: WireArtifactSourceClass | None = None,
    title_hint: ShortText = "Document Root",
    extractor: GuardedWindowExtractor | None = None,
) -> ProfileDocumentOutlineResult:
    """Compile UTF-8 document into ``profile.corpus_namespace`` and render its zero-LLM outline."""
    async with asyncio.timeout(compute_profile_wall_timeout_sec(profile)):
        _enforce_profile_graph_posture_and_egress(profile, deps)
        active_extractor: WindowExtractionPort = (
            extractor if extractor is not None else DeterministicRuleWindowExtractor()
        )
        compiled, sub_receipt = await compile_and_persist_document(
            content_bytes,
            graph_namespace=profile.corpus_namespace,
            artifact_lake=deps.artifact_lake,
            state_store=deps.state_store,
            corpus_graph=deps.corpus_graph,
            blocking_index=_resolve_blocking_index(deps),
            extractor=active_extractor,
            artifact_class=artifact_class,
            title_hint=title_hint,
        )
        return ProfileDocumentOutlineResult(
            profile_id=profile.profile_id,
            graph_namespace=profile.corpus_namespace,
            doc_sha256=compiled.doc_sha256,
            subgraph_receipt=sub_receipt,
            compiled_graph=compiled,
            rendered_outline=render_document_outline(compiled),
        )


@jezz_callable
def inspect_profile_document_outline(
    profile: DomainResearchProfile,
    doc_sha256: Sha256HexStr,
    *,
    corpus_graph: GuardedCorpusGraph,
) -> BoundedText:
    """Fetch sealed ``StoredDocumentSubgraph`` for ``profile`` and render its outline offline."""
    stored = corpus_graph.get_document_subgraph(profile.corpus_namespace, doc_sha256)
    if stored is None:
        msg = (
            f"Document subgraph '{doc_sha256}' not found in profile '{profile.profile_id}' "
            f"namespace '{profile.corpus_namespace}'."
        )
        raise ValueError(msg)
    return render_document_outline(stored)


def _format_scope_tag(scope: ScopeNode) -> ShortText:
    return f"[scope:{scope.subtype}: {scope.constraint_outline}]"[:1024]


def _format_scoped_fact_statement(
    canonical_outline: str,
    scope_tags: Sequence[str],
) -> NonEmptyStr:
    if not scope_tags:
        return canonical_outline[:8192]
    return f"{canonical_outline} {' '.join(scope_tags)}"[:8192]


def _fact_confidence(subtype: FactSubtype) -> ConfidenceScore:
    if subtype == FactSubtype.VETTED_CONSENSUS:
        return 0.95
    if subtype == FactSubtype.PRIMARY_TRACE_VERIFIED:
        return 0.90
    return 0.75


def _infer_fact_severity(text: str) -> AdvisorySeverity:
    sanitized = _NEGATED_SEVERITY_RE.sub(" ", text)
    for pattern, sev in _SEVERITY_PATTERNS:
        if pattern.search(sanitized) is not None:
            return sev
    return AdvisorySeverity.INFO


def _extract_fact_advisory_id(text: str) -> IdentifierStr:
    match = _ADVISORY_ID_RE.search(text)
    if match is None:
        return "ADVISORY-GENERAL"
    raw = match.group(0)
    if raw.upper().startswith("CVE-"):
        return raw.upper()
    return "GHSA-" + raw[5:].lower()


def _extract_doi_and_arxiv(
    scoped_text: str,
    extra_identifiers: Sequence[str],
) -> tuple[str | None, str | None]:
    doi_hit = _INLINE_DOI_RE.search(scoped_text)
    arxiv_hit = _INLINE_ARXIV_RE.search(scoped_text)
    primary_doi = doi_hit.group(1).rstrip(".,;:") if doi_hit is not None else None
    arxiv_id = arxiv_hit.group(1) if arxiv_hit is not None else None
    for ident in extra_identifiers:
        low = ident.strip().lower()
        if primary_doi is None and low.startswith("doi:"):
            primary_doi = ident.strip()[4:]
        if arxiv_id is None and low.startswith("arxiv:"):
            arxiv_id = ident.strip()[6:]
    return primary_doi, arxiv_id


def _build_domain_record_for_fact(
    profile: DomainResearchProfile,
    fact: FactNode,
    scoped_text: NonEmptyStr,
    record_index: int,
    extra_identifiers: Sequence[str],
) -> DomainTypedRecord:
    conf = _fact_confidence(FactSubtype(fact.subtype))
    rec_stem = f"{profile.profile_id}_fact_{record_index}"
    if profile.kind == DomainProfileKind.SOFTWARE_ADVISORY:
        return SoftwareAdvisoryFinding(
            finding_id=rec_stem,
            claim_id=fact.node_id,
            advisory_id=_extract_fact_advisory_id(scoped_text),
            package_or_component=profile.corpus_namespace,
            severity=_infer_fact_severity(scoped_text),
            summary=scoped_text,
            confidence=conf,
            provenance_spans=fact.provenance_spans,
        )
    if profile.kind == DomainProfileKind.SCIENTIFIC_LITERATURE:
        doi, arxiv = _extract_doi_and_arxiv(scoped_text, extra_identifiers)
        return ScientificLiteratureFinding(
            finding_id=rec_stem,
            claim_id=fact.node_id,
            primary_doi=doi,
            arxiv_id=arxiv,
            citation_status=UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT,
            summary=scoped_text,
            confidence=conf,
            provenance_spans=fact.provenance_spans,
        )
    if profile.kind == DomainProfileKind.PERSONAL_SYNTHESIS:
        return CrossContextKnowledgeNote(
            note_id=rec_stem,
            claim_id=fact.node_id,
            title=f"[{profile.title[:64]}] {fact.canonical_outline[:120]}",
            synthesis_body=scoped_text,
            context_sources=profile.allowed_connector_ids,
            tags=("meridian-draft", profile.profile_id, str(fact.subtype)),
            confidence=conf,
            provenance_spans=fact.provenance_spans,
        )
    return MediaEpisodeSynthesisNote(
        episode_note_id=rec_stem,
        claim_id=fact.node_id,
        feed_or_show_title=profile.title[:200],
        episode_title=fact.canonical_outline[:200],
        key_takeaway=scoped_text,
        confidence=conf,
        provenance_spans=fact.provenance_spans,
    )


@jezz_callable
def project_fact_to_domain_record(
    profile: DomainResearchProfile,
    fact: FactNode,
    inherited_scopes: ScopeNodeSeq = (),
    *,
    record_index: NonNegativeInt = 0,
    validated_at: UtcIsoTimestampStr = DEFAULT_SYNTHESIS_VALIDATED_AT,
    extra_identifiers: Annotated[Sequence[ShortText], Field(max_length=64)] = (),
) -> tuple[DomainTypedRecord, ValidatedCoreEnvelope, tuple[ShortText, ...]]:
    """Project an admitted ``FactNode`` and its ``SCOPED_BY`` constraints into a typed record."""
    unique_scopes = tuple(dict.fromkeys(inherited_scopes))
    scope_tags = tuple(_format_scope_tag(sc) for sc in unique_scopes)
    scoped_text = _format_scoped_fact_statement(fact.canonical_outline, scope_tags)
    record = _build_domain_record_for_fact(
        profile,
        fact,
        scoped_text,
        record_index,
        extra_identifiers,
    )
    envelope = project_domain_record_to_envelope(
        record,
        profile_kind=profile.kind,
        validated_at=validated_at,
    )
    return record, envelope, scope_tags


def _load_hydrated_subgraphs(
    namespace: str,
    doc_sha256s: Sequence[str],
    corpus_graph: CorpusGraphPort,
) -> tuple[CompiledDocumentGraph, ...]:
    hydrated: list[CompiledDocumentGraph] = []
    for sha in dict.fromkeys(doc_sha256s):
        stored = corpus_graph.get_document_subgraph(namespace, sha)
        if stored is None:
            msg = f"Document subgraph '{sha}' not found in namespace '{namespace}'."
            raise ValueError(msg)
        hydrated.append(hydrate_document_graph(stored))
    return tuple(hydrated)


def _collect_subgraph_nodes(
    graphs: Sequence[CompiledDocumentGraph],
) -> tuple[dict[str, ScopeNode], dict[str, ReferentNode]]:
    scopes_by_id: dict[str, ScopeNode] = {}
    refs_by_id: dict[str, ReferentNode] = {}
    for graph in graphs:
        for node in graph.nodes:
            if isinstance(node, ScopeNode):
                scopes_by_id[node.node_id] = node
            elif isinstance(node, ReferentNode):
                refs_by_id[node.node_id] = node
    return scopes_by_id, refs_by_id


def _index_hydrated_subgraphs(
    graphs: Sequence[CompiledDocumentGraph],
    report: CorpusCorrelationReport,
) -> _HydratedSubgraphIndex:
    same_rep = {
        e.source_id: e.target_id
        for e in report.overlay_edges
        if e.edge_kind == EdgeKind.SAME_ENTITY_AS
    }
    scopes_by_id, refs_by_id = _collect_subgraph_nodes(graphs)
    stmt_scopes: dict[str, set[str]] = {}
    stmt_ref_ids: dict[str, list[str]] = {}
    cites: list[tuple[str, str]] = []
    for edge in (e for g in graphs for e in g.edges):
        match edge.edge_kind:
            case EdgeKind.SCOPED_BY:
                if edge.target_id in scopes_by_id:
                    stmt_scopes.setdefault(edge.source_id, set()).add(edge.target_id)
            case EdgeKind.ABOUT_REFERENT:
                ref = refs_by_id.get(edge.target_id)
                if ref is not None and ref.identifiers:
                    stmt_ref_ids.setdefault(edge.source_id, []).extend(ref.identifiers)
            case EdgeKind.DERIVES_FROM_OR_CITES:
                cites.append((edge.source_id, same_rep.get(edge.target_id, edge.target_id)))
            case _:
                pass
    return _HydratedSubgraphIndex(
        scopes_by_id=scopes_by_id,
        stmt_scope_ids={k: frozenset(v) for k, v in stmt_scopes.items()},
        stmt_ref_identifiers={k: tuple(dict.fromkeys(v))[:64] for k, v in stmt_ref_ids.items()},
        fused_citation_pairs=tuple(cites),
    )


def _lookup_scope_node(
    scope_id: str,
    idx: _HydratedSubgraphIndex,
    namespace: str,
    corpus_graph: CorpusGraphPort,
) -> ScopeNode | None:
    cached = idx.scopes_by_id.get(scope_id)
    if cached is not None:
        return cached
    raw_vertex = corpus_graph.get_vertex(namespace, scope_id)
    if raw_vertex is None:
        return None
    hydrated = hydrate_graph_node(raw_vertex)
    return hydrated if isinstance(hydrated, ScopeNode) else None


def _resolve_single_fact_vetting(
    fact: FactNode,
    report: CorpusCorrelationReport,
    idx: _HydratedSubgraphIndex,
    corpus_graph: CorpusGraphPort,
) -> _ResolvedFactVetting:
    supporting_ids = [
        e.target_id
        for e in report.overlay_edges
        if e.source_id == fact.node_id
        and e.edge_kind == EdgeKind.VETTED_FROM
        and e.edge_role == "supporting"
    ]
    inherited_ids = [
        e.target_id
        for e in report.overlay_edges
        if e.source_id == fact.node_id and e.edge_kind == EdgeKind.SCOPED_BY
    ]
    scopes = tuple(
        sc
        for sc_id in dict.fromkeys(inherited_ids)
        if (sc := _lookup_scope_node(sc_id, idx, report.graph_namespace, corpus_graph)) is not None
    )
    upstream_req = {
        sc_id for st_id in supporting_ids for sc_id in idx.stmt_scope_ids.get(st_id, ())
    }
    dropped = bool(upstream_req - {sc.node_id for sc in scopes})

    eff_witnesses = fact.independent_root_witness_count
    if supporting_ids:
        sup_set = frozenset(supporting_ids)
        cited_targets = tuple(dst for src, dst in idx.fused_citation_pairs if src in sup_set)
        contracted = contract_root_witnesses(
            (*supporting_ids, *cited_targets),
            idx.fused_citation_pairs,
        )
        eff_witnesses = min(eff_witnesses, len(contracted))

    ref_idents = tuple(
        dict.fromkeys(
            ident for st_id in supporting_ids for ident in idx.stmt_ref_identifiers.get(st_id, ())
        )
    )[:64]
    tags = tuple(_format_scope_tag(sc) for sc in scopes)
    return _ResolvedFactVetting(
        fact=fact,
        inherited_scopes=scopes,
        scope_tags=tags,
        effective_root_witnesses=eff_witnesses,
        dropped_upstream_scopes=dropped,
        referent_identifiers=ref_idents,
    )


def _fact_admitted_by_all_criteria(
    vetted: _ResolvedFactVetting,
    criteria: Sequence[DomainRubricCriterion],
) -> bool:
    rank = fact_subtype_to_rank(vetted.fact.subtype)
    return all(
        admits_fact_under_profile_rubric(
            rank,
            vetted.effective_root_witnesses,
            crit.min_independent_root_witnesses,
            crit.require_preserved_scope_modifiers and vetted.dropped_upstream_scopes,
        )
        for crit in criteria
    )


def _criterion_passes_on_corpus(
    crit: DomainRubricCriterion,
    admitted: Sequence[_ResolvedFactVetting],
    refuted_count: int,
    distinct_artifacts: int,
    combined_text: str,
) -> bool:
    if len(admitted) < crit.min_supported_claims:
        return False
    if distinct_artifacts < crit.min_distinct_artifacts:
        return False
    if crit.require_zero_refuted_claims and refuted_count > 0:
        return False
    return all(kw.lower() in combined_text for kw in crit.required_keywords)


def _evaluate_corpus_criteria(
    profile: DomainResearchProfile,
    all_vetted: Sequence[_ResolvedFactVetting],
    admitted: Sequence[_ResolvedFactVetting],
) -> tuple[bool, tuple[str, ...]]:
    refuted_count = sum(1 for item in all_vetted if fact_subtype_to_rank(item.fact.subtype) == 0)
    distinct_artifacts = len(
        {sp.artifact_uri for item in admitted for sp in item.fact.provenance_spans}
    )
    combined_text = " ".join(
        f"{item.fact.canonical_outline} {' '.join(item.scope_tags)}".lower() for item in admitted
    )
    failed = tuple(
        crit.criterion_id
        for crit in profile.rubric_criteria
        if not _criterion_passes_on_corpus(
            crit,
            admitted,
            refuted_count,
            distinct_artifacts,
            combined_text,
        )
    )
    return (len(failed) == 0 and len(admitted) >= 1), failed


@jezz_callable
async def correlate_profile_corpus(
    profile: DomainResearchProfile,
    doc_sha256s: DocSha256Seq,
    *,
    deps: ProfileGraphDeps,
    adjudicator: GuardedClusterAdjudicator | None = None,
    require_rubric_pass: bool = True,
) -> ProfileCorpusCorrelationResult:
    """Correlate ``doc_sha256s`` in ``profile.corpus_namespace`` and project vetted FactNodes."""
    async with asyncio.timeout(compute_profile_wall_timeout_sec(profile)):
        _enforce_profile_graph_posture_and_egress(profile, deps)
        cfg = CorpusCorrelatorConfig(
            graph_namespace=profile.corpus_namespace,
            compiler_model=profile.synthesizer_model,
            adjudicator_model=profile.falsifier_model,
            top_k_candidates=deps.top_k_candidates,
            agent_timeout_sec=profile.agent_timeout_sec,
        )
        active_adj: ClusterAdjudicatorPort = (
            adjudicator if adjudicator is not None else DeterministicRuleClusterAdjudicator()
        )
        report = await correlate_corpus_graphs(
            cfg,
            doc_sha256s=tuple(doc_sha256s),
            corpus_graph=deps.corpus_graph,
            blocking_index=_resolve_blocking_index(deps),
            adjudicator=active_adj,
        )
        graphs = _load_hydrated_subgraphs(profile.corpus_namespace, doc_sha256s, deps.corpus_graph)
        sub_idx = _index_hydrated_subgraphs(graphs, report)
        vetted_all = tuple(
            _resolve_single_fact_vetting(fact, report, sub_idx, deps.corpus_graph)
            for fact in report.promoted_facts
        )
        admitted = tuple(
            v for v in vetted_all if _fact_admitted_by_all_criteria(v, profile.rubric_criteria)
        )
        rubric_passed, failed_ids = _evaluate_corpus_criteria(profile, vetted_all, admitted)
        if require_rubric_pass and not rubric_passed:
            joined = ", ".join(failed_ids) if failed_ids else "zero_admitted_facts"
            msg = (
                f"Profile '{profile.profile_id}' corpus correlation failed rubric verification "
                f"(failed criteria: {joined}) (INV-MRD-GRAPH-002)."
            )
            raise ValueError(msg)

        projected = tuple(
            project_fact_to_domain_record(
                profile,
                v.fact,
                v.inherited_scopes,
                record_index=idx_pos,
                validated_at=deps.validated_at,
                extra_identifiers=v.referent_identifiers,
            )
            for idx_pos, v in enumerate(admitted)
        )
        scopes_map = {v.fact.node_id: v.scope_tags for v in vetted_all}
        return ProfileCorpusCorrelationResult(
            profile_id=profile.profile_id,
            profile_kind=profile.kind,
            graph_namespace=profile.corpus_namespace,
            correlation_report=report,
            admitted_facts=tuple(v.fact for v in admitted),
            inherited_scopes_by_fact=scopes_map,
            domain_records=tuple(item[0] for item in projected),
            core_envelopes=tuple(item[1] for item in projected),
            rubric_passed=rubric_passed,
        )
