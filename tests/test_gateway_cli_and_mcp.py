"""Unit and Hypothesis property tests for ``meridian.gateway`` (INV-008)."""

import io
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest
from alloy.domain import ValidatedCoreEnvelope
from augur.domain import (
    BoundConnectorCapability,
    BoundedHttpTimeoutSec,
    BoundedIngestBatchLimit,
    ConnectorCapabilitySpec,
    ConnectorPort,
    FetchedDocument,
    MutationPosture,
    SearchQuery,
    SearchResultItem,
    posture_to_rank,
)
from bedrock.domain import (
    BoundedSearchTopK,
    CasConflictError,
    EmbeddingVectorTuple,
    HybridSearchHit,
    IndexedPassage,
    ProvenanceSpan,
)
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore
from hypothesis import given
from hypothesis import strategies as st
from jezz.agents.workspace import InProcessGateRunner, WorkspaceSandbox
from jezz.codes.polyglot_ir import InspectedUnit
from jezz.guards import ContainedPath, FiniteFloat, IdentifierStr, NonNegativeInt, ShortText
from jezz.secrets import DEFAULT_AGENT_REASON
from mcp.server.mcpserver import MCPServer
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel

from meridian.connectors import FeedConnectorConfig, FeedVerticalConnector
from meridian.domain import DomainProfileRunResult
from meridian.gateway import (
    McpConnectorIngestReport,
    McpProfilesCatalogReport,
    MeridianCliDependencies,
    MeridianMcpDependencies,
    atomic_write_contained_text,
    build_meridian_mcp_server,
    resolve_vertical_connectors,
    run_meridian_cli,
    seal_meridian_workspace,
    write_sealed_pair_transactional,
)

_RSS_WIRE_XML: bytes = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b"<rss version='2.0'><channel><title>Gateway Feed</title>"
    b"<item><guid>gw-1</guid><title>Gateway Advisory</title>"
    b"<link>https://blog.example.com/gw-1?utm_source=rss</link>"
    b"<description>Gateway feed body.</description>"
    b"<pubDate>2026-12-16T06:00:00.000Z</pubDate></item></channel></rss>"
)


def _count_fixture_units(_sandbox: WorkspaceSandbox, units: Sequence[InspectedUnit]) -> int:
    return max(1, len(units))


class _HermeticVault:
    """SecretProviderPort double with LCOM4 == 1."""

    def __init__(self, entries: dict[str, str]) -> None:
        self._entries: dict[str, str] = dict(entries)

    def resolve_uri(
        self,
        ref_uri: ShortText,
        /,
        *,
        reason: ShortText = DEFAULT_AGENT_REASON,
    ) -> SecretStr:
        _ = reason
        return SecretStr(self._entries[ref_uri])


class _HermeticSearch:
    """SearchProviderPort double with LCOM4 == 1 and optional injected fault."""

    def __init__(self, body_text: str, fault: Exception | None = None) -> None:
        self._state: tuple[str, Exception | None] = (body_text, fault)

    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        _ = query
        if self._state[1] is not None:
            raise self._state[1]
        return (
            SearchResultItem(
                url="https://advisories.example.com/gw",
                title="Gateway Source",
                snippet=self._state[0][:80],
            ),
        )

    async def fetch(
        self,
        url: ShortText,
        *,
        timeout_sec: BoundedHttpTimeoutSec = 15,
    ) -> FetchedDocument:
        _ = timeout_sec
        return FetchedDocument(
            url=url,
            title="Gateway Source",
            content_text=self._state[0],
            media_type="text/plain",
        )


class _InMemoryIndex:
    """HybridIndexPort double with LCOM4 == 1."""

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
        hits = [p for p in self._rows if p.corpus_namespace == corpus_namespace][:top_k]
        return tuple(
            HybridSearchHit(
                passage=p,
                lexical_score=1.0,
                vector_score=0.0,
                fused_score=1.0,
            )
            for p in hits
        )


class _GatedWriteStubConnector:
    """ConnectorPort exposing READ_ONLY, DRAFT_ONLY, and GATED_WRITE tools for pruning checks."""

    def __init__(self, cid: str) -> None:
        self._cid: str = cid

    @property
    def connector_id(self) -> IdentifierStr:
        return self._cid

    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        return (
            ConnectorCapabilitySpec(
                connector_id=self._cid,
                name="stub_read_lookup",
                description="Read lookup.",
                posture=MutationPosture.READ_ONLY,
                posture_rank=posture_to_rank(MutationPosture.READ_ONLY),
            ),
            ConnectorCapabilitySpec(
                connector_id=self._cid,
                name="stub_stage_draft",
                description="Draft stage.",
                posture=MutationPosture.DRAFT_ONLY,
                posture_rank=posture_to_rank(MutationPosture.DRAFT_ONLY),
            ),
            ConnectorCapabilitySpec(
                connector_id=self._cid,
                name="stub_gated_write",
                description="Gated write that MCP must prune.",
                posture=MutationPosture.GATED_WRITE,
                posture_rank=posture_to_rank(MutationPosture.GATED_WRITE),
            ),
        )

    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        cid = self._cid

        def _handler() -> dict[str, str]:
            return {"cid": cid}

        return tuple(
            BoundConnectorCapability(spec=s, handler=_handler) for s in self.capability_specs()
        )

    async def ingest_batch(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
    ) -> tuple[ValidatedCoreEnvelope, ...]:
        _ = (self._cid, limit)
        return ()


def _build_cli_research_deps(
    tmp_path: Path,
    cap_http: httpx.AsyncClient | None = None,
    feed_conn: ConnectorPort | None = None,
    search_fault: Exception | None = None,
) -> MeridianCliDependencies:
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "cli_lake"))
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "cli_state.db"))
    doc_text = "Critical CVE-2026-9900 vulnerability in gateway parser < 1.2.0."
    rec = lake.put_blob(doc_text.encode("utf-8"), media_type="text/plain")
    span = ProvenanceSpan(
        artifact_uri=rec.artifact_uri,
        artifact_sha256=rec.sha256_hex,
        start_byte=0,
        end_byte=rec.size_bytes,
    )
    synth = TestModel(
        custom_output_args={
            "claims": [
                {
                    "claim_id": "clm-gw-1",
                    "statement": doc_text,
                    "confidence": 0.91,
                    "provenance_spans": [span.model_dump()],
                }
            ]
        }
    )
    fals = TestModel(
        custom_output_args={
            "outcome": "supported",
            "rationale": "Confirmed in archived blob.",
            "contradicting_spans": [],
        }
    )
    return MeridianCliDependencies(
        search_provider=_HermeticSearch(doc_text, fault=search_fault),
        artifact_lake=lake,
        hybrid_index=_InMemoryIndex(),
        state_store=state,
        secret_provider=_HermeticVault({"env://CAP_TOK": "cap-val", "env://PC_TOK": "pc-val"}),
        capacities_http_client=cap_http,
        connectors=(feed_conn,) if feed_conn is not None else (),
        synthesizer_runtime_model=synth,
        falsifier_runtime_model=fals,
        gate_runner_override=InProcessGateRunner(dynamic_check=_count_fixture_units),
    )


def _run_cli_capture(
    argv: Sequence[str],
    workspace_root: Path,
    deps: MeridianCliDependencies | None = None,
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = run_meridian_cli(argv, stdout=out, stderr=err, workspace_root=workspace_root, deps=deps)
    return rc, out.getvalue(), err.getvalue()


async def test_meridian_cli_dry_run_and_mcp_connector_wiring(tmp_path: Path) -> None:
    """CLI defaults Capacities to dry-run and MCP wires TOML/CLI connectors with truthful hints."""
    rc_list, out_list, _ = _run_cli_capture(("list-profiles",), tmp_path)
    assert rc_list == 0
    catalog = McpProfilesCatalogReport.model_validate_json(out_list)
    assert len(catalog.profiles) == 3

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/rss.xml":
            return httpx.Response(200, content=_RSS_WIRE_XML)
        return httpx.Response(200, json={"id": "cap-cli-01"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler)) as mock_http:
        feed_conn = FeedVerticalConnector(
            FeedConnectorConfig.from_unclamped(feed_urls=("https://feeds.example.com/rss.xml",)),
            state_store=LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "feed.db")),
            http_client=mock_http,
        )
        deps = _build_cli_research_deps(tmp_path, cap_http=mock_http, feed_conn=feed_conn)

        rc_dry, out_dry, _ = _run_cli_capture(
            (
                "run-profile",
                "--profile",
                "software_advisory",
                "--query",
                "CVE-2026-9900",
                "--publish-capacities",
            ),
            tmp_path,
            deps=deps,
        )
        assert rc_dry == 0
        dry_res = DomainProfileRunResult.model_validate_json(out_dry)
        assert dry_res.capacities_dry_run is True
        assert dry_res.capacities_receipt is None

        rc_app, out_app, _ = _run_cli_capture(
            (
                "run-profile",
                "--profile",
                "software_advisory",
                "--query",
                "CVE-2026-9900",
                "--publish-capacities",
                "--apply",
                "--capacities-space-id",
                "sp-01",
                "--capacities-credential-uri",
                "env://CAP_TOK",
            ),
            tmp_path,
            deps=deps,
        )
        assert rc_app == 0
        app_res = DomainProfileRunResult.model_validate_json(out_app)
        assert app_res.capacities_dry_run is False
        assert app_res.capacities_receipt is not None

        rc_ing, out_ing, _ = _run_cli_capture(
            ("ingest-vertical", "--connector", "feeds", "--limit", "5"),
            tmp_path,
            deps=deps,
        )
        assert rc_ing == 0
        assert McpConnectorIngestReport.model_validate_json(out_ing).envelopes_ingested == 1

    await _assert_mcp_out_of_box_wiring_and_annotations(tmp_path)


async def _assert_mcp_out_of_box_wiring_and_annotations(tmp_path: Path) -> None:
    mcp_ws = ContainedPath.from_parts(tmp_path, "mcp_ws").resolved_path
    toml_cp = ContainedPath.from_parts(mcp_ws, ".meridian/connectors.toml")
    atomic_write_contained_text(
        toml_cp,
        '[feeds]\nurls = ["https://feeds.example.com/rss.xml"]\n\n'
        '[pocketcasts]\ncredential_uri = "env://PC_TOK"\n',
    )
    resolved = resolve_vertical_connectors(
        mcp_ws,
        feed_urls=("https://feeds.example.com/atom.xml",),
        pocketcasts_credential_uri="env://PC_TOK",
    )
    assert {c.connector_id for c in resolved} == {"feeds", "pocketcasts"}

    server_oob = build_meridian_mcp_server(mcp_ws)
    tools_oob = {t.name: t for t in await server_oob.list_tools()}
    assert {
        "feeds_fetch_items",
        "feeds_search_items",
        "pocketcasts_list_subscriptions",
        "pocketcasts_list_episodes",
        "meridian_list_profiles",
        "meridian_list_capabilities",
        "meridian_run_profile",
        "meridian_ingest_vertical",
    }.issubset(tools_oob)
    for ro_name in (
        "meridian_list_profiles",
        "meridian_list_capabilities",
        "feeds_fetch_items",
        "pocketcasts_list_subscriptions",
    ):
        ann = tools_oob[ro_name].annotations
        assert ann is not None and ann.read_only_hint is True
    for rw_name in ("meridian_run_profile", "meridian_ingest_vertical"):
        ann_rw = tools_oob[rw_name].annotations
        assert ann_rw is not None and ann_rw.read_only_hint is False

    await _assert_mcp_pruning_and_cli_mcp_dispatch(tmp_path, mcp_ws)


async def _assert_mcp_pruning_and_cli_mcp_dispatch(tmp_path: Path, mcp_ws: Path) -> None:
    cli_deps = _build_cli_research_deps(tmp_path)
    mcp_deps = MeridianMcpDependencies(
        search_provider=cli_deps.search_provider,
        artifact_lake=cli_deps.artifact_lake,
        hybrid_index=cli_deps.hybrid_index,
        state_store=cli_deps.state_store,
        secret_provider=cli_deps.secret_provider,
        synthesizer_model_override=cli_deps.synthesizer_runtime_model,
        falsifier_model_override=cli_deps.falsifier_runtime_model,
    )
    server = build_meridian_mcp_server(
        mcp_ws,
        connectors=(_GatedWriteStubConnector("stub_c"),),
        runtime_deps=mcp_deps,
    )
    by_name = {t.name: t for t in await server.list_tools()}
    assert "stub_read_lookup" in by_name
    assert "stub_stage_draft" in by_name
    assert "stub_gated_write" not in by_name
    assert by_name["stub_stage_draft"].annotations is not None
    assert by_name["stub_stage_draft"].annotations.read_only_hint is False

    _ = await server.call_tool("meridian_list_profiles", {})
    _ = await server.call_tool("meridian_list_capabilities", {})
    _ = await server.call_tool(
        "meridian_run_profile",
        {"profile_id": "software_advisory", "query": "Test MCP profile run"},
    )
    _ = await server.call_tool(
        "meridian_ingest_vertical",
        {"connector_id": "stub_c", "limit": 5},
    )

    launched: list[MCPServer[object]] = []
    rc_mcp, _, _ = _run_cli_capture(
        (
            "mcp",
            "--root",
            "mcp_ws",
            "--feed-url",
            "https://feeds.example.com/cli.xml",
            "--pocketcasts-credential-uri",
            "env://PC_TOK",
        ),
        tmp_path,
        deps=MeridianCliDependencies(mcp_runner_override=launched.append),
    )
    assert rc_mcp == 0 and len(launched) == 1


@given(
    escape_rel=st.sampled_from(("../outside", "../../etc/passwd", "sub/../../outside")),
)
def test_hypothesis_cli_contained_path_escapes_rejected(escape_rel: str) -> None:
    """Property: any parent-traversal path on --output-dir, --config, or mcp --root returns 1."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        anchor = Path(tmp_dir).resolve()
        for argv in (
            ("seal", "--output-dir", escape_rel),
            ("ingest-vertical", "--config", escape_rel),
            ("mcp", "--root", escape_rel),
        ):
            rc, _out, err = _run_cli_capture(argv, anchor)
            assert rc == 1
            assert "meridian error:" in err


def test_cli_exception_exit_codes_across_mandated_error_types(tmp_path: Path) -> None:
    """CLI catches mandated runtime/validation/HTTP/CAS error classes and returns exit code 1."""
    rc_missing, _, err_missing = _run_cli_capture(
        ("ingest-vertical", "--config", "nonexistent.toml"),
        tmp_path,
    )
    assert rc_missing == 1 and "meridian error:" in err_missing
    rc_unconf, _, err_unconf = _run_cli_capture(
        ("ingest-vertical", "--connector", "pocketcasts"),
        tmp_path,
    )
    assert rc_unconf == 1 and "not configured" in err_unconf

    for fault in (
        ImportError("missing optional driver"),
        TypeError("type mismatch"),
        OSError("io fault"),
        TimeoutError("timed out"),
        RuntimeError("runtime abort"),
        CasConflictError("cas version mismatch"),
        httpx.ConnectError("network unreachable"),
    ):
        deps = _build_cli_research_deps(tmp_path, search_fault=fault)
        rc, _, err = _run_cli_capture(
            ("run-profile", "--profile", "software_advisory", "--query", "fault probe"),
            tmp_path,
            deps=deps,
        )
        assert rc == 1
        assert "meridian error:" in err


def test_transactional_two_file_sealer_rollback_and_positive_seal(tmp_path: Path) -> None:
    """write_sealed_pair_transactional restores both files on second-write fault; seal succeeds."""
    bp_cp = ContainedPath.from_parts(tmp_path, "blueprint.json")
    ds_cp = ContainedPath.from_parts(tmp_path, "dossier.json")
    atomic_write_contained_text(bp_cp, '{"prior": "blueprint"}\n')
    atomic_write_contained_text(ds_cp, '{"prior": "dossier"}\n')

    calls = {"n": 0}

    def _fail_on_second(target: ContainedPath, content: str) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            atomic_write_contained_text(target, content)
            return
        msg = "simulated second-file write failure"
        raise OSError(msg)

    with pytest.raises(OSError, match="simulated second-file"):
        write_sealed_pair_transactional(
            bp_cp,
            '{"mutated": "blueprint"}\n',
            ds_cp,
            '{"mutated": "dossier"}\n',
            writer_fn=_fail_on_second,
        )
    assert bp_cp.resolved_path.read_bytes() == b'{"prior": "blueprint"}\n'
    assert ds_cp.resolved_path.read_bytes() == b'{"prior": "dossier"}\n'

    fresh_dir = ContainedPath.from_parts(tmp_path, "fresh").resolved_path
    fresh_bp = ContainedPath.from_parts(fresh_dir, "blueprint.json")
    fresh_ds = ContainedPath.from_parts(fresh_dir, "dossier.json")
    calls["n"] = 0
    with pytest.raises(OSError, match="simulated second-file"):
        write_sealed_pair_transactional(
            fresh_bp,
            '{"new": "bp"}\n',
            fresh_ds,
            '{"new": "ds"}\n',
            writer_fn=_fail_on_second,
        )
    assert not fresh_bp.resolved_path.exists()
    assert not fresh_ds.resolved_path.exists()

    _assert_positive_workspace_seal_fixture(tmp_path)


def _assert_positive_workspace_seal_fixture(tmp_path: Path) -> None:
    repo_anchor = Path(__file__).resolve().parents[1]
    ws = ContainedPath.from_parts(tmp_path, "seal_ws").resolved_path
    shutil.copytree(
        ContainedPath.from_parts(repo_anchor, ".jezz").resolved_path,
        ws / ".jezz",
    )
    shutil.copy(
        ContainedPath.from_parts(repo_anchor, "pyproject.toml").resolved_path,
        ws / "pyproject.toml",
    )
    shutil.copytree(
        ContainedPath.from_parts(repo_anchor, "src").resolved_path,
        ws / "src",
    )
    shutil.copytree(
        ContainedPath.from_parts(repo_anchor, "tests").resolved_path,
        ws / "tests",
    )
    runner = InProcessGateRunner(dynamic_check=_count_fixture_units)
    audit = seal_meridian_workspace(
        ws,
        output_dir=Path("sealed_out"),
        gate_runner=runner,
    )
    assert audit.is_occupancy_sealed is True
    assert ContainedPath.from_parts(ws, "sealed_out/blueprint.json").resolved_path.is_file()
    assert ContainedPath.from_parts(ws, "sealed_out/dossier.json").resolved_path.is_file()

    rc_seal, out_seal, _ = _run_cli_capture(
        ("seal", "--output-dir", "cli_sealed"),
        ws,
        deps=MeridianCliDependencies(gate_runner_override=runner),
    )
    assert rc_seal == 0 and "OCCUPANCY_SEALED" in out_seal
    assert ContainedPath.from_parts(ws, "cli_sealed/blueprint.json").resolved_path.is_file()
    assert ContainedPath.from_parts(ws, "cli_sealed/dossier.json").resolved_path.is_file()
