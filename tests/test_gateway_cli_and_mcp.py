"""Unit and Hypothesis property tests for ``meridian.gateway`` (INV-008, 012)."""

import argparse
import asyncio
import inspect
import io
import json
import shutil
import tempfile
import tomllib
from collections.abc import Awaitable, Mapping, Sequence
from pathlib import Path

import httpx
import pytest
from alloy.domain import ValidatedCoreEnvelope
from augur.connectors import CapacitiesDraftMode
from augur.domain import (
    MAX_AGENT_TURN_TIMEOUT_SEC,
    MIN_AGENT_TURN_TIMEOUT_SEC,
    BoundConnectorCapability,
    BoundedHttpTimeoutSec,
    BoundedIngestBatchLimit,
    ConnectorCapabilitySpec,
    ConnectorPort,
    FetchedDocument,
    MutationPosture,
    SearchQuery,
    SearchResultItem,
    are_distinct_model_families,
    posture_to_rank,
)
from bedrock.aws import (
    DynamoAttrValue,
    DynamoGetItemEnvelope,
    DynamoOperationalStateStore,
    DynamoQueryEnvelope,
    S3ArtifactLake,
    S3GetObjectEnvelope,
    S3HeadObjectEnvelope,
)
from bedrock.domain import (
    BoundedSearchTopK,
    CasConflictError,
    EmbeddingVectorTuple,
    HybridSearchHit,
    IndexedPassage,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore
from hypothesis import given
from hypothesis import strategies as st
from jezz.agents.workspace import InProcessGateRunner, WorkspaceSandbox
from jezz.codes.polyglot_ir import InspectedUnit
from jezz.guards import ContainedPath, FiniteFloat, IdentifierStr, NonNegativeInt, ShortText
from jezz.secrets import DEFAULT_AGENT_REASON
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult
from pydantic import SecretStr, ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from meridian.connectors import FeedConnectorConfig, FeedPollFailure, FeedVerticalConnector
from meridian.domain import DomainProfileRunResult
from meridian.gateway import (
    BedrockTomlSection,
    BibliographicTomlSection,
    CapacitiesTomlSection,
    FeedsTomlSection,
    McpConnectorIngestReport,
    McpProfilesCatalogReport,
    MeridianBedrockPorts,
    MeridianCliDependencies,
    MeridianConnectorsToml,
    MeridianMcpDependencies,
    ModelsTomlSection,
    PocketCastsTomlSection,
    ProfileModelOverride,
    atomic_write_contained_text,
    build_bibliographic_connector_config,
    build_meridian_mcp_server,
    load_contained_connectors_toml,
    resolve_meridian_bedrock_ports,
    resolve_profile_with_overrides,
    resolve_vertical_connectors,
    run_meridian_cli,
    seal_meridian_workspace,
    write_sealed_pair_transactional,
)
from meridian.profiles import get_builtin_profile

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
    """SearchProviderPort double with LCOM4 == 1 and optional injected fault or delay."""

    def __init__(
        self,
        body_text: str,
        fault: Exception | None = None,
        sleep_sec: float = 0.0,
    ) -> None:
        self._state: tuple[str, Exception | None, float] = (body_text, fault, sleep_sec)

    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        _ = query
        body, fault, sleep_sec = self._state
        if sleep_sec > 0.0:
            await asyncio.sleep(sleep_sec)
        if fault is not None:
            raise fault
        return (
            SearchResultItem(
                url="https://advisories.example.com/gw",
                title="Gateway Source",
                snippet=body[:80],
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

    def __init__(
        self,
        cid: str,
        ingest_fault: Exception | None = None,
        ingest_sleep_sec: float = 0.0,
    ) -> None:
        self._state: tuple[str, Exception | None, float] = (cid, ingest_fault, ingest_sleep_sec)

    @property
    def connector_id(self) -> IdentifierStr:
        return self._state[0]

    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        cid = self._state[0]
        return (
            ConnectorCapabilitySpec(
                connector_id=cid,
                name="stub_read_lookup",
                description="Read lookup.",
                posture=MutationPosture.READ_ONLY,
                posture_rank=posture_to_rank(MutationPosture.READ_ONLY),
            ),
            ConnectorCapabilitySpec(
                connector_id=cid,
                name="stub_stage_draft",
                description="Draft stage.",
                posture=MutationPosture.DRAFT_ONLY,
                posture_rank=posture_to_rank(MutationPosture.DRAFT_ONLY),
            ),
            ConnectorCapabilitySpec(
                connector_id=cid,
                name="stub_gated_write",
                description="Gated write that MCP must prune.",
                posture=MutationPosture.GATED_WRITE,
                posture_rank=posture_to_rank(MutationPosture.GATED_WRITE),
            ),
        )

    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        cid = self._state[0]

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
        _ = limit
        _cid, fault, sleep_sec = self._state
        if sleep_sec > 0.0:
            await asyncio.sleep(sleep_sec)
        if fault is not None:
            raise fault
        return ()


def _build_anchor_synth_model(
    claim_id: str,
    doc_text: str,
    confidence: float = 0.91,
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


def _build_cli_research_deps(
    tmp_path: Path,
    cap_http: httpx.AsyncClient | None = None,
    feed_conn: ConnectorPort | None = None,
    search_fault: Exception | None = None,
) -> MeridianCliDependencies:
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "cli_lake"))
    state = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "cli_state.db"))
    doc_text = "Critical CVE-2026-9900 vulnerability in gateway parser < 1.2.0."
    synth = _build_anchor_synth_model("clm-gw-1", doc_text, confidence=0.91)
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
    assert len(catalog.profiles) == 4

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
        KeyError("unmapped_lookup_key"),
    ):
        deps = _build_cli_research_deps(tmp_path, search_fault=fault)
        rc, _, err = _run_cli_capture(
            ("run-profile", "--profile", "software_advisory", "--query", "fault probe"),
            tmp_path,
            deps=deps,
        )
        assert rc == 1
        assert "meridian error:" in err


def _assert_inv012_toml_bounds_and_cli_exit_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError):
        FeedsTomlSection(timeout_sec=0)
    with pytest.raises(ValidationError):
        FeedsTomlSection(item_limit_per_feed=0)
    with pytest.raises(ValidationError):
        PocketCastsTomlSection(timeout_sec=0)
    with pytest.raises(ValidationError):
        PocketCastsTomlSection(item_limit=0)
    with pytest.raises(ValidationError):
        CapacitiesTomlSection(timeout_sec=0)

    rc_help, _, _ = _run_cli_capture(("--help",), tmp_path)
    assert rc_help == 0
    rc_bad_flag, _, _ = _run_cli_capture(("--unknown-flag",), tmp_path)
    assert rc_bad_flag == 2

    base_deps = _build_cli_research_deps(tmp_path)
    unwrapped_cli = inspect.unwrap(run_meridian_cli)
    for invalid_timeout in (float("nan"), float("inf"), float("-inf"), 0.0, -2.5):
        bad_deps = base_deps.model_copy(update={"cli_timeout_sec": invalid_timeout})
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        rc_bad = unwrapped_cli(
            ("run-profile", "--profile", "software_advisory", "--query", "nan deadline"),
            stdout=out_buf,
            stderr=err_buf,
            workspace_root=tmp_path,
            deps=bad_deps,
        )
        assert rc_bad == 1
        assert "timeout_sec must be finite" in err_buf.getvalue()

    def _parse_exit_none(_self: argparse.ArgumentParser, _args: list[str]) -> argparse.Namespace:
        raise SystemExit(None)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _parse_exit_none)
    rc_none, _, _ = _run_cli_capture(("list-profiles",), tmp_path)
    assert rc_none == 0


async def test_inv012_cli_deadlines_exit_codes_mcp_timeouts_and_toml_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI rejects non-finite timeouts and SystemExit(None)->0; MCP enforces 120s ToolError."""
    with monkeypatch.context() as parse_ctx:
        _assert_inv012_toml_bounds_and_cli_exit_mapping(tmp_path, parse_ctx)

    mcp_ws = ContainedPath.from_parts(tmp_path, "mcp_inv012").resolved_path
    key_err_server = build_meridian_mcp_server(
        mcp_ws,
        connectors=(_GatedWriteStubConnector("stub_fault", ingest_fault=KeyError("missing_k")),),
        runtime_deps=MeridianMcpDependencies(
            search_provider=_HermeticSearch("body", fault=KeyError("missing_search_k")),
            artifact_lake=LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "mcp_lake")),
            hybrid_index=_InMemoryIndex(),
            state_store=LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "mcp_state.db")),
        ),
    )
    with pytest.raises(ToolError):
        await key_err_server.call_tool("meridian_ingest_vertical", {"connector_id": "stub_fault"})
    with pytest.raises(ToolError):
        await key_err_server.call_tool(
            "meridian_run_profile",
            {"profile_id": "software_advisory", "query": "KeyError conversion"},
        )

    observed_timeouts: list[float | None] = []
    real_wait_for = asyncio.wait_for

    async def _fast_wait_for[T](fut: Awaitable[T], timeout: float | None) -> T:
        observed_timeouts.append(timeout)
        return await real_wait_for(fut, timeout=0.01)

    slow_server = build_meridian_mcp_server(
        mcp_ws,
        connectors=(_GatedWriteStubConnector("stub_slow", ingest_sleep_sec=0.2),),
        runtime_deps=MeridianMcpDependencies(
            search_provider=_HermeticSearch("body", sleep_sec=0.2),
            artifact_lake=LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "mcp_lake2")),
            hybrid_index=_InMemoryIndex(),
            state_store=LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "mcp_state2.db")),
        ),
    )
    monkeypatch.setattr(asyncio, "wait_for", _fast_wait_for)
    with pytest.raises(ToolError, match="timed out"):
        await slow_server.call_tool("meridian_ingest_vertical", {"connector_id": "stub_slow"})
    with pytest.raises(ToolError, match="timed out"):
        await slow_server.call_tool(
            "meridian_run_profile",
            {"profile_id": "software_advisory", "query": "Timeout conversion"},
        )
    assert observed_timeouts == [600.0, 600.0]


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


def test_inv014_atomic_write_contained_text_utf8_byte_cap(tmp_path: Path) -> None:
    """atomic_write_contained_text rejects multi-byte UTF-8 payloads > 16,777,216 bytes."""
    oversized_utf8 = "\u00e9" * 8_388_609
    assert len(oversized_utf8) <= 16_777_216
    assert len(oversized_utf8.encode("utf-8")) > 16_777_216

    target_cp = ContainedPath.from_parts(tmp_path, "utf8_cap/oversized.json")
    with pytest.raises(ValueError, match=r"16777216|UTF-8|byte"):
        atomic_write_contained_text(target_cp, oversized_utf8)
    assert not target_cp.resolved_path.exists()
    assert not target_cp.resolved_path.parent.exists()

    valid_cp = ContainedPath.from_parts(tmp_path, "utf8_ok/valid.json")
    valid_text = '{"note": "\u00e9\U0001f680"}\n'
    atomic_write_contained_text(valid_cp, valid_text)
    assert valid_cp.resolved_path.read_text(encoding="utf-8") == valid_text


class _SimAwsClientError(RuntimeError):
    """Typed AWS SDK error carrier exposing ``response['Error']['Code']`` without ignores."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response: dict[str, dict[str, object]] = {"Error": {"Code": code}}


class _HermeticS3Client:
    """In-memory S3 client double satisfying S3ArtifactLake protocol with LCOM4 == 1."""

    def __init__(self) -> None:
        self._objects: dict[tuple[str, str], tuple[bytes, str, str, dict[str, str]]] = {}

    def put_object(self, **kwargs: object) -> dict[str, str]:
        bucket = str(kwargs["Bucket"])
        key = str(kwargs["Key"])
        raw_body = kwargs["Body"]
        body = bytes(raw_body) if isinstance(raw_body, bytes | bytearray) else b""
        ctype = str(kwargs.get("ContentType", "application/octet-stream"))
        chk = str(kwargs.get("ChecksumSHA256", ""))
        raw_meta = kwargs.get("Metadata")
        meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
        self._objects[(bucket, key)] = (body, ctype, chk, meta)
        return {"ETag": '"s3-etag"'}

    def head_object(self, *, Bucket: str, Key: str) -> S3HeadObjectEnvelope:
        entry = self._objects.get((Bucket, Key))
        if entry is None:
            raise _SimAwsClientError("404")
        body, ctype, chk, meta = entry
        return {
            "ContentLength": len(body),
            "ContentType": ctype,
            "ChecksumSHA256": chk,
            "Metadata": meta,
        }

    def get_object(self, *, Bucket: str, Key: str) -> S3GetObjectEnvelope:
        entry = self._objects.get((Bucket, Key))
        if entry is None:
            raise _SimAwsClientError("NoSuchKey")
        body, ctype, chk, meta = entry
        return {
            "Body": io.BytesIO(body),
            "ContentLength": len(body),
            "ContentType": ctype,
            "ChecksumSHA256": chk,
            "Metadata": meta,
        }


class _HermeticDynamoClient:
    """In-memory DynamoDB client double satisfying DynamoOperationalStateStore with LCOM4 == 1."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str, str], dict[str, DynamoAttrValue]] = {}

    def get_item(
        self,
        *,
        TableName: str,
        Key: Mapping[str, DynamoAttrValue],
        ConsistentRead: bool = True,
    ) -> DynamoGetItemEnvelope:
        _ = ConsistentRead
        row = self._rows.get((TableName, Key["pk"]["S"], Key["sk"]["S"]))
        return {"Item": row} if row is not None else {}

    def put_item(
        self,
        *,
        TableName: str,
        Item: Mapping[str, DynamoAttrValue],
        ConditionExpression: str,
        ExpressionAttributeNames: Mapping[str, str] | None = None,
        ExpressionAttributeValues: Mapping[str, DynamoAttrValue] | None = None,
    ) -> Mapping[str, str]:
        _ = ExpressionAttributeNames
        key = (TableName, Item["pk"]["S"], Item["sk"]["S"])
        existing = self._rows.get(key)
        if ConditionExpression == "attribute_not_exists(pk)" and existing is not None:
            raise _SimAwsClientError("ConditionalCheckFailedException")
        if ExpressionAttributeValues is not None:
            exp_ver = ExpressionAttributeValues[":expected_ver"]["N"]
            if existing is None or existing["version"]["N"] != exp_ver:
                raise _SimAwsClientError("ConditionalCheckFailedException")
        self._rows[key] = dict(Item)
        return {}

    def query(
        self,
        *,
        TableName: str,
        KeyConditionExpression: str,
        ExpressionAttributeValues: Mapping[str, DynamoAttrValue],
        ScanIndexForward: bool = True,
        Limit: int = 100,
    ) -> DynamoQueryEnvelope:
        _ = (KeyConditionExpression, ScanIndexForward)
        target_pk = ExpressionAttributeValues[":pk"]["S"]
        matched = [
            row
            for (tbl, pk, _sk), row in sorted(self._rows.items())
            if tbl == TableName and pk == target_pk
        ][:Limit]
        return {"Items": matched}


_BEDROCK_MANIFEST_SAMPLE: str = (
    'schema_version = "1.0"\n'
    'aws_region = "us-east-1"\n'
    "timeout_sec = 12\n\n"
    "[lake]\n"
    'bucket_name = "meridian-sor-lake"\n'
    'key_prefix = "meridian"\n'
    "enforce_public_access_block = true\n"
    "enforce_versioning = true\n"
    'sse_algorithm = "AES256"\n\n'
    "[state]\n"
    'table_name = "meridian_operational_state"\n'
    'billing_mode = "PAY_PER_REQUEST"\n'
    "deletion_protection = true\n\n"
    "[index]\n"
    'storage_uri = "s3://meridian-sor-lake/lancedb"\n'
    'table_name = "meridian_passages"\n'
)


def _assert_inv015_manifest_port_binding_and_escapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = ContainedPath.from_parts(tmp_path, "bedrock_ws").resolved_path
    offline: MeridianBedrockPorts = resolve_meridian_bedrock_ports(ws)
    assert isinstance(offline.artifact_lake, LocalCasArtifactLake)
    assert isinstance(offline.hybrid_index, LanceHybridIndex)
    assert isinstance(offline.state_store, LocalSqliteStateStore)
    assert offline.manifest_path is None

    atomic_write_contained_text(
        ContainedPath.from_parts(ws, "infra/bedrock.toml"),
        _BEDROCK_MANIFEST_SAMPLE,
    )
    atomic_write_contained_text(
        ContainedPath.from_parts(ws, ".meridian/connectors.toml"),
        '[bedrock]\nmanifest = "infra/bedrock.toml"\n\n'
        "[capacities]\n"
        'space_id = "sp-toml-01"\n'
        'credential_uri = "env://CAP_TOK"\n'
        'api_version = "2026-03-01"\n'
        'default_mode = "daily_note_append"\n'
        'default_structure_id = "struct-toml-01"\n',
    )
    loaded_toml: MeridianConnectorsToml = load_contained_connectors_toml(ws)
    assert loaded_toml.bedrock == BedrockTomlSection(manifest="infra/bedrock.toml")
    assert loaded_toml.capacities.default_mode == CapacitiesDraftMode.DAILY_NOTE_APPEND
    assert loaded_toml.capacities.default_structure_id == "struct-toml-01"
    assert loaded_toml.capacities.api_version == "2026-03-01"

    monkeypatch.setattr(
        "lancedb.connect",
        lambda _uri, **_kw: object(),
    )
    aws_ports = resolve_meridian_bedrock_ports(
        ws,
        toml_manifest_rel=loaded_toml.bedrock.manifest,
    )
    assert isinstance(aws_ports.artifact_lake, S3ArtifactLake)
    assert isinstance(aws_ports.hybrid_index, LanceHybridIndex)
    assert isinstance(aws_ports.state_store, DynamoOperationalStateStore)
    assert aws_ports.manifest_path is not None
    assert aws_ports.manifest_path.relative_posix == "infra/bedrock.toml"

    for escape_argv in (
        ("run-profile", "--query", "probe", "--bedrock-manifest", "../escape.toml"),
        ("ingest-vertical", "--bedrock-manifest", "../escape.toml"),
        ("mcp", "--bedrock-manifest", "../escape.toml"),
    ):
        rc_esc, _out_esc, err_esc = _run_cli_capture(escape_argv, ws)
        assert rc_esc == 1 and "meridian error:" in err_esc


async def test_inv015_and_inv016_bedrock_manifest_ports_and_capacities_v2_cli_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI and MCP wire [bedrock] S3/Lance/Dynamo ports and Capacities OpenAPI v2 options."""
    _assert_inv015_manifest_port_binding_and_escapes(tmp_path, monkeypatch)

    ws = ContainedPath.from_parts(tmp_path, "bedrock_e2e").resolved_path
    atomic_write_contained_text(
        ContainedPath.from_parts(ws, "bedrock.toml"),
        _BEDROCK_MANIFEST_SAMPLE,
    )
    atomic_write_contained_text(
        ContainedPath.from_parts(ws, ".meridian/connectors.toml"),
        '[bedrock]\nmanifest = "bedrock.toml"\n\n'
        "[capacities]\n"
        'space_id = "sp-mcp-01"\n'
        'credential_uri = "env://CAP_TOK"\n'
        'api_version = "2026-03-01"\n'
        'default_mode = "daily_note_append"\n'
        'default_structure_id = "struct-mcp-01"\n',
    )
    s3_lake = S3ArtifactLake(
        "meridian-sor-lake",
        key_prefix="meridian",
        client=_HermeticS3Client(),
    )
    dynamo_store = DynamoOperationalStateStore(
        "meridian_operational_state",
        client=_HermeticDynamoClient(),
    )
    doc_text = "Critical CVE-2026-5511 advisory archived in S3 lake."
    s3_rec = s3_lake.put_blob(doc_text.encode("utf-8"), media_type="text/plain")
    assert s3_rec.artifact_uri.startswith("s3://meridian-sor-lake/meridian/sha256/")
    synth = _build_anchor_synth_model("clm-aws-1", doc_text, confidence=0.92)
    fals = TestModel(
        custom_output_args={
            "outcome": "supported",
            "rationale": "Confirmed in S3 artifact.",
            "contradicting_spans": [],
        }
    )
    cap_calls: list[tuple[str, str, bytes]] = []

    def _http_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/rss.xml":
            return httpx.Response(200, content=_RSS_WIRE_XML)
        cap_calls.append(
            (
                req.url.path,
                req.headers.get("X-Capacities-Api-Version", ""),
                req.content,
            )
        )
        return httpx.Response(200, json={"id": "cap-aws-01"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_http_handler)) as mock_http:
        feed_conn = FeedVerticalConnector(
            FeedConnectorConfig.from_unclamped(feed_urls=("https://feeds.example.com/rss.xml",)),
            state_store=dynamo_store,
            http_client=mock_http,
        )
        cli_deps = MeridianCliDependencies(
            search_provider=_HermeticSearch(doc_text),
            artifact_lake=s3_lake,
            hybrid_index=_InMemoryIndex(),
            state_store=dynamo_store,
            secret_provider=_HermeticVault({"env://CAP_TOK": "cap-val"}),
            capacities_http_client=mock_http,
            connectors=(feed_conn,),
            synthesizer_runtime_model=synth,
            falsifier_runtime_model=fals,
        )
        for profile_id in ("software_advisory", "personal_synthesis", "media_feeds"):
            rc_dry, out_dry, _ = _run_cli_capture(
                (
                    "run-profile",
                    "--profile",
                    profile_id,
                    "--query",
                    "CVE-2026-5511",
                    "--bedrock-manifest",
                    "bedrock.toml",
                    "--publish-capacities",
                    "--capacities-mode",
                    "markdown_object",
                    "--capacities-structure-id",
                    "struct-cli-01",
                    "--capacities-api-version",
                    "2026-03-01",
                ),
                ws,
                deps=cli_deps,
            )
            assert rc_dry == 0
            parsed_dry = DomainProfileRunResult.model_validate_json(out_dry)
            assert parsed_dry.capacities_dry_run is True
            assert cap_calls == []

        rc_apply, out_apply, _ = _run_cli_capture(
            (
                "run-profile",
                "--profile",
                "software_advisory",
                "--query",
                "CVE-2026-5511",
                "--bedrock-manifest",
                "bedrock.toml",
                "--publish-capacities",
                "--apply",
                "--capacities-mode",
                "markdown_object",
                "--capacities-structure-id",
                "struct-cli-01",
                "--capacities-api-version",
                "2026-03-01",
            ),
            ws,
            deps=cli_deps,
        )
        assert rc_apply == 0
        parsed_apply = DomainProfileRunResult.model_validate_json(out_apply)
        assert parsed_apply.capacities_dry_run is False
        assert cap_calls[-1][0] == "/object/markdown"
        assert cap_calls[-1][1] == "2026-03-01"
        assert b"struct-cli-01" in cap_calls[-1][2]

        await _assert_inv015_inv016_ingest_and_mcp_toml(
            ws,
            cli_deps,
            dynamo_store,
            feed_conn,
            cap_calls,
        )


async def _assert_inv015_inv016_ingest_and_mcp_toml(
    ws: Path,
    cli_deps: MeridianCliDependencies,
    dynamo_store: DynamoOperationalStateStore,
    feed_conn: ConnectorPort,
    cap_calls: list[tuple[str, str, bytes]],
) -> None:
    rc_ing, out_ing, _ = _run_cli_capture(
        (
            "ingest-vertical",
            "--connector",
            "feeds",
            "--bedrock-manifest",
            "bedrock.toml",
        ),
        ws,
        deps=cli_deps,
    )
    assert rc_ing == 0
    assert McpConnectorIngestReport.model_validate_json(out_ing).envelopes_ingested == 1
    assert dynamo_store.list_namespace_keys("meridian_vertical_feed_watermarks") != ()

    mcp_server = build_meridian_mcp_server(
        ws,
        connectors=(feed_conn,),
        bedrock_manifest_rel="bedrock.toml",
        runtime_deps=MeridianMcpDependencies(
            search_provider=cli_deps.search_provider,
            artifact_lake=cli_deps.artifact_lake,
            hybrid_index=cli_deps.hybrid_index,
            state_store=dynamo_store,
            secret_provider=cli_deps.secret_provider,
            capacities_http_client=cli_deps.capacities_http_client,
            synthesizer_model_override=cli_deps.synthesizer_runtime_model,
            falsifier_model_override=cli_deps.falsifier_runtime_model,
        ),
    )
    assert mcp_server.version == "0.5.0"
    _ = await mcp_server.call_tool(
        "meridian_run_profile",
        {
            "profile_id": "software_advisory",
            "query": "MCP TOML Capacities config wiring",
            "dossier_id": "dos-mcp-aws-01",
            "publish_capacities": True,
            "apply_capacities_write": True,
        },
    )
    assert cap_calls[-1][0] == "/blocks/daily-note/append"
    assert cap_calls[-1][1] == "2026-03-01"


class _CountingSearch:
    """SearchProviderPort spy counting invocations to prove zero-I/O fail-closed rejection."""

    def __init__(self, counters: dict[str, int]) -> None:
        self._counters: dict[str, int] = counters

    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        _ = query
        self._counters["calls"] = self._counters.get("calls", 0) + 1
        return ()

    async def fetch(
        self,
        url: ShortText,
        *,
        timeout_sec: BoundedHttpTimeoutSec = 15,
    ) -> FetchedDocument:
        _ = timeout_sec
        self._counters["calls"] = self._counters.get("calls", 0) + 1
        return FetchedDocument(
            url=url,
            title="Unused",
            content_text="Unused",
            media_type="text/plain",
        )


def _assert_models_toml_validation_and_unknown_profile_rejection(tmp_path: Path) -> None:
    ws = ContainedPath.from_parts(tmp_path, "models_toml_ws").resolved_path
    atomic_write_contained_text(
        ContainedPath.from_parts(ws, ".meridian/connectors.toml"),
        "[models]\n"
        'synthesizer_model = "antigravity:claude-sonnet-5-5-low"\n'
        'falsifier_model = "google:gemini-3.8-flash"\n'
        "agent_timeout_sec = 180\n\n"
        "[models.profiles.software_advisory]\n"
        'synthesizer_model = "openai:gpt-5"\n'
        "agent_timeout_sec = 240\n",
    )
    loaded = load_contained_connectors_toml(ws)
    assert loaded.models.synthesizer_model == "antigravity:claude-sonnet-5-5-low"
    assert loaded.models.falsifier_model == "google:gemini-3.8-flash"
    assert loaded.models.agent_timeout_sec == 180
    assert loaded.models.profiles["software_advisory"] == ProfileModelOverride(
        synthesizer_model="openai:gpt-5",
        agent_timeout_sec=240,
    )

    bad_ws = ContainedPath.from_parts(tmp_path, "unknown_prof_ws").resolved_path
    atomic_write_contained_text(
        ContainedPath.from_parts(bad_ws, ".meridian/connectors.toml"),
        '[models.profiles.nonexistent_profile]\nsynthesizer_model = "openai:gpt-5"\n',
    )
    with pytest.raises(ValidationError, match="nonexistent_profile"):
        load_contained_connectors_toml(bad_ws)
    with pytest.raises(ValidationError):
        ModelsTomlSection(agent_timeout_sec=0)
    with pytest.raises(ValidationError):
        ProfileModelOverride(agent_timeout_sec=MAX_AGENT_TURN_TIMEOUT_SEC + 1)


async def _assert_cli_and_mcp_four_tier_precedence(tmp_path: Path) -> None:
    ws = ContainedPath.from_parts(tmp_path, "precedence_ws").resolved_path
    atomic_write_contained_text(
        ContainedPath.from_parts(ws, ".meridian/connectors.toml"),
        "[models]\n"
        'synthesizer_model = "antigravity:claude-sonnet-5-5-low"\n'
        'falsifier_model = "google:gemini-3.8-flash"\n'
        "agent_timeout_sec = 180\n\n"
        "[models.profiles.software_advisory]\n"
        'synthesizer_model = "openai:gpt-5"\n'
        "agent_timeout_sec = 240\n",
    )
    cli_deps = _build_cli_research_deps(tmp_path)
    assert cli_deps.cli_timeout_sec == 600.0

    rc_t3, out_t3, _ = _run_cli_capture(
        ("run-profile", "--profile", "personal_synthesis", "--query", "Tier 3 global TOML"),
        ws,
        deps=cli_deps,
    )
    assert rc_t3 == 0
    res_t3 = DomainProfileRunResult.model_validate_json(out_t3)
    assert res_t3.dossier.synthesizer_model == "antigravity:claude-sonnet-5-5-low"
    assert res_t3.dossier.falsifier_model == "google:gemini-3.8-flash"

    rc_t2, out_t2, _ = _run_cli_capture(
        ("run-profile", "--profile", "software_advisory", "--query", "Tier 2 profile TOML"),
        ws,
        deps=cli_deps,
    )
    assert rc_t2 == 0
    res_t2 = DomainProfileRunResult.model_validate_json(out_t2)
    assert res_t2.dossier.synthesizer_model == "openai:gpt-5"
    assert res_t2.dossier.falsifier_model == "google:gemini-3.8-flash"

    rc_t1, out_t1, _ = _run_cli_capture(
        (
            "run-profile",
            "--profile",
            "software_advisory",
            "--query",
            "Tier 1 CLI flags",
            "--synthesizer-model",
            "mistral:mistral-large-latest",
            "--falsifier-model",
            "anthropic:claude-sonnet-4-6",
            "--agent-timeout-sec",
            "300",
        ),
        ws,
        deps=cli_deps,
    )
    assert rc_t1 == 0
    res_t1 = DomainProfileRunResult.model_validate_json(out_t1)
    assert res_t1.dossier.synthesizer_model == "mistral:mistral-large-latest"
    assert res_t1.dossier.falsifier_model == "anthropic:claude-sonnet-4-6"

    await _assert_mcp_override_tool_execution(ws, cli_deps)


async def _assert_mcp_override_tool_execution(
    ws: Path,
    cli_deps: MeridianCliDependencies,
) -> None:
    server = build_meridian_mcp_server(
        ws,
        runtime_deps=MeridianMcpDependencies(
            search_provider=cli_deps.search_provider,
            artifact_lake=cli_deps.artifact_lake,
            hybrid_index=cli_deps.hybrid_index,
            state_store=cli_deps.state_store,
            secret_provider=cli_deps.secret_provider,
            synthesizer_model_override=cli_deps.synthesizer_runtime_model,
            falsifier_model_override=cli_deps.falsifier_runtime_model,
        ),
    )
    tools = {t.name: t for t in await server.list_tools()}
    run_schema = tools["meridian_run_profile"].input_schema
    props = run_schema.get("properties", {})
    assert isinstance(props, dict)
    assert {"synthesizer_model", "falsifier_model", "agent_timeout_sec"}.issubset(props)

    mcp_t2 = await server.call_tool(
        "meridian_run_profile",
        {"profile_id": "software_advisory", "query": "MCP Tier 2 TOML"},
    )
    assert isinstance(mcp_t2, CallToolResult)
    parsed_mcp_t2 = DomainProfileRunResult.model_validate_json(
        json.dumps(mcp_t2.structured_content)
    )
    assert parsed_mcp_t2.dossier.synthesizer_model == "openai:gpt-5"
    assert parsed_mcp_t2.dossier.falsifier_model == "google:gemini-3.8-flash"

    mcp_t1 = await server.call_tool(
        "meridian_run_profile",
        {
            "profile_id": "software_advisory",
            "query": "MCP Tier 1 explicit args",
            "synthesizer_model": "antigravity:claude-sonnet-5-5-low",
            "falsifier_model": "google:gemini-3.8-flash",
            "agent_timeout_sec": 260,
        },
    )
    assert isinstance(mcp_t1, CallToolResult)
    parsed_mcp_t1 = DomainProfileRunResult.model_validate_json(
        json.dumps(mcp_t1.structured_content)
    )
    assert parsed_mcp_t1.dossier.synthesizer_model == "antigravity:claude-sonnet-5-5-low"
    assert parsed_mcp_t1.dossier.falsifier_model == "google:gemini-3.8-flash"


async def _assert_same_family_overrides_fail_closed_zero_io(tmp_path: Path) -> None:
    ws = ContainedPath.from_parts(tmp_path, "fail_closed_ws").resolved_path
    counters: dict[str, int] = {}
    base_deps = _build_cli_research_deps(tmp_path)
    spy_cli_deps = base_deps.model_copy(update={"search_provider": _CountingSearch(counters)})

    for bad_argv in (
        (
            "run-profile",
            "--query",
            "same google",
            "--synthesizer-model",
            "google:gemini-3.8-flash",
            "--falsifier-model",
            "google:gemini-3.8-pro",
        ),
        (
            "run-profile",
            "--query",
            "agy gemini vs google",
            "--synthesizer-model",
            "antigravity:gemini-3.8-flash",
            "--falsifier-model",
            "google:gemini-3.8-flash",
        ),
        (
            "run-profile",
            "--query",
            "invalid timeout",
            "--agent-timeout-sec",
            "0",
        ),
    ):
        rc_bad, _, err_bad = _run_cli_capture(bad_argv, ws, deps=spy_cli_deps)
        assert rc_bad == 1 and "meridian error:" in err_bad
        assert counters.get("calls", 0) == 0

    server = build_meridian_mcp_server(
        ws,
        runtime_deps=MeridianMcpDependencies(
            search_provider=_CountingSearch(counters),
            artifact_lake=base_deps.artifact_lake,
            hybrid_index=base_deps.hybrid_index,
            state_store=base_deps.state_store,
        ),
    )
    with pytest.raises(ToolError, match="distinct synthesizer and falsifier"):
        await server.call_tool(
            "meridian_run_profile",
            {
                "profile_id": "software_advisory",
                "query": "MCP same family",
                "synthesizer_model": "antigravity:gemini-3.8-flash",
                "falsifier_model": "google:gemini-3.8-pro",
            },
        )
    assert counters.get("calls", 0) == 0


async def test_inv017_inv018_four_tier_model_overrides_and_gateway_deadlines(
    tmp_path: Path,
) -> None:
    """TOML [models], CLI flags, and MCP tool args enforce 4-tier precedence and INV-003."""
    _assert_models_toml_validation_and_unknown_profile_rejection(tmp_path)
    await _assert_cli_and_mcp_four_tier_precedence(tmp_path)
    await _assert_same_family_overrides_fail_closed_zero_io(tmp_path)


_MODEL_TIER_POOL: tuple[str | None, ...] = (
    None,
    "google:gemini-3.8-flash",
    "antigravity:gemini-3.8-pro",
    "anthropic:claude-sonnet-4-6",
    "antigravity:claude-sonnet-5-5-low",
    "openai:gpt-5",
)
_TIMEOUT_TIER_POOL: tuple[int | None, ...] = (
    None,
    MIN_AGENT_TURN_TIMEOUT_SEC,
    120,
    210,
    MAX_AGENT_TURN_TIMEOUT_SEC,
)


def _coalesce_optional_int(
    tier1: int | None,
    tier2: int | None,
    tier3: int | None,
    fallback: int,
) -> int:
    for candidate in (tier1, tier2, tier3):
        if candidate is not None:
            return candidate
    return fallback


@given(
    global_pair=st.tuples(
        st.sampled_from(_MODEL_TIER_POOL),
        st.sampled_from(_MODEL_TIER_POOL),
        st.sampled_from(_TIMEOUT_TIER_POOL),
    ),
    prof_pair=st.tuples(
        st.sampled_from(_MODEL_TIER_POOL),
        st.sampled_from(_MODEL_TIER_POOL),
        st.sampled_from(_TIMEOUT_TIER_POOL),
    ),
    call_pair=st.tuples(
        st.sampled_from(_MODEL_TIER_POOL),
        st.sampled_from(_MODEL_TIER_POOL),
        st.sampled_from(_TIMEOUT_TIER_POOL),
    ),
)
def test_hypothesis_inv017_four_tier_precedence_and_family_gate(
    global_pair: tuple[str | None, str | None, int | None],
    prof_pair: tuple[str | None, str | None, int | None],
    call_pair: tuple[str | None, str | None, int | None],
) -> None:
    """Property: 4-tier resolution coalesces deterministically and enforces distinct families."""
    base = get_builtin_profile("software_advisory")
    models_sec = ModelsTomlSection(
        synthesizer_model=global_pair[0],
        falsifier_model=global_pair[1],
        agent_timeout_sec=global_pair[2],
        profiles={
            "software_advisory": ProfileModelOverride(
                synthesizer_model=prof_pair[0],
                falsifier_model=prof_pair[1],
                agent_timeout_sec=prof_pair[2],
            )
        },
    )
    call_ov = ProfileModelOverride(
        synthesizer_model=call_pair[0],
        falsifier_model=call_pair[1],
        agent_timeout_sec=call_pair[2],
    )
    exp_synth = call_pair[0] or prof_pair[0] or global_pair[0] or base.synthesizer_model
    exp_fals = call_pair[1] or prof_pair[1] or global_pair[1] or base.falsifier_model
    exp_timeout = _coalesce_optional_int(
        call_pair[2],
        prof_pair[2],
        global_pair[2],
        base.agent_timeout_sec,
    )
    if are_distinct_model_families(exp_synth, exp_fals):
        resolved = resolve_profile_with_overrides(
            base,
            models_toml=models_sec,
            call_override=call_ov,
        )
        assert resolved.synthesizer_model == exp_synth
        assert resolved.falsifier_model == exp_fals
        assert resolved.agent_timeout_sec == exp_timeout
        return
    with pytest.raises(ValueError):
        resolve_profile_with_overrides(
            base,
            models_toml=models_sec,
            call_override=call_ov,
        )


async def _assert_inv019_mcp_and_all_dead_gateway(
    tmp_path: Path,
    mock_http: httpx.AsyncClient,
    base_deps: MeridianCliDependencies,
) -> None:
    mcp_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "inv019_mcp.db"))
    mcp_feed_conn = FeedVerticalConnector(
        FeedConnectorConfig.from_unclamped(
            feed_urls=(
                "https://feeds.example.com/dead-404.xml",
                "https://feeds.example.com/rss.xml",
            )
        ),
        state_store=mcp_store,
        http_client=mock_http,
    )
    server = build_meridian_mcp_server(
        ContainedPath.from_parts(tmp_path, "inv019_mcp_ws").resolved_path,
        connectors=(mcp_feed_conn, _GatedWriteStubConnector("stub_ok")),
        runtime_deps=MeridianMcpDependencies(
            search_provider=base_deps.search_provider,
            artifact_lake=base_deps.artifact_lake,
            hybrid_index=base_deps.hybrid_index,
            state_store=mcp_store,
        ),
    )
    assert server.version == "0.5.0"
    mcp_res = await server.call_tool(
        "meridian_ingest_vertical",
        {"connector_id": "feeds", "limit": 10},
    )
    assert isinstance(mcp_res, CallToolResult)
    parsed_mcp = McpConnectorIngestReport.model_validate_json(
        json.dumps(mcp_res.structured_content)
    )
    assert parsed_mcp.envelopes_ingested == 1
    assert len(parsed_mcp.failed_feeds) == 1
    assert parsed_mcp.failed_feeds[0].feed_url == "https://feeds.example.com/dead-404.xml"

    stub_res = await server.call_tool(
        "meridian_ingest_vertical",
        {"connector_id": "stub_ok", "limit": 5},
    )
    assert isinstance(stub_res, CallToolResult)
    parsed_stub = McpConnectorIngestReport.model_validate_json(
        json.dumps(stub_res.structured_content)
    )
    assert parsed_stub.failed_feeds == ()

    stub_pc_deps = base_deps.model_copy(
        update={"connectors": (_GatedWriteStubConnector("pocketcasts"),)}
    )
    rc_stub, out_stub, _ = _run_cli_capture(
        ("ingest-vertical", "--connector", "pocketcasts", "--limit", "5"),
        tmp_path,
        deps=stub_pc_deps,
    )
    assert rc_stub == 0
    assert McpConnectorIngestReport.model_validate_json(out_stub).failed_feeds == ()

    dead_conn = FeedVerticalConnector(
        FeedConnectorConfig.from_unclamped(
            feed_urls=(
                "https://feeds.example.com/dead-404.xml",
                "https://feeds.example.com/dead-503.xml",
            )
        ),
        state_store=mcp_store,
        http_client=mock_http,
    )
    dead_cli_deps = base_deps.model_copy(update={"connectors": (dead_conn,)})
    rc_dead, _out_dead, err_dead = _run_cli_capture(
        ("ingest-vertical", "--connector", "feeds", "--limit", "10"),
        tmp_path,
        deps=dead_cli_deps,
    )
    assert rc_dead == 1 and "dead-404.xml" in err_dead

    dead_server = build_meridian_mcp_server(
        ContainedPath.from_parts(tmp_path, "inv019_dead_ws").resolved_path,
        connectors=(dead_conn,),
    )
    with pytest.raises(ToolError, match=r"dead-404\.xml"):
        await dead_server.call_tool("meridian_ingest_vertical", {"connector_id": "feeds"})


async def test_inv019_cli_and_mcp_vertical_ingest_failed_feeds_and_version(
    tmp_path: Path,
) -> None:
    """CLI and stdio MCP surface McpConnectorIngestReport.failed_feeds and v0.4.0 version."""
    repo_anchor = Path(__file__).resolve().parents[1]
    pyproject_cp = ContainedPath.from_parts(repo_anchor, "pyproject.toml")
    pyproject_doc = tomllib.loads(pyproject_cp.resolved_path.read_text(encoding="utf-8"))
    project_tbl = pyproject_doc.get("project", {})
    assert isinstance(project_tbl, dict) and project_tbl.get("version") == "0.5.0"

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/rss.xml":
            return httpx.Response(200, content=_RSS_WIRE_XML)
        if req.url.path == "/dead-503.xml":
            return httpx.Response(503)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as mock_http:
        cli_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "inv019_cli.db"))
        cli_feed_conn = FeedVerticalConnector(
            FeedConnectorConfig.from_unclamped(
                feed_urls=(
                    "https://feeds.example.com/dead-404.xml",
                    "https://feeds.example.com/rss.xml",
                )
            ),
            state_store=cli_store,
            http_client=mock_http,
        )
        cli_deps = _build_cli_research_deps(tmp_path, feed_conn=cli_feed_conn)
        rc_ing, out_ing, err_ing = _run_cli_capture(
            ("ingest-vertical", "--connector", "feeds", "--limit", "10"),
            tmp_path,
            deps=cli_deps,
        )
        assert rc_ing == 0, err_ing
        cli_rep = McpConnectorIngestReport.model_validate_json(out_ing)
        assert cli_rep.envelopes_ingested == 1
        assert len(cli_rep.failed_feeds) == 1
        assert isinstance(cli_rep.failed_feeds[0], FeedPollFailure)
        assert cli_rep.failed_feeds[0].feed_url == "https://feeds.example.com/dead-404.xml"

        await _assert_inv019_mcp_and_all_dead_gateway(tmp_path, mock_http, cli_deps)


async def test_inv_bib_003_gateway_bibliographic_toml_and_v040_parity(
    tmp_path: Path,
) -> None:
    """MeridianConnectorsToml parses [bibliographic] and wires scientific_literature over MCP."""
    ws = ContainedPath.from_parts(tmp_path, "bib_gw_ws").resolved_path
    atomic_write_contained_text(
        ContainedPath.from_parts(ws, ".meridian/connectors.toml"),
        "[bibliographic]\n"
        'polite_mailto = "polite-pool@example.org"\n'
        "timeout_sec = 20\n"
        "base_backoff_ms = 500\n"
        "item_limit = 15\n",
    )
    loaded = load_contained_connectors_toml(ws)
    assert loaded.bibliographic == BibliographicTomlSection(
        polite_mailto="polite-pool@example.org",
        timeout_sec=20,
        base_backoff_ms=500,
        item_limit=15,
    )
    bib_cfg = build_bibliographic_connector_config(loaded.bibliographic)
    assert bib_cfg.polite_mailto == "polite-pool@example.org"
    assert bib_cfg.timeout_sec == 20
    assert bib_cfg.base_backoff_ms == 500
    assert bib_cfg.item_limit == 15

    resolved = resolve_vertical_connectors(ws)
    assert [c.connector_id for c in resolved] == ["bibliographic"]

    cli_deps = _build_cli_research_deps(tmp_path)
    rc_sci, out_sci, err_sci = _run_cli_capture(
        ("run-profile", "--profile", "scientific_literature", "--query", "CVE-2026-9900"),
        ws,
        deps=cli_deps,
    )
    assert rc_sci == 0, err_sci
    parsed_sci = DomainProfileRunResult.model_validate_json(out_sci)
    assert parsed_sci.profile_id == "scientific_literature"
    assert len(parsed_sci.domain_records) == 1
