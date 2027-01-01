"""Stream-injected Meridian CLI for list-profiles, run-profile, ingest-vertical, mcp, & seal."""

import argparse
import asyncio
import concurrent.futures
import io
import math
import sys
from collections.abc import Callable, Coroutine, Sequence
from pathlib import Path
from typing import Annotated, Final

from augur.connectors import CapacitiesConnectorConfig, CapacitiesDraftMode
from augur.domain import (
    ArtifactSourceClass,
    ConnectorPort,
    MutationPosture,
    VertexBlockingIndexPort,
)
from augur.gateway import BedrockPortOverrides
from augur.kernel import HybridWebSearchAdapter
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    ContainedPath,
    FiniteFloat,
    InstanceGuard,
    jezz_callable,
    read_bounded_text,
)
from jezz.secrets import GuardedSecretProvider
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from meridian.connectors import (
    BibliographicConnectorConfig,
    FeedVerticalConnector,
    GuardedAsyncHttpClient,
    GuardedStateStore,
)
from meridian.gateway.bedrock_runtime import (
    CapacitiesCliOverrides,
    CapacitiesTomlSection,
    GuardedGraphPort,
    GuardedIndexPort,
    GuardedLakePort,
    build_capacities_connector_config,
    coalesce_bedrock_manifest_rel,
    resolve_meridian_bedrock_ports,
    resolve_meridian_state_store,
)
from meridian.gateway.mcp_server import (
    GuardedConnector,
    GuardedSearchPort,
    McpConnectorIngestReport,
    McpProfileOutlineReport,
    McpProfilesCatalogReport,
    MeridianConnectorsToml,
    MeridianMcpDependencies,
    ProfileModelOverride,
    build_bibliographic_connector_config,
    build_meridian_mcp_server,
    load_contained_connectors_toml,
    resolve_profile_with_overrides,
    resolve_vertical_connectors,
)
from meridian.gateway.sealer import GuardedGateRunner, seal_meridian_workspace
from meridian.profiles import (
    GuardedClusterAdjudicator,
    GuardedWindowExtractor,
    ProfileExecutionDeps,
    ProfileExecutionRequest,
    ProfileGraphDeps,
    compile_profile_document,
    correlate_profile_corpus,
    execute_domain_profile,
    get_builtin_profile,
    inspect_profile_document_outline,
    list_builtin_profiles,
)

type CliExitCode = Annotated[int, Field(ge=0, le=2)]
type GuardedStream = Annotated[io.TextIOBase, InstanceGuard(io.TextIOBase)]
type CliArgvSeq = Annotated[Sequence[str], Field(max_length=64)]
type BoundedCliTimeoutSec = Annotated[FiniteFloat, Field(gt=0.0, le=600.0)]
type McpRunnerFn = Callable[[MCPServer[object]], None]
type GuardedMcpRunner = Annotated[McpRunnerFn, InstanceGuard(Callable)]

_CLI_CORO_TIMEOUT_SEC: Final[float] = 600.0


class MeridianCliDependencies(BaseModel):
    """Injectable runtime ports and overrides for hermetic ``run_meridian_cli`` execution."""

    model_config = STRICT_FROZEN_CONFIG

    search_provider: GuardedSearchPort | None = None
    artifact_lake: GuardedLakePort | None = None
    hybrid_index: GuardedIndexPort | None = None
    state_store: GuardedStateStore | None = None
    corpus_graph: GuardedGraphPort | None = None
    secret_provider: GuardedSecretProvider | None = Field(default=None, repr=False)
    capacities_config: CapacitiesConnectorConfig | None = None
    capacities_http_client: GuardedAsyncHttpClient | None = None
    bibliographic_config: BibliographicConnectorConfig | None = None
    bibliographic_http_client: GuardedAsyncHttpClient | None = None
    connectors: Annotated[
        tuple[GuardedConnector, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=32),
    ] = ()
    synthesizer_runtime_model: GuardedProviderModel | None = None
    falsifier_runtime_model: GuardedProviderModel | None = None
    window_extractor: GuardedWindowExtractor | None = None
    cluster_adjudicator: GuardedClusterAdjudicator | None = None
    gate_runner_override: GuardedGateRunner | None = None
    mcp_runner_override: GuardedMcpRunner | None = None
    cli_timeout_sec: BoundedCliTimeoutSec = _CLI_CORO_TIMEOUT_SEC


def _emit(stream: io.TextIOBase, text: str) -> None:
    stream.write(text if text.endswith("\n") else f"{text}\n")
    stream.flush()


async def _await_with_deadline[T](
    coro: Coroutine[object, object, T],
    timeout_sec: float,
) -> T:
    return await asyncio.wait_for(coro, timeout=timeout_sec)


def _run_coro_sync[T](
    coro: Coroutine[object, object, T],
    *,
    timeout_sec: float = _CLI_CORO_TIMEOUT_SEC,
) -> T:
    if isinstance(timeout_sec, bool) or not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
        coro.close()
        msg = (
            f"Meridian CLI coroutine timeout_sec must be finite and > 0.0 "
            f"(got {timeout_sec!r}) (INV-012)."
        )
        raise ValueError(msg)
    effective_timeout = min(_CLI_CORO_TIMEOUT_SEC, max(0.001, float(timeout_sec)))
    bounded = _await_with_deadline(coro, effective_timeout)
    try:
        _ = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(bounded)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(asyncio.run, bounded)
        return future.result(timeout=effective_timeout)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _add_shared_vertical_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", dest="config_path", default=None)
    parser.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)
    parser.add_argument("--feed-url", dest="feed_urls", action="append", default=None)
    parser.add_argument(
        "--pocketcasts-credential-uri",
        dest="pocketcasts_credential_uri",
        default=None,
    )


def _add_profile_and_ingest_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    _ = sub.add_parser("list-profiles", help="List built-in Meridian domain research profiles.")

    p_run = sub.add_parser("run-profile", help="Execute a Meridian domain research profile.")
    p_run.add_argument("--profile", dest="profile_id", default="software_advisory")
    p_run.add_argument("--query", dest="query", required=True)
    p_run.add_argument("--dossier-id", dest="dossier_id", default="meridian-cli-01")
    p_run.add_argument("--config", dest="config_path", default=None)
    p_run.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)
    p_run.add_argument("--publish-capacities", dest="publish_capacities", action="store_true")
    p_run.add_argument("--apply", dest="apply", action="store_true", default=False)
    p_run.add_argument("--capacities-space-id", dest="capacities_space_id", default=None)
    p_run.add_argument(
        "--capacities-credential-uri",
        dest="capacities_credential_uri",
        default=None,
    )
    p_run.add_argument(
        "--capacities-mode",
        dest="capacities_mode",
        choices=tuple(m.value for m in CapacitiesDraftMode),
        default=None,
    )
    p_run.add_argument("--capacities-structure-id", dest="capacities_structure_id", default=None)
    p_run.add_argument("--capacities-api-version", dest="capacities_api_version", default=None)
    p_run.add_argument("--synthesizer-model", dest="synthesizer_model", default=None)
    p_run.add_argument("--falsifier-model", dest="falsifier_model", default=None)
    p_run.add_argument("--agent-timeout-sec", dest="agent_timeout_sec", type=int, default=None)

    p_ing = sub.add_parser(
        "ingest-vertical",
        help="Ingest vertical RSS/Atom/JSONFeed or PocketCasts records into Alloy envelopes.",
    )
    p_ing.add_argument(
        "--connector",
        dest="connector_id",
        choices=("feeds", "pocketcasts"),
        default="feeds",
    )
    p_ing.add_argument("--limit", dest="limit", type=int, default=25)
    _add_shared_vertical_flags(p_ing)


def _add_mcp_and_seal_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_mcp = sub.add_parser("mcp", help="Run workspace-contained Meridian stdio MCP server.")
    p_mcp.add_argument("--root", dest="mcp_root", default=None)
    p_mcp.add_argument(
        "--posture",
        dest="posture",
        choices=("read_only", "draft_only"),
        default="draft_only",
    )
    _add_shared_vertical_flags(p_mcp)

    p_seal = sub.add_parser("seal", help="Transactionally seal blueprint.json and dossier.json.")
    p_seal.add_argument("--charter", default=".jezz/charter.json")
    p_seal.add_argument("--dossier", default="dossier.json")
    p_seal.add_argument("--blueprint", default="blueprint.json")
    p_seal.add_argument("--output-dir", dest="output_dir", default=None)


def _add_graph_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_cmp = sub.add_parser(
        "compile-document",
        help="Compile a UTF-8 document into a profile-scoped bedrock subgraph and outline.",
    )
    p_cmp.add_argument("--profile", dest="profile_id", default="software_advisory")
    p_cmp.add_argument("--input", dest="input_rel", required=True)
    p_cmp.add_argument(
        "--artifact-class",
        dest="artifact_class",
        choices=tuple(c.value for c in ArtifactSourceClass),
        default=None,
    )
    p_cmp.add_argument("--title-hint", dest="title_hint", default=None)
    p_cmp.add_argument("--config", dest="config_path", default=None)
    p_cmp.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)

    p_out = sub.add_parser(
        "inspect-outline",
        help="Render deterministic zero-LLM outline from a sealed profile document subgraph.",
    )
    p_out.add_argument("--profile", dest="profile_id", default="software_advisory")
    p_out.add_argument("--doc-sha256", dest="doc_sha256", required=True)
    p_out.add_argument(
        "--format",
        dest="output_format",
        choices=("json", "markdown"),
        default="json",
    )
    p_out.add_argument("--config", dest="config_path", default=None)
    p_out.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)

    p_cor = sub.add_parser(
        "correlate-corpus",
        help="Correlate profile document subgraphs into vetted FactNodes and typed records.",
    )
    p_cor.add_argument("--profile", dest="profile_id", default="software_advisory")
    p_cor.add_argument("--doc-sha256", dest="doc_sha256s", action="append", required=True)
    p_cor.add_argument(
        "--no-require-rubric-pass",
        dest="no_require_rubric_pass",
        action="store_true",
        default=False,
    )
    p_cor.add_argument("--synthesizer-model", dest="synthesizer_model", default=None)
    p_cor.add_argument("--falsifier-model", dest="falsifier_model", default=None)
    p_cor.add_argument("--agent-timeout-sec", dest="agent_timeout_sec", type=int, default=None)
    p_cor.add_argument("--config", dest="config_path", default=None)
    p_cor.add_argument("--bedrock-manifest", dest="bedrock_manifest", default=None)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meridian",
        description="Declarative domain research profiles, least-privilege binder, & vertical hub.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_profile_and_ingest_parsers(sub)
    _add_graph_parsers(sub)
    _add_mcp_and_seal_parsers(sub)
    return parser


def _resolve_coro_timeout(deps: MeridianCliDependencies | None) -> float:
    return deps.cli_timeout_sec if deps is not None else _CLI_CORO_TIMEOUT_SEC


def _resolve_capacities_config(
    args: argparse.Namespace,
    toml_cap: CapacitiesTomlSection,
    active_deps: MeridianCliDependencies,
) -> CapacitiesConnectorConfig | None:
    if active_deps.capacities_config is not None:
        return active_deps.capacities_config
    overrides = CapacitiesCliOverrides(
        space_id=str(args.capacities_space_id) if args.capacities_space_id is not None else None,
        credential_uri=(
            str(args.capacities_credential_uri)
            if args.capacities_credential_uri is not None
            else None
        ),
        api_version=(
            str(args.capacities_api_version) if args.capacities_api_version is not None else None
        ),
        structure_id=(
            str(args.capacities_structure_id) if args.capacities_structure_id is not None else None
        ),
    )
    return build_capacities_connector_config(toml_cap, overrides)


def _build_cli_profile_deps(
    args: argparse.Namespace,
    root: Path,
    toml_cfg: MeridianConnectorsToml,
    deps: MeridianCliDependencies | None,
) -> ProfileExecutionDeps:
    active = deps if deps is not None else MeridianCliDependencies()
    cfg_rel = str(args.config_path) if args.config_path is not None else None
    cli_manifest = str(args.bedrock_manifest) if args.bedrock_manifest is not None else None
    ports = resolve_meridian_bedrock_ports(
        root,
        cli_manifest_rel=cli_manifest,
        toml_manifest_rel=toml_cfg.bedrock.manifest,
        overrides=BedrockPortOverrides(
            artifact_lake=active.artifact_lake,
            hybrid_index=active.hybrid_index,
            state_store=active.state_store,
            corpus_graph=active.corpus_graph,
        ),
    )
    search = active.search_provider or HybridWebSearchAdapter()
    connectors: tuple[ConnectorPort, ...] = (
        active.connectors
        if active.connectors
        else resolve_vertical_connectors(
            root,
            config_rel=cfg_rel,
            state_store=ports.state_store,
            secret_provider=active.secret_provider,
        )
    )
    bib_cfg = (
        active.bibliographic_config
        if active.bibliographic_config is not None
        else (
            build_bibliographic_connector_config(toml_cfg.bibliographic)
            if toml_cfg.bibliographic.enabled
            else None
        )
    )
    return ProfileExecutionDeps(
        search_provider=search,
        artifact_lake=ports.artifact_lake,
        hybrid_index=ports.hybrid_index,
        connectors=connectors,
        capacities_config=_resolve_capacities_config(args, toml_cfg.capacities, active),
        state_store=ports.state_store,
        secret_provider=active.secret_provider,
        capacities_http_client=active.capacities_http_client,
        bibliographic_config=bib_cfg,
        bibliographic_http_client=active.bibliographic_http_client,
        synthesizer_runtime_model=active.synthesizer_runtime_model,
        falsifier_runtime_model=active.falsifier_runtime_model,
    )


def _build_cli_profile_request(
    args: argparse.Namespace,
    toml_cap: CapacitiesTomlSection,
) -> ProfileExecutionRequest:
    publish_flag = bool(args.publish_capacities)
    apply_flag = publish_flag and bool(args.apply)
    cap_mode: CapacitiesDraftMode | None = None
    if args.capacities_mode is not None:
        cap_mode = CapacitiesDraftMode(str(args.capacities_mode))
    elif "default_mode" in toml_cap.model_fields_set:
        cap_mode = toml_cap.default_mode
    cap_struct = (
        str(args.capacities_structure_id)
        if args.capacities_structure_id is not None
        else toml_cap.default_structure_id
    )
    return ProfileExecutionRequest(
        query=str(args.query),
        dossier_id=str(args.dossier_id),
        publish_to_capacities=publish_flag,
        apply_capacities_write=apply_flag,
        capacities_mode=cap_mode,
        capacities_structure_id=cap_struct,
    )


def _build_cli_model_override(args: argparse.Namespace) -> ProfileModelOverride:
    synth = str(args.synthesizer_model) if args.synthesizer_model is not None else None
    fals = str(args.falsifier_model) if args.falsifier_model is not None else None
    agent_timeout = int(args.agent_timeout_sec) if args.agent_timeout_sec is not None else None
    return ProfileModelOverride(
        synthesizer_model=synth,
        falsifier_model=fals,
        agent_timeout_sec=agent_timeout,
    )


def _handle_run_profile(
    args: argparse.Namespace,
    root: Path,
    deps: MeridianCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    base_profile = get_builtin_profile(str(args.profile_id))
    cfg_rel = str(args.config_path) if args.config_path is not None else None
    toml_cfg = load_contained_connectors_toml(root, cfg_rel)
    effective_profile = resolve_profile_with_overrides(
        base_profile,
        models_toml=toml_cfg.models,
        call_override=_build_cli_model_override(args),
    )
    exec_deps = _build_cli_profile_deps(args, root, toml_cfg, deps)
    req = _build_cli_profile_request(args, toml_cfg.capacities)
    result = _run_coro_sync(
        execute_domain_profile(effective_profile, req, deps=exec_deps),
        timeout_sec=_resolve_coro_timeout(deps),
    )
    _emit(stdout, result.model_dump_json(indent=2))
    return 0


def _resolve_vertical_for_cli(
    args: argparse.Namespace,
    anchor: Path,
    deps: MeridianCliDependencies | None,
) -> tuple[ConnectorPort, ...]:
    active = deps if deps is not None else MeridianCliDependencies()
    cfg_rel = str(args.config_path) if args.config_path is not None else None
    toml_cfg = load_contained_connectors_toml(anchor, cfg_rel)
    cli_manifest = str(args.bedrock_manifest) if args.bedrock_manifest is not None else None
    effective_manifest = coalesce_bedrock_manifest_rel(
        cli_manifest,
        toml_cfg.bedrock.manifest,
    )
    resolved_store = (
        resolve_meridian_state_store(
            anchor,
            cli_manifest_rel=cli_manifest,
            toml_manifest_rel=toml_cfg.bedrock.manifest,
            state_store_override=active.state_store,
        )
        if effective_manifest is not None
        else active.state_store
    )
    if active.connectors:
        return active.connectors
    feeds = tuple(str(u) for u in args.feed_urls) if args.feed_urls else ()
    pc_uri = (
        str(args.pocketcasts_credential_uri)
        if args.pocketcasts_credential_uri is not None
        else None
    )
    return resolve_vertical_connectors(
        anchor,
        config_rel=cfg_rel,
        feed_urls=feeds,
        pocketcasts_credential_uri=pc_uri,
        state_store=resolved_store,
        secret_provider=active.secret_provider,
    )


def _run_cli_vertical_poll(
    matched: ConnectorPort,
    limit: int,
    timeout_sec: float,
) -> McpConnectorIngestReport:
    if isinstance(matched, FeedVerticalConnector):
        feed_rep = _run_coro_sync(
            matched.ingest_with_quarantine(limit=limit),
            timeout_sec=timeout_sec,
        )
        return McpConnectorIngestReport(
            connector_id=matched.connector_id,
            envelopes_ingested=len(feed_rep.envelopes),
            envelopes=feed_rep.envelopes,
            failed_feeds=feed_rep.failed_feeds,
        )
    envelopes = _run_coro_sync(
        matched.ingest_batch(limit=limit),
        timeout_sec=timeout_sec,
    )
    return McpConnectorIngestReport(
        connector_id=matched.connector_id,
        envelopes_ingested=len(envelopes),
        envelopes=envelopes,
    )


def _handle_ingest_vertical(
    args: argparse.Namespace,
    root: Path,
    deps: MeridianCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    target_id = str(args.connector_id)
    candidates = _resolve_vertical_for_cli(args, root, deps)
    matched = next((c for c in candidates if c.connector_id == target_id), None)
    if matched is None:
        msg = (
            f"Vertical connector '{target_id}' is not configured; provide "
            "--config / .meridian/connectors.toml or CLI connector flags."
        )
        raise ValueError(msg)
    rep = _run_cli_vertical_poll(matched, int(args.limit), _resolve_coro_timeout(deps))
    _emit(stdout, rep.model_dump_json(indent=2))
    return 0


def _handle_mcp(
    args: argparse.Namespace,
    root: Path,
    deps: MeridianCliDependencies | None,
) -> int:
    mcp_root = (
        ContainedPath.from_parts(root, str(args.mcp_root)).resolved_path
        if args.mcp_root is not None
        else root
    )
    connectors = _resolve_vertical_for_cli(args, mcp_root, deps)
    cfg_rel = str(args.config_path) if args.config_path is not None else None
    cli_manifest = str(args.bedrock_manifest) if args.bedrock_manifest is not None else None
    mcp_deps = (
        MeridianMcpDependencies(
            search_provider=deps.search_provider,
            artifact_lake=deps.artifact_lake,
            hybrid_index=deps.hybrid_index,
            state_store=deps.state_store,
            corpus_graph=deps.corpus_graph,
            secret_provider=deps.secret_provider,
            capacities_config=deps.capacities_config,
            capacities_http_client=deps.capacities_http_client,
            bibliographic_http_client=deps.bibliographic_http_client,
            synthesizer_model_override=deps.synthesizer_runtime_model,
            falsifier_model_override=deps.falsifier_runtime_model,
            window_extractor=deps.window_extractor,
            cluster_adjudicator=deps.cluster_adjudicator,
        )
        if deps is not None
        else None
    )
    server = build_meridian_mcp_server(
        workspace_root=mcp_root,
        connectors=connectors,
        session_ceiling=MutationPosture(str(args.posture)),
        config_rel=cfg_rel,
        bedrock_manifest_rel=cli_manifest,
        runtime_deps=mcp_deps,
    )
    if deps is not None and deps.mcp_runner_override is not None:
        deps.mcp_runner_override(server)
        return 0
    asyncio.run(server.run_stdio_async())
    return 0


def _build_cli_graph_deps(
    args: argparse.Namespace,
    root: Path,
    toml_cfg: MeridianConnectorsToml,
    deps: MeridianCliDependencies | None,
) -> ProfileGraphDeps:
    active = deps if deps is not None else MeridianCliDependencies()
    cfg_rel = str(args.config_path) if args.config_path is not None else None
    cli_manifest = str(args.bedrock_manifest) if args.bedrock_manifest is not None else None
    ports = resolve_meridian_bedrock_ports(
        root,
        cli_manifest_rel=cli_manifest,
        toml_manifest_rel=toml_cfg.bedrock.manifest,
        overrides=BedrockPortOverrides(
            artifact_lake=active.artifact_lake,
            hybrid_index=active.hybrid_index,
            state_store=active.state_store,
            corpus_graph=active.corpus_graph,
        ),
    )
    connectors: tuple[ConnectorPort, ...] = (
        active.connectors
        if active.connectors
        else resolve_vertical_connectors(
            root,
            config_rel=cfg_rel,
            state_store=ports.state_store,
            secret_provider=active.secret_provider,
        )
    )
    bib_cfg = (
        active.bibliographic_config
        if active.bibliographic_config is not None
        else (
            build_bibliographic_connector_config(toml_cfg.bibliographic)
            if toml_cfg.bibliographic.enabled
            else None
        )
    )
    blocking = (
        ports.hybrid_index if isinstance(ports.hybrid_index, VertexBlockingIndexPort) else None
    )
    return ProfileGraphDeps(
        artifact_lake=ports.artifact_lake,
        state_store=ports.state_store,
        corpus_graph=ports.corpus_graph,
        hybrid_index=ports.hybrid_index,
        blocking_index=blocking,
        connectors=connectors,
        bibliographic_config=bib_cfg,
        bibliographic_http_client=active.bibliographic_http_client,
    )


def _handle_compile_document(
    args: argparse.Namespace,
    root: Path,
    deps: MeridianCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    base_profile = get_builtin_profile(str(args.profile_id))
    cfg_rel = str(args.config_path) if args.config_path is not None else None
    toml_cfg = load_contained_connectors_toml(root, cfg_rel)
    effective_profile = resolve_profile_with_overrides(
        base_profile,
        models_toml=toml_cfg.models,
    )
    in_cp = ContainedPath.from_parts(root, str(args.input_rel))
    raw_bytes = read_bounded_text(in_cp).encode("utf-8")
    eff_title = (
        str(args.title_hint) if args.title_hint is not None else in_cp.resolved_path.name[:200]
    )
    art_cls = (
        ArtifactSourceClass(str(args.artifact_class)) if args.artifact_class is not None else None
    )
    graph_deps = _build_cli_graph_deps(args, root, toml_cfg, deps)
    extractor = deps.window_extractor if deps is not None else None
    result = _run_coro_sync(
        compile_profile_document(
            effective_profile,
            raw_bytes,
            deps=graph_deps,
            artifact_class=art_cls,
            title_hint=eff_title,
            extractor=extractor,
        ),
        timeout_sec=_resolve_coro_timeout(deps),
    )
    _emit(stdout, result.model_dump_json(indent=2))
    return 0


def _handle_inspect_outline(
    args: argparse.Namespace,
    root: Path,
    deps: MeridianCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    base_profile = get_builtin_profile(str(args.profile_id))
    cfg_rel = str(args.config_path) if args.config_path is not None else None
    toml_cfg = load_contained_connectors_toml(root, cfg_rel)
    effective_profile = resolve_profile_with_overrides(
        base_profile,
        models_toml=toml_cfg.models,
    )
    graph_deps = _build_cli_graph_deps(args, root, toml_cfg, deps)
    sha = str(args.doc_sha256)
    outline = inspect_profile_document_outline(
        effective_profile,
        sha,
        corpus_graph=graph_deps.corpus_graph,
    )
    if str(args.output_format) == "markdown":
        _emit(stdout, outline)
        return 0
    rep = McpProfileOutlineReport(
        profile_id=effective_profile.profile_id,
        graph_namespace=effective_profile.corpus_namespace,
        doc_sha256=sha,
        rendered_outline=outline,
    )
    _emit(stdout, rep.model_dump_json(indent=2))
    return 0


def _handle_correlate_corpus(
    args: argparse.Namespace,
    root: Path,
    deps: MeridianCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    base_profile = get_builtin_profile(str(args.profile_id))
    cfg_rel = str(args.config_path) if args.config_path is not None else None
    toml_cfg = load_contained_connectors_toml(root, cfg_rel)
    effective_profile = resolve_profile_with_overrides(
        base_profile,
        models_toml=toml_cfg.models,
        call_override=_build_cli_model_override(args),
    )
    graph_deps = _build_cli_graph_deps(args, root, toml_cfg, deps)
    shas = tuple(str(s) for s in args.doc_sha256s)
    adjudicator = deps.cluster_adjudicator if deps is not None else None
    result = _run_coro_sync(
        correlate_profile_corpus(
            effective_profile,
            shas,
            deps=graph_deps,
            adjudicator=adjudicator,
            require_rubric_pass=not bool(args.no_require_rubric_pass),
        ),
        timeout_sec=_resolve_coro_timeout(deps),
    )
    _emit(stdout, result.model_dump_json(indent=2))
    return 0


def _handle_seal_cli(
    args: argparse.Namespace,
    root: Path,
    deps: MeridianCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    out_dir = (
        ContainedPath.from_parts(root, str(args.output_dir)).resolved_path
        if args.output_dir is not None
        else None
    )
    audit = seal_meridian_workspace(
        root,
        output_dir=out_dir,
        charter_rel=str(args.charter),
        dossier_rel=str(args.dossier),
        blueprint_rel=str(args.blueprint),
        gate_runner=(deps.gate_runner_override if deps is not None else None),
    )
    _emit(stdout, audit.to_markdown())
    return 0


def _dispatch_cli(
    args: argparse.Namespace,
    root: Path,
    deps: MeridianCliDependencies | None,
    stdout: io.TextIOBase,
) -> int:
    match str(args.command):
        case "list-profiles":
            rep = McpProfilesCatalogReport(profiles=list_builtin_profiles())
            _emit(stdout, rep.model_dump_json(indent=2))
            return 0
        case "run-profile":
            return _handle_run_profile(args, root, deps, stdout)
        case "ingest-vertical":
            return _handle_ingest_vertical(args, root, deps, stdout)
        case "compile-document":
            return _handle_compile_document(args, root, deps, stdout)
        case "inspect-outline":
            return _handle_inspect_outline(args, root, deps, stdout)
        case "correlate-corpus":
            return _handle_correlate_corpus(args, root, deps, stdout)
        case "mcp":
            return _handle_mcp(args, root, deps)
        case _:
            return _handle_seal_cli(args, root, deps, stdout)


def _map_system_exit_code(exc: SystemExit) -> CliExitCode:
    if exc.code is None or (not isinstance(exc.code, bool) and exc.code == 0):
        return 0
    return 2


@jezz_callable
def run_meridian_cli(
    argv: CliArgvSeq,
    *,
    stdout: GuardedStream,
    stderr: GuardedStream,
    workspace_root: Path | None = None,
    deps: MeridianCliDependencies | None = None,
) -> CliExitCode:
    """Execute a Meridian CLI subcommand with ContainedPath anchors and dry-run defaults."""
    root = workspace_root.resolve() if workspace_root is not None else Path.cwd().resolve()
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv))
    except SystemExit as exc:
        return _map_system_exit_code(exc)

    try:
        rc = _dispatch_cli(args, root, deps, stdout)
    except SystemExit as exc:
        return _map_system_exit_code(exc)
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        _emit(stderr, f"meridian error: {detail}")
        return 1
    return 0 if rc == 0 else 1


@jezz_callable
def main() -> None:
    """Console script entrypoint for the ``meridian`` CLI."""
    out_stream = sys.stdout if isinstance(sys.stdout, io.TextIOBase) else io.StringIO()
    err_stream = sys.stderr if isinstance(sys.stderr, io.TextIOBase) else io.StringIO()
    rc = run_meridian_cli(tuple(sys.argv[1:64]), stdout=out_stream, stderr=err_stream)
    raise SystemExit(rc)
