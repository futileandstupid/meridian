"""Workspace-contained stdio MCP server wiring vertical connectors and profile tools (INV-008)."""

import asyncio
import inspect
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, ClassVar, Final

from alloy.domain import ValidatedCoreEnvelope
from augur.connectors import CapacitiesConnectorConfig
from augur.domain import (
    ArtifactSourceClass,
    BoundedAgentTurnTimeoutSec,
    BoundedIngestBatchLimit,
    ConnectorCapabilitySpec,
    ConnectorPort,
    HttpUrlStr,
    MutationPosture,
    MutationPostureRank,
    SearchProviderPort,
    VertexBlockingIndexPort,
    admits_callable_posture,
)
from augur.gateway import BedrockPortOverrides
from augur.kernel import HybridWebSearchAdapter
from bedrock.domain import OperationalStatePort, Sha256HexStr, parse_credential_vault_uri
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    ShortText,
    jezz_callable,
    read_bounded_text,
)
from jezz.secrets import GuardedSecretProvider
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import AfterValidator, AliasChoices, BaseModel, Field

from meridian.connectors import (
    BibliographicConnectorConfig,
    BibliographicRegistryConnector,
    FeedConnectorConfig,
    FeedPollFailure,
    FeedVerticalConnector,
    GuardedAsyncHttpClient,
    GuardedStateStore,
    PocketCastsConnectorConfig,
    PocketCastsVerticalConnector,
)
from meridian.domain import (
    BoundedBackoffDelayMs,
    BoundedFeedItemLimit,
    BoundedHttpTimeoutSec,
    DomainProfileRunResult,
    DomainResearchProfile,
    ProfileCorpusCorrelationResult,
    ProfileDocumentOutlineResult,
    resolve_effective_profile,
)
from meridian.gateway.bedrock_runtime import (
    BedrockTomlSection,
    CapacitiesTomlSection,
    GuardedGraphPort,
    GuardedIndexPort,
    GuardedLakePort,
    build_capacities_connector_config,
    coalesce_bedrock_manifest_rel,
    resolve_meridian_bedrock_ports,
    resolve_meridian_state_store,
)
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

type GuardedMcpServer = Annotated[MCPServer[object], InstanceGuard(MCPServer)]
type GuardedConnector = Annotated[ConnectorPort, InstanceGuard(ConnectorPort)]
type ConnectorSeq = Annotated[Sequence[GuardedConnector], Field(max_length=32)]
type GuardedSearchPort = Annotated[SearchProviderPort, InstanceGuard(SearchProviderPort)]
type DocShaTuple = Annotated[
    tuple[Sha256HexStr, ...],
    WIRE_TUPLE_VALIDATOR,
    Field(min_length=1, max_length=256),
]

DEFAULT_CONNECTORS_TOML_REL: Final[str] = ".meridian/connectors.toml"
_SERVER_VERSION: Final[str] = "0.5.0"
_MCP_HANDLER_TIMEOUT_SEC: Final[float] = 600.0
_INSTRUCTIONS: Final[str] = (
    "Meridian Domain Research Profiles & Vertical Connector Hub. Exposes least-privilege "
    "domain research profiles (software_advisory, personal_synthesis, media_feeds, "
    "scientific_literature) and READ_ONLY syndication feed, PocketCasts, and primary "
    "bibliographic registry capabilities while pruning GATED_WRITE tools."
)
_PURE_READ_ANNOTATIONS: Final[ToolAnnotations] = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_STATEFUL_RUN_ANNOTATIONS: Final[ToolAnnotations] = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)
_STATEFUL_INGEST_ANNOTATIONS: Final[ToolAnnotations] = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)


class FeedsTomlSection(BaseModel):
    """TOML configuration section for ``FeedVerticalConnector``."""

    model_config = STRICT_FROZEN_CONFIG

    urls: Annotated[
        tuple[ShortText, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = Field(default=(), validation_alias=AliasChoices("urls", "feed_urls"))
    timeout_sec: BoundedHttpTimeoutSec = 15
    item_limit_per_feed: BoundedFeedItemLimit = 25


class PocketCastsTomlSection(BaseModel):
    """TOML configuration section for ``PocketCastsVerticalConnector``."""

    model_config = STRICT_FROZEN_CONFIG

    credential_uri: ShortText | None = Field(
        default=None,
        validation_alias=AliasChoices("credential_uri", "credential_ref"),
    )
    base_url: HttpUrlStr = "https://api.pocketcasts.com"
    timeout_sec: BoundedHttpTimeoutSec = 15
    item_limit: BoundedFeedItemLimit = 25
    base_backoff_ms: NonNegativeInt = 250


class BibliographicTomlSection(BaseModel):
    """TOML configuration section for ``BibliographicRegistryConnector`` (INV-BIB-001)."""

    model_config = STRICT_FROZEN_CONFIG

    enabled: bool = True
    polite_mailto: ShortText | None = None
    timeout_sec: BoundedHttpTimeoutSec = 15
    base_backoff_ms: BoundedBackoffDelayMs = 250
    item_limit: BoundedFeedItemLimit = 10


@jezz_callable
def build_bibliographic_connector_config(
    section: BibliographicTomlSection,
    *,
    corpus_namespace: IdentifierStr = "meridian_scientific_literature",
) -> BibliographicConnectorConfig:
    """Project ``BibliographicTomlSection`` onto clamped ``BibliographicConnectorConfig``."""
    return BibliographicConnectorConfig.from_unclamped(
        polite_mailto=section.polite_mailto,
        corpus_namespace=corpus_namespace,
        timeout_sec=section.timeout_sec,
        item_limit=section.item_limit,
        base_backoff_ms=section.base_backoff_ms,
    )


class ProfileModelOverride(BaseModel):
    """Optional per-tier synthesizer, falsifier, and agent-turn timeout overrides (INV-017)."""

    model_config = STRICT_FROZEN_CONFIG

    synthesizer_model: IdentifierStr | None = None
    falsifier_model: IdentifierStr | None = None
    agent_timeout_sec: BoundedAgentTurnTimeoutSec | None = None


def _freeze_profile_override_map(
    entries: Mapping[IdentifierStr, ProfileModelOverride],
) -> Mapping[IdentifierStr, ProfileModelOverride]:
    known_ids = {profile.profile_id for profile in list_builtin_profiles()}
    frozen: dict[IdentifierStr, ProfileModelOverride] = {}
    for raw_key, override in entries.items():
        if raw_key not in known_ids:
            available = ", ".join(sorted(known_ids))
            msg = (
                f"Unknown profile_id '{raw_key}' in [models.profiles]; "
                f"available profiles: {available} (INV-017)."
            )
            raise ValueError(msg)
        frozen[raw_key] = override
    return MappingProxyType(frozen)


type ProfileModelOverridesMap = Annotated[
    Mapping[IdentifierStr, ProfileModelOverride],
    Field(max_length=32),
    AfterValidator(_freeze_profile_override_map),
]


def _empty_profile_overrides() -> Mapping[IdentifierStr, ProfileModelOverride]:
    return MappingProxyType({})


class ModelsTomlSection(BaseModel):
    """TOML configuration section for ``[models]`` and ``[models.profiles.<id>]`` (INV-017)."""

    model_config = STRICT_FROZEN_CONFIG

    synthesizer_model: IdentifierStr | None = None
    falsifier_model: IdentifierStr | None = None
    agent_timeout_sec: BoundedAgentTurnTimeoutSec | None = None
    profiles: ProfileModelOverridesMap = Field(
        default_factory=_empty_profile_overrides,
        max_length=32,
    )


class MeridianConnectorsToml(BaseModel):
    """Workspace-contained ``.meridian/connectors.toml`` schema."""

    model_config = STRICT_FROZEN_CONFIG

    bedrock: BedrockTomlSection = Field(default_factory=BedrockTomlSection)
    feeds: FeedsTomlSection = Field(default_factory=FeedsTomlSection)
    pocketcasts: PocketCastsTomlSection = Field(default_factory=PocketCastsTomlSection)
    bibliographic: BibliographicTomlSection = Field(default_factory=BibliographicTomlSection)
    capacities: CapacitiesTomlSection = Field(default_factory=CapacitiesTomlSection)
    models: ModelsTomlSection = Field(default_factory=ModelsTomlSection)


class MeridianMcpDependencies(BaseModel):
    """Optional runtime port overrides injected into ``build_meridian_mcp_server``."""

    model_config = STRICT_FROZEN_CONFIG

    search_provider: GuardedSearchPort | None = None
    artifact_lake: GuardedLakePort | None = None
    hybrid_index: GuardedIndexPort | None = None
    state_store: GuardedStateStore | None = None
    corpus_graph: GuardedGraphPort | None = None
    secret_provider: GuardedSecretProvider | None = Field(default=None, repr=False)
    capacities_config: CapacitiesConnectorConfig | None = None
    capacities_http_client: GuardedAsyncHttpClient | None = None
    bibliographic_http_client: GuardedAsyncHttpClient | None = None
    synthesizer_model_override: GuardedProviderModel | None = None
    falsifier_model_override: GuardedProviderModel | None = None
    window_extractor: GuardedWindowExtractor | None = None
    cluster_adjudicator: GuardedClusterAdjudicator | None = None


class McpProfileOutlineReport(BaseModel):
    """Structured report for zero-LLM profile document outline inspection."""

    model_config = STRICT_FROZEN_CONFIG

    profile_id: IdentifierStr
    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr
    rendered_outline: BoundedText


class McpProfilesCatalogReport(BaseModel):
    """Structured JSON report listing Meridian built-in ``DomainResearchProfile`` entries."""

    model_config = STRICT_FROZEN_CONFIG

    profiles: Annotated[
        tuple[DomainResearchProfile, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=32),
    ] = ()


class McpCapabilitiesReport(BaseModel):
    """Structured MCP listing of Plane B connector tools admitted by session posture."""

    model_config = STRICT_FROZEN_CONFIG

    session_ceiling: MutationPosture
    effective_ceiling_rank: MutationPostureRank
    admitted_capabilities: Annotated[
        tuple[ConnectorCapabilitySpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()


class McpConnectorIngestReport(BaseModel):
    """Structured report for Plane A vertical connector ingestion into Alloy envelopes."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr
    envelopes_ingested: NonNegativeInt
    envelopes: Annotated[
        tuple[ValidatedCoreEnvelope, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=500),
    ] = ()
    failed_feeds: Annotated[
        tuple[FeedPollFailure, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()


@dataclass(frozen=True)
class _McpRuntimeCtx:
    anchor: Path
    config_rel: ShortText | None
    bedrock_manifest_rel: ShortText | None
    active_connectors: tuple[ConnectorPort, ...]
    admitted_specs: tuple[ConnectorCapabilitySpec, ...]
    effective_rank: MutationPostureRank
    runtime_deps: MeridianMcpDependencies | None


@jezz_callable
def load_contained_connectors_toml(
    anchor_root: Path,
    config_rel: ShortText | None = None,
) -> MeridianConnectorsToml:
    """Load ``config_rel`` or default ``.meridian/connectors.toml`` inside ``anchor_root``."""
    resolved_anchor = anchor_root.resolve()
    if config_rel is not None:
        cfg_cp = ContainedPath.from_parts(resolved_anchor, config_rel)
        if not cfg_cp.resolved_path.is_file():
            msg = f"Meridian connector config '{cfg_cp.relative_posix}' does not exist."
            raise FileNotFoundError(msg)
        return MeridianConnectorsToml.model_validate(tomllib.loads(read_bounded_text(cfg_cp)))

    default_cp = ContainedPath.from_parts(resolved_anchor, DEFAULT_CONNECTORS_TOML_REL)
    if not default_cp.resolved_path.is_file():
        return MeridianConnectorsToml()
    return MeridianConnectorsToml.model_validate(tomllib.loads(read_bounded_text(default_cp)))


@jezz_callable
def resolve_vertical_connectors(
    anchor_root: Path,
    *,
    config_rel: ShortText | None = None,
    feed_urls: Annotated[Sequence[ShortText], Field(max_length=64)] = (),
    pocketcasts_credential_uri: ShortText | None = None,
    state_store: GuardedStateStore | None = None,
    secret_provider: GuardedSecretProvider | None = None,
) -> tuple[GuardedConnector, ...]:
    """Instantiate configured ``FeedVerticalConnector`` and ``PocketCastsVerticalConnector``."""
    resolved_anchor = anchor_root.resolve()
    toml_cfg = load_contained_connectors_toml(resolved_anchor, config_rel)
    merged_feeds = tuple(dict.fromkeys((*toml_cfg.feeds.urls, *feed_urls)))
    pc_uri = (
        pocketcasts_credential_uri
        if pocketcasts_credential_uri is not None
        else toml_cfg.pocketcasts.credential_uri
    )
    want_biblio = "bibliographic" in toml_cfg.model_fields_set and toml_cfg.bibliographic.enabled
    if not merged_feeds and pc_uri is None:
        if toml_cfg.bedrock.manifest is not None:
            _ = resolve_meridian_state_store(
                resolved_anchor,
                toml_manifest_rel=toml_cfg.bedrock.manifest,
                state_store_override=state_store,
            )
        if not want_biblio:
            return ()
        return (
            BibliographicRegistryConnector(
                build_bibliographic_connector_config(toml_cfg.bibliographic)
            ),
        )

    active_store: OperationalStatePort = resolve_meridian_state_store(
        resolved_anchor,
        toml_manifest_rel=toml_cfg.bedrock.manifest,
        state_store_override=state_store,
    )
    built: list[ConnectorPort] = []
    if merged_feeds:
        f_cfg = FeedConnectorConfig.from_unclamped(
            feed_urls=merged_feeds,
            timeout_sec=toml_cfg.feeds.timeout_sec,
            item_limit_per_feed=toml_cfg.feeds.item_limit_per_feed,
        )
        built.append(FeedVerticalConnector(f_cfg, state_store=active_store))
    if pc_uri is not None:
        p_cfg = PocketCastsConnectorConfig.from_unclamped(
            credential_ref=parse_credential_vault_uri(pc_uri),
            base_url=toml_cfg.pocketcasts.base_url,
            timeout_sec=toml_cfg.pocketcasts.timeout_sec,
            item_limit=toml_cfg.pocketcasts.item_limit,
            base_backoff_ms=toml_cfg.pocketcasts.base_backoff_ms,
        )
        built.append(
            PocketCastsVerticalConnector(
                p_cfg,
                state_store=active_store,
                secret_provider=secret_provider,
            )
        )
    if want_biblio:
        built.append(
            BibliographicRegistryConnector(
                build_bibliographic_connector_config(toml_cfg.bibliographic)
            )
        )
    return tuple(built)


def _clamp_mcp_ceiling_rank(session_ceiling: MutationPosture) -> MutationPostureRank:
    return 0 if session_ceiling == MutationPosture.READ_ONLY else 1


def _annotations_for_connector_spec(spec: ConnectorCapabilitySpec) -> ToolAnnotations:
    return ToolAnnotations(
        read_only_hint=(spec.posture_rank == 0),
        destructive_hint=False,
        idempotent_hint=spec.idempotent,
        open_world_hint=True,
    )


def _register_connector_tools(
    server: MCPServer[object],
    connectors: Sequence[ConnectorPort],
    effective_rank: MutationPostureRank,
) -> tuple[ConnectorCapabilitySpec, ...]:
    admitted_specs: list[ConnectorCapabilitySpec] = []
    for connector in connectors:
        for bound in connector.bind_capabilities():
            if not admits_callable_posture(effective_rank, bound.spec.posture_rank):
                continue
            admitted_specs.append(bound.spec)
            server.add_tool(
                bound.handler,
                name=bound.spec.name,
                title=bound.spec.name,
                description=bound.spec.description,
                annotations=_annotations_for_connector_spec(bound.spec),
            )
    return tuple(admitted_specs)


def _build_mcp_profile_deps(
    ctx: _McpRuntimeCtx,
    toml_cfg: MeridianConnectorsToml,
) -> ProfileExecutionDeps:
    rd = ctx.runtime_deps
    ports = resolve_meridian_bedrock_ports(
        ctx.anchor,
        cli_manifest_rel=ctx.bedrock_manifest_rel,
        toml_manifest_rel=toml_cfg.bedrock.manifest,
        overrides=BedrockPortOverrides(
            artifact_lake=(rd.artifact_lake if rd is not None else None),
            hybrid_index=(rd.hybrid_index if rd is not None else None),
            state_store=(rd.state_store if rd is not None else None),
            corpus_graph=(rd.corpus_graph if rd is not None else None),
        ),
    )
    search = (
        rd.search_provider
        if (rd is not None and rd.search_provider is not None)
        else HybridWebSearchAdapter()
    )
    cap_cfg = (
        rd.capacities_config
        if (rd is not None and rd.capacities_config is not None)
        else build_capacities_connector_config(toml_cfg.capacities)
    )
    return ProfileExecutionDeps(
        search_provider=search,
        artifact_lake=ports.artifact_lake,
        hybrid_index=ports.hybrid_index,
        connectors=ctx.active_connectors,
        capacities_config=cap_cfg,
        state_store=ports.state_store,
        secret_provider=(rd.secret_provider if rd is not None else None),
        capacities_http_client=(rd.capacities_http_client if rd is not None else None),
        bibliographic_config=(
            build_bibliographic_connector_config(toml_cfg.bibliographic)
            if toml_cfg.bibliographic.enabled
            else None
        ),
        bibliographic_http_client=(rd.bibliographic_http_client if rd is not None else None),
        synthesizer_runtime_model=(rd.synthesizer_model_override if rd is not None else None),
        falsifier_runtime_model=(rd.falsifier_model_override if rd is not None else None),
    )


def _coalesce_tier_value[ValueT](
    call_val: ValueT | None,
    profile_toml_val: ValueT | None,
    global_toml_val: ValueT | None,
) -> ValueT | None:
    if call_val is not None:
        return call_val
    if profile_toml_val is not None:
        return profile_toml_val
    return global_toml_val


@jezz_callable
def resolve_profile_with_overrides(
    base_profile: DomainResearchProfile,
    *,
    models_toml: ModelsTomlSection | None = None,
    call_override: ProfileModelOverride | None = None,
) -> DomainResearchProfile:
    """Resolve 4-tier (call > [models.profiles.<id>] > [models] > built-in) overrides (INV-017)."""
    active_models = models_toml if models_toml is not None else ModelsTomlSection()
    active_call = call_override if call_override is not None else ProfileModelOverride()
    per_profile = active_models.profiles.get(base_profile.profile_id)
    prof_ov = per_profile if per_profile is not None else ProfileModelOverride()
    return resolve_effective_profile(
        base_profile,
        synthesizer_model=_coalesce_tier_value(
            active_call.synthesizer_model,
            prof_ov.synthesizer_model,
            active_models.synthesizer_model,
        ),
        falsifier_model=_coalesce_tier_value(
            active_call.falsifier_model,
            prof_ov.falsifier_model,
            active_models.falsifier_model,
        ),
        agent_timeout_sec=_coalesce_tier_value(
            active_call.agent_timeout_sec,
            prof_ov.agent_timeout_sec,
            active_models.agent_timeout_sec,
        ),
    )


async def _execute_mcp_profile_tool(
    ctx: _McpRuntimeCtx,
    profile_id: str,
    request: ProfileExecutionRequest,
    call_override: ProfileModelOverride | None = None,
) -> DomainProfileRunResult:
    try:
        base_profile = get_builtin_profile(profile_id)
        toml_cfg = load_contained_connectors_toml(ctx.anchor, ctx.config_rel)
        effective_profile = resolve_profile_with_overrides(
            base_profile,
            models_toml=toml_cfg.models,
            call_override=call_override,
        )
        deps = _build_mcp_profile_deps(ctx, toml_cfg)
        active_req = (
            request.model_copy(update={"capacities_mode": toml_cfg.capacities.default_mode})
            if request.capacities_mode is None
            and "default_mode" in toml_cfg.capacities.model_fields_set
            else request
        )
        return await asyncio.wait_for(
            execute_domain_profile(effective_profile, active_req, deps=deps),
            timeout=_MCP_HANDLER_TIMEOUT_SEC,
        )
    except ToolError:
        raise
    except TimeoutError as exc:
        msg = (
            f"Meridian MCP profile tool '{profile_id}' timed out after "
            f"{_MCP_HANDLER_TIMEOUT_SEC:.1f}s."
        )
        raise ToolError(msg) from exc
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise ToolError(detail) from exc


async def _poll_vertical_connector(
    connector: ConnectorPort,
    limit: BoundedIngestBatchLimit,
) -> tuple[tuple[ValidatedCoreEnvelope, ...], tuple[FeedPollFailure, ...]]:
    async with asyncio.timeout(_MCP_HANDLER_TIMEOUT_SEC):
        if isinstance(connector, FeedVerticalConnector):
            report = await connector.ingest_with_quarantine(limit=limit)
            return report.envelopes, report.failed_feeds
        envelopes = await connector.ingest_batch(limit=limit)
        return envelopes, ()


async def _execute_mcp_vertical_ingest(
    connector_by_id: Mapping[str, ConnectorPort],
    connector_id: str,
    limit: BoundedIngestBatchLimit,
) -> McpConnectorIngestReport:
    connector = connector_by_id.get(connector_id)
    if connector is None:
        known = sorted(connector_by_id)
        msg = f"Unknown connector_id '{connector_id}'. Registered connectors: {known}."
        raise ToolError(msg)
    try:
        envelopes, failed_feeds = await asyncio.wait_for(
            _poll_vertical_connector(connector, limit),
            timeout=_MCP_HANDLER_TIMEOUT_SEC,
        )
    except ToolError:
        raise
    except TimeoutError as exc:
        msg = (
            f"Meridian MCP vertical ingest '{connector_id}' timed out after "
            f"{_MCP_HANDLER_TIMEOUT_SEC:.1f}s."
        )
        raise ToolError(msg) from exc
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise ToolError(detail) from exc
    return McpConnectorIngestReport(
        connector_id=connector.connector_id,
        envelopes_ingested=len(envelopes),
        envelopes=envelopes,
        failed_feeds=failed_feeds,
    )


class _McpRunProfileOptions(BaseModel):
    """Validated optional parameters for MCP tool ``meridian_run_profile``."""

    model_config = STRICT_FROZEN_CONFIG

    dossier_id: IdentifierStr = "meridian-mcp-01"
    publish_capacities: bool = False
    apply_capacities_write: bool = False
    synthesizer_model: IdentifierStr | None = None
    falsifier_model: IdentifierStr | None = None
    agent_timeout_sec: BoundedAgentTurnTimeoutSec | None = None


_RUN_PROFILE_TOOL_SIGNATURE: Final[inspect.Signature] = inspect.Signature(
    parameters=(
        inspect.Parameter(
            "profile_id",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=IdentifierStr,
        ),
        inspect.Parameter(
            "query",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=ShortText,
        ),
        inspect.Parameter(
            "dossier_id",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default="meridian-mcp-01",
            annotation=IdentifierStr,
        ),
        inspect.Parameter(
            "publish_capacities",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=False,
            annotation=bool,
        ),
        inspect.Parameter(
            "apply_capacities_write",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=False,
            annotation=bool,
        ),
        inspect.Parameter(
            "synthesizer_model",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=None,
            annotation=IdentifierStr | None,
        ),
        inspect.Parameter(
            "falsifier_model",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=None,
            annotation=IdentifierStr | None,
        ),
        inspect.Parameter(
            "agent_timeout_sec",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=None,
            annotation=BoundedAgentTurnTimeoutSec | None,
        ),
    ),
    return_annotation=DomainProfileRunResult,
)


class _McpRunProfileHandler:
    """Callable MCP tool handler exposing ``meridian_run_profile`` parameters within JBC arity."""

    __signature__: ClassVar[inspect.Signature] = _RUN_PROFILE_TOOL_SIGNATURE
    __name__: ClassVar[str] = "meridian_run_profile"

    def __init__(self, ctx: _McpRuntimeCtx) -> None:
        self._ctx: _McpRuntimeCtx = ctx

    async def __call__(
        self,
        profile_id: IdentifierStr,
        query: ShortText,
        **raw_options: object,
    ) -> DomainProfileRunResult:
        opts = _McpRunProfileOptions.model_validate(raw_options)
        allow_apply = opts.apply_capacities_write and self._ctx.effective_rank >= 1
        req = ProfileExecutionRequest(
            query=query,
            dossier_id=opts.dossier_id,
            publish_to_capacities=opts.publish_capacities,
            apply_capacities_write=allow_apply,
        )
        call_override = ProfileModelOverride(
            synthesizer_model=opts.synthesizer_model,
            falsifier_model=opts.falsifier_model,
            agent_timeout_sec=opts.agent_timeout_sec,
        )
        return await _execute_mcp_profile_tool(self._ctx, profile_id, req, call_override)


def _register_meridian_core_tools(
    server: MCPServer[object],
    ctx: _McpRuntimeCtx,
) -> None:
    effective_posture = (
        MutationPosture.READ_ONLY if ctx.effective_rank == 0 else MutationPosture.DRAFT_ONLY
    )
    connector_by_id = {c.connector_id: c for c in ctx.active_connectors}

    def _list_profiles() -> McpProfilesCatalogReport:
        return McpProfilesCatalogReport(profiles=list_builtin_profiles())

    def _list_capabilities() -> McpCapabilitiesReport:
        return McpCapabilitiesReport(
            session_ceiling=effective_posture,
            effective_ceiling_rank=ctx.effective_rank,
            admitted_capabilities=ctx.admitted_specs,
        )

    async def _ingest_vertical_tool(
        connector_id: IdentifierStr,
        limit: BoundedIngestBatchLimit = 25,
    ) -> McpConnectorIngestReport:
        return await _execute_mcp_vertical_ingest(connector_by_id, connector_id, limit)

    server.add_tool(
        _list_profiles,
        name="meridian_list_profiles",
        title="List Meridian Built-In Domain Research Profiles",
        description="Return declarative Meridian domain research profiles and allowlists.",
        annotations=_PURE_READ_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _list_capabilities,
        name="meridian_list_capabilities",
        title="List Posture-Admitted Plane B Capabilities",
        description="Return effective MCP session posture and admitted connector capability specs.",
        annotations=_PURE_READ_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _McpRunProfileHandler(ctx),
        name="meridian_run_profile",
        title="Execute Meridian Domain Research Profile",
        description="Run least-privilege domain research archiving blobs/passages to bedrock.",
        annotations=_STATEFUL_RUN_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _ingest_vertical_tool,
        name="meridian_ingest_vertical",
        title="Ingest Vertical Connector Batch Into Alloy Envelopes",
        description="Poll vertical feeds or PocketCasts and persist CAS watermarks in bedrock.",
        annotations=_STATEFUL_INGEST_ANNOTATIONS,
        structured_output=True,
    )


def _build_mcp_graph_deps(
    ctx: _McpRuntimeCtx,
    toml_cfg: MeridianConnectorsToml,
) -> ProfileGraphDeps:
    rd = ctx.runtime_deps
    ports = resolve_meridian_bedrock_ports(
        ctx.anchor,
        cli_manifest_rel=ctx.bedrock_manifest_rel,
        toml_manifest_rel=toml_cfg.bedrock.manifest,
        overrides=BedrockPortOverrides(
            artifact_lake=(rd.artifact_lake if rd is not None else None),
            hybrid_index=(rd.hybrid_index if rd is not None else None),
            state_store=(rd.state_store if rd is not None else None),
            corpus_graph=(rd.corpus_graph if rd is not None else None),
        ),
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
        connectors=ctx.active_connectors,
        bibliographic_config=(
            build_bibliographic_connector_config(toml_cfg.bibliographic)
            if toml_cfg.bibliographic.enabled
            else None
        ),
        bibliographic_http_client=(rd.bibliographic_http_client if rd is not None else None),
    )


def _resolve_mcp_compile_bytes(
    anchor: Path,
    content_text: str,
    input_path: str | None,
    title_hint: str,
) -> tuple[bytes, str]:
    if input_path is not None and input_path.strip():
        in_cp = ContainedPath.from_parts(anchor, input_path.strip())
        raw = read_bounded_text(in_cp).encode("utf-8")
        hint = title_hint if title_hint != "Document Root" else in_cp.resolved_path.name[:200]
        return raw, hint
    if content_text.strip():
        return content_text.encode("utf-8"), title_hint
    msg = "meridian_compile_document requires non-empty 'content_text' or 'input_path'."
    raise ValueError(msg)


async def _execute_mcp_compile_document(
    ctx: _McpRuntimeCtx,
    profile_id: str,
    doc_inputs: tuple[str, str | None, str | None, str],
) -> ProfileDocumentOutlineResult:
    content_text, input_path, artifact_class, title_hint = doc_inputs
    try:
        base_profile = get_builtin_profile(profile_id)
        toml_cfg = load_contained_connectors_toml(ctx.anchor, ctx.config_rel)
        effective_profile = resolve_profile_with_overrides(
            base_profile,
            models_toml=toml_cfg.models,
        )
        raw_bytes, eff_title = _resolve_mcp_compile_bytes(
            ctx.anchor,
            content_text,
            input_path,
            title_hint,
        )
        art_cls = ArtifactSourceClass(artifact_class) if artifact_class is not None else None
        graph_deps = _build_mcp_graph_deps(ctx, toml_cfg)
        extractor = ctx.runtime_deps.window_extractor if ctx.runtime_deps is not None else None
        return await asyncio.wait_for(
            compile_profile_document(
                effective_profile,
                raw_bytes,
                deps=graph_deps,
                artifact_class=art_cls,
                title_hint=eff_title,
                extractor=extractor,
            ),
            timeout=_MCP_HANDLER_TIMEOUT_SEC,
        )
    except ToolError:
        raise
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise ToolError(detail) from exc


def _execute_mcp_inspect_outline(
    ctx: _McpRuntimeCtx,
    profile_id: str,
    doc_sha256: str,
) -> McpProfileOutlineReport:
    try:
        base_profile = get_builtin_profile(profile_id)
        toml_cfg = load_contained_connectors_toml(ctx.anchor, ctx.config_rel)
        effective_profile = resolve_profile_with_overrides(
            base_profile,
            models_toml=toml_cfg.models,
        )
        graph_deps = _build_mcp_graph_deps(ctx, toml_cfg)
        outline = inspect_profile_document_outline(
            effective_profile,
            doc_sha256,
            corpus_graph=graph_deps.corpus_graph,
        )
        return McpProfileOutlineReport(
            profile_id=effective_profile.profile_id,
            graph_namespace=effective_profile.corpus_namespace,
            doc_sha256=doc_sha256,
            rendered_outline=outline,
        )
    except ToolError:
        raise
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise ToolError(detail) from exc


async def _execute_mcp_correlate_corpus(
    ctx: _McpRuntimeCtx,
    profile_id: str,
    doc_sha256s: DocShaTuple,
    require_rubric_pass: bool,
    call_override: ProfileModelOverride,
) -> ProfileCorpusCorrelationResult:
    try:
        base_profile = get_builtin_profile(profile_id)
        toml_cfg = load_contained_connectors_toml(ctx.anchor, ctx.config_rel)
        effective_profile = resolve_profile_with_overrides(
            base_profile,
            models_toml=toml_cfg.models,
            call_override=call_override,
        )
        graph_deps = _build_mcp_graph_deps(ctx, toml_cfg)
        adj = ctx.runtime_deps.cluster_adjudicator if ctx.runtime_deps is not None else None
        return await asyncio.wait_for(
            correlate_profile_corpus(
                effective_profile,
                doc_sha256s,
                deps=graph_deps,
                adjudicator=adj,
                require_rubric_pass=require_rubric_pass,
            ),
            timeout=_MCP_HANDLER_TIMEOUT_SEC,
        )
    except ToolError:
        raise
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise ToolError(detail) from exc


def _register_meridian_graph_tools(
    server: MCPServer[object],
    ctx: _McpRuntimeCtx,
) -> None:
    async def _compile_document_tool(
        profile_id: IdentifierStr = "software_advisory",
        content_text: BoundedText = "",
        input_path: ShortText | None = None,
        artifact_class: ShortText | None = None,
        title_hint: ShortText = "Document Root",
    ) -> ProfileDocumentOutlineResult:
        return await _execute_mcp_compile_document(
            ctx,
            profile_id,
            (content_text, input_path, artifact_class, title_hint),
        )

    def _inspect_outline_tool(
        profile_id: IdentifierStr,
        doc_sha256: Sha256HexStr,
    ) -> McpProfileOutlineReport:
        return _execute_mcp_inspect_outline(ctx, profile_id, doc_sha256)

    async def _correlate_corpus_tool(
        profile_id: IdentifierStr,
        doc_sha256s: DocShaTuple,
        require_rubric_pass: bool = True,
        synthesizer_model: IdentifierStr | None = None,
        falsifier_model: IdentifierStr | None = None,
        agent_timeout_sec: BoundedAgentTurnTimeoutSec | None = None,
    ) -> ProfileCorpusCorrelationResult:
        call_ov = ProfileModelOverride(
            synthesizer_model=synthesizer_model,
            falsifier_model=falsifier_model,
            agent_timeout_sec=agent_timeout_sec,
        )
        return await _execute_mcp_correlate_corpus(
            ctx,
            profile_id,
            doc_sha256s,
            require_rubric_pass,
            call_ov,
        )

    server.add_tool(
        _compile_document_tool,
        name="meridian_compile_document",
        title="Compile Profile-Scoped Document Into Epistemic Subgraph & Outline",
        description="Compile UTF-8 document into profile namespace and render zero-LLM outline.",
        annotations=_STATEFUL_INGEST_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _inspect_outline_tool,
        name="meridian_inspect_outline",
        title="Inspect Deterministic Zero-LLM Profile Document Outline",
        description="Fetch sealed profile document subgraph and render outline offline.",
        annotations=_PURE_READ_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _correlate_corpus_tool,
        name="meridian_correlate_profile_corpus",
        title="Correlate Profile Corpus Into Vetted FactNodes & Domain Typed Records",
        description="Correlate profile subgraphs, enforce witness rubric, and preserve scopes.",
        annotations=_STATEFUL_INGEST_ANNOTATIONS,
        structured_output=True,
    )


def _resolve_mcp_connectors(
    anchor: Path,
    connectors: ConnectorSeq,
    config_rel: ShortText | None,
    bedrock_manifest_rel: ShortText | None,
    runtime_deps: MeridianMcpDependencies | None,
) -> tuple[ConnectorPort, ...]:
    toml_cfg = load_contained_connectors_toml(anchor, config_rel)
    effective_manifest = coalesce_bedrock_manifest_rel(
        bedrock_manifest_rel,
        toml_cfg.bedrock.manifest,
    )
    raw_store = runtime_deps.state_store if runtime_deps is not None else None
    resolved_store = (
        resolve_meridian_state_store(
            anchor,
            cli_manifest_rel=bedrock_manifest_rel,
            toml_manifest_rel=toml_cfg.bedrock.manifest,
            state_store_override=raw_store,
        )
        if effective_manifest is not None
        else raw_store
    )
    if connectors:
        return tuple(connectors)
    return resolve_vertical_connectors(
        anchor,
        config_rel=config_rel,
        state_store=resolved_store,
        secret_provider=(runtime_deps.secret_provider if runtime_deps is not None else None),
    )


@jezz_callable
def build_meridian_mcp_server(
    workspace_root: Path | None = None,
    *,
    connectors: ConnectorSeq = (),
    session_ceiling: MutationPosture = MutationPosture.DRAFT_ONLY,
    config_rel: ShortText | None = None,
    bedrock_manifest_rel: ShortText | None = None,
    runtime_deps: MeridianMcpDependencies | None = None,
) -> GuardedMcpServer:
    """Build stdio MCP server wiring vertical connectors and truthful ToolAnnotations (INV-008)."""
    anchor = workspace_root.resolve() if workspace_root is not None else Path.cwd().resolve()
    active_connectors = _resolve_mcp_connectors(
        anchor,
        connectors,
        config_rel,
        bedrock_manifest_rel,
        runtime_deps,
    )
    effective_rank = _clamp_mcp_ceiling_rank(session_ceiling)
    server: MCPServer[object] = MCPServer(
        name="meridian",
        title="Meridian Domain Research Profiles & Vertical Connector Hub",
        instructions=_INSTRUCTIONS,
        version=_SERVER_VERSION,
        log_level="WARNING",
    )
    admitted_specs = _register_connector_tools(server, active_connectors, effective_rank)
    ctx = _McpRuntimeCtx(
        anchor=anchor,
        config_rel=config_rel,
        bedrock_manifest_rel=bedrock_manifest_rel,
        active_connectors=active_connectors,
        admitted_specs=admitted_specs,
        effective_rank=effective_rank,
        runtime_deps=runtime_deps,
    )
    _register_meridian_core_tools(server, ctx)
    _register_meridian_graph_tools(server, ctx)
    return server


@jezz_callable
def run_meridian_mcp_stdio(
    workspace_root: Path | None = None,
    *,
    connectors: ConnectorSeq = (),
    session_ceiling: MutationPosture = MutationPosture.DRAFT_ONLY,
    config_rel: ShortText | None = None,
    bedrock_manifest_rel: ShortText | None = None,
    runtime_deps: MeridianMcpDependencies | None = None,
) -> None:
    """Run the Meridian stdio MCP server over stdin/stdout."""
    server = build_meridian_mcp_server(
        workspace_root=workspace_root,
        connectors=connectors,
        session_ceiling=session_ceiling,
        config_rel=config_rel,
        bedrock_manifest_rel=bedrock_manifest_rel,
        runtime_deps=runtime_deps,
    )
    asyncio.run(server.run_stdio_async())
