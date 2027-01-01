"""Declarative [bedrock] AWS/local port & Capacities OpenAPI v2 config resolver (INV-015..016)."""

from pathlib import Path
from typing import Annotated

from augur.connectors import (
    DEFAULT_CAPACITIES_API_VERSION,
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
)
from augur.domain import HttpUrlStr
from augur.gateway import BedrockPortOverrides, resolve_contained_manifest_path
from bedrock.aws import AwsDynamoS3CorpusGraph, DynamoOperationalStateStore, S3ArtifactLake
from bedrock.domain import (
    ArtifactLakePort,
    CorpusGraphPort,
    HybridIndexPort,
    OperationalStatePort,
    load_bedrock_manifest,
    parse_credential_vault_uri,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteCorpusGraph, LocalSqliteStateStore
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    ShortText,
    jezz_callable,
)
from pydantic import AliasChoices, BaseModel, BeforeValidator, Field

from meridian.connectors import GuardedStateStore
from meridian.domain import BoundedHttpTimeoutSec

type GuardedLakePort = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type GuardedIndexPort = Annotated[HybridIndexPort, InstanceGuard(HybridIndexPort)]
type GuardedGraphPort = Annotated[CorpusGraphPort, InstanceGuard(CorpusGraphPort)]


def _coerce_capacities_draft_mode(value: object) -> object:
    if isinstance(value, str) and not isinstance(value, CapacitiesDraftMode):
        return CapacitiesDraftMode(value)
    return value


type WireCapacitiesDraftMode = Annotated[
    CapacitiesDraftMode,
    BeforeValidator(_coerce_capacities_draft_mode),
]


class BedrockTomlSection(BaseModel):
    """TOML configuration section for ``[bedrock]`` AWS/local manifest binding (INV-015)."""

    model_config = STRICT_FROZEN_CONFIG

    manifest: ShortText | None = None


class CapacitiesTomlSection(BaseModel):
    """TOML configuration section for optional Capacities OpenAPI v2 draft publication."""

    model_config = STRICT_FROZEN_CONFIG

    space_id: IdentifierStr | None = None
    credential_uri: ShortText | None = Field(
        default=None,
        validation_alias=AliasChoices("credential_uri", "credential_ref"),
    )
    base_url: HttpUrlStr = "https://api.capacities.io"
    timeout_sec: BoundedHttpTimeoutSec = 15
    api_version: ShortText = DEFAULT_CAPACITIES_API_VERSION
    default_mode: WireCapacitiesDraftMode = CapacitiesDraftMode.DAILY_NOTE_APPEND
    default_structure_id: IdentifierStr | None = None


class CapacitiesCliOverrides(BaseModel):
    """Optional CLI flag overrides layered onto ``CapacitiesTomlSection`` (INV-016)."""

    model_config = STRICT_FROZEN_CONFIG

    space_id: IdentifierStr | None = None
    credential_uri: ShortText | None = None
    api_version: ShortText | None = None
    structure_id: IdentifierStr | None = None


class MeridianBedrockPorts(BaseModel):
    """Resolved hexagonal bedrock persistence ports for Meridian CLI and MCP execution."""

    model_config = STRICT_FROZEN_CONFIG

    artifact_lake: GuardedLakePort
    hybrid_index: GuardedIndexPort
    state_store: GuardedStateStore
    corpus_graph: GuardedGraphPort
    manifest_path: ContainedPath | None = None
    is_aws_backed: bool = False


@jezz_callable
def coalesce_bedrock_manifest_rel(
    cli_manifest_rel: ShortText | None = None,
    toml_manifest_rel: ShortText | None = None,
) -> ShortText | None:
    """Return ``cli_manifest_rel`` when supplied, taking precedence over ``toml_manifest_rel``."""
    if cli_manifest_rel is not None:
        return cli_manifest_rel
    return toml_manifest_rel


@jezz_callable
def resolve_meridian_state_store(
    workspace_root: Path,
    *,
    cli_manifest_rel: ShortText | None = None,
    toml_manifest_rel: ShortText | None = None,
    state_store_override: GuardedStateStore | None = None,
) -> GuardedStateStore:
    """Resolve offline SQLite or AWS DynamoDB ``OperationalStatePort`` for vertical connectors."""
    anchor = workspace_root.resolve()
    effective_rel = coalesce_bedrock_manifest_rel(cli_manifest_rel, toml_manifest_rel)
    if effective_rel is None:
        if state_store_override is not None:
            return state_store_override
        return LocalSqliteStateStore(ContainedPath.from_parts(anchor, ".meridian/state.db"))

    manifest_cp = resolve_contained_manifest_path(anchor, effective_rel)
    manifest = load_bedrock_manifest(manifest_cp)
    if state_store_override is not None:
        return state_store_override
    return DynamoOperationalStateStore(
        manifest.state.table_name,
        region_name=manifest.aws_region,
        timeout_sec=manifest.timeout_sec,
    )


def _resolve_local_meridian_ports(
    anchor: Path,
    ov: BedrockPortOverrides,
) -> MeridianBedrockPorts:
    lake: ArtifactLakePort = (
        ov.artifact_lake
        if ov.artifact_lake is not None
        else LocalCasArtifactLake(ContainedPath.from_parts(anchor, ".meridian/lake"))
    )
    index: HybridIndexPort = (
        ov.hybrid_index
        if ov.hybrid_index is not None
        else LanceHybridIndex(
            ContainedPath.from_parts(anchor, ".meridian/lancedb"),
            artifact_lake=lake,
        )
    )
    state_db_cp = ContainedPath.from_parts(anchor, ".meridian/state.db")
    store: OperationalStatePort = (
        ov.state_store if ov.state_store is not None else LocalSqliteStateStore(state_db_cp)
    )
    graph: CorpusGraphPort = (
        ov.corpus_graph
        if ov.corpus_graph is not None
        else LocalSqliteCorpusGraph(state_db_cp, lake)
    )
    return MeridianBedrockPorts(
        artifact_lake=lake,
        hybrid_index=index,
        state_store=store,
        corpus_graph=graph,
        manifest_path=None,
        is_aws_backed=False,
    )


def _resolve_aws_meridian_ports(
    anchor: Path,
    effective_rel: str,
    ov: BedrockPortOverrides,
) -> MeridianBedrockPorts:
    manifest_cp = resolve_contained_manifest_path(anchor, effective_rel)
    manifest = load_bedrock_manifest(manifest_cp)
    aws_lake: ArtifactLakePort = (
        ov.artifact_lake
        if ov.artifact_lake is not None
        else S3ArtifactLake(
            manifest.lake.bucket_name,
            key_prefix=manifest.lake.key_prefix,
            region_name=manifest.aws_region,
            timeout_sec=manifest.timeout_sec,
            sse_algorithm=manifest.lake.sse_algorithm,
        )
    )
    aws_index: HybridIndexPort = (
        ov.hybrid_index
        if ov.hybrid_index is not None
        else LanceHybridIndex(
            manifest.index.storage_uri,
            table_name=manifest.index.table_name,
            artifact_lake=aws_lake,
        )
    )
    aws_store: OperationalStatePort = (
        ov.state_store
        if ov.state_store is not None
        else DynamoOperationalStateStore(
            manifest.state.table_name,
            region_name=manifest.aws_region,
            timeout_sec=manifest.timeout_sec,
        )
    )
    aws_graph: CorpusGraphPort = (
        ov.corpus_graph
        if ov.corpus_graph is not None
        else AwsDynamoS3CorpusGraph(
            manifest.state.table_name,
            aws_lake,
            region_name=manifest.aws_region,
            timeout_sec=manifest.timeout_sec,
        )
    )
    return MeridianBedrockPorts(
        artifact_lake=aws_lake,
        hybrid_index=aws_index,
        state_store=aws_store,
        corpus_graph=aws_graph,
        manifest_path=manifest_cp,
        is_aws_backed=True,
    )


@jezz_callable
def resolve_meridian_bedrock_ports(
    workspace_root: Path,
    *,
    cli_manifest_rel: ShortText | None = None,
    toml_manifest_rel: ShortText | None = None,
    overrides: BedrockPortOverrides | None = None,
) -> MeridianBedrockPorts:
    """Bind offline ``.meridian`` or AWS S3/LanceDB/DynamoDB ports from a ``BedrockManifest``."""
    anchor = workspace_root.resolve()
    ov = overrides if overrides is not None else BedrockPortOverrides()
    effective_rel = coalesce_bedrock_manifest_rel(cli_manifest_rel, toml_manifest_rel)
    if effective_rel is None:
        return _resolve_local_meridian_ports(anchor, ov)
    return _resolve_aws_meridian_ports(anchor, effective_rel, ov)


@jezz_callable
def build_capacities_connector_config(
    toml_cap: CapacitiesTomlSection,
    overrides: CapacitiesCliOverrides | None = None,
) -> CapacitiesConnectorConfig | None:
    """Construct ``CapacitiesConnectorConfig`` from ``[capacities]`` TOML and CLI overrides."""
    ov = overrides if overrides is not None else CapacitiesCliOverrides()
    space_id = ov.space_id if ov.space_id is not None else toml_cap.space_id
    cred_uri = ov.credential_uri if ov.credential_uri is not None else toml_cap.credential_uri
    if space_id is None or cred_uri is None:
        return None
    api_ver = ov.api_version if ov.api_version is not None else toml_cap.api_version
    struct_id = ov.structure_id if ov.structure_id is not None else toml_cap.default_structure_id
    return CapacitiesConnectorConfig.from_unclamped(
        space_id=space_id,
        credential_ref=parse_credential_vault_uri(cred_uri),
        base_url=toml_cap.base_url,
        timeout_sec=toml_cap.timeout_sec,
        api_version=api_ver,
        default_structure_id=struct_id,
    )
