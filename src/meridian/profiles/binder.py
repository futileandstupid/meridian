"""Least-privilege capability binder pruning undeclared connectors and posture ranks (INV-006)."""

from collections.abc import Sequence
from typing import Annotated

from augur.domain import (
    BoundConnectorCapability,
    CapabilityToolName,
    ConnectorPort,
    posture_to_rank,
)
from augur.sandbox import GuardedToolset, build_posture_scoped_toolset
from jezz.guards import InstanceGuard, jezz_callable
from pydantic import Field

from meridian.domain.bounds import admits_profile_capability_rank
from meridian.domain.schemas import DomainResearchProfile

type GuardedConnectorPort = Annotated[ConnectorPort, InstanceGuard(ConnectorPort)]
type ConnectorPortSeq = Annotated[Sequence[GuardedConnectorPort], Field(max_length=64)]


@jezz_callable
def bind_profile_capabilities(
    profile: DomainResearchProfile,
    connectors: ConnectorPortSeq,
) -> tuple[BoundConnectorCapability, ...]:
    """Prune undeclared connectors and tools outside ``profile`` allowlist or posture ceiling."""
    ceiling_rank = posture_to_rank(profile.session_ceiling)
    allowed_connectors = frozenset(profile.allowed_connector_ids)
    allowed_names = frozenset(profile.allowed_capability_names)
    seen_names: set[str] = set()
    admitted: list[BoundConnectorCapability] = []

    for connector in connectors:
        if connector.connector_id not in allowed_connectors:
            continue
        for bound in connector.bind_capabilities():
            spec = bound.spec
            if spec.connector_id not in allowed_connectors:
                continue
            is_allowlisted = spec.name in allowed_names
            if not admits_profile_capability_rank(
                ceiling_rank,
                spec.posture_rank,
                is_allowlisted,
            ):
                continue
            if spec.name in seen_names:
                msg = (
                    f"Duplicate capability '{spec.name}' bound across connectors in "
                    f"profile '{profile.profile_id}' (INV-006)."
                )
                raise ValueError(msg)
            seen_names.add(spec.name)
            admitted.append(bound)
    return tuple(admitted)


@jezz_callable
def list_admitted_capability_names(
    profile: DomainResearchProfile,
    connectors: ConnectorPortSeq,
) -> tuple[CapabilityToolName, ...]:
    """Return ordered Plane B tool names admitted by ``bind_profile_capabilities``."""
    return tuple(bound.spec.name for bound in bind_profile_capabilities(profile, connectors))


@jezz_callable
def build_profile_scoped_toolset(
    profile: DomainResearchProfile,
    connectors: ConnectorPortSeq,
) -> GuardedToolset:
    """Construct a Monty ``CodeMode`` toolset containing strictly profile-admitted tools."""
    admitted = bind_profile_capabilities(profile, connectors)
    return build_posture_scoped_toolset(
        admitted,
        session_ceiling=profile.session_ceiling,
        timeout_sec=profile.timeout_sec,
    )
