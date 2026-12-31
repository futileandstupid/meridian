"""Public portal for Meridian least-privilege profile binding, catalog, and execution."""

from meridian.profiles.binder import (
    ConnectorPortSeq,
    GuardedConnectorPort,
    bind_profile_capabilities,
    build_profile_scoped_toolset,
    list_admitted_capability_names,
)
from meridian.profiles.catalog import (
    MEDIA_FEEDS_PROFILE,
    PERSONAL_SYNTHESIS_PROFILE,
    SCIENTIFIC_LITERATURE_PROFILE,
    SOFTWARE_ADVISORY_PROFILE,
    get_builtin_profile,
    list_builtin_profiles,
)
from meridian.profiles.runner import (
    BoundedProfileWallTimeoutSec,
    GuardedCitationVerifier,
    ProfileExecutionDeps,
    ProfileExecutionRequest,
    compute_profile_wall_timeout_sec,
    evaluate_profile_rubric,
    execute_domain_profile,
    project_dossier_to_domain_records,
)

__all__ = [
    "MEDIA_FEEDS_PROFILE",
    "PERSONAL_SYNTHESIS_PROFILE",
    "SCIENTIFIC_LITERATURE_PROFILE",
    "SOFTWARE_ADVISORY_PROFILE",
    "BoundedProfileWallTimeoutSec",
    "ConnectorPortSeq",
    "GuardedCitationVerifier",
    "GuardedConnectorPort",
    "ProfileExecutionDeps",
    "ProfileExecutionRequest",
    "bind_profile_capabilities",
    "build_profile_scoped_toolset",
    "compute_profile_wall_timeout_sec",
    "evaluate_profile_rubric",
    "execute_domain_profile",
    "get_builtin_profile",
    "list_admitted_capability_names",
    "list_builtin_profiles",
    "project_dossier_to_domain_records",
]
