# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, field_validator

from domyn_swarm.config.defaults import default_for
from domyn_swarm.config.settings import get_settings

if TYPE_CHECKING:
    from leptonai.api.v1.types.deployment import Mount as _Mount

    MountLike = _Mount  # editors see the real type
else:
    MountLike = Any  # runtime stays lightweight (no lepton import)


def _default_mounts() -> list[dict[str, Any]] | list[MountLike]:
    """Lazy default: return a ready Mount if SDK is present, else a dict."""
    spec = {
        "path": "/",
        "from": "node-nfs:lepton-shared-fs",
        "mount_path": "/mnt/lepton-shared-fs",
        "mount_options": {"local_cache_size_mib": None, "read_only": None},
    }
    try:
        from leptonai.api.v1.types.deployment import Mount  # type: ignore

        return [Mount.model_validate(spec, by_alias=True)]
    except Exception:
        return [spec]


_DEFAULT_RESOURCE_SHAPES = {
    8: "gpu.8xh200",
    4: "gpu.4xh200",
    2: "gpu.2xh200",
    1: "gpu.1xh200",
}


class LeptonEndpointConfig(BaseModel):
    image: str = Field(
        default="vllm/vllm-openai:latest",
        description=(
            "Container image running the vLLM serving endpoint. The top-level `image` "
            "takes precedence when set. `engine: llama_cpp` requires the top-level `image`."
        ),
    )
    allowed_dedicated_node_groups: list[str] | None = Field(
        default=None,
        description=(
            "Restrict the endpoint to one or more Lepton dedicated node groups. "
            "Unrestricted when unset."
        ),
    )
    resource_shape: str = Field(
        default="gpu.8xh200",
        description=(
            "Lepton resource shape for endpoint replicas, describing accelerator "
            "type, count and memory, e.g. `gpu.4xh200`."
        ),
    )
    allowed_nodes: list[str] = Field(
        default_factory=list,
        description=(
            "Specific nodes within a node group on which the endpoint may run. "
            "Empty means any node in the allowed groups."
        ),
    )
    mounts: list[MountLike] = Field(  # type: ignore
        default_factory=_default_mounts,
        description=(
            "Filesystem mounts injected into the endpoint container. Normalised to "
            "Lepton `Mount` objects when the Lepton SDK is installed, otherwise "
            "accepted as dicts."
        ),
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Environment variables set on the endpoint container.",
    )
    api_token_secret_name: str | None = Field(
        default=None,
        description=(
            "Name of the Lepton secret holding the API token exposed to jobs and "
            "clients. The endpoint is unauthenticated when unset."
        ),
    )
    image_pull_secrets: list[str] | None = Field(
        default=None,
        description=("Lepton secrets used to pull the endpoint image from a private registry."),
    )

    @field_validator("mounts", mode="before")
    @classmethod
    def _coerce_mounts(cls, v: Any) -> Any:
        if v is None:
            return []
        try:
            from leptonai.api.v1.types.deployment import Mount
        except Exception:
            return v
        # Normalize to Mount instances
        out = []
        for item in v:
            if isinstance(item, Mount):
                out.append(item)
            else:
                out.append(Mount.model_validate(item, by_name=True))
        return out


class LeptonJobConfig(BaseModel):
    allowed_dedicated_node_groups: list[str] | None = Field(
        default=None,
        description=(
            "Restrict batch jobs to one or more Lepton dedicated node groups. "
            "Unrestricted when unset."
        ),
    )
    image: str = Field(
        default="igeniusai/domyn-swarm:latest",
        description="Container image used by domyn-swarm driver jobs on Lepton.",
    )
    resource_shape: str = Field(
        default="gpu.8xh200",
        description="Lepton resource shape for batch job execution.",
    )
    allowed_nodes: list[str] = Field(
        default_factory=list,
        description=(
            "Specific nodes on which batch jobs may run. Empty means any node in "
            "the allowed groups."
        ),
    )
    mounts: list[MountLike] = Field(  # type: ignore
        default_factory=_default_mounts,
        description=(
            "Filesystem mounts injected into the job container. Normalised to "
            "Lepton `Mount` objects when the Lepton SDK is installed, otherwise "
            "accepted as dicts."
        ),
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Environment variables set on the job container.",
    )
    image_pull_secrets: list[str] | None = Field(
        default=None,
        description=("Lepton secrets used to pull the job image from a private registry."),
    )

    @field_validator("mounts", mode="before")
    @classmethod
    def _coerce_mounts(cls, v: Any) -> Any:
        if v is None:
            return []
        try:
            from leptonai.api.v1.types.deployment import Mount
        except Exception:
            return v
        # Normalize to Mount instances
        out = []
        for item in v:
            if isinstance(item, Mount):
                out.append(item)
            else:
                out.append(Mount.model_validate(item, by_name=True))
        return out


class LeptonConfig(BaseModel):
    type: Literal["lepton"] = Field(
        description="Backend discriminator; always `lepton` for this model.",
    )
    workspace_id: str = Field(
        default_factory=default_for("lepton.workspace_id", get_settings().lepton_workspace_id),
        description="Lepton workspace ID",
    )
    # default_factory (not a shared instance) so the Lepton SDK is imported only
    # when a LeptonConfig is actually built, not when this module is imported.
    endpoint: LeptonEndpointConfig = Field(
        default_factory=LeptonEndpointConfig,
        description=(
            "Serving endpoint configuration: image, resource shape, mounts, "
            "environment and token secret."
        ),
    )
    job: LeptonJobConfig = Field(
        default_factory=LeptonJobConfig,
        description=("Batch job configuration: image, resource shape, mounts and environment."),
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Global environment variables applied to both the endpoint and jobs where relevant."
        ),
    )
