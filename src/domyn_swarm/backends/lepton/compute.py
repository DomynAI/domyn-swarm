# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass

from domyn_swarm.config.lepton import LeptonConfig
from domyn_swarm.config.settings import get_settings
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.platform.protocols import (
    DefaultComputeMixin,
    JobDefaults,
    JobHandle,
    JobProbe,
    JobStatus,
)
from domyn_swarm.utils.imports import _require_lepton, make_lepton_client


@dataclass
class LeptonComputeBackend(DefaultComputeMixin):  # type: ignore[misc]
    """DGX Cloud Lepton batch job backend via leptonai Python SDK.

    Docs (Aug 2025): https://docs.nvidia.com/dgx-cloud/lepton/reference/api/

    Submit a container that runs your runner CLI. You can pass endpoint URL and model
    via environment variables; secrets can be injected via Lepton workspace secrets.

    resources (suggested)
    ---------------------
    {
      "resource_shape": str,              # e.g., A100x1_80GB
      "node_group": str | None,          # optional: constrain to a node group
      "allowed_nodes": list[str] | None, # optional: subset of nodes
      "completions": int,                # default 1
      "parallelism": int,                # default 1
    }
    """

    _client_cached = None
    workspace: str | None = None  # if multiple workspaces, else default

    def _client(self):
        if self._client_cached is None:
            _require_lepton()  # quick availability check
            lepton_api_token = get_settings().lepton_api_token
            token = lepton_api_token.get_secret_value() if lepton_api_token else None
            self._client_cached = make_lepton_client(
                token=token,
                workspace=getattr(self, "workspace", None),
            )
        return self._client_cached

    def submit(
        self,
        *,
        name: str,
        image: str | None,
        command: Sequence[str],
        env: Mapping[str, str] | None = None,
        resources: dict | None = None,
        detach: bool = False,
        nshards: int | None = None,
        shard_id: int | None = None,
        extras: dict | None = None,
    ) -> JobHandle:
        _require_lepton()
        from leptonai.api.v1.types.common import Metadata
        from leptonai.api.v1.types.deployment import (
            EnvValue,
            EnvVar,
            LeptonContainer,
        )
        from leptonai.api.v1.types.job import (
            LeptonJob,
            LeptonJobUserSpec,
        )

        client = self._client()

        container = LeptonContainer(
            image=image,
            command=[*map(str, command)],
        )

        spec = LeptonJobUserSpec.model_validate(resources or {}, by_alias=True)
        spec.container = container
        secret_name = extras.get("token_secret_name") if extras else None

        if spec.envs is None:
            spec.envs = []
        spec.envs.append(
            EnvVar(
                name="DOMYN_SWARM_API_TOKEN",
                value_from=EnvValue(secret_name_ref=secret_name),
            )
        )

        job = LeptonJob(spec=spec, metadata=Metadata(name=name))

        created = client.job.create(job)
        job_id = created.metadata.id_ if created and created.metadata else None
        if not job_id:
            raise RuntimeError("Failed to create Lepton job")
        return JobHandle(id=job_id, status=JobStatus.PENDING, meta={"raw": created})

    @staticmethod
    def _status_from_lepton_state(state) -> JobStatus:
        """Map Lepton state to normalized job status.

        Args:
            state: Lepton job/deployment state.

        Returns:
            Normalized job status.
        """
        _require_lepton()
        from leptonai.api.v1.types.deployment import LeptonDeploymentState

        if state in {LeptonDeploymentState.Stopped, LeptonDeploymentState.Stopping}:
            return JobStatus.FAILED
        if state == LeptonDeploymentState.Ready:
            return JobStatus.RUNNING
        return JobStatus.SUCCEEDED

    def probe(self, handle: JobHandle) -> JobProbe:
        """Probe Lepton job status without blocking.

        Args:
            handle: Job handle to probe.

        Returns:
            Best-effort status probe payload.
        """
        _require_lepton()
        from leptonai.api.v1.types.job import LeptonJobState

        client = self._client()
        job = client.job.get(handle.id)
        state: LeptonJobState | None = job.status.state if job.status else None
        status = self._status_from_lepton_state(state)
        handle.status = status
        raw_status = None if state is None else str(getattr(state, "value", state))
        return JobProbe(status=status, raw_status=raw_status, source="lepton")

    def wait(self, handle: JobHandle, *, stream_logs: bool = True) -> JobStatus:
        probe = self.probe(handle)
        return probe.status

    def cancel(self, handle: JobHandle) -> None:
        client = self._client()
        with contextlib.suppress(Exception):
            client.job.delete(handle.id)

    def job_defaults(self, cfg: DomynLLMSwarmConfig) -> JobDefaults:
        backend = cfg.backend
        assert isinstance(backend, LeptonConfig)
        _require_lepton()
        from leptonai.api.v1.types.affinity import (
            LeptonResourceAffinity,
        )
        from leptonai.api.v1.types.job import LeptonJobUserSpec

        affinity = LeptonResourceAffinity(
            allowed_dedicated_node_groups=backend.job.allowed_dedicated_node_groups,
            allowed_nodes_in_node_group=backend.job.allowed_nodes or None,
        )
        spec = LeptonJobUserSpec(
            affinity=affinity,
            resource_shape=backend.job.resource_shape or backend.endpoint.resource_shape,
            completions=1,
            parallelism=1,
            mounts=backend.job.mounts,
            image_pull_secrets=backend.job.image_pull_secrets,
        )
        return JobDefaults(
            python="python", image=backend.job.image, resources=spec.model_dump(by_alias=True)
        )
