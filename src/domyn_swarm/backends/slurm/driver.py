# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
from importlib import resources
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import jinja2

import domyn_swarm
from domyn_swarm import utils
from domyn_swarm.config.router import VllmRouter
from domyn_swarm.config.slurm import SlurmConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.helpers.logger import setup_logger
import domyn_swarm.runtime.watchdog_args as watchdog_args_mod

logger = setup_logger(__name__)


def _is_folder(path: str):
    return utils.EnvPath(path).is_dir()


def _get_device_slices(gpus_per_node: int, gpus_per_replica: int) -> list[str]:
    """
    Generate a list of device slices for the given number of GPUs per node
    and GPUs per replica.
    Each slice is a comma-separated string of GPU indices.
    """
    slices = []
    for i in range(0, gpus_per_node, gpus_per_replica):
        dev_ids = list(range(i, i + gpus_per_replica))
        if dev_ids[-1] >= gpus_per_node:
            dev_ids = [x for x in dev_ids if x < gpus_per_node]
            if dev_ids:
                # If we have a partial slice, we still want to add it
                # but we don't want to break the loop
                slices.append(",".join(str(x) for x in dev_ids))
            break

        slices.append(",".join(str(x) for x in dev_ids))
    return slices


def endpoint_job_file(swarm_directory: str | Path) -> Path:
    """Return where a colocated load balancer's replica task records its location.

    The first array task writes ``<array job ID> <its job ID> <its node>`` there.
    """
    return Path(swarm_directory) / "serving" / "endpoint.job"


class SlurmDriver:
    """Submit and inspect Slurm serving allocations for one swarm."""

    def __init__(self, cfg: DomynLLMSwarmConfig):
        self.cfg: DomynLLMSwarmConfig = cfg

    def cancel(self, jobid: str) -> None:
        """Cancel a Slurm serving allocation by job ID."""
        subprocess.run(["scancel", jobid], check=False)

    def submit_replicas(
        self,
        job_name: str,
        replicas: int,
        nodes: int,
        gpus_per_node: int,
        gpus_per_replica: int,
        replicas_per_node: int,
        swarm_directory: str,
    ) -> int:
        """Submit the replica array job and return its Slurm job ID."""

        assert isinstance(self.cfg.backend, SlurmConfig)
        env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(self.cfg.backend.template_path.parent),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        script_txt = env.get_template(self.cfg.backend.template_path.name).render(
            cfg=self.cfg,
            job_name=job_name,
            path_exists=os.path.exists,
            is_folder=_is_folder,
            cuda_visible_devices=_get_device_slices(gpus_per_node, gpus_per_replica),
            swarm_directory=swarm_directory,
            watchdog_script_path=self._copy_to_swarm_mounts(
                "domyn_swarm.runtime", "watchdog.py", swarm_directory
            ),
            build_watchdog_args=watchdog_args_mod.build_watchdog_args,
            args_to_str=watchdog_args_mod.args_to_str,
            dswarm_agent_version=domyn_swarm.__version__,
            dcgm_core_counters_path=self._copy_to_swarm_mounts(
                "domyn_swarm.data.dcgm", "core-counters.csv", swarm_directory
            ),
        )

        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".sbatch") as fh:
            fh.write(script_txt)
            script_path = fh.name

        sbatch_cmd = ["sbatch", "--parsable", "--export=ALL"]
        array_spec = None
        if self.cfg.backend.requires_ray:
            logger.info(
                "Detected gpus_per_replica > gpus_per_node with "
                "multiple nodes: enabling Ray support."
            )
            array_spec = f"0-{replicas - 1}%{replicas}"
            # In this case, the nodes are the total number of nodes to be allocated
            # So we divide by replicas to get the number of nodes per array task
            sbatch_cmd.append(f"--nodes={nodes // replicas}")
        elif nodes and nodes >= 1 and replicas >= 1:
            array_spec = f"0-{nodes - 1}%{nodes}"
            sbatch_cmd.append("--nodes=1")
            sbatch_cmd.append(f"--ntasks-per-node={replicas_per_node}")

        if array_spec is not None:
            sbatch_cmd.extend(["--array", array_spec])
        sbatch_cmd.append(script_path)

        out = subprocess.check_output(sbatch_cmd, text=True).strip()
        job_id = out.split(";")[0]

        logger.info(f"Submitted replicas job {job_id} with command: {' '.join(sbatch_cmd)}")

        return int(job_id)

    def submit_endpoint(
        self, job_name: str, dep_jobid: int, replicas: int, swarm_directory: str
    ) -> int:
        """Submit the load balancer job to Slurm with a dependency on the replica array job."""
        script_path = self._write_endpoint_script(job_name, replicas, swarm_directory)
        cmd = [
            "sbatch",
            "--parsable",
            "--dependency",
            f"after:{dep_jobid}",
            "--export",
            f"ALL,DEP_JOBID={dep_jobid}",
            script_path,
        ]
        out = subprocess.check_output(cmd, text=True).strip()
        logger.info(f"Submitted load balancer job {out} with command: {' '.join(cmd)}")
        return int(out)

    def stage_colocated_endpoint(self, job_name: str, replicas: int, swarm_directory: str) -> None:
        """Write the load-balancer script that the replica job starts itself.

        Must run before the replicas are submitted: the first array task starts
        `serving/lb.sh` as soon as it runs. Removes the endpoint record of a
        previous deployment in the same directory so readiness cannot read it.
        """
        endpoint_job_file(swarm_directory).unlink(missing_ok=True)
        script_path = self._write_endpoint_script(job_name, replicas, swarm_directory)
        shutil.move(script_path, Path(swarm_directory) / "serving" / "lb.sh")

    @staticmethod
    def _copy_to_swarm_mounts(package: str, name: str, swarm_directory: str | Path) -> str:
        """Copy a package file the jobs mount into the swarm's `mounts/` directory; return its path.

        The jobs mount it on the compute nodes, which may not see where domyn-swarm is
        installed: when it runs from a container on the login node, its files exist
        only in that container. The swarm directory is shared with the compute nodes,
        as the jobs write their logs there.

        Args:
            package: The package holding the file, e.g. `domyn_swarm.runtime`.
            name: The file's name in that package, e.g. `watchdog.py`.
            swarm_directory: The swarm's directory.
        """
        mounts_dir = Path(swarm_directory) / "mounts"
        mounts_dir.mkdir(parents=True, exist_ok=True)
        target = mounts_dir / name
        target.write_bytes(resources.files(package).joinpath(name).read_bytes())
        return target.resolve().as_posix()

    def _write_endpoint_script(self, job_name: str, replicas: int, swarm_directory: str) -> str:
        """Render the nginx and Prometheus configs and the LB script; return the script path."""
        backend = self.cfg.backend
        assert isinstance(backend, SlurmConfig)

        router = backend.endpoint.router
        if isinstance(router, VllmRouter) and router.policy == "consistent_hash":
            logger.warning(
                "vllm-router consistent_hash sends every request without a session ID "
                "to one replica"
            )

        env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(backend.template_path.parent),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        serving_dir = Path(swarm_directory) / "serving"
        serving_dir.mkdir(parents=True, exist_ok=True)

        # Static nginx server block (dynamic upstreams come from the supervisor).
        server_conf = env.get_template("nginx_server.conf.j2").render(cfg=self.cfg)
        (serving_dir / "10-server.conf").write_text(server_conf)

        # Main nginx config (mounted at $HOST_DIR/nginx.conf by lb.sh.j2).
        (Path(swarm_directory) / "nginx.conf").write_text(
            env.get_template("nginx.conf.j2").render(cfg=self.cfg)
        )

        # Prometheus config (only when monitoring is enabled).
        mon = backend.endpoint.monitoring
        if getattr(mon, "enabled", False):
            if mon.mode == "container":
                targets_path = "/etc/prometheus/serving/targets.json"
                gpu_targets_path = "/etc/prometheus/serving/gpu_targets.json"
                ray_targets_path = "/etc/prometheus/serving/ray_targets.json"
            else:
                targets_path = (serving_dir / "targets.json").as_posix()
                gpu_targets_path = (serving_dir / "gpu_targets.json").as_posix()
                ray_targets_path = (serving_dir / "ray_targets.json").as_posix()
            prom_yml = env.get_template("prometheus.yml.j2").render(
                monitoring=mon,
                targets_path=targets_path,
                gpu_targets_path=gpu_targets_path,
                ray_targets_path=ray_targets_path,
                router_metrics=router.metrics_target(),
                cfg=self.cfg,
            )
            (serving_dir / "prometheus.yml").write_text(prom_yml)

        lb_script_txt = env.get_template("lb.sh.j2").render(
            cfg=self.cfg,
            job_name=job_name,
            replicas=replicas,
            swarm_directory=swarm_directory,
            collector_script_path=self._copy_to_swarm_mounts(
                "domyn_swarm.runtime", "collector.py", swarm_directory
            ),
            supervisor_script_path=self._copy_to_swarm_mounts(
                "domyn_swarm.runtime", "lb_supervisor.py", swarm_directory
            ),
            thunderagent_policy_path=self._copy_to_swarm_mounts(
                "domyn_swarm.templates.routers", "dynamo_thunderagent.yaml", swarm_directory
            ),
        )

        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".sbatch") as fh:
            fh.write(lb_script_txt)
            return fh.name

    def get_node_from_jobid(self, jobid: int) -> str:
        """Get the head node of the job given its job ID."""
        nodespec = subprocess.check_output(
            ["squeue", "-j", str(jobid), "-h", "-O", "NodeList:2048"],
            text=True,
        ).strip()
        nodes = subprocess.check_output(
            ["scontrol", "show", "hostnames", nodespec],
            text=True,
        ).splitlines()

        if not nodes:
            raise RuntimeError(f"Could not find nodes for job ID {jobid}")
        head_node = nodes[0]
        logger.info(f"Job ID {jobid} is running on head node {head_node}")

        return head_node

    def get_job_state(self, jobid: int) -> str:
        """Return the current state of a Slurm job.

        Queries `squeue`, `sacct`, and `scontrol` in order so active and
        recently completed jobs are both discoverable.

        Args:
            jobid: Slurm job ID to query.

        Returns:
            The normalized Slurm state, or `UNKNOWN` if no command reports one.
        """

        def _run(cmd: list[str]) -> str:
            try:
                res = subprocess.run(cmd, check=False, text=True, capture_output=True)
                if res.returncode == 0 and res.stdout:
                    return res.stdout.strip()
            except Exception:
                pass
            return ""

        out = _run(["squeue", "-j", str(jobid), "-h", "-o", "%T"])
        if out:
            # %T returns a single token (e.g., RUNNING). Be cautious if someone changes the format.
            state = out.split()[0].upper()
            # Some sites prepend headers if -h is ignored; guard that:
            if state != "STATE":
                return state

        out = _run(["sacct", "-j", str(jobid), "-o", "State", "-n", "-X", "-P"])
        if out:
            # sacct may still return multiple lines in some schedulers (array parent/children).
            # Take the first non-empty token; with -P, fields are ';'-separated,
            # but we asked only State.
            for line in out.splitlines():
                s = line.strip()
                if not s:
                    continue
                # Drop trailing details like "CANCELLED by 12345" or "FAILED+"
                s = s.split()[0].split("+")[0].upper()
                if s and s != "STATE":
                    return s

        out = _run(["scontrol", "show", "job", "-o", str(jobid)])
        if out:
            # one line of key=val pairs, e.g., "... JobState=FAILED Reason=..."
            for field in out.split():
                if field.startswith("JobState="):
                    state = field.split("=", 1)[1].split()[0].upper()
                    if state:
                        return state

        return "UNKNOWN"

    def get_job_end_time(self, jobid: int) -> datetime | None:
        """Return the earliest scheduled end time of a Slurm job in UTC.

        `squeue` prints the end time in the local timezone of the host without
        an offset, so a naive value is read as local time. An array job prints
        one line per task; unparseable lines are skipped.

        Args:
            jobid: Slurm job ID to query.

        Returns:
            An aware UTC datetime, or `None` if `squeue` reports no usable end
            time or fails.
        """
        try:
            res = subprocess.run(
                ["squeue", "-j", str(jobid), "-h", "-o", "%e"],
                check=False,
                text=True,
                capture_output=True,
            )
        except Exception:
            return None
        if res.returncode != 0:
            return None

        end_times = []
        for line in res.stdout.splitlines():
            try:
                end_times.append(datetime.fromisoformat(line.strip()).astimezone(UTC))
            except ValueError:
                continue
        return min(end_times, default=None)
