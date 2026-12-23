# Running on Lepton

NVIDIA DGX Cloud Lepton is supported through the Lepton SDK: a serving endpoint
plus batch jobs, in place of Slurm's array and load-balancer jobs.

## Prerequisites

```bash
pip install 'domyn-swarm[lepton]'
lep login
```

`lep login` initialises the credentials domyn-swarm uses to create deployments
and jobs.

## Configuration

```yaml
backend:
  type: lepton
  workspace_id: workspace_id
  endpoint:
    image: vllm/vllm-openai
    allowed_dedicated_node_groups:
      - nodegroup-xx
    resource_shape: gpu.4xh200
    env:
      HF_HOME: /mnt/lepton-shared-fs/hf_home/
  job:
    allowed_dedicated_node_groups:
      - nodegroup-xx
    image: igeniusai/domyn-swarm:latest
```

The two sub-sections are deliberately separate: `endpoint` configures the
container that serves the model, `job` configures the containers that run your
batch work. They can use different images and different resource shapes — the
serving side needs GPUs for the model, the job side mostly needs enough CPU and
network to keep the endpoint busy.

`resource_shape` is a Lepton preset describing accelerator type and count, for
example `gpu.4xh200`. `mounts` on either section accepts Lepton `Mount` objects,
or plain dicts with the same fields when the SDK is not installed.

Full field list: [Configuration](../reference/configuration.md).

## Secrets and API tokens

The endpoint can be token-protected. domyn-swarm stores the *name* of the Lepton
secret in the serving handle — never the value — and passes it to jobs as
`DOMYN_SWARM_API_TOKEN` or as a secret reference:

```yaml
backend:
  type: lepton
  endpoint:
    api_token_secret_name: my-endpoint-token
```

Private registries are handled by `image_pull_secrets` on the endpoint or job
section.

## Serving GGUF models with llama.cpp

With `engine: llama_cpp`, the endpoint runs `llama-server` instead of vLLM.
[Serving with llama.cpp](llama-cpp.md) covers the engine; this section covers
what differs on Lepton.

```yaml
name: gguf-swarm
engine: llama_cpp
model: /mnt/lepton-shared-fs/models/model-q4_k_m.gguf
image: ghcr.io/ggml-org/llama.cpp:server-cuda
replicas: 4
args: "-c 65536 -np 4"
backend:
  type: lepton
  workspace_id: workspace_id
  endpoint:
    allowed_dedicated_node_groups:
      - nodegroup-xx
    resource_shape: gpu.1xh200
  job:
    allowed_dedicated_node_groups:
      - nodegroup-xx
    image: igeniusai/domyn-swarm:latest
```

- Set the top-level `image` to a llama.cpp image. `backend.endpoint.image` is
  not enough: when the top-level `image` is unset, it comes from
  `defaults.yaml` and takes precedence over `endpoint.image`. Validation
  therefore rejects a llama.cpp swarm on Lepton without `image` in its
  configuration.
- `llama-server` uses every GPU of the resource shape. Choose the shape for
  the GPUs one replica needs, such as `gpu.1xh200`. The default shape has
  eight GPUs.
- `model` is a path inside the container. The shared filesystem is mounted
  at `/mnt/lepton-shared-fs` by default.
- The image needs `llama-server` on `PATH` or at `/app/llama-server`, where
  the upstream images keep it. It does not need Python: the watchdog runs
  only on Slurm.
- The Lepton endpoint checks the API token, so replicas run without a key.

## Differences from Slurm

Worth knowing before you port a Slurm config across:

- **No load-balancer job.** The Lepton endpoint fronts its own replicas, so
  there is no Nginx job and nothing corresponding to
  `backend.endpoint.nginx_image`.
- **Readiness is deployment-state polling**, not an HTTP probe on `/v1/health`.
  domyn-swarm asks Lepton whether the deployment is ready rather than testing the
  endpoint itself.
- **No Singularity.** Images are Docker images pulled by Lepton, so
  `examples/singularity_images/` is irrelevant here.
- **Node selection is by node group**, via `allowed_dedicated_node_groups` and
  optionally `allowed_nodes`, rather than Slurm partitions and node lists.

The CLI is otherwise identical: `up`, `job submit`, `status` and `down` behave
the same way, as in [Quickstart](../getting-started/quickstart.md).
