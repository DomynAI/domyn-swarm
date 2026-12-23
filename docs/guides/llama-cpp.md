# Serving with llama.cpp

With `engine: llama_cpp`, each replica runs `llama-server` from
[llama.cpp](https://github.com/ggml-org/llama.cpp) instead of vLLM. Use it to
serve GGUF models, such as quantized checkpoints. vLLM stays the default
engine.

On Slurm, llama.cpp replicas run behind the Nginx router, and each replica must
fit on one node. On Lepton, see
[Running on Lepton](lepton.md#serving-gguf-models-with-llamacpp).

## Configuration

The example below runs on Slurm.

```yaml
name: gguf-swarm
engine: llama_cpp
model: /shared/models/model-q4_k_m.gguf
image: /shared/images/llama-cpp.sif
gpus_per_replica: 1
gpus_per_node: 4
replicas: 8
args: "-c 65536 -np 4"
backend:
  type: slurm
  partition: gpu
  account: my-account
  qos: normal
  endpoint:
    nginx_image: /shared/images/nginx.sif
```

Each replica runs:

```text
llama-server -m <model> --host 0.0.0.0 [--metrics] <args> --port <port>
```

Domyn Swarm sets `-m`, `--host` and `--port`. Do not repeat them in `args`.
Other `llama-server` flags go in `args` verbatim.

`model` must be the path to a `.gguf` file. For a split model, give the first
shard, such as `model-00001-of-00003.gguf`. Domyn Swarm bind-mounts the file's
directory into the container, so the other shards are visible too. Hugging Face
model IDs are not supported, and neither is `revision`.

## Sizing replicas

llama.cpp has no tensor parallelism. When `gpus_per_replica` is greater than 1,
llama-server splits the model's layers across the replica's GPUs. Give a
replica more than one GPU only when the model does not fit on one, and add
replicas for more throughput.

Replicas spread across nodes like vLLM replicas. The configuration above places
four replicas on each of two nodes, and Nginx balances requests across all
eight.

Two `llama-server` flags set the concurrency of each replica:

- `-np` sets the number of parallel slots. A replica serves at most `-np`
  requests at a time, so the swarm serves at most `replicas × np`.
- `-c` sets the context size of the whole server, shared by its slots.
  To ensure each slot gets `c / np` tokens, provide `--no-kv-unified` to
  `llama-server` args.

Size `-c` for the longest request times `-np`. A request longer than its slot
fails.

## Chat templates and tool calls

Recent llama.cpp builds apply the chat template stored in the GGUF file by
default, and parse tool calls into OpenAI's `tool_calls` format. Older builds
need `--jinja` in `args` for both. Domyn Swarm does not add it.
`llama-server --help` shows the default of the build in the image.

To replace a model's template, pass `--chat-template-file` in `args`, with a
path that is bind-mounted into the container.

## API key

Replicas use the same API key as vLLM replicas. See
[API key](load-balancing.md#api-key). `llama-server` does not read
`VLLM_API_KEY`, so Domyn Swarm passes the key in the `LLAMA_ARG_API_KEY`
environment variable rather than on the command line, where `ps` and Slurm
accounting would show it. `/health` stays open without a key.

On Lepton, the endpoint checks the token, and replicas run without a key.

## Container image

On Lepton, use a Docker image such as `ghcr.io/ggml-org/llama.cpp:server-cuda`
directly. On Slurm, build a Singularity image from the recipe in
[`examples/singularity_images/`](https://github.com/DomynAI/domyn-swarm/tree/main/examples/singularity_images):

```bash
sudo apptainer build llama-cpp.sif examples/singularity_images/llama-cpp.def
```

The recipe starts from the upstream `server-cuda` image and adds Python, which
the watchdog needs. The tag follows the latest llama.cpp build. To keep a
tested build, change the `From:` line to a pinned tag such as
`server-cuda-b<build>`.

Check the image before deploying:

```bash
apptainer exec llama-cpp.sif sh -c 'command -v llama-server && python3 --version'
apptainer exec --nv llama-cpp.sif llama-server --version
```

### Custom images

Any image works if it provides:

- `llama-server` on `PATH`
- `python3`, for the watchdog
- GPUs that work under `--nv`

Build your own image when:

- The host driver is older than the CUDA runtime of the upstream image. Then
  `llama-server` fails at startup with a driver and runtime version mismatch.
  `nvidia-smi` on a compute node shows the CUDA version the driver supports.
- You need a specific llama.cpp commit or build options, such as
  `GGML_CUDA_FA_ALL_QUANTS`.

When building llama.cpp, set `-DCMAKE_CUDA_ARCHITECTURES` to the compute
capability of the target GPUs. Architecture detection fails where no GPU is
visible, such as on login nodes and during container builds.

## Metrics

With monitoring enabled on Slurm, Domyn Swarm adds `--metrics`, and Prometheus
scrapes each replica under the `vllm` job, as it does for vLLM. llama.cpp names its
metrics `llamacpp:*`, so the bundled dashboard's replica panels stay empty. The
Nginx and GPU panels work. There is no bundled llama.cpp dashboard.

Prometheus scrapes replicas without an API key. If the `llama-server` build
requires the key on `/metrics`, a swarm with an API key has no replica metrics.

## Logs

Replica output goes to `vllm.log` in each replica's log directory, the same
file name vLLM replicas use. See [Log locations](monitoring.md#log-locations).

## Limits

- On Slurm, Nginx only. Configuration validation rejects vllm-router, ramjet
  and Dynamo.
- A replica cannot span nodes. On Slurm, `gpus_per_replica` must not exceed
  `gpus_per_node`.
- On Lepton, the top-level `image` must be set.
