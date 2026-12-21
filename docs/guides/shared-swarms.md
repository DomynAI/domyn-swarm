# Sharing a long-lived swarm

One swarm can serve many runs. You deploy it once, and each run finds its endpoint.
This guide describes the two commands that do this, the reuse rules, and the output formats.

## Two commands

On a login node, make sure that a swarm exists for a configuration:

```bash
domyn-swarm up -c judge.yaml --reuse --min-ttl 72h -o json
```

In each chained job, find the endpoint without the configuration file:

```bash
domyn-swarm status --base judge --min-ttl 6h -o json
```

The first command can deploy a swarm. The second command never submits a job and never runs preflight checks.
For the lookup options, see [Finding a swarm by base name](swarm-state.md#finding-a-swarm-by-base-name).

Python code can use the same two operations.
`DomynLLMSwarm.ensure(cfg, min_ttl=...)` returns an `EnsureResult` with `swarm` and `reused`.
`DomynLLMSwarm.resolve(base_name, min_ttl=...)` is the lookup that never deploys.

## Reuse rules

The base name of a swarm is the `name` field of the configuration. Each deployment gets a unique name,
`<base-name>-<id>`. Several deployments of one base name can run at the same time.

`up --reuse` looks at the live deployments of the base name. A deployment is live when its phase is `running`,
`pending` or `initializing`, and its expiry time has not passed.
A deployment has enough lifetime when `expires_at` is null or at least `--min-ttl` from now.
If you do not set `--min-ttl`, any lifetime is enough.

The command uses the first rule that matches:

1. A ready deployment has the same fingerprint and enough lifetime. The command returns it with `reused: true`.
2. A deployment has the same fingerprint and enough lifetime, but it is still starting. It is `pending` or
   `initializing`, or it is `running`, not ready, and has no failed replicas. The command waits until it is
   ready, then returns it with `reused: true`.
3. No deployment matches. The command submits a new deployment and waits until it is ready. Old deployments keep running.

If a deployment is `running`, not ready, and has a failed replica, the command does not reuse it and does not wait for it.
The command submits a new deployment.

`--replicas` and `--skip-preflight` work with `--reuse`, but they apply only when the command deploys.
The number of replicas is not part of the fingerprint, so `--replicas` has no effect on a reused or awaited deployment.

## Fingerprint mismatch

The fingerprint identifies what an endpoint serves. It covers the backend type, `model`, `revision`, `image`,
`args` and `env`. Capacity and lifecycle fields are not part of it, for example `replicas`, GPU counts and `time_limit`.

If a live deployment has a different fingerprint, the command fails and deploys nothing.
It prints the live deployment, each field that differs, and a hint. For `env`, it prints only the key names.
To continue, change `name` in the configuration, or run `domyn-swarm down <deployment>`.

## Expired records

A record is dead when its expiry time has passed. The command ignores a dead record
and can submit a new deployment next to it.

This rule exists because Slurm reports a job that it no longer knows as pending or initializing.
As a result, a job that stays queued longer than its own time limit also looks expired.

A Slurm deployment ends when its replica job or its load-balancer job ends.
Its lifetime is the shorter of `time_limit` and `endpoint.wall_time`.
If `endpoint.colocate` is `true`, the load balancer runs in the replica job, and only `time_limit` counts.

`--min-ttl` must not be longer than this lifetime, because then no deployment can qualify.
In that case, the command fails before it submits anything. The error names both limits.

## The lock

While the command looks up, submits and records a deployment, it holds a lock for the base name.
The lock stops two clients from deploying the same swarm. It does not cover the wait for readiness.

The lock has these properties:

- The lock is a file at `${DOMYN_SWARM_HOME}/locks/<base-name>.lock`. It works on NFS.
- A lock file that is older than 600 seconds is stale. The command removes it.
- A client that cannot get the lock waits up to 300 seconds, then fails with exit code 1.
- The lock works only between processes that use the same `DOMYN_SWARM_HOME`.

To abort `up --reuse`, press Ctrl+C. The command does not ask for confirmation.
A deployment that the command already submitted stays recorded. The log line `Submitted deployment <name>` shows its name.
To stop it, run `domyn-swarm down <name>`. If the log has no such line, the command submitted nothing.
Do not use `domyn-swarm down --config` here. Another client can own the live deployment of that base name.

## JSON output

With `-o json`, stdout carries one JSON object. All other output goes to stderr.
The object is the status payload plus `reused`. These are the main fields:

| Field | Meaning |
| --- | --- |
| `schema_version` | Payload version. The value is `1`. |
| `name` | Unique deployment name. |
| `base_name` | The `name` of the configuration. |
| `fingerprint` | Serving fingerprint, such as `v1:3f9a...`. |
| `ready` | Whether the endpoint accepts requests. |
| `endpoint` | URL of the endpoint. |
| `expires_at` | Expiry time, or `null` if there is no time limit. |
| `reused` | `true` if the deployment existed before this call. |

In text mode, the command logs whether it reused or deployed a swarm.
If stdout is not a terminal, the command also prints the bare deployment name to stdout.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | A ready deployment is returned. |
| 1 | The deployment failed, a replica failed, the lock timed out, or Ctrl+C interrupted the command. |
| 2 | Configuration error: a fingerprint mismatch, an impossible `--min-ttl`, an invalid option or an unusable path. |
| 3 | No deployment qualifies. Only `status --base` returns this, including for an ambiguous lookup. |
