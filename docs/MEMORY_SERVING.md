# Versioned local inference releases

The general API serves on loopback port 18200. RPC Hindsight uses the decision and rerank process on 18206 and the normalized 1536-dimensional embeddings adapter on 18207. The adapter calls a single Nemotron runtime on 18208. The guest uses a mutually authenticated private relay. Its model client and the relay each check an exact method and route allowlist. Databases and cloud provider credentials belong to their respective Hindsight instances.

## Provision

Use a Python 3.12 general inference environment provisioned by `scripts/init_inference_venv.sh`. Provision the external decision runtime with the 0.6.0 Hindsight decision package, its compatible Transformers CPU environment, and the HTTP adapter environment with FastAPI, uvicorn, httpx, numpy and aiohttp. The CPU llama-server baseline is upstream b12549. Its GGUF must support mean pooling, eight slots and 8192 tokens per slot. The production decision revision is 75ac8fbc27d29b4a10a0dedc84ccfce9e71cc7f7. Check the four pinned memory weights from the model directory with `sha256sum -c /path/to/release/config/memory-weights.sha256`. With the example environment and LOCAL_INFERENCE_VENV exported, run `python3 scripts/verify_runtime.py` to validate runtime package versions, native build and weight digests. Keep the package installation, model snapshots and certificates outside Git.

Copy `config/memory.env.example` to `~/.config/local-inference/memory.env` and set absolute local paths. Supply a separate mode-0600 `~/.config/local-inference/decision.env` containing the model-only decision token. The relay reads its local token from the configured file. Give the guest only the CA certificate and the signed client identity. Store the issuer's private key off the serving path or mask its file using a host-specific systemd `InaccessiblePaths=` override. Retain the existing guest-address firewall restriction and TLS client certificate requirement. Set the general API's paths and model selectors in `~/.config/local-inference/local-inference.env`.

## Stage, select and roll back

Use the following commands from a clone. Staging extracts the committed Git tree. Untracked files are excluded. The release selector uses an atomic symlink replacement, keeps the previous revision, and does not reload running processes. Unit installation backs up any replaced fragments and removes the recognized legacy checkout-linked memory overrides. Other host drop-ins remain in effect. Use the default release root for the shipped unit paths.

```sh
rev=$(python3 scripts/release.py stage HEAD)
python3 scripts/release.py select "$rev"
python3 scripts/release.py install-units
systemd-analyze --user verify local-inference.service local-inference-memory.target local-inference-memory-relay.service
systemctl --user daemon-reload
```

On first install, enable local-inference.service, local-inference-memory.target and local-inference-memory-relay.service. For an existing installation, coordinate restarts of the changed services with their dependents. Restarting the decision worker can restart RPC Hindsight. Poll the general API, native runtime and adapter, use `src/local_inference/memory_status.py` from RPC and with `--guest-base` inside the guest, and verify a synthetic decision, rerank and embedding from each client. The general API includes its loaded release and checkpoint identity in diagnostics. The native runtime exposes metrics on loopback.

For a service release rollback, capture the desired revision from the previous release, select it, reload systemd, restart the affected units and repeat the probes. On the first migration the installer prints a private unit-backup directory. To restore the original fragments, run `python3 scripts/release.py restore-units /path/to/unit-backup` and reload the user manager. Keep host runtime environments and weights required by the previous version available until the rollback window closes.

## Hindsight lifecycle

Check `systemctl --user show hindsight.service -p Requires -p After` and the configured embedding, decision and rerank URLs. Once an isolated rehearsal of all enabled memory paths succeeds during a general API restart, remove only the general API dependency from the owning Hindsight unit's Requires and After lists. Keep the database, embedding adapter and decision worker dependencies. systemd dependency lists inherited from a primary unit cannot be cleared with a drop-in.

## Verify both memory client paths

On RPC, run `python3 src/local_inference/memory_status.py`. It checks the real embedding adapter /health route and retrieval worker /retrieval/info concurrently. Each check has a five-second I/O timeout. The command reports embedding, rerank and exact decision-revision readiness separately and exits nonzero when any capability is unavailable. The same script supports `--guest-base http://127.0.0.1:8000` inside the guest adapter. These requests perform no inference. Both proxy tiers reserve separate probe connections and slots. Only the RPC relay adds the decision credential.

The decision worker publishes per-operation active and waiting counts, cumulative queue and execution durations, rejections and observed disconnects on loopback `18206/metrics`. Relay and guest adapter journals record the fixed POST route, status and elapsed time. A four-request guest inference limit remains in effect. The guest has no metrics forwarding route. For a deliberate active check, `scripts/probe-memory-inference.py` validates embeddings, relevance ranking and typed decisions. Use `--decision-key-file` for direct RPC and `--guest-base` for the guest.

With the six artifact location variables from `config/memory.env.example` exported, run `python3 scripts/rehearse-memory-rollout.py` from the staged release. The rehearsal starts the real CPU model processes on ephemeral loopback ports, private mTLS peers and a representative systemd client dependency unit. It checks all three operations from both paths before and after a general API restart, compares serving PIDs and result identity, then stops the isolated decision worker to verify partial readiness. It uses disposable local credentials, CPU quotas and no production services or external providers. The client unit represents the dependency graph. Verify the actual Hindsight instances and the guest after rollout.

## Update the guest adapter

Transfer the approved release's `src/local_inference/{memory_relay,memory_status}.py` and `scripts/{probe-memory-inference,install-guest-adapter}.py` to a guest staging directory, preserving relative paths. On the guest run these commands with an account that can control the existing Compose stack. Supply the guest's existing private relay origin and the absolute platform/agents directory.

```sh
python3 scripts/install-guest-adapter.py stage --agents "$agents"
python3 scripts/install-guest-adapter.py activate --agents "$agents" --upstream "$relay_origin"
"$agents/../compose.sh" agents exec -T model-client /app/api/.venv/bin/python \
    /service/probe-memory-inference.py --guest-base http://127.0.0.1:8000
```

Staging prints a content SHA-256 and verifies the files at that digest. The installer stores the preceding model-client service block in the deployment's private `.local-inference-adapter` directory. Activation preserves the guest TLS mount and private network and recreates only model-client. Run `python3 scripts/install-guest-adapter.py rollback --agents "$agents"` to restore the previous service block and process. The previous adapter's allowlist supports the new passive checks after the RPC workers have been updated.

## Preserve the first migration rollback before advancing the legacy checkout

The original unit backup records prior symlink targets. The pre-release deployment also runs scripts from its working checkout. Freeze that checkout while it still contains the original on-disk worker implementations and overrides. This command creates a separate mode-0700 restore bundle, resolves the recognized unit symlinks, and rewrites checkout references in the captured unit files to the frozen source tree. It preserves the first backup. It captures the known launch scripts, Python modules, dependency list and operational document. Site environment files, model weights, TLS material and external environments remain on the host.

```sh
frozen=$(python3 scripts/release.py freeze-legacy "$first_unit_backup" --checkout "$legacy_checkout")
unit_test_dir=$(mktemp -d)
python3 scripts/release.py --unit-dir "$unit_test_dir" restore-units "$frozen"
SYSTEMD_UNIT_PATH="$unit_test_dir:" systemd-analyze --user verify "$unit_test_dir/"*.service "$unit_test_dir/local-inference-memory.target"
```

Record the printed absolute bundle path. Keep it at that location. A migration rollback uses `python3 scripts/release.py restore-units "$frozen"`, followed by `systemctl --user daemon-reload` and coordinated restarts of the affected services. Restoration verifies the frozen checksums before replacing unit files. Check each service and both memory client paths afterwards. This restores the captured code on disk with the host's provisioned runtimes and environments. A historical process that loaded an older revision may have served different behavior.

## Restored index compatibility

The qualified Hindsight clients use the OpenAI-shaped Nemotron API at 1,536 dimensions and prepend `query: ` and `passage: ` respectively. The native launcher checks the selected GGUF against the release's SHA-256 manifest before starting llama.cpp with mean pooling. The adapter escapes opening special-token delimiters, keeps the first 1,536 of 2,048 coordinates and renormalizes the result.

Run `python scripts/check-memory-space.py` in the Hindsight client environment after a restore and before serving traffic. It uses the client's installed asyncpg and connection configuration in a read-only transaction. Both `memory_units.embedding` and `mental_models.embedding` must have the expected pgvector width and the model marker recorded by Hindsight's re-embedding procedure. Use `--schema` for a non-default schema. For a container, mount or copy the single script and run it using the application environment. It reads no document content. A failed check calls for inspecting the restored schema or performing a verified re-embedding migration before startup.

### Check the guest Hindsight database on startup and restore

Each Hindsight installation uses its own database. The shared adapter cannot verify which stored vector space a particular client will search. The guest preflight runs `scripts/check-memory-space.py` with that Hindsight instance’s existing environment and database credentials. It verifies both persisted embedding markers, 1,536 dimensions and the effective query/passage configuration before handing the original command and environment to the guest’s existing entrypoint. A mismatch prevents startup. Hold ingestion and search during database restoration, then start Hindsight with this check in place.

Stage `scripts/{check-memory-space,hindsight-space-entrypoint,install-guest-adapter}.py` from the same commit, preserving relative paths. On the guest run:

```sh
python3 scripts/install-guest-adapter.py stage --service hindsight --agents "$agents"
python3 scripts/install-guest-adapter.py activate --service hindsight --agents "$agents"
```

Activation tests the preflight in the existing container before replacing it. The installer changes only the Hindsight startup-script mounts, preserves its Compose entrypoint, command, secret mounts and environment configuration, then waits for Hindsight’s local health endpoint. The receipt contains only the changed mount lines. Run `python3 scripts/install-guest-adapter.py rollback --service hindsight --agents "$agents"` to restore the previous mounts and check the original service’s health.

For the RPC Hindsight client, install `config/hindsight-space-check.conf.example` as a user-service drop-in with the actual Hindsight Python interpreter. Its startup check uses the client's own database connection and effective prefix settings, reads the stored identity of both vector columns in a read-only transaction, and stops startup on a mismatch. Preserve host-specific `RequiresMountsFor=` settings for the mounted model store when adopting full unit files.
