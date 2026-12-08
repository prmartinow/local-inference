# Standalone container

The Linux amd64 image serves the shared CPU API on the host. Run it on Vega
outside the K3s VM. Hindsight, its relay, its native model servers, and model
downloads are managed separately. The repository's systemd install remains the
recovery path.

## Build and transfer

Build a clean revision using Docker Buildx with a container driver and keep its
data root and build output on the builder SSD. The Dockerfile pins the base
images, the Debian package snapshot, Python runtime wheels and the GGUF
binding's build backend. The llama.cpp binding builds for a generic CPU target
without using the builder's native CPU flags. Model files and credentials
stay outside the build context.

```bash
revision=$(git rev-parse HEAD)
artifact_dir=/path/on/builder-ssd/release
mkdir -p "$artifact_dir"
git archive "$revision" | docker buildx build --platform linux/amd64 \
  --build-arg VCS_REF="$revision" --tag "local-inference:$revision" \
  --sbom=true --provenance=mode=max \
  --output "type=oci,dest=$artifact_dir/local-inference.oci.tar" \
  --metadata-file "$artifact_dir/build.json" -
(cd "$artifact_dir" && sha256sum local-inference.oci.tar > local-inference.oci.tar.sha256)
```

Verify the archive checksum on receipt. Import it into an approved registry
without transforming the manifests. For an OCI archive with attestations,
use Skopeo's `--all --preserve-digests` flags.

```bash
cd "$artifact_dir"
sha256sum -c local-inference.oci.tar.sha256
repository=registry.example.net/local-inference
skopeo copy --all --preserve-digests \
  oci-archive:local-inference.oci.tar "docker://$repository:$revision"
digest=$(jq -er '."containerimage.digest"' build.json)
skopeo inspect --raw "docker://$repository@$digest" | sha256sum
```

The last command must return the digest from `build.json`. Set
`INFERENCE_IMAGE` to `$repository@$digest`. Use a registry with trusted TLS
for deployment. Registry credentials belong in the operator's credential
store. This also permits importing a verified artifact into a registry on a
disconnected host and pulling it locally by the same digest.

## Configure and verify

Copy [compose.env.example](../container/compose.env.example) outside the
checkout. Set `INFERENCE_MODELS`, `INFERENCE_CACHE`, and `INFERENCE_STATE`
to absolute directories on Atlas and verify the filesystem is mounted before
starting the service. Arrange boot ordering so the mounts are available before
Docker starts the container.

| Host setting | Container mount | Contents |
|---|---|---|
| `INFERENCE_MODELS` | `/data/models` read-only | Local checkpoints and tokenizer files using the directory names in [runtime.env](../container/runtime.env), plus the small OCR weights under `ddddocr/`. Keep symlink targets within this mount. |
| `INFERENCE_CACHE` | `/data/cache` | Hugging Face and PaddleOCR caches. For an offline OCR start, seed `paddleocr/paddlex-cache/official_models` from the provisioned cache. |
| `INFERENCE_STATE` | `/data/state` | Writable home and persistent library settings. |
| `INFERENCE_INPUTS` | Same absolute path, read-only | Client media and other file inputs, when using [compose.inputs.yaml](../container/compose.inputs.yaml). |

Provision the three `common*.onnx` files from the pinned `ddddocr==1.6.1`
wheel or the matching existing Python environment. Copy them from the
`ddddocr/` package directory to `$INFERENCE_MODELS/ddddocr/` and verify their
SHA-256 hashes against [ddddocr.sha256](../container/ddddocr.sha256) from that
destination. The container resolves the package's usual model paths to this
directory.

Use the overlay if a client supplies a server-side path, including VL and
media OCR. Every path passed by an existing client must resolve to the same
file inside the container. Add a read-only bind for each required input root
using the same source and destination path. Include worker startup fixture
directories. Use only the specific shared input roots. The process runs as
UID/GID `10001:10001` unless overridden with `INFERENCE_UID` and
`INFERENCE_GID`. Grant that identity read and traverse permissions for models
and inputs and write permission for the cache and state directories.

The image reads pre-provisioned weights. If a library needs a Hugging Face
credential at runtime, bind a readable token file under `/run/secrets`
read-only in a host-only Compose override and set `HF_TOKEN_PATH` to it.
Keep tokens out of image arguments, the example config, and the archive.

Set `INFERENCE_CPUSET` from Vega's `lscpu -e=CPU,CORE,SOCKET,ONLINE` output.
On the reference 24-core RPC host, the guard started with IDs `0-47`, used
the first online thread per physical core (`0-23`), and ran 16 PyTorch
threads. Select the corresponding allowed set for Vega's topology and verify
the resulting process mask. The queue and model settings in `runtime.env`
mirror the deployed RPC general API. Compose uses host networking and leaves
the listener on loopback. Keep the existing authenticated relay or SSH
forwarding for clients that reach it from outside the host.

With the required directories and digest set, rehearse on an unused
`INFERENCE_PORT` while the systemd API is serving on 18200.

```bash
compose=(docker compose --env-file /path/to/vega.env -f container/compose.yaml)
# If needed, append -f container/compose.inputs.yaml and any host overrides.
"${compose[@]}" config --quiet
"${compose[@]}" pull inference
"${compose[@]}" up -d --wait inference
url=http://127.0.0.1:18200  # Use the configured staging port during rehearsal.
curl -fsS "$url/healthz" | jq '{release, torch_threads, model_path_exists, guardrails}'
curl -fsS "$url/metrics"
curl -fsS "$url/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"BAAI/bge-m3","input":"container smoke check"}' \
  | jq '{model, embedding_contract}'
```

Compose health reports API liveness and the loaded source revision. Verify
readiness for each needed capability by checking `model_path_exists` and
running its warmup or an actual request. Compare the returned embedding
contract to the existing index contract before changing any clients. For
media clients, exercise the actual shared input path on Vega.

## Rollback during a future cutover

Preserve the versioned systemd release, environment, venv and weights before
switching the production listener. Drain the container's active requests and
stop it before reclaiming port 18200. Restore the existing systemd unit under
its service user and verify the release and representative client requests.

```bash
"${compose[@]}" down
systemctl --user start local-inference.service
curl -fsS http://127.0.0.1:18200/healthz | jq '{ok, release, torch_threads}'
```

To roll back between container releases, set `INFERENCE_IMAGE` to the previous
verified digest, run `pull` and `up -d --wait`, then repeat the same checks.
Use the matching model weights and cache paths for the selected release.

## Update the locks

Use `uv pip compile --generate-hashes --no-annotate --no-header
--python-version 3.12.13 --python-platform x86_64-manylinux_2_28` with
`requirements.txt` as the input for runtime dependencies. Omit the
embedding worker's `confluent-kafka` and add the two CPU wheel URLs already
in `container/runtime.lock`. Use the old lock as a constraint for packages
that should retain their versions. Generate `container/build.lock` with the
same flags from `scikit-build-core[pyproject]==0.12.2`. Review the package
diff and rerun image checks when the base digest, OS snapshot or either lock
changes.
