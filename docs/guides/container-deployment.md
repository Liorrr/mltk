# Container Deployment

mltk ships two officially supported Docker images published simultaneously to
**Docker Hub** and GitHub Container Registry (GHCR). Both are
multi-architecture (`linux/amd64` and `linux/arm64`) and are built from the
root `Dockerfile` in this repository.

| Image | Base | Extra tooling | Use case |
| --- | --- | --- | --- |
| `liorrr/mltk:latest` | `python:3.12-slim` + `mlspec[all]` | none | General CLI, scans, MCP server, CI jobs |
| `liorrr/mltk:full` | `latest` + Trivy 0.60.0 | `/usr/local/bin/trivy` | Container security scanning |

Version-pinned tags (`liorrr/mltk:v0.12.0`, `...:v0.12.0-full`) are published
automatically on every `v*` git tag via the `docker-publish.yml` GitHub
Actions workflow.

The legacy `server/Dockerfile` is superseded by this root `Dockerfile`. Use
the root image for all new deployments.

## 1. Pulling the images

Docker Hub is the default registry — no URL prefix needed:

```bash
# Slim runtime (default — the one you want 90% of the time)
docker pull liorrr/mltk:latest

# Full runtime with Trivy bundled for container scanning
docker pull liorrr/mltk:full
```

The same images are also available on GHCR if you prefer:

```bash
docker pull liorrr/mltk:latest
docker pull liorrr/mltk:full
```

Pin to a specific release in production:

```bash
docker pull liorrr/mltk:v0.12.0
docker pull liorrr/mltk:v0.12.0-full
```

## 2. Quick smoke test

```bash
docker run --rm liorrr/mltk:latest --help
docker run --rm liorrr/mltk:latest --version
```

The image's `ENTRYPOINT` is `mltk`, so any CLI subcommand works directly:

```bash
docker run --rm -v "$PWD":/work -w /work liorrr/mltk:latest \
  scan data --path ./datasets/train.csv
```

## 3. Running a container security scan

The `:full` image bundles a pinned Trivy binary so container scans produce
deterministic JSON output across runs. Enable the end-to-end container scan
path by setting `MLTK_CONTAINER_E2E=1`.

```bash
docker run --rm \
  -e MLTK_CONTAINER_E2E=1 \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v "$PWD":/work -w /work \
  liorrr/mltk:full \
  container scan python:3.12-slim --json
```

To point mltk at a Trivy binary that lives somewhere other than the default,
override `TRIVY_BIN`:

```bash
docker run --rm -e TRIVY_BIN=/opt/trivy/bin/trivy liorrr/mltk:full ...
```

If `TRIVY_BIN` points at a path that does not exist or is not a file, mltk
fails with an error naming the variable and the path; it does not fall back
to `PATH`.

## 4. docker-compose

A minimal compose file for running the mltk MCP/HTTP server alongside a
long-lived scan worker:

```yaml
services:
  mltk-server:
    image: liorrr/mltk:latest
    command: ["server", "--host", "0.0.0.0", "--port", "8080"]
    ports:
      - "8080:8080"
    volumes:
      - ./workspace:/work
    working_dir: /work

  mltk-scan:
    image: liorrr/mltk:full
    command: ["scan", "all", "--path", "/work"]
    environment:
      MLTK_CONTAINER_E2E: "1"
    volumes:
      - ./workspace:/work
      - /var/run/docker.sock:/var/run/docker.sock
    working_dir: /work
    depends_on:
      - mltk-server
```

Run it:

```bash
docker compose up --build
```

## 5. Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `MLTK_CONTAINER_E2E` | unset | Set to `1` to enable end-to-end container-scan flows that shell out to Trivy. Off by default so unit-test runs stay hermetic. |
| `TRIVY_BIN` | `/usr/local/bin/trivy` (in `:full`) | Absolute path to the Trivy binary mltk should invoke. Override when bundling a different Trivy version or when running the `:latest` image with a host-mounted Trivy. Checked before `PATH`; an empty value counts as unset; a path that does not exist or is not a file is an error (no fallback). |
| `PYTHONDONTWRITEBYTECODE` | `1` | Set in the image; keeps `.pyc` files out of read-only layers. |
| `PYTHONUNBUFFERED` | `1` | Set in the image; flushes stdout/stderr so container logs appear immediately. |

## 6. Verifying the image

Every published image is signed with the default GitHub-issued
`GITHUB_TOKEN`-backed provenance. To inspect which Trivy version is baked in:

```bash
docker run --rm liorrr/mltk:full trivy --version
```

Expected output begins with `Version: 0.60.0`.

## 7. Helm chart

A chart lives at `charts/mltk`. It deploys `mltk server` with SQLite on a
PVC. Health probes hit `/api/health/live` and `/api/health/ready`.

```bash
helm install mltk charts/mltk --set image.tag=v0.18.0
```

`replicaCount` defaults to `1` (SQLite single writer). Ingress is off
until you set `ingress.enabled=true`.

Back up the database before uninstalling because uninstalling the release deletes the PVC.

```bash
POD=$(kubectl get pod -l app.kubernetes.io/instance=mltk --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}') &&
  test -n "$POD" &&
  kubectl exec "$POD" -- mltk server-backup --out /tmp/mltk-backup.db --force &&
  kubectl cp "$POD:/tmp/mltk-backup.db" ./mltk-backup.db &&
  test -s ./mltk-backup.db &&
  helm uninstall mltk
```

`helm uninstall` runs only after the backup and the copy succeed. See `charts/mltk/README.md` for restoring a backup and for images without `server-backup`.

KinD is **not** a CI job. To smoke-test locally:

```bash
export MLTK_KIND_SMOKE=1
python charts/mltk/kind_smoke.py
```

The script waits until the Deployment is Available (the readiness probe on
`/api/health/ready` has passed). Its install timeout defaults to 15 minutes;
set `MLTK_KIND_SMOKE_TIMEOUT` to override it. For repeated runs, pull the
image once; the script then copies it into each fresh KinD node instead of
pulling it in-cluster:

```bash
docker pull ghcr.io/liorrr/mltk:v0.18.0
MLTK_KIND_SMOKE=1 MLTK_KIND_SMOKE_PRELOAD=ghcr.io/liorrr/mltk:v0.18.0 python charts/mltk/kind_smoke.py
```

The preloaded tag must match the chart's default image (`v` + the chart's
`appVersion`), or the pod pulls the image anyway.

See `charts/mltk/README.md` for details.
