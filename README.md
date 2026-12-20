# occiptera-cv-tracking-worker

The CV Foundry tracking worker (GPU). It runs SAM 2: it tracks the objects a job was started for
through the video, and re-anchors a track when a correction moves it. It takes its work from the
Storage Queues `jobs-tracking` and `jobs-reanchor` and runs as the Azure Container Apps Job
`cvf-<env>-tracking` on the T4 profile: the job scales from zero on its queues, one execution handles
one message (`WORKER_MODE=single`), then it exits.

| Part | What it is |
|---|---|
| `tracking_worker/` | `main.py` (the entry point), `handlers/` (tracking and re-anchoring), and the one-shot scripts `multi_object_worker.py` and `reanchor_worker.py` that the handlers run as child processes |
| `tests/` | The worker's tests |
| `benchmarks/` | Load and throughput benchmarks |
| `Dockerfile` | Builds the image `cvf-worker-tracking` (about 10 GB with the SAM 2 model and CUDA; built without the layer cache) |
| `requirements_core.txt` | Pins the shared `occiptera-cv-core` package by release tag |

## Develop
```
pip install -r requirements_dev.txt        # needs read access to the core repository (a git `insteadOf` rule with a token that can read it, or `pip install -e ../occiptera-cv-core`)
python -m pytest -q
ruff check --select E9,F63,F7,F82 .
```
The tests run on a CPU; a GPU is needed only to run the worker itself.

## Build the image
```
docker build -t cvf-worker-tracking .
```

## Deploy
A push to `development` builds the image `cvf-worker-tracking` and deploys it to the dev job
(`cvf-dev-tracking`); a manual run of `.github/workflows/deploy.yml` can choose `prod`. The infrastructure
repository owns the job's settings and everything else about it.

## Release a bundle
The runtime bundle for a user's own machine (`bundle.yaml`) is built, signed and uploaded by the infrastructure
repository's `publish-bundle.yml`; this repository only starts it.
1. A bundle version is a tag `bundle-vX.Y.Z` (dotted numbers, new every time, never moved or reused) on a commit that is
   already on `development`. These tags are restricted by a tag ruleset (set by the owner).
2. The tag runs `.github/workflows/bundle.yml` (environment `bundle-dispatch`, secret `BUNDLE_DISPATCH_TOKEN`). It checks the
   tag name and that the commit is on `development`, reads the core tag from `requirements_core.txt`
   (`scripts/bundle_dispatch.py`) and starts `publish-bundle.yml` with role `tracking`, the version, the tag and the core tag.
3. The owner approves that run on the infrastructure repository's environment. When it succeeds, it opens a pull request in
   the API repository that pins the new version and its manifest hash in `foundry_api/compute/bundles.yaml`; the owner reviews
   and merges it. Until then the API keeps serving the previous version.
