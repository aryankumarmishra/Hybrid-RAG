# Deployment

The Docker image serves React and FastAPI on the same origin and keeps the public corpus read-only. It defaults to CPU, prefetches pinned model weights during the build and uses an extractive answer provider that requires no inference account.

The public Railway deployment uses the CPU profile with one replica, 1 vCPU, a 1 GB memory limit, idle sleep, and a readiness check on `/api/v1/health/ready`. The first request after the service sleeps may start it again. [Verified public demo](https://rag-api-production-b9675c64.up.railway.app)

## Verify the local CPU image

```bash
docker build -t hybrid-rag-engine:local .
docker run --rm --name rag-demo -p 127.0.0.1:8080:8080 \
  --env-file deploy/cloud.env.example -e HF_HUB_OFFLINE=1 \
  --memory 2g --cpus 2 hybrid-rag-engine:local
```

In a second terminal:

```bash
python scripts/smoke_http.py http://127.0.0.1:8080
```

If an internal proxy requires a custom CA bundle, configure certificate trust for your builder or supply the CA through a temporary BuildKit Dockerfile override. The tracked Dockerfile uses standard instructions supported by Railway's validator.

## Publish the public demo with Cloud Run

Use a project where billing and public Cloud Run access are already allowed. Cloud Run can scale to zero and offers request-based free allowances. Build, registry storage, egress and compute above allowances can incur charges. The following settings cap instances but do not cap billing. Review charges before running the commands. [Cloud Run pricing](https://cloud.google.com/run/pricing) · [Memory limits](https://docs.cloud.google.com/run/docs/configuring/services/memory-limits) · [Deployment quickstart](https://docs.cloud.google.com/run/docs/quickstarts/deploy-container)

Run from a clean checkout using the account owner’s authenticated Google Cloud CLI:

```bash
gcloud auth login
export RAG_GCP_PROJECT='replace-with-your-existing-project-id'
export RAG_GCP_REGION='us-central1'
gcloud config set project "$RAG_GCP_PROJECT"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud run deploy hybrid-rag-engine --source . --region "$RAG_GCP_REGION" \
  --allow-unauthenticated --port 8080 --cpu 2 --memory 2Gi \
  --concurrency 4 --min-instances 0 --max-instances 1 --timeout 60 \
  --env-vars-file deploy/cloud-run.yaml
RAG_PUBLIC_URL="$(gcloud run services describe hybrid-rag-engine --region "$RAG_GCP_REGION" \
  --format='value(status.url)')"
python scripts/smoke_http.py "$RAG_PUBLIC_URL"
```

An organization can restrict unauthenticated IAM grants. Confirm public access and run the smoke test from an unauthenticated client before adding the link to the README. The public benchmark reports are packaged as static artifacts. SQLite and embedded Qdrant can rebuild this immutable corpus at cold start. Keep uploads disabled on an ephemeral filesystem.

## Hugging Face Docker Spaces

Hugging Face lists CPU Basic as 2 vCPU and 16 GB with no hourly charge. Creating a Docker Space now requires an eligible paid plan according to the Spaces documentation. Use this option if an existing plan covers it. From a clean checkout, install the Hugging Face Hub CLI, sign in, and upload a tracked source snapshot to a public Docker Space. [Spaces overview and hardware](https://huggingface.co/docs/hub/spaces-overview) · [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)

```bash
uv sync --locked
uv run --no-sync hf auth login
export RAG_SPACE_ID='your-namespace/hybrid-rag-engine'
uv run --no-sync hf repo create "$RAG_SPACE_ID" --repo-type space --space_sdk docker --exist-ok
stage="$(mktemp -d)"
git archive HEAD | tar -x -C "$stage"
cat deploy/huggingface-header.yml README.md > "$stage/README.md"
uv run --no-sync hf upload "$RAG_SPACE_ID" "$stage" . --repo-type space
```

Use the Direct URL shown in Space settings and run `python scripts/smoke_http.py "$RAG_PUBLIC_URL"` after status is Running. A Space may sleep and rebuild its demo index.

## Optional Vercel frontend and persistent Qdrant

For an independent frontend, import the repository in Vercel and select `frontend` as Root Directory and Vite as the framework. Set `VITE_API_BASE` to the backend HTTPS base URL before deployment. Set `RAG_CORS_ORIGINS='["https://YOUR-APP.vercel.app"]'` on the FastAPI host. Keep API keys and administrator credentials in the backend secret store. Vercel Hobby is intended for personal, non-commercial use. [Vercel Hobby](https://vercel.com/docs/plans/hobby)

For a durable deployment, mount a persistent volume at `/app/runtime` or set `RAG_DATA_DIR` to its mount path. Provision a dedicated Qdrant Cloud collection and set `RAG_QDRANT_URL`, `RAG_COLLECTION`, and the backend secret `RAG_QDRANT_API_KEY`. Keep the metadata volume and collection paired. The free cluster has 1 GB RAM and 4 GB storage. Qdrant Cloud can suspend and later delete inactive free clusters. [Qdrant Cloud limits and inactivity](https://qdrant.tech/documentation/cloud/getting-started/)

A persistent CPU VM with Compose is another option. Keep Qdrant on the internal network and terminate TLS at the reverse proxy in front of FastAPI. Use separate volumes, keys and instances for private libraries. For a hosted provider, inject the LLM settings through backend secrets and bound both provider quotas and request traffic. Turn on Ragas only in a private instance or a separate CLI environment.

Render's free instance provides 512 MB RAM and 0.1 CPU, sleeps after 15 idle minutes and lacks a persistent disk. The measured Python process exceeded that memory budget in the benchmark environment, so use a larger instance if hosting the PyTorch variant there. [Render compute plans](https://render.com/docs/compute-plans) · [Render free tier](https://render.com/docs/free)

## GitHub and release workflow

In an authenticated shell, create a GitHub repository for this local checkout:

```bash
gh auth login
gh repo create hybrid-rag-engine --public --source . --remote origin --push
```

The test workflow runs on pushes to `main` and pull requests. A version tag such as `v1.0.0` runs the GHCR release workflow and publishes the CPU container under the repository namespace. The owner controls package visibility. Deploy only a release or tracked commit that passed the checks.
