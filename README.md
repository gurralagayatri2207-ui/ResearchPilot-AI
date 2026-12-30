# ResearchPilot AI v2

Evidence-first agentic literature research with **LangGraph, a real local LLM, Qdrant, FlashRank, Langfuse and RAGAS**. Turns a research question into a bounded plan, retrieves licensed papers, checks verbatim evidence, pauses for human approval and produces a cited brief.

**[Free live demo](https://gurralagayatri2207-ui.github.io/ResearchPilot-AI/)** · [Architecture](docs/architecture.md) · [RAGAS results](docs/ragas-results.json) · [Real model smoke](docs/live-model-smoke.json) · [Langfuse SDK smoke](docs/langfuse-smoke.json)

## Two execution profiles

| Capability | Public GitHub Pages | Local Python service |
|---|---|---|
| OpenAlex corpus | 125 licensed papers | Same 125 papers |
| Agent orchestration | Browser state machine | LangGraph StateGraph |
| Retrieval | Browser lexical ranking | Qdrant BGE dense + BM25/RRF |
| Reranker | Diversity heuristic | FlashRank TinyBERT |
| LLM | None / extractive | Ollama, llama.cpp GGUF or local OpenAI-compatible endpoint |
| Approval | In browser | LangGraph interrupt, durable SQLite checkpoint |
| Observability | Stage timings | Optional Langfuse spans, no raw prompts |
| Evaluation | Local weak-label metrics | Real RAGAS context ID metrics |
| Cost | GitHub Free public static hosting | Local compute, no paid API |

The free static demo remains functional. GitHub Pages cannot execute Python or host model inference; the advanced service runs on your local laptop or authorized self-hosted infrastructure. No paid services, cloud keys, or model weights are committed.

## Run the full backend locally

Python 3.12 recommended. Install [Ollama](https://ollama.com/) and pull a local model:

```bash
git clone https://github.com/gurralagayatri2207-ui/ResearchPilot-AI.git
cd ResearchPilot-AI
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
pip install -r requirements-eval.txt
ollama pull qwen2.5:1.5b
```

Start Ollama if it is not already running. Then configure the model and run the backend (PowerShell):

```powershell
$env:RP_LLM_PROVIDER="ollama"
$env:RP_LLM_URL="http://127.0.0.1:11434"
$env:RP_LLM_MODEL="qwen2.5:1.5b"
uvicorn researchpilot.service:app --host 127.0.0.1 --port 8000
```

Bash: `RP_LLM_PROVIDER=ollama RP_LLM_MODEL=qwen2.5:1.5b uvicorn researchpilot.service:app --host 127.0.0.1 --port 8000`.

Open http://127.0.0.1:8000. The UI detects the LangGraph service. First start downloads BGE and FlashRank weights and indexes Qdrant. Set `RP_LLM_REQUIRED=true` to fail instead of using the deterministic fallback if the selected model fails. By default, the server can also run without an LLM (`RP_LLM_PROVIDER=none`).

### Reproduce the actual embedded LLM test (no Ollama needed)

Install an official CPU wheel (or build llama-cpp-python on your platform). Download the [Qwen2.5-0.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) from its official model repository to an untracked file.

```bash
pip install -r requirements-local-llm.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python -m scripts.check_local_model --gguf /path/to/model.gguf
```

Set `RP_LLM_PROVIDER=llama_cpp`, `RP_GGUF_PATH=/path/to/model.gguf`, `RP_LLM_MODEL=Qwen2.5-0.5B-Instruct-Q4_K_M` to use it in the API. Only local LLM endpoints are accepted; model output may propose search phrases and evidence IDs but cannot supply final factual claims or approve sources.

## Architecture

```mermaid
flowchart LR
 Q[Question] --> P[LangGraph planner / local LLM]
 P --> R[Hybrid retrieval: Qdrant BGE + BM25]
 D[(OpenAlex snapshot)] --> R
 R --> F[FlashRank cross-encoder]
 F --> E[Evidence extractor]
 E --> C[Citation critic]
 C -->|insufficient| A[Abstain]
 C -->|verified| S[LLM evidence ID suggestion]
 S --> H[Human approval interrupt]
 H <--> K[(SQLite checkpoint)]
 H --> W[Verified cited report]
 T[Langfuse metadata spans] -.-> P
 T -.-> R
 T -.-> W
 V[RAGAS retrieval evaluation] -.-> R
```

API: `GET /api/v2/healthz`; `POST /api/v2/research` with question and limit; `GET /api/v2/runs/{run_id}`; `POST /api/v2/runs/{run_id}/approve` with approved_ids. State lives on the server; approval resumes the persisted LangGraph thread. Repeated approval of the same IDs is idempotent.

### Qdrant and Ollama containers

A local Compose configuration is supplied. Run `docker compose up -d qdrant ollama`, then `docker compose exec ollama ollama pull qwen2.5:1.5b`, then `docker compose up -d --build api`. The service binds to localhost. The standalone default uses Qdrant in-memory (real Qdrant API) and SQLite checkpoint storage. Container execution was not verified in this environment; the Python standalone path was exercised.

### Langfuse

Use a self-hosted instance or an explicitly configured free-plan account. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL`. The SDK emits metadata-only timing spans; keys and raw research questions are not sent in span output. Without all three settings, tracing stays off. No hosted Langfuse account is provisioned. The SDK was tested against a local OTLP receiver.

## Data and measured evaluation

[OpenAlex](https://openalex.org) snapshot includes 125 real publications from five research areas. Ingestion filters primary-location `cc-by` and `has_abstract:true`, retains author/title/year/DOI/license and deduplicates work IDs. Publisher licenses should be verified independently before reuse. Refresh: `python scripts/ingest.py --limit 25` (observe API rate limits).

```bash
npm test
python -m pytest tests_py -q
python -m researchpilot.evaluate --output docs/ragas-results.json
python -m scripts.check_langfuse
```

Measured RAGAS evaluation on 10 manually written questions: **1.00 mean ID-based context precision@5; 0.20 mean context recall@5**. Each topic has 25 reference records, so max recall with 5 retrieved papers is 0.20. These weak labels are derived from ingestion topics, not independent relevance judgments or answer correctness. See the complete JSON results. CI runs no-download test paths; the manually triggered neural workflow runs actual embedding/reranking. The real local Qwen smoke includes two model calls, Qdrant and FlashRank, a LangGraph interrupt/resume and final report.

## Production-oriented safeguards and remaining work

- Checked-in direct dependency versions, versioned corpus-derived Qdrant collections; model caches are local and excluded from Git.
- Bounded input, model response validation, explicit citation checks, human approval, SQLite WAL, single worker, idempotent approval attempts, auth token for remote use, rate limit, API health and security headers.
- Optional production mode `RP_ENV=production` requires a strong token, neural embeddings and FlashRank. Use HTTPS/authenticated ingress for external access.
- Agent traces and evaluation artifacts are reproducible. No paid calls are made by the default profile.
- Not a certified multi-tenant production deployment: external service infrastructure, high availability, tenant isolation, retention policy, distributed rate limiting, scalable vector ingestion, independent relevance judgments, full-text license and factuality audit, and load/security tests remain necessary. LLM synthesis is deliberately evidence-extractive to avoid unsupported claims.

Original free browser demo: `npm run dev` (Node.js 22+). The optional Node service is retained for compatibility.

## Railway trial deployment profile

The optional `Dockerfile.railway` embeds a smaller actual SmolLM2-135M Instruct GGUF model to fit the 1 GB Railway trial cap. It downloads and validates the model at build time, uses BGE/FlashRank/Qdrant local, retains a single worker, and does not call paid LLM endpoints. The real trial-model benchmark is [here](docs/railway-model-smoke.json). The configured live frontend connects only to the exact Railway domain when explicitly enabled; it never stores the server access token.

The Railway trial allocation is limited; it is not guaranteed to fit the permanent 512 MB free plan. No paid subscription is authorized. Railway may stop service when credits or trial eligibility end. The local checkpoint file in the trial container is ephemeral across deployment replacement; durable persistence and hosted Langfuse credentials are optional follow-up work. Langfuse keys should be entered in Railway's Variables settings, never committed to Git.

**Hosted advanced API:** https://researchpilot-api-production.up.railway.app — verified live LangGraph/Qdrant/BGE/FlashRank/SmolLM2 research and approval: 5 verified sources, 2 approved, report complete in 9.48 seconds. [Live smoke evidence](docs/railway-live-smoke.json).

On the [public application](https://gurralagayatri2207-ui.github.io/ResearchPilot-AI/), select **Advanced research** to explicitly wake the trial backend, then enter the `RP_API_TOKEN` stored in Railway service Variables. The browser demo is the default and remains available even after the trial expires. The token is never checked into Git or saved by the frontend. Langfuse remains opt-in: create a no-card Hobby project at https://cloud.langfuse.com and add `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` in the Railway service Variables screen (use the URL for your project region). Enable only the free plan. Do not put keys in public files.

## Recurring free-tier profile (two services)

The optional split deployment uses `Dockerfile.free-api` for LangGraph, Qdrant, quantized BGE and FlashRank, and `Dockerfile.free-model` for SmolLM2 CPU inference. Each service is designed for a 0.5 GB RAM cap. The worker has no public domain, accepts only a separate strong `RP_MODEL_WORKER_TOKEN`, and the frontend never receives that token. Set the API's `RP_LLM_PROVIDER=private_worker`, `RP_LLM_URL=http://researchpilot-model.railway.internal:8000`, and the same worker token on both services. Mount a single 500 MB-or-smaller volume at `/data` with `RP_CHECKPOINT=/data/checkpoints.sqlite3`. The API starts as root only to fix mount ownership then drops to the dedicated non-root UID. Do not expose the worker publicly or buy extra capacity.

Railway's ongoing free plan has resource quotas, sleeping services and monthly usage limits; deployment success and a local memory benchmark are not an uptime guarantee. GitHub Pages always provides the offline browser demo. Cloud Langfuse requires a user-owned free account and keys.

The Chromium CI workflow exercises the actual UI against a test-only backend; `scripts/browser_smoke.py` can also test the live app with `RP_BROWSER_URL` and `RP_BROWSER_TOKEN` supplied securely.
