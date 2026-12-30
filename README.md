# ResearchPilot AI

Evidence-first agentic literature research assistant. A question becomes a bounded research plan, ranked literature, verbatim evidence and a citation-checked brief — after human approval.

**[Live portfolio demo](https://gurralagayatri2207-ui.github.io/ResearchPilot-AI/)** · [Evaluation results](docs/evaluation.json) · [Architecture](docs/architecture.md)

## What works

- 125 real OpenAlex publications across five topics: RAG, LLM evaluation, renewable energy storage, climate adaptation and ML in healthcare.
- Query expansion, BM25 lexical retrieval, title/coverage scoring and diversity-aware reranking.
- Extractive evidence agent and citation critic: every displayed excerpt is checked against its source record, with explicit abstention when evidence is insufficient.
- Human review of sources, cited Markdown export and browser-local saved research.
- Structured, bounded agent execution trace with observed stage latencies.
- Zero-key static demo on GitHub Pages; optional Node HTTP API and optional locally hosted Ollama source-selection model.
- Automated tests, retrieval evaluation, CI, non-root Docker image, health endpoint, bounded request sizes and rate limiting.

## Architecture

```mermaid
flowchart LR
  Q[Question] --> P[Planner]
  P --> R[Researcher: BM25]
  D[(OpenAlex snapshot)] --> R
  R --> S[Diversity reranker]
  S --> E[Evidence extractor]
  E --> C[Citation critic]
  C -->|insufficient| A[Abstain / refine]
  C -->|verified| H[Human review]
  H --> W[Cited report]
  W --> M[Markdown / local history]
  C -. optional .-> L[Local Ollama source suggestions]
  L -. advisory only .-> H
```

The browser and API share the same JavaScript research engine. The explicit state machine is deterministic and auditable; it is not a LangGraph, Qdrant, FlashRank, Langfuse or RAGAS implementation. The model is optional and cannot add factual claims or approve a report. This is a portfolio-grade production-oriented architecture, not a certified production service.

## Quick start

Node.js 22+ and Python 3.10+ (Python only for ingestion). No npm dependencies needed.

```bash
npm test
npm run evaluate
npm run dev
# open http://localhost:8000
```

Docker: `docker build -t researchpilot . && docker run --rm -p 8000:8000 researchpilot`.

API: `GET /healthz`, `POST /api/research` (question, limit), and `POST /api/report` (question, limit, approvedIds). Report endpoint recalculates evidence to avoid trusting client-provided quotes.

Optional local Ollama: run an Ollama server with an installed model, set `OLLAMA_URL=http://localhost:11434` and optionally `OLLAMA_MODEL=qwen2.5:3b`, then run the API. The API returns advisory source IDs; the static UI uses the deterministic workflow. Model failures fall back to grounded extraction.

## Dataset and evaluation

Source: [OpenAlex](https://openalex.org), snapshot in `site/data/papers.json`. Ingestion filters on OpenAlex primary-location `cc-by` and `has_abstract:true`, records author/title/year/source/DOI/license and deduplicates work IDs. The abstract text is reproduced with attribution under the recorded license; see [license vocabulary](https://help.openalex.org/data/licenses/). Individual source license metadata may be imperfect; verify with the publisher before reusing outside this demo.

Refresh: `python scripts/ingest.py --limit 25`. This calls the public API; follow its rate limits and current quota terms. No external requests are made by the demo.

Evaluation: five query/topic pairs, weak labels based on ingestion topics. Measured mean topic precision@5 **1.00** and citation substring integrity **1.00**, across 25 excerpts. These are small in-domain retrieval measures, not independently annotated relevance or scientific accuracy. See `docs/evaluation.json`. Unit tests cover input bounds, deduplication, abstention, human approval, citation integrity and invalid model outputs.

## Hosting and limitations

Static GitHub Pages is the zero-cost demo option. A separately hosted optional API needs compute; no paid infrastructure is configured. Sources are a fixed snapshot, not full-text or live literature research. No user accounts, remote persistent data, paid model, production monitoring service, or independent clinical/scientific validation. Browser records can be removed by clearing site data. For real deployment add authenticated multi-tenant storage, server-side approval audit, distributed rate limits, independent relevance judgments, full-text rights verification, monitoring and penetration testing.
