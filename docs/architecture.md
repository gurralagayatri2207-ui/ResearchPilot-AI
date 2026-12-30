# ResearchPilot AI v2 — architecture

The public site is a static research application. The Python service uses the same licensed snapshot but executes actual LangGraph/Qdrant/FlashRank/LLM integration.

| Layer | Advanced implementation | Failure handling |
|---|---|---|
| Interface | Static UI served by FastAPI, detects /api/v2/healthz | Hosted browser demo remains separate |
| Planner | Local LLM query suggestions, bounded and lexical overlap validated | Deterministic original query or explicit failure if required |
| Retrieval | BGE small dense vectors inside Qdrant, BM25, reciprocal-rank fusion | Startup fails on inaccessible models/vector store rather than pretending it worked |
| Reranker | FlashRank TinyBERT on top 30 | Explicit test baseline configurable, not silent |
| Evidence | Source-linked literal abstract sentences | Empty/unrelated evidence abstains |
| Critic | Metadata and exact quote consistency | Fabrications/duplicate IDs rejected |
| Model review | Local model suggests source IDs only | Invalid recommendations fall back |
| HITL | LangGraph interrupt, SQLite checkpointer | Reject unknown IDs; safe repeated approval |
| Report | Extractive attributed findings from approved evidence | Revalidate all sources |
| Observability | Langfuse SDK optional span exporter plus local trace | Local trace retained on exporter failure |
| Eval | RAGAS IDBasedContextPrecision/Recall, weak topic labels | Explicit limitations, no LLM correctness claims |
| Security | Local model URLs, token, strict JSON size, request rate limits | Auth fails before running graph |
| Infra | Local Qdrant or remote configured service; optional Compose | No externally provisioned paid resources |

Production deployment boundary: single-worker SQLite is fine for this portfolio service, but multi-instance production needs a durable shared checkpoint database, distributed rate limits, per-user auth, retention and deletion policies, HTTPS, monitoring/alerting, provider health checks and load tests. The corpus is snapshot-level rather than full-text, and the citation verifier checks source consistency rather than scientific validity.
