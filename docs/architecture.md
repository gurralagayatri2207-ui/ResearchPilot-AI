# Architecture and operational notes

| Layer | Implementation | Failure behavior |
|---|---|---|
| Presentation | Accessible responsive browser workspace | Dataset error shown, research disabled |
| Planning | Bounded input and synonym expansion | Invalid queries rejected |
| Retrieval | BM25 with title and coverage boost | Empty matches return insufficient |
| Reranking | Relevance/diversity scoring | At most 10 sources |
| Evidence | Literal excerpts from records | No invented content |
| Critic | Source ID, title, URL, license and literal excerpt checks | Invalid and duplicate sources rejected |
| Approval | User selects at least 2 verified IDs | Report refuses unreviewed/insufficient evidence |
| Model | Optional self-hosted Ollama ID selector | Timeout, malformed output or unknown IDs -> fallback |
| Observability | Per-stage latency, evaluation JSON | No logging of user questions on the server |
| Storage | Snapshot, browser localStorage (15 reports max) | No remote retention |
| Deployment | Pages static UI; optional Node/Docker | Health endpoint for API |

## Security
Data is untrusted, rendered through textContent not innerHTML. Browser CSP blocks external scripts and connections. Sources use OpenAlex IDs rather than arbitrary supplied URLs. The API has a fixed static file allowlist, JSON request size cap and per-IP in-memory limits; place behind authenticated ingress for internet deployment. Local model URL is administrator configuration, not user input. Model-generated prose is never accepted as evidence.

## Scaling plan
For large corpora use OpenAlex snapshot ingestion with a durable queue, chunk-level indexes, dense embeddings and vector search, hybrid candidate fusion, calibrated rankers, per-tenant data isolation and verified source licenses. Introduce an external tracing sink, independent labels for retrieval metrics, and factuality evaluations. The current small demo intentionally needs no hosted services.
