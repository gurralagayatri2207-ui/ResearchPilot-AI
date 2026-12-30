"""RAGAS ID-based metrics; zero model calls, explicit weak-label references."""
import argparse,asyncio,json
from pathlib import Path
from ragas import SingleTurnSample
from ragas.metrics import IDBasedContextPrecision,IDBasedContextRecall
from .config import Settings
from .retrieval import Retriever

CASES=[
("How does RAG reduce hallucinations?","retrieval augmented generation"),
("Which retrieval methods support knowledge grounded language models?","retrieval augmented generation"),
("How do researchers evaluate large language models?","large language model evaluation"),
("What benchmarks measure language model reasoning?","large language model evaluation"),
("How do batteries help integrate renewable power?","renewable energy storage"),
("What technologies provide grid-scale energy storage?","renewable energy storage"),
("How can cities adapt to extreme climate risks?","climate change adaptation"),
("What adaptation strategies improve climate resilience?","climate change adaptation"),
("What are clinical applications of machine learning?","machine learning healthcare"),
("How can machine learning improve healthcare prediction?","machine learning healthcare"),
]
async def evaluate(r):
    rows=[]
    for query,topic in CASES:
        # References come from ingestion labels, not ranked results.
        refs=[p["id"] for p in r.papers if topic in p["topics"]]
        ids=r.rerank(query,r.candidates([query]),5)
        sample=SingleTurnSample(user_input=query,retrieved_context_ids=ids,reference_context_ids=refs)
        p=await IDBasedContextPrecision().single_turn_ascore(sample)
        recall=await IDBasedContextRecall().single_turn_ascore(sample)
        rows.append({"query":query,"topic":topic,"retrieved_ids":ids,"reference_count":len(refs),"precision":float(p),"recall":float(recall)})
    return {"dataset_size":len(r.papers),"corpus_sha256":r.digest,"ragas":"0.4.4","embedding":r.embedder.name,"reranker":"FlashRank TinyBERT" if r.ranker else "RRF only","cases":len(rows),"mean_context_precision_at_5":sum(x["precision"] for x in rows)/len(rows),"mean_context_recall_at_5":sum(x["recall"] for x in rows)/len(rows),"limitations":"Topic labels are weak proxies rather than independent relevance judgments; recall denominator is all topic records, so at most 5/25. No LLM judge or answer correctness score.","results":rows}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output");args=p.parse_args()
    r=Retriever(Settings())
    try:result=asyncio.run(evaluate(r))
    finally:r.close()
    text=json.dumps(result,indent=2)+"\n"
    if args.output:Path(args.output).write_text(text)
    print(text)
