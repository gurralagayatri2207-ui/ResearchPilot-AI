"""Run the full neural and local LLM path with a real GGUF file."""
import argparse, hashlib, json, sqlite3, time
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from researchpilot.config import Settings
from researchpilot.retrieval import Retriever
from researchpilot.llm import LocalLLM
from researchpilot.graph import build_graph

p=argparse.ArgumentParser()
p.add_argument("--gguf",required=True)
p.add_argument("--model-name",default="Qwen2.5-0.5B-Instruct-Q4_K_M")
p.add_argument("--output",default="docs/live-model-smoke.json")
a=p.parse_args()
s=Settings(provider="llama_cpp",gguf=a.gguf,model=a.model_name,llm_required=True)
r=Retriever(s);m=LocalLLM(s);db=sqlite3.connect(":memory:",check_same_thread=False)
try:
    g=build_graph(r,m,SqliteSaver(db));cfg={"configurable":{"thread_id":"real-model-smoke"}}
    start=time.monotonic()
    result=g.invoke({"question":"How does retrieval augmented generation improve language model reliability?","limit":5},cfg)
    assert result["status"]=="awaiting_review" and m.calls==2
    approved=result["suggested_ids"][:2]
    done=g.invoke(Command(resume={"approved_ids":approved}),cfg)
    assert done["status"]=="complete"
    with open(a.gguf,"rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    output={"model":s.model,"provider":"llama_cpp local CPU","actual_model_calls":m.calls,"model_status":result["model_status"],"queries":result["queries"],"suggested_ids":result["suggested_ids"],"candidate_count":len(result["candidates"]),"verified_sources":len(result["evidence"]),"approved_ids":approved,"final_status":done["status"],"trace":done["trace"],"wall_seconds":round(time.monotonic()-start,2),"dataset_count":len(r.papers),"qdrant_count":r.client.count(r.collection,exact=True).count,"embedding":r.embedder.name,"reranker":"FlashRank TinyBERT","model_sha256":digest}
    Path(a.output).write_text(json.dumps(output,indent=2)+"\n");print(json.dumps(output,indent=2))
finally:r.close();db.close()
