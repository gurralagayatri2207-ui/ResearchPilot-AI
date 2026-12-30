"""Precompute immutable corpus vectors at build-time to lower startup memory."""
import json,os
from pathlib import Path
from researchpilot.retrieval import load_corpus,DenseEmbed
from researchpilot.config import Settings
papers,digest=load_corpus()
model=DenseEmbed(Settings().cache)
vectors=dict(zip((p["id"] for p in papers), model.embed([p["title"]+"\n"+p["abstract"] for p in papers])))
Path(os.environ["RP_VECTOR_CACHE"]).write_text(json.dumps({"digest":digest,"model":model.name,"vectors":vectors}))
