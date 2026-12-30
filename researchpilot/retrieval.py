"""Versioned Qdrant collection, true local dense embeddings, BM25 and FlashRank."""
import hashlib
import json
import math
import os
import re
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from qdrant_client import QdrantClient, models
from .config import ROOT, Settings

STOP=set("a an the and or is are was were be been in on of for to with by as at from this that it which how what when why do does can could would should about into using use study research evidence paper papers".split())
def tokens(s):
    return [t for t in re.findall(r"[a-z0-9]+",s.lower()) if len(t)>1 and t not in STOP]

def load_corpus():
    raw=(ROOT/"site/data/papers.json").read_bytes()
    papers=json.loads(raw)["papers"]
    return papers,hashlib.sha256(raw).hexdigest()

class HashEmbed:
    """Explicit test-only deterministic lexical feature baseline, not a neural model."""
    name="hash-384"
    dim=384
    def embed(self, texts):
        for s in texts:
            v=[0.0]*self.dim
            for t in tokens(s):
                v[int(hashlib.sha256(t.encode()).hexdigest(),16)%self.dim]+=1
            norm=math.sqrt(sum(x*x for x in v)) or 1
            yield [x/norm for x in v]

class DenseEmbed:
    name="BAAI/bge-small-en-v1.5"
    dim=384
    def __init__(self, cache):
        from fastembed import TextEmbedding
        self.model=TextEmbedding(model_name=self.name,cache_dir=cache,threads=1,enable_cpu_mem_arena=False,local_files_only=os.getenv("HF_HUB_OFFLINE")=="1")
    def embed(self,texts):
        for v in self.model.embed(texts,batch_size=4):
            yield v.tolist()

class Retriever:
    def __init__(self, settings: Settings):
        self.settings=settings
        self.papers,self.digest=load_corpus()
        self.by_id={p["id"]:p for p in self.papers}
        self.embedder=DenseEmbed(settings.cache) if settings.embedding=="fastembed" else HashEmbed()
        self.client=QdrantClient(url=settings.qdrant_url,api_key=settings.qdrant_key or None,timeout=10) if settings.qdrant_url else QdrantClient(":memory:")
        suffix=hashlib.sha256(self.embedder.name.encode()).hexdigest()[:8]
        self.collection=f"researchpilot_{self.digest[:12]}_{suffix}"
        self.terms={p["id"]:tokens(p["title"]+" "+p["title"]+" "+p["abstract"]) for p in self.papers}
        self.df=Counter(t for words in self.terms.values() for t in set(words))
        self.avg=sum(map(len,self.terms.values()))/len(self.terms)
        self.ranker=None
        if settings.flashrank:
            from flashrank import Ranker
            self.ranker=Ranker(model_name="ms-marco-TinyBERT-L-2-v2",cache_dir=settings.cache,max_length=256)
        self.index()
    def index(self):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection,vectors_config=models.VectorParams(size=self.embedder.dim,distance=models.Distance.COSINE))
        if self.client.count(self.collection,exact=True).count != len(self.papers):
            cached=None
            if os.getenv("RP_VECTOR_CACHE") and self.settings.embedding=="fastembed":
                data=json.loads(Path(os.environ["RP_VECTOR_CACHE"]).read_text())
                if data["digest"]!=self.digest or data["model"]!=self.embedder.name or set(data["vectors"])!=set(self.by_id) or any(len(v)!=self.embedder.dim or not all(math.isfinite(x) for x in v) for v in data["vectors"].values()):
                    raise ValueError("Precomputed vector manifest does not match corpus")
                cached=data["vectors"]
            for start in range(0,len(self.papers),32):
                batch=self.papers[start:start+32]
                vectors=[cached[p["id"]] for p in batch] if cached else self.embedder.embed([p["title"]+"\n"+p["abstract"] for p in batch])
                self.client.upsert(self.collection,points=[models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL,p["url"])),vector=v,payload={"paper_id":p["id"],"corpus":self.digest}) for p,v in zip(batch,vectors)],wait=True)
    def lexical(self,query):
        q=set(tokens(query)); scores={}
        for pid,words in self.terms.items():
            c=Counter(words)
            score=sum(math.log(1+(len(self.papers)-self.df[t]+.5)/(self.df[t]+.5))*c[t]*2.2/(c[t]+1.2*(.25+.75*len(words)/self.avg)) for t in q if c[t])
            if score>0:scores[pid]=score
        return sorted(scores,key=lambda p:(-scores[p],p))[:24]
    def candidates(self,queries):
        fused=defaultdict(float)
        for q in queries:
            if not tokens(q):continue
            lexical=self.lexical(q)
            dense=[] if not lexical and self.settings.embedding=="hash" else [p.payload["paper_id"] for p in self.client.query_points(self.collection,query=next(self.embedder.embed([q])),limit=24,with_payload=True).points if p.payload and p.payload.get("paper_id") in self.by_id and p.payload.get("corpus")==self.digest]
            for ranking in (lexical,dense):
                for rank,pid in enumerate(dict.fromkeys(ranking),1):
                    fused[pid]+=1/(60+rank)
        return sorted(fused,key=lambda p:(-fused[p],p))[:30]
    def rerank(self,question,ids,limit):
        if not ids:return []
        if self.ranker is None:
            return ids[:limit]
        from flashrank import RerankRequest
        ranked=[]
        for start in range(0,len(ids),5):
            ranked.extend(self.ranker.rerank(RerankRequest(query=question,passages=[{"id":pid,"text":self.by_id[pid]["title"]+"\n"+self.by_id[pid]["abstract"]} for pid in ids[start:start+5]])))
        ranked.sort(key=lambda row: float(row["score"]),reverse=True)
        return [r["id"] for r in ranked[:limit]]
    def close(self):
        self.client.close()
