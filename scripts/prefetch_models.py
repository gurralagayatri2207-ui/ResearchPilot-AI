"""Build-time, unauthenticated downloads; no API keys or paid model endpoints."""
import argparse
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen
parser=argparse.ArgumentParser()
parser.add_argument("--only", choices=["retrieval","llm","all"], default="all")
args=parser.parse_args()
cache=Path(os.getenv("RP_MODEL_CACHE","/opt/models"))
cache.mkdir(parents=True,exist_ok=True)
# Real BGE quantized ONNX embedding and neural reranking weights.
if args.only!="llm":
    from fastembed import TextEmbedding
    from flashrank import Ranker
    embedding=TextEmbedding(model_name="BAAI/bge-small-en-v1.5",cache_dir=str(cache),threads=1)
    next(iter(embedding.embed(["researchpilot warmup"],batch_size=1)))
    del embedding
    Ranker(model_name="ms-marco-TinyBERT-L-2-v2",cache_dir=str(cache),max_length=256)
if args.only=="retrieval":
    raise SystemExit(0)
target=cache/"smollm2.gguf"
expected="2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"
url="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
if not target.exists():
    temp=target.with_suffix(".part")
    with urlopen(url,timeout=90) as source,temp.open("wb") as sink:
        while chunk:=source.read(1024*1024):sink.write(chunk)
    temp.replace(target)
with target.open("rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
        raise RuntimeError("Local LLM artifact SHA256 mismatch; do not deploy")
print("Verified free local model artifacts")
