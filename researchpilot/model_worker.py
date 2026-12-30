"""Private, authenticated CPU inference process. No public domain or user-facing API."""
from contextlib import asynccontextmanager
from dataclasses import replace
import hmac
import threading
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field, ConfigDict
from .llm import LocalLLM
from .config import Settings

class Completion(BaseModel):
    model_config=ConfigDict(extra="forbid")
    system:str=Field(min_length=1,max_length=2000)
    data:dict

def create_worker(settings=None,model_factory=LocalLLM):
    s=settings or Settings()
    if len(s.worker_token)<32: raise ValueError("A strong worker-only token is required")
    s=replace(s,provider="llama_cpp",llm_required=True).validate()
    lock=threading.Lock()
    @asynccontextmanager
    async def lifespan(app):
        app.state.model=model_factory(s)
        yield
    app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    @app.get("/healthz")
    def health():return {"status":"ok","model":s.model}
    @app.post("/complete")
    def complete(payload:Completion,authorization:str=Header(default="")):
        if not hmac.compare_digest(authorization.encode(),("Bearer "+s.worker_token).encode()):
            raise HTTPException(401,"Unauthorized")
        if len(str(payload.data))>14000:raise HTTPException(413,"Payload too large")
        if not lock.acquire(blocking=False):raise HTTPException(503,"Worker busy")
        try:return app.state.model.complete(payload.system,payload.data)
        except (ValueError,RuntimeError,KeyError,TypeError,IndexError):raise HTTPException(503,"Model call failed") from None
        finally:lock.release()
    return app

def app_factory():return create_worker()
