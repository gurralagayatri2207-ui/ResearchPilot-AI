"""FastAPI adapter: server-owned checkpoints, bounded requests and authenticated access."""
from contextlib import asynccontextmanager
import hmac
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from .config import Settings, ROOT
from .retrieval import Retriever,tokens
from .llm import LocalLLM
from .graph import build_graph
from .telemetry import enabled,span

logger=logging.getLogger("researchpilot")
class Start(BaseModel):
    model_config=ConfigDict(extra="forbid")
    question:str=Field(min_length=5,max_length=500)
    limit:int=Field(default=6,ge=2,le=10)
class Approval(BaseModel):
    model_config=ConfigDict(extra="forbid")
    approved_ids:list[str]=Field(min_length=2,max_length=10)

def create_app(settings=None,retriever_factory=Retriever,llm_factory=LocalLLM):
    settings=(settings or Settings()).validate()
    lock=threading.Lock()
    rate_lock=threading.Lock(); rate={}
    @asynccontextmanager
    async def lifespan(app):
        if settings.checkpoint!=":memory:":Path(settings.checkpoint).parent.mkdir(parents=True,exist_ok=True)
        db=sqlite3.connect(settings.checkpoint,check_same_thread=False,timeout=10)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            app.state.retriever=retriever_factory(settings)
            app.state.llm=llm_factory(settings)
            app.state.graph=build_graph(app.state.retriever,app.state.llm,SqliteSaver(db))
            yield
        finally:
            if hasattr(app.state,"retriever"):app.state.retriever.close()
            if enabled():
                try:
                    from langfuse import get_client
                    get_client().flush()
                except Exception:logger.warning("Langfuse shutdown flush failed")
            db.close()
    app=FastAPI(title="ResearchPilot AI",version="2.0.0",lifespan=lifespan,docs_url=None if settings.production else "/docs",redoc_url=None)
    @app.middleware("http")
    async def guards(request:Request,call_next):
        path=request.url.path
        if path.startswith("/api/v2/") and path!="/api/v2/healthz":
            if settings.token and not hmac.compare_digest(request.headers.get("authorization","").encode(),("Bearer "+settings.token).encode()):
                return JSONResponse({"detail":"Unauthorized"},status_code=401)
            if request.method=="POST":
                if not request.headers.get("content-type","").lower().startswith("application/json"):
                    return JSONResponse({"detail":"JSON required"},status_code=415)
                size=request.headers.get("content-length")
                if size is None:return JSONResponse({"detail":"Content-Length required"},status_code=411)
                try:
                    if not 0<=int(size)<=8192:return JSONResponse({"detail":"Request too large"},status_code=413)
                except ValueError:return JSONResponse({"detail":"Invalid length"},status_code=400)
            ip=request.client.host if request.client else "unknown"
            now=time.monotonic()
            with rate_lock:
                for k in list(rate):
                    if not rate[k] or rate[k][-1]<now-60:del rate[k]
                if ip not in rate and len(rate)>=10000:return JSONResponse({"detail":"Busy"},status_code=503)
                queue=rate.setdefault(ip,deque())
                while queue and queue[0]<now-60:queue.popleft()
                if len(queue)>=20:return JSONResponse({"detail":"Rate limit exceeded"},status_code=429,headers={"Retry-After":"60"})
                queue.append(now)
        response=await call_next(request)
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["X-Frame-Options"]="DENY"
        response.headers["Referrer-Policy"]="no-referrer"
        if path.startswith("/api/"):response.headers["Cache-Control"]="no-store"
        return response
    @app.get("/api/v2/healthz")
    def health():
        r=app.state.retriever
        return {"status":"ok","papers":len(r.papers),"collection":r.collection,"embedding":settings.embedding,"flashrank":settings.flashrank,"llm_configured":settings.provider!="none","langfuse_configured":enabled(),"orchestration":"LangGraph","authentication_required":bool(settings.token),"persistent_checkpoint":bool(settings.checkpoint!=":memory:" and os.getenv("RAILWAY_VOLUME_MOUNT_PATH") and Path(settings.checkpoint).resolve().is_relative_to(Path(os.environ["RAILWAY_VOLUME_MOUNT_PATH"]).resolve()))}
    def config(run_id):
        return {"configurable":{"thread_id":str(run_id)},"recursion_limit":20}
    def output(run_id,state):
        return {"run_id":str(run_id),**{k:v for k,v in state.items() if k in {"question","limit","queries","status","evidence","suggested_ids","coverage","trace","report","model_status"}},"candidates":len(state.get("candidates",[]))}
    def snapshot(run_id):
        snap=app.state.graph.get_state(config(run_id))
        if not snap.values:raise HTTPException(404,"Run not found")
        return snap
    def execute(run_id,value):
        if not lock.acquire(blocking=False):raise HTTPException(503,"Research worker busy; retry shortly")
        try:
            with span("run"):
                return app.state.graph.invoke(value,config=config(run_id))
        except (ValueError,RuntimeError):
            logger.warning("Research execution failed")
            raise HTTPException(503,"Research service could not complete this run") from None
        finally:lock.release()
    @app.post("/api/v2/research")
    def start(payload:Start):
        if not tokens(payload.question):raise HTTPException(422,"Enter a specific research question")
        run_id=uuid.uuid4()
        state=execute(run_id,{"question":payload.question.strip(),"limit":payload.limit,"trace":[]})
        return output(run_id,state)
    @app.get("/api/v2/runs/{run_id}")
    def get_run(run_id:uuid.UUID):
        return output(run_id,snapshot(run_id).values)
    @app.post("/api/v2/runs/{run_id}/approve")
    def approve(run_id:uuid.UUID,payload:Approval):
        # Check status and transition under the same single-worker lock.
        if not lock.acquire(blocking=False):raise HTTPException(503,"Research worker busy")
        try:
            state=snapshot(run_id).values
            if state.get("status")=="complete":
                if set(payload.approved_ids)==set(state.get("approved_ids",[])):return output(run_id,state)
                raise HTTPException(409,"Run already approved")
            if state.get("status")!="awaiting_review":raise HTTPException(409,"Run is not awaiting review")
            valid={e["id"] for e in state["evidence"]}
            if len(set(payload.approved_ids))<2 or not set(payload.approved_ids)<=valid:raise HTTPException(422,"Approve at least two valid source IDs")
            with span("approval"):
                state=app.state.graph.invoke(Command(resume={"approved_ids":payload.approved_ids}),config=config(run_id))
            return output(run_id,state)
        finally:lock.release()
    if settings.cors_origin:
        app.add_middleware(CORSMiddleware,allow_origins=[settings.cors_origin],allow_methods=["GET","POST"],allow_headers=["Authorization","Content-Type"],allow_credentials=False,max_age=600)
    app.mount("/",StaticFiles(directory=ROOT/"site",html=True),name="site")
    return app

app=create_app()
