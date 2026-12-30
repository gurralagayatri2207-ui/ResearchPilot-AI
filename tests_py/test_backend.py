import sqlite3
from dataclasses import replace
from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
import pytest
from researchpilot.config import Settings
from researchpilot.retrieval import Retriever
from researchpilot.graph import build_graph,validate_evidence
from researchpilot.llm import LocalLLM
from researchpilot.service import create_app

Q="How does retrieval augmented generation improve language model factuality?"
@pytest.fixture(scope="module")
def settings():
    return Settings(embedding="hash",flashrank=False,provider="none",checkpoint=":memory:",token="secret")
@pytest.fixture(scope="module")
def r(settings):
    r=Retriever(settings);yield r;r.close()

def test_index_is_real_qdrant(r):
    assert r.client.count(r.collection,exact=True).count==125
    ids=r.candidates([Q])
    assert len(ids)>0 and all(i in r.by_id for i in ids)
def test_graph_pauses_and_resumes(r,settings):
    conn=sqlite3.connect(":memory:",check_same_thread=False)
    g=build_graph(r,LocalLLM(settings),SqliteSaver(conn))
    cfg={"configurable":{"thread_id":"test"}}
    state=g.invoke({"question":Q,"limit":6},cfg)
    assert state["status"]=="awaiting_review" and "__interrupt__" in state
    assert g.get_state(cfg).next==("human_approval",)
    ids=[e["id"] for e in state["evidence"][:2]]
    done=g.invoke(Command(resume={"approved_ids":ids}),cfg)
    assert done["status"]=="complete"
    assert len(done["report"]["sources"])==2
    assert all(f["text"]==s["quote"] for f,s in zip(done["report"]["findings"],done["report"]["sources"]))
    conn.close()
def test_critic_rejects_fabrication(r):
    paper=r.papers[0]
    e={"paperId":paper["id"],"title":paper["title"],"quote":"hallucination","url":paper["url"],"year":paper["year"],"authors":paper["authors"],"license":paper["license"]}
    assert validate_evidence([e],r.by_id)==[]
def test_http_approval_persists_and_is_idempotent(settings,tmp_path):
    settings=replace(settings,checkpoint=str(tmp_path/"cp.sqlite3"))
    headers={"Authorization":"Bearer secret"}
    with TestClient(create_app(settings)) as c:
        assert c.get("/api/v2/healthz").json()["papers"]==125
        assert c.post("/api/v2/research",json={"question":Q}).status_code==401
        response=c.post("/api/v2/research",json={"question":Q},headers=headers)
        assert response.status_code==200,response.text
        state=response.json();run=state["run_id"];ids=[e["id"] for e in state["evidence"][:2]]
        assert c.post(f"/api/v2/runs/{run}/approve",json={"approved_ids":["S1","fake"]},headers=headers).status_code==422
    # Restart the entire API, proving SQLite checkpoint resume survives process state.
    with TestClient(create_app(settings)) as c:
        assert c.get(f"/api/v2/runs/{run}",headers=headers).json()["status"]=="awaiting_review"
        done=c.post(f"/api/v2/runs/{run}/approve",json={"approved_ids":ids},headers=headers)
        assert done.status_code==200,done.text
        assert done.json()["status"]=="complete"
        assert c.post(f"/api/v2/runs/{run}/approve",json={"approved_ids":ids},headers=headers).json()["status"]=="complete"
def test_unknown_query_abstains(settings):
    with TestClient(create_app(settings)) as c:
        state=c.post("/api/v2/research",json={"question":"xyzzy flurple wibble"},headers={"Authorization":"Bearer secret"}).json()
        assert state["status"]=="insufficient"
def test_no_cloud_model_hosts(settings):
    with pytest.raises(ValueError):replace(settings,provider="openai_compatible",model_url="https://api.example.com").validate()
def test_model_proposal_invalid_falls_back(settings):
    class Fake(LocalLLM):
        def complete(self,*_):raise ValueError("invalid JSON")
    model=Fake(replace(settings,provider="ollama"))
    assert model.propose("system",{})==(None,"fallback")
def test_body_guard(settings):
    with TestClient(create_app(settings)) as c:
        assert c.post("/api/v2/research",content="a"*9000,headers={"Authorization":"Bearer secret","Content-Type":"application/json"}).status_code==413
def test_production_requires_neural_and_token(settings):
    with pytest.raises(ValueError):replace(settings,production=True).validate()
def test_cross_origin_only_allows_configured_pages(settings):
    origin="https://gurralagayatri2207-ui.github.io"
    with TestClient(create_app(replace(settings,cors_origin=origin))) as c:
        r=c.options("/api/v2/research",headers={"Origin":origin,"Access-Control-Request-Method":"POST","Access-Control-Request-Headers":"authorization,content-type"})
        assert r.status_code==200 and r.headers["access-control-allow-origin"]==origin
        assert c.options("/api/v2/research",headers={"Origin":"https://other.example","Access-Control-Request-Method":"POST"}).status_code==400

def test_private_worker_endpoint_guard(settings):
    token="x"*40
    s=replace(settings,provider="private_worker",worker_token=token,model_url="http://researchpilot-model.railway.internal:8000")
    assert s.validate().provider=="private_worker"
    with pytest.raises(ValueError):replace(s,model_url="http://evil.example:8000").validate()
    with pytest.raises(ValueError):replace(s,worker_token="").validate()

def test_private_model_worker_authentication(tmp_path):
    from researchpilot.model_worker import create_worker
    file=tmp_path/"model.gguf";file.touch()
    class Fake:
        def __init__(self,s):pass
        def complete(self,system,data):return {"queries":["research"]}
    token="x"*40
    s=Settings(gguf=str(file),worker_token=token)
    with TestClient(create_worker(s,Fake)) as c:
        assert c.get("/healthz").status_code==200
        body={"system":"test","data":{"question":"test"}}
        assert c.post("/complete",json=body).status_code==401
        assert c.post("/complete",json=body,headers={"Authorization":"Bearer "+token}).json()=={"queries":["research"]}
