"""Free local generative inference; outputs are proposals, never trusted facts."""
import json
import httpx
from .config import Settings

class LocalLLM:
    def __init__(self,settings:Settings):
        self.settings=settings
        self.calls=0
        self.local=None
        if settings.provider=="llama_cpp":
            from llama_cpp import Llama
            self.local=Llama(model_path=settings.gguf,n_ctx=4096,n_threads=2,verbose=False,chat_format="chatml")
    def complete(self,system,data):
        if self.settings.provider=="none":return None
        s=self.settings
        messages=[{"role":"system","content":system},{"role":"user","content":json.dumps(data,ensure_ascii=False)}]
        self.calls+=1
        # Endpoint is fixed by trusted server configuration and validated on startup.
        if s.provider=="llama_cpp":
            key="ids" if "evidence" in data else "queries"
            item={"type":"string","enum":[e["id"] for e in data["evidence"]]} if key=="ids" else {"type":"string","minLength":5,"maxLength":100}
            schema={"type":"object","properties":{key:{"type":"array","items":item,"minItems":2 if key=="ids" else 1,"maxItems":min(len(data.get("evidence",[])),3) if key=="ids" else 2}},"required":[key],"additionalProperties":False}
            response=self.local.create_chat_completion(messages=messages,temperature=0,max_tokens=220,response_format={"type":"json_object","schema":schema})
            output=response["choices"][0]["message"]["content"]
            return self.parse(output)
        with httpx.Client(timeout=httpx.Timeout(45,connect=4),follow_redirects=False,trust_env=False) as client:
            if s.provider=="private_worker":
                response=client.post(s.model_url+"/complete",json={"system":system,"data":data},headers={"Authorization":"Bearer "+s.worker_token})
                response.raise_for_status()
                return self.parse(json.dumps(response.json()))
            if s.provider=="ollama":
                response=client.post(s.model_url.rstrip("/")+"/api/chat",json={"model":s.model,"messages":messages,"format":"json","stream":False,"options":{"temperature":0,"num_predict":160}})
                response.raise_for_status()
                output=response.json()["message"]["content"]
            else:
                base=s.model_url.rstrip("/")
                if not base.endswith("/v1"):base+="/v1"
                response=client.post(base+"/chat/completions",json={"model":s.model,"messages":messages,"temperature":0,"max_tokens":160,"response_format":{"type":"json_object"}})
                response.raise_for_status()
                output=response.json()["choices"][0]["message"]["content"]
        return self.parse(output)
    @staticmethod
    def parse(output):
        if not isinstance(output,str):raise ValueError("No model content")
        if len(output)>8000:raise ValueError("Oversized model response")
        parsed=json.loads(output)
        if not isinstance(parsed,dict):raise ValueError("Model returned non-object")
        return parsed
    def propose(self,system,data):
        if self.settings.provider=="none":
            return None,"disabled"
        try:
            return self.complete(system,data),"model"
        except (httpx.HTTPError,ValueError,KeyError,TypeError,IndexError):
            if self.settings.llm_required:raise RuntimeError("Local model unavailable or invalid output") from None
            return None,"fallback"
