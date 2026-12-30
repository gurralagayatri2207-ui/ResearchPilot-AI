from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
def flag(name, default="false"):
    return os.getenv(name, default).lower() in {"1", "true", "yes"}

@dataclass(frozen=True)
class Settings:
    qdrant_url: str = os.getenv("RP_QDRANT_URL", "")
    qdrant_key: str = os.getenv("RP_QDRANT_API_KEY", "")
    embedding: str = os.getenv("RP_EMBEDDING", "fastembed")
    flashrank: bool = flag("RP_FLASHRANK","true")
    cache: str = os.getenv("RP_MODEL_CACHE", str(ROOT / ".runtime/models"))
    checkpoint: str = os.getenv("RP_CHECKPOINT", str(ROOT / ".runtime/checkpoints.sqlite3"))
    provider: str = os.getenv("RP_LLM_PROVIDER","none")
    model_url: str = os.getenv("RP_LLM_URL","http://127.0.0.1:11434")
    gguf: str = os.getenv("RP_GGUF_PATH","")
    model: str = os.getenv("RP_LLM_MODEL","qwen2.5:1.5b")
    worker_token: str = os.getenv("RP_MODEL_WORKER_TOKEN","")
    llm_required: bool = flag("RP_LLM_REQUIRED")
    token: str = os.getenv("RP_API_TOKEN","")
    cors_origin: str = os.getenv("RP_CORS_ORIGIN","")
    production: bool = os.getenv("RP_ENV","development") == "production"
    def validate(self):
        from urllib.parse import urlparse
        if self.cors_origin and (not self.cors_origin.startswith("https://") or self.cors_origin.endswith("/") or "*" in self.cors_origin):
            raise ValueError("RP_CORS_ORIGIN must be an exact HTTPS origin")
        if self.embedding not in ("fastembed","hash"):
            raise ValueError("RP_EMBEDDING must be fastembed or hash")
        if self.provider not in ("none","ollama","openai_compatible","llama_cpp","private_worker"):
            raise ValueError("Unsupported LLM provider")
        if self.production and (len(self.token)<32 or self.embedding=="hash" or not self.flashrank):
            raise ValueError("Production requires a strong API token and neural retrieval")
        if self.provider=="llama_cpp" and not Path(self.gguf).is_file():
            raise ValueError("RP_GGUF_PATH must name a local GGUF model")
        if self.provider in ("ollama","openai_compatible"):
            u=urlparse(self.model_url)
            if u.scheme not in {"http","https"} or not u.hostname or u.username or u.password:
                raise ValueError("Invalid LLM URL")
            # No paid API calls or third-party prompt transmission in the free profile.
            if u.hostname not in {"localhost","127.0.0.1","::1","ollama","llama"}:
                raise ValueError("LLM URL must be a local or Compose model endpoint")
        if self.provider=="private_worker":
            if self.model_url not in {"http://researchpilot-model.railway.internal:8000","http://127.0.0.1:8001"} or (self.production and self.model_url.endswith(":8001")) or len(self.worker_token)<32:
                raise ValueError("Private worker requires its fixed internal endpoint and strong token")
        if self.llm_required and self.provider=="none":
            raise ValueError("RP_LLM_REQUIRED needs a local model")
        return self
