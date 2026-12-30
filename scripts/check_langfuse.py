"""Exercise real SDK span export against a local OTLP receiver, not a cloud service."""
import gzip
import json
import os
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

events=[]
class Receiver(BaseHTTPRequestHandler):
    def do_POST(self):
        payload=self.rfile.read(int(self.headers.get("Content-Length",0)))
        if self.headers.get("Content-Encoding")=="gzip":payload=gzip.decompress(payload)
        if "/traces" in self.path:
            request=ExportTraceServiceRequest.FromString(payload)
            for resource in request.resource_spans:
                for scope in resource.scope_spans:
                    for span in scope.spans:
                        events.append({"name":span.name,"attribute_keys":[a.key for a in span.attributes]})
        self.send_response(200);self.send_header("Content-Type","application/x-protobuf");self.end_headers()
    def log_message(self,*args):pass
server=ThreadingHTTPServer(("127.0.0.1",0),Receiver)
threading.Thread(target=server.serve_forever,daemon=True).start()
os.environ["OTEL_TRACES_SAMPLER"]="always_on"
os.environ.update(LANGFUSE_PUBLIC_KEY="pk-lf-local-smoke",LANGFUSE_SECRET_KEY="sk-lf-local-smoke",LANGFUSE_BASE_URL=f"http://127.0.0.1:{server.server_port}",LANGFUSE_TRACING_ENABLED="true")
from researchpilot.telemetry import span
from langfuse import get_client
with span("smoke"):
    with span("retrieve"):
        pass
get_client().flush()
server.shutdown()
assert any(s["name"]=="researchpilot.smoke" for s in events),events
assert any(s["name"]=="researchpilot.retrieve" for s in events),events
out={"sdk":"Langfuse 5.4.0","destination":"local OTLP test receiver (no hosted account)","exported_spans":events,"status":"passed","raw_user_question_sent":False}
Path("docs/langfuse-smoke.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
