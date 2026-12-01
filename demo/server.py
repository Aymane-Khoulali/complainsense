"""Loopback-only defence workbench. No complaint logging or result persistence."""
import argparse
import dataclasses
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
MODE_LOCKS = {"live": threading.Lock(), "ml": threading.Lock()}

def serialize(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if dataclasses.is_dataclass(value):
        return {f.name: serialize(getattr(value,f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k: serialize(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [serialize(v) for v in value]
    return value

PREVIEW_CHECKS = {
    "valid_confidence": "The classifier score is invalid.",
    "category_consistent": "The category in the explanation disagrees with the classifier.",
    "complaint_consistent": "The evidence does not belong to this complaint.",
    "source_spans_valid": "The complaint quotes did not pass validation.",
    "semantic_assessment_supported": "The automated verifier did not support the explanation.",
    "confidence_sufficient": "The classifier score is below the routing threshold.",
}


def routing_preview(result):
    """Evaluate local routing eligibility using the full agent's existing gate results."""
    agent = result.agent_result
    pipeline = result.pipeline_result
    if (
        agent is None or agent.status != "FINISHED"
        or pipeline is None or pipeline.stage != "completed"
        or pipeline.routing is None
    ):
        return {
            "decision": "HUMAN_REVIEW",
            "destination": None,
            "reasons": ["The full agent did not finish its routing checks."],
        }

    routing = pipeline.routing
    reasons = [
        prompt for gate, prompt in PREVIEW_CHECKS.items()
        if routing.policy_checks.get(gate) is not True
    ]
    return {
        "decision": "HUMAN_REVIEW" if reasons else "ROUTE",
        "destination": None if reasons else routing.recommended_category,
        "reasons": reasons,
    }


def analyze(text, mode, *, preview=False):
    from src.pipeline.agent_schemas import ComplaintInput
    item=ComplaintInput(complaint_id='DEMO-'+uuid4().hex, complaint_text=text)
    started=time.monotonic()
    if mode == 'ml':
        from src.classification.agent_adapter import classify_complaint
        from src.retrieval.agent_adapter import retrieve_similar_cases
        classification=classify_complaint(item)
        retrieval=retrieve_similar_cases(item)
        return dict(mode=mode, classification=serialize(classification), retrieval=serialize(retrieval),
                    final_decision='HUMAN_REVIEW', explanation=None,
                    note='Real ML and retrieval only. Explanation and verification have not run.',
                    seconds=round(time.monotonic()-started,2))
    from src.llm.gemini_client import GeminiClient
    from src.llm.request_budget import RequestBudget
    from src.evaluation.processor_factory import build_experiment_processors
    client=GeminiClient(use_cache=False,max_attempts=1,request_budget=RequestBudget(max_requests=8))
    try:
        result=build_experiment_processors(client)['full_agent'](item)
        record = dict(
            mode=mode,
            result=serialize(result),
            attempts=client.request_budget.attempts,
            seconds=round(time.monotonic()-started, 2),
        )
        if preview:
            record["routing_preview"] = routing_preview(result)
        return record
    finally:
        client.close()

class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # The browser can stop waiting without cancelling server-side inference.
            pass

    def log_message(self,*args):
        pass
    def send(self,status,value,kind='application/json'):
        body=value.encode() if isinstance(value,str) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path=='/':
            self.send(200,(ROOT/'demo/index.html').read_text(),'text/html')
        else:
            self.send(404,{'error':'Not found'})
    def do_POST(self):
        # Reject cross-origin browser requests, including local-file origins.
        host=self.headers.get('Host','')
        if host not in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}:
            return self.send(403,{'error':'Invalid host'})
        if self.headers.get('Origin') not in {f'http://{host}'}:
            return self.send(403,{'error':'Open this workbench in its local browser address.'})
        if self.path!='/api/analyze':
            return self.send(404,{'error':'Not found'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=24000:
                raise ValueError()
            payload=json.loads(self.rfile.read(size))
            text=payload['text']; mode=payload['mode']
            preview = payload.get("routing_preview", False)
            if not isinstance(preview, bool) or (preview and mode != "live"):
                raise ValueError()
            if not isinstance(text,str) or not 20<=len(text.strip())<=6000 or mode not in {'ml','live'}:
                raise ValueError()
        except (ValueError,TypeError,KeyError):
            return self.send(400,{'error':'Enter 20–6000 characters and select a valid mode. Routing preview requires Full agent.'})
        lock = MODE_LOCKS[mode]
        if not lock.acquire(blocking=False):
            return self.send(409,{'error':'An analysis in this mode is already running.'})
        try:
            result = analyze(text.strip(), mode, preview=preview)
        except Exception as exc:
            self.send(503,{'error':f'Analysis unavailable ({type(exc).__name__}). Check model artifacts, network access, and the local key. No result was produced.'})
        else:
            self.send(200, result)
        finally:
            lock.release()

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    print(f'ComplainSense workbench: http://127.0.0.1:{args.port}')
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
