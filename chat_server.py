"""Web chat for the RAG system: a browser interface with conversation memory, the gate decision and the provisions used.

  python chat_server.py --gate gemma --gate_adapter outputs/gate-lora
  then open http://localhost:8000   (on a remote machine: ssh -L 8000:localhost:8000 <host>)

It uses exactly the pipeline of `rag.py ask` (query expansion, retrieval, answerability gate, answer, citation checks)
and adds conversation memory: a follow-up such as "and what about deployers?" is first rewritten into a standalone
question with the answering model, and the rewritten question is shown. Models are loaded once at start-up.

Notes: no new dependencies (Python standard library only). The server listens on 127.0.0.1 only. There is no
login: if you bind another address with --host, restrict access in the network and list the host names that
browsers use with --allow_host. One question is processed at a time; others wait in line.
"""
import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import gate as G
import rag

PAGE = Path(__file__).resolve().parent / "web" / "chat.html"
MAX_BODY, MAX_QUESTION, MAX_HISTORY, MAX_TURN, MAX_JOBS = 64 * 1024, 2000, 8, 4000, 200
REFUSAL = ("The retrieved provisions do not contain the answer to this question, so no answer is given. "
           "The closest provisions are listed below.")


class ChatService:
    """The pipeline behind the chat, independent of HTTP (so it can be tested without a server)."""

    def __init__(self, index, llm, gate, expand=True, expansions=3, top_k=5, candidates=20, cfg=None, description=""):
        self.index, self.llm, self.gate = index, llm, gate
        self.opts = {"expand": expand, "n_expansions": expansions, "top_k": top_k, "candidates": candidates, "cfg": cfg}
        self.description = description
        self.lock = threading.Lock()  # the models process one question at a time
        self.jobs = {}

    def standalone(self, question, history):
        """Rewrite a follow-up question so that it can be understood without the conversation."""
        turns = [(h["role"], h["content"]) for h in history[-6:]]
        if not turns:
            return question
        convo = "\n".join(f"{'User' if r == 'user' else 'Assistant'}: {c[:600]}" for r, c in turns)
        prompt = ("Below is a conversation about the EU Artificial Intelligence Act (Regulation (EU) 2024/1689), followed by "
                  "a new question. Rewrite the new question as a complete, standalone question that can be understood "
                  "without the conversation: keep its meaning, add the missing subject from the conversation and do not "
                  "answer it. If it is already standalone, repeat it unchanged. Reply with the question only.\n\n"
                  f"CONVERSATION:\n{convo}\n\nNEW QUESTION: {question}\n\nSTANDALONE QUESTION:")
        lines = [l.strip() for l in self.llm.generate(prompt).splitlines() if l.strip()]
        rewritten = lines[0] if lines else ""
        return rewritten if 8 <= len(rewritten) <= 600 else question

    def provisions(self, ret):
        out = []
        for ci in ret["selected"]:
            c = self.index.chunks[ci]
            part = f" (part {c['part']} of {c['parts']})" if c["parts"] > 1 else ""
            out.append({"label": c["label"] + part, "context": c.get("context", ""), "score": float(ret["scores"].get(ci, 0.0)),
                        "signals": sorted(ret["evidence"].get(ci, [])), "text": c["text"]})
        return out

    def _run(self, job, question, history):
        with self.lock:
            job.update(state="running", stage="Starting")
            t0 = time.time()
            try:
                searched = self.standalone(question, history) if history else question
                if searched != question:
                    job["stage"] = "Rewriting the follow-up question"
                result = rag.ask_once(self.index, self.llm, self.gate, searched, progress=lambda s: job.update(stage=s), **self.opts)
                job.update(state="done", result={
                    "status": result["status"], "answer": result["answer"], "refusal": REFUSAL, "original": question,
                    "searched_for": searched, "expansions": [t for t, k in result["expansions"]], "gate": result["gate"],
                    "warnings": result["warnings"], "provisions": self.provisions(result["ret"]), "seconds": time.time() - t0})
            except Exception as e:  # report the problem in the chat instead of leaving the page waiting
                job.update(state="error", error=f"{type(e).__name__}: {str(e)[:300]}")

    def start(self, question, history):
        job = {"state": "queued", "stage": "", "result": None, "error": None, "created": time.time()}
        job_id = uuid.uuid4().hex
        self.jobs[job_id] = job
        for old in sorted(self.jobs, key=lambda k: self.jobs[k]["created"])[:-MAX_JOBS]:
            self.jobs.pop(old, None)
        threading.Thread(target=self._run, args=(job, question, history), daemon=True).start()
        return job_id


def clean_request(data):
    """Validate the JSON body of /api/chat; returns (question, history) or raises ValueError."""
    if not isinstance(data, dict) or not isinstance(data.get("question"), str):
        raise ValueError("The request needs a 'question' text.")
    question = data["question"].strip()
    if not question or len(question) > MAX_QUESTION:
        raise ValueError(f"The question must have 1 to {MAX_QUESTION} characters.")
    history = []
    for h in (data.get("history") or [])[-MAX_HISTORY:]:
        if isinstance(h, dict) and h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str):
            history.append({"role": h["role"], "content": h["content"][:MAX_TURN]})
    return question, history


def host_name(header):
    """Host name of a Host header value ('localhost:8000' -> 'localhost', '[::1]:8000' -> '::1')."""
    header = (header or "").strip().lower()
    if header.startswith("["):
        return header[1:header.find("]")] if "]" in header else header
    return header.split(":")[0]


def make_handler(service, allowed_hosts):
    class Handler(BaseHTTPRequestHandler):
        server_version = "AiActChat"

        def log_message(self, fmt, *args):  # quiet: no per-request lines
            pass

        def _send(self, code, body, content_type="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(data)

        def _host_ok(self):
            if host_name(self.headers.get("Host")) in allowed_hosts:
                return True
            self._send(403, {"error": "This host name is not allowed (see --allow_host)."})
            return False

        def do_GET(self):
            if not self._host_ok():
                return
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/info":
                self._send(200, {"description": service.description})
            elif path.startswith("/api/job/"):
                job = service.jobs.get(path[len("/api/job/"):])
                if job is None:
                    self._send(404, {"error": "unknown job"})
                else:
                    self._send(200, {k: job[k] for k in ("state", "stage", "result", "error")})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return
            if self.path.split("?")[0] != "/api/chat":
                return self._send(404, {"error": "not found"})
            if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                return self._send(415, {"error": "Content-Type must be application/json"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                return self._send(413, {"error": "The request body is empty or too large."})
            try:
                question, history = clean_request(json.loads(self.rfile.read(length).decode("utf-8")))
            except (ValueError, UnicodeDecodeError) as e:
                return self._send(400, {"error": str(e)})
            self._send(200, {"job": service.start(question, history)})

    return Handler


def serve(service, host, port, allow_hosts=()):
    allowed = {"localhost", "127.0.0.1", "::1", host.lower(), *[h.lower() for h in allow_hosts]}
    server = ThreadingHTTPServer((host, port), make_handler(service, allowed))
    server.daemon_threads = True
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__, parents=[rag.common_parser()],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="Answering model (default: the project default, Gemma 2 27B, untuned)")
    p.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: this machine only)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--allow_host", action="append", default=[], help="Extra host name that browsers use to reach the server")
    p.add_argument("--no_expand", action="store_true", help="Skip LLM query expansion (faster, a little less accurate)")
    p.add_argument("--expansions", type=int, default=3)
    G.add_gate_args(p)
    args = p.parse_args()
    if args.model is None:
        import common

        args.model = common.DEFAULT_MODEL

    print("Loading the index and the retrieval models ...", flush=True)
    index = rag.make_index(args)
    print("Loading the answering model (this takes a few minutes) ...", flush=True)
    llm = rag.make_llm(args)
    print("Loading the answerability gate ..." if args.gate != "none" else
          "No answerability gate (add --gate gemma --gate_adapter outputs/gate-lora to refuse unanswerable questions).", flush=True)
    gate = G.make_gate(args)
    description = (f"answering model: {args.model} (untuned) | gate: " +
                   (f"{gate.name}" if gate else "none") + f" | query expansion: {'off' if args.no_expand else 'on'}")
    service = ChatService(index, llm, gate, expand=not args.no_expand, expansions=args.expansions, top_k=args.top_k,
                          candidates=args.candidates, cfg=rag.cfg_from_args(args), description=description)
    server = serve(service, args.host, args.port, args.allow_host)
    print(f"\nChat is ready: http://{'localhost' if args.host in ('127.0.0.1', '::1') else args.host}:{args.port}")
    if args.host in ("127.0.0.1", "::1"):
        print(f"From another computer: ssh -L {args.port}:localhost:{args.port} <this machine>, then open http://localhost:{args.port}")
    else:
        print("WARNING: there is no login; make sure only trusted users can reach this address.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
