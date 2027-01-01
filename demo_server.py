"""Serve a local web demo and JSON API over the cited-answer pipeline."""
import argparse
import gzip
import json
import subprocess
import sys
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from answer_search import MIN_MARGIN, EvidenceReader, answer_request
from answer_verifier import VERIFIER_MODEL, VERIFIER_REVISION
from evidence_search import focused_query
from vector_search import open_db, retrieve

ROOT = Path(__file__).resolve().parent
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/bootstrap.min.css": ("bootstrap.min.css", "text/css; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/theme.js": ("theme.js", "text/javascript; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
DEMO_DOCUMENTS = ROOT / "demo" / "documents.jsonl"
DEMO_INDEX = ROOT / "data" / "demo.sqlite"
MAX_QUESTION_CHARS = 500
MAX_BODY_BYTES = 10_000
CLOSEST_DOCUMENTS = 3
LOCAL_HOSTS = frozenset(("127.0.0.1", "localhost"))


class BadRequest(ValueError):
    """The caller sent an unusable question."""


def closest_documents(db, question):
    """List the best keyword matches so a reader can see what was searched."""
    documents = {}
    for hit in retrieve(db, None, None, focused_query(question), "lexical"):
        documents.setdefault(hit["doc_id"], hit)
    return list(documents.values())[:CLOSEST_DOCUMENTS]


class AnswerService:
    """Hold the models once and open the index read-only for each request."""

    def __init__(self, database, reader, verifier):
        self.database, self.reader, self.verifier = database, reader, verifier

    def status(self):
        with closing(open_db(self.database)) as db:
            documents = db.execute("SELECT count(*) FROM indexed_documents").fetchone()[0]
        return {"documents": documents, "index": self.database.name}

    def ask(self, question):
        if not isinstance(question, str) or not question.strip():
            raise BadRequest("Enter a question.")
        question = question.strip()
        if len(question) > MAX_QUESTION_CHARS:
            raise BadRequest(f"Keep the question under {MAX_QUESTION_CHARS} characters.")
        start = time.perf_counter()
        with closing(open_db(self.database)) as db:
            result = answer_request(db, self.reader, question, MIN_MARGIN, verifier=self.verifier,
                                    completeness=True, time_evidence=True)
            closest = [] if result["citations"] else closest_documents(db, question)
        elapsed = (time.perf_counter() - start) * 1000
        return {**result, "closest_documents": closest, "elapsed_ms": round(elapsed, 1)}


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            # Bootstrap is about 230 kB, so compress whatever the browser accepts compressed.
            compress = "gzip" in self.headers.get("Accept-Encoding", "")
            if compress:
                data = gzip.compress(data)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Vary", "Accept-Encoding")
            if compress:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def respond(self, action):
            """Hide internal details from the page and never turn a failure into an answer."""
            try:
                self.send(200, action())
            except BadRequest as error:
                self.send(400, {"error": str(error)})
            except Exception as error:
                print(f"Request failed: {type(error).__name__}", file=sys.stderr)
                self.send(503, {"error": "The search index or the reading model is unavailable."})

        def local_host(self):
            """Refuse other host names, so a website cannot reach the index by pointing its name here."""
            name = self.headers.get("Host", "").rsplit(":", 1)[0].lower()
            if name in LOCAL_HOSTS:
                return True
            self.close_connection = True
            self.send(403, {"error": "Open this page at 127.0.0.1 or localhost."})
            return False

        def do_GET(self):
            if not self.local_host():
                return
            if self.path in STATIC:
                filename, content_type = STATIC[self.path]
                self.send(200, (ROOT / "demo" / filename).read_bytes(), content_type)
            elif self.path == "/api/status":
                self.respond(service.status)
            else:
                self.send(404, {"error": "Not found."})

        def do_POST(self):
            if not self.local_host():
                return
            if self.path != "/api/ask":
                return self.send(404, {"error": "Not found."})
            self.respond(lambda: service.ask(self.question()))

        def question(self):
            if self.headers.get_content_type() != "application/json":
                raise BadRequest("Send the question as JSON.")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise BadRequest("Send a Content-Length header.") from None
            if not 0 <= length <= MAX_BODY_BYTES:
                self.close_connection = True
                raise BadRequest("The request is too large.")
            try:
                body = json.loads(self.rfile.read(length))
            except ValueError:
                raise BadRequest("The request is not valid JSON.") from None
            return body.get("question") if isinstance(body, dict) else None

        def log_message(self, *_):
            """Keep request details out of the logs."""

    return Handler


def build_demo_index():
    DEMO_INDEX.parent.mkdir(exist_ok=True)
    subprocess.run(["node", str(ROOT / "search.mjs"), "ingest", str(DEMO_INDEX), str(DEMO_DOCUMENTS), "160", "30"],
                   check=True, stdout=subprocess.DEVNULL)
    return DEMO_INDEX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, nargs="?",
                        help="An existing passage index. Omit it to build the small synthetic demo index.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.database and not args.database.is_file():
        parser.error(f"No index at {args.database}")
    database = args.database or build_demo_index()
    print("Loading the reading models. The first run downloads about 480 MB.", flush=True)
    service = AnswerService(database, EvidenceReader(args.threads),
                            EvidenceReader(args.threads, VERIFIER_MODEL, VERIFIER_REVISION))
    # Only this computer can connect. There is no login or document access control yet.
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(service)) as server:
        print(f"Open http://127.0.0.1:{args.port} (press Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
