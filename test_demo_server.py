"""Exercise the demo over real HTTP with a stand-in reader, so no model download is needed."""
import gzip
import json
import re
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from demo_server import MAX_QUESTION_CHARS, AnswerService, make_handler

ROWS = [
    ("access", "confluence", "Contractor access", "Contractor accounts expire after 30 days.", 1),
    ("inc-1", "jira", "INC-1041 outage", "The INC-1041 outage lasted 47 minutes.", 1),
    ("inc-2", "jira", "INC-1042 outage", "The INC-1042 outage lasted 19 minutes.", 1),
]


class FakeReader:
    """Propose fixed quotes, including the wrong case, at a passing margin."""
    quotes = ("30 days", "47 minutes", "19 minutes")

    def candidates(self, question, hits):
        for hit in hits:
            for quote in self.quotes:
                if (("contractor" in question.lower()) == (quote == "30 days")
                        and (start := hit["passage"].find(quote)) >= 0):
                    yield hit, 9.0, start, start + len(quote)


class BrokenReader:
    def candidates(self, question, hits):
        raise RuntimeError("secret internal path")


class DemoServerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.database = Path(folder.name) / "test.sqlite"
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("""CREATE VIRTUAL TABLE passages USING fts5(doc_id UNINDEXED,
                source_type UNINDEXED, title, passage, ordinal UNINDEXED)""")
            db.execute("CREATE TABLE indexed_documents (id TEXT PRIMARY KEY)")
            db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?)", ROWS)
            db.executemany("INSERT INTO indexed_documents VALUES (?)", [(row[0],) for row in ROWS])
            db.commit()

    def request(self, method, path, body=None, *, reader=None, database=None,
                content_type="application/json", accept="identity", raw=False, host=None):
        reader = reader or FakeReader()
        service = AnswerService(database or self.database, reader, reader)
        with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service)) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                with closing(HTTPConnection(*server.server_address, timeout=10)) as connection:
                    connection.request(method, path, body, {
                        "Content-Type": content_type, "Accept-Encoding": accept,
                        "Host": host or f"127.0.0.1:{server.server_port}"})
                    response = connection.getresponse()
                    data = response.read()
                    return response.status, data if raw else data.decode("utf-8")
            finally:
                server.shutdown()
                thread.join()

    def ask(self, question, **options):
        status, body = self.request("POST", "/api/ask", json.dumps({"question": question}), **options)
        return status, json.loads(body)

    def test_complete_answer_has_an_exact_citation(self):
        status, body = self.ask("How long do contractor accounts last?")
        source = body["citations"][0]
        self.assertEqual((status, body["answer"], source["doc_id"]), (200, "30 days", "access"))
        self.assertEqual(source["passage"][source["start"]:source["end"]], "30 days")

    def test_wrong_case_is_not_used(self):
        self.assertEqual(self.ask("How long did the INC-1042 outage last?")[1]["answer"], "19 minutes")
        self.assertEqual(self.ask("How long did the INC-1043 outage last?")[1]["status"], "insufficient_evidence")

    def test_one_missing_part_withholds_everything(self):
        status, body = self.ask("How long do contractor accounts last, and what is the parental leave allowance?")
        self.assertEqual((status, body["answer"], body["citations"]), (200, None, []))
        self.assertTrue(body["closest_documents"])

    def test_unusable_input_is_rejected(self):
        for question in ("", "   ", None, 7, "x" * (MAX_QUESTION_CHARS + 1)):
            self.assertEqual(self.ask(question)[0], 400)
        for body in ("not json", "[]", "x" * 20_000):
            self.assertEqual(self.request("POST", "/api/ask", body)[0], 400)
        self.assertEqual(self.request("POST", "/api/ask", "{}", content_type="text/plain")[0], 400)

    def test_only_local_host_names_are_accepted(self):
        for host, expected in (("localhost:8000", 200), ("LOCALHOST", 200), ("evil.example", 403),
                               ("evil.example:8000", 403), ("127.0.0.1.evil.example", 403)):
            with self.subTest(host=host):
                self.assertEqual(self.ask("How long do contractor accounts last?", host=host)[0], expected)
                self.assertEqual(self.request("GET", "/", host=host)[0], expected)

    def test_elapsed_time_includes_the_search_for_closest_documents(self):
        def slow(db, question):
            time.sleep(0.05)
            return []

        with patch("demo_server.closest_documents", side_effect=slow):
            self.assertGreaterEqual(self.ask("What is the parental leave policy?")[1]["elapsed_ms"], 50)

    def test_failures_are_reported_without_an_answer_or_internal_details(self):
        for options in ({"reader": BrokenReader()}, {"database": Path("missing.sqlite")}):
            status, body = self.ask("How long do contractor accounts last?", **options)
            self.assertEqual((status, list(body)), (503, ["error"]))
            self.assertNotIn("secret", body["error"])

    def test_page_and_status_load(self):
        status, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Enterprise Search", page)
        self.assertEqual(json.loads(self.request("GET", "/api/status")[1])["documents"], 3)
        self.assertEqual(self.request("GET", "/../README.md")[0], 404)

    def test_every_page_asset_is_served_locally(self):
        assets = re.findall(r'(?:src|href)="([^"]+)"', self.request("GET", "/")[1])
        self.assertIn("/bootstrap.min.css", assets)
        for asset in assets:
            with self.subTest(asset=asset):
                self.assertEqual(self.request("GET", asset)[0], 200)

    def test_assets_are_compressed_on_request(self):
        plain = self.request("GET", "/app.css")[1]
        packed = self.request("GET", "/app.css", accept="gzip", raw=True)[1]
        self.assertEqual(gzip.decompress(packed).decode("utf-8"), plain)


if __name__ == "__main__":
    unittest.main()
