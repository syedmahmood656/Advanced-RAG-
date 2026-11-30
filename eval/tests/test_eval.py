"""
Offline tests for the evaluation harness (no internet, no API key, no GPU needed).

    python -m unittest discover -s eval/tests -v

A local HTTP server pretends to be OpenRouter (including 429s, daily-limit errors, garbage
output and missing items) and another pretends to be the RAG backend.
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

import judge as J  # noqa: E402
import local_metrics as L  # noqa: E402
import run_eval  # noqa: E402


# ------------------------------------------------------------------ mock servers
class MockOpenRouter:
    """Scriptable fake of POST /chat/completions."""

    def __init__(self):
        self.calls = 0
        self.behaviour = self.good  # swap per test
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length))
                outer.calls += 1
                status, body = outer.behaviour(payload, outer.calls)
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # ---- helpers to build responses
    @staticmethod
    def ids_and_ctx(payload):
        prompt = payload["messages"][-1]["content"]
        ids = re.findall(r"### ITEM id=(\S+)", prompt)
        counts = [int(c) for c in re.findall(r"CONTEXTS \((\d+)\)", prompt)]
        return ids, counts

    @staticmethod
    def ok(content):
        return 200, {"model": "mock/judge:free", "choices": [{"message": {"content": content}}], "usage": {}}

    def record(self, id_, n_ctx, verdict="correct"):
        return {"id": id_, "answer_claims_total": 4, "answer_claims_supported": 3,
                "reference_facts_total": 2, "reference_facts_in_contexts": 2, "reference_facts_in_answer": 1,
                "context_relevant": [True] + [False] * (n_ctx - 1), "verdict": verdict, "note": "ok"}

    def good(self, payload, n):
        ids, counts = self.ids_and_ctx(payload)
        return self.ok(json.dumps({"results": [self.record(i, c) for i, c in zip(ids, counts)]}))


class MockBackend:
    def __init__(self, fail_ids=()):
        self.chat_calls = []
        self.fail_ids = set(fail_ids)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"status": "ok"})

            def do_POST(self):
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["question"]
                outer.chat_calls.append(q)
                if q in outer.fail_ids:
                    return self._send(500, {"detail": "boom"})
                if "tungsten" in q:
                    return self._send(200, {"answer": "I couldn't find information about this.", "citations": [],
                                            "status": "insufficient_context", "retries": 2, "final_query": q})
                self._send(200, {"answer": "Santiago, Chile.", "status": "answered", "retries": 0, "final_query": q,
                                 "citations": [{"source": "Mossad.pdf", "excerpt": "short", "full_text": "Full parent text"}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


# --------------------------------------------------------------------- fixtures
def make_testset(path: Path, n_answerable=6):
    rows = [{"id": f"q{i:02d}", "question": f"question {i}", "ground_truth": f"fact {i} alpha beta",
             "answerable": True, "expected_source": "Mossad"} for i in range(1, n_answerable + 1)]
    rows.append({"id": "u01", "question": "tungsten boiling point?", "ground_truth": "", "answerable": False})
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return rows


def seed_outputs(results: Path, testset_rows, refuse_ids=()):
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "pipeline_outputs.jsonl", "w", encoding="utf-8") as f:
        for r in testset_rows:
            refused = r["id"] in refuse_ids or r["id"] == "u01"
            f.write(json.dumps({
                "id": r["id"], "status": "insufficient_context" if refused else "answered",
                "answer": "I couldn't find information about this in the uploaded documents." if refused else f"answer {r['id']}",
                "contexts": [] if refused else ["ctx one fact alpha beta", "ctx two", "ctx three"],
                "sources": [] if refused else ["Mossad.pdf"], "retries": 0, "latency_s": 1.0}) + "\n")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.testset = self.tmp / "testset.jsonl"
        self.results = self.tmp / "results"
        self.rows = make_testset(self.testset)
        self.or_ = MockOpenRouter()
        os.environ["OPENROUTER_API_KEY"] = "test-key"

    def tearDown(self):
        self.or_.close()

    def run_cli(self, *args):
        argv = list(args) + ["--testset", str(self.testset), "--results-dir", str(self.results),
                             "--base-url", self.or_.url, "--rpm", "100000",
                             "--backoff-base", "0", "--rate-limit-wait", "0", "--no-semantic"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = run_eval.main(argv)
        return code, buf.getvalue()

    def judgments(self):
        return run_eval.read_jsonl(self.results / "judgments.jsonl")


# ------------------------------------------------------------------------ tests
class TestJudgeLogic(unittest.TestCase):
    def test_extract_json_handles_fences_and_think_tags(self):
        raw = '<think>hmm</think>\nSure!\n```json\n{"results": [{"id": "a"}]}\n```'
        self.assertEqual(J.extract_json(raw), {"results": [{"id": "a"}]})

    def test_parse_accepts_missing_wrapper_for_single_item(self):
        rec = {"answer_claims_total": 1, "verdict": "correct", "reference_facts_total": 1}
        self.assertIn("q1", J.parse_response(json.dumps(rec), ["q1"]))

    def test_parse_rejects_prose(self):
        with self.assertRaises(ValueError):
            J.parse_response("I cannot comply.", ["q1"])

    def test_average_precision(self):
        self.assertAlmostEqual(J.average_precision([True, False, False]), 1.0)
        self.assertAlmostEqual(J.average_precision([False, True, False]), 0.5)
        self.assertAlmostEqual(J.average_precision([True, False, True]), (1 + 2 / 3) / 2)
        self.assertEqual(J.average_precision([False, False]), 0.0)

    def test_score_record_clamps_and_validates(self):
        raw = {"answer_claims_total": 2, "answer_claims_supported": 9, "reference_facts_total": 2,
               "reference_facts_in_contexts": 5, "reference_facts_in_answer": 1,
               "context_relevant": [True, False], "verdict": "partial"}
        s = J.score_record(raw, 2)
        self.assertEqual(s["faithfulness"], 1.0)        # supported clamped to total
        self.assertEqual(s["context_recall"], 1.0)      # clamped to total
        self.assertEqual(s["answer_fact_coverage"], 0.5)
        self.assertEqual(s["answer_correctness"], 0.5)
        self.assertIsNone(J.score_record({**raw, "context_relevant": [True]}, 2)["context_precision"])  # wrong length
        with self.assertRaises(ValueError):
            J.score_record({**raw, "verdict": "maybe"}, 2)

    def test_zero_claims_gives_no_faithfulness(self):
        raw = {"answer_claims_total": 0, "reference_facts_total": 1, "verdict": "incorrect"}
        self.assertIsNone(J.score_record(raw, 1)["faithfulness"])


class TestLocalMetrics(unittest.TestCase):
    def test_lexical_metrics(self):
        self.assertEqual(L.lexical_context_recall("Santiago Chile", ["they flew to Santiago, Chile"]), 1.0)
        self.assertEqual(L.lexical_context_recall("Santiago Chile", ["nothing here"]), 0.0)
        self.assertEqual(L.token_f1("same words", "same words"), 1.0)
        self.assertTrue(L.source_hit(["Mossad The Greatest.pdf"], "mossad"))
        self.assertIsNone(L.source_hit(["x"], None))

    def test_refusal_detection(self):
        self.assertTrue(L.looks_like_refusal("whatever", "insufficient_context"))
        self.assertTrue(L.looks_like_refusal("The context does not provide this.", "answered"))
        self.assertFalse(L.looks_like_refusal("Tungsten boils at 5555 C.", "answered"))


class TestJudgeBatching(Base):
    def test_budget_limits_requests_and_resume_next_day(self):
        seed_outputs(self.results, self.rows)
        code, out = self.run_cli("judge", "--budget", "3")
        self.assertEqual(code, 0)
        self.assertEqual(self.or_.calls, 3)                     # budget respected exactly
        llm_done = [j for j in self.judgments() if j.get("method") == "llm"]
        self.assertEqual(len(llm_done), 3)
        self.assertIn("quota reached", out)

        # same day again: no budget left -> zero new requests
        self.run_cli("judge", "--budget", "3")
        self.assertEqual(self.or_.calls, 3)

        # simulate the next UTC day by wiping the counter
        (self.results / "quota.json").write_text("{}")
        self.run_cli("judge", "--budget", "10")
        self.assertEqual(self.or_.calls, 6)                     # only the 3 remaining items
        llm_ids = [j["id"] for j in self.judgments() if j.get("method") == "llm" and j["ok"]]
        self.assertEqual(sorted(llm_ids), [f"q{i:02d}" for i in range(1, 7)])  # each judged exactly once

    def test_batch_size_caps_items_per_run(self):
        seed_outputs(self.results, self.rows)
        self.run_cli("judge", "--batch-size", "2")
        self.assertEqual(self.or_.calls, 2)

    def test_rule_based_cases_cost_zero_requests(self):
        seed_outputs(self.results, self.rows, refuse_ids={"q01", "q02", "q03", "q04", "q05", "q06"})
        code, _ = self.run_cli("judge")
        self.assertEqual(code, 0)
        self.assertEqual(self.or_.calls, 0)
        by_id = {j["id"]: j for j in self.judgments()}
        self.assertTrue(by_id["u01"]["scores"]["refusal_correct"])
        self.assertTrue(by_id["q01"]["scores"]["false_refusal"])
        self.assertEqual(by_id["q01"]["scores"]["answer_correctness"], 0.0)

    def test_hallucinated_answer_to_unanswerable_is_flagged(self):
        seed_outputs(self.results, self.rows)
        outs = run_eval.read_jsonl(self.results / "pipeline_outputs.jsonl")
        for o in outs:
            if o["id"] == "u01":
                o.update(status="answered", answer="Tungsten boils at 5555 C.", contexts=["x"], sources=["Mossad.pdf"])
        (self.results / "pipeline_outputs.jsonl").write_text("\n".join(json.dumps(o) for o in outs))
        self.run_cli("judge", "--batch-size", "1")
        u = next(j for j in self.judgments() if j["id"] == "u01")
        self.assertFalse(u["scores"]["refusal_correct"])

    def test_daily_limit_429_stops_cleanly_and_is_remembered(self):
        seed_outputs(self.results, self.rows)
        self.or_.behaviour = lambda p, n: (429, {"error": {"code": 429, "message":
                                           "Rate limit exceeded: free-models-per-day. Add credits."}})
        code, out = self.run_cli("judge", "--budget", "45")
        self.assertEqual(code, 0)
        self.assertEqual(self.or_.calls, 1)                     # stopped at the first daily-limit error
        self.assertIn("Stopped early", out)
        self.run_cli("judge", "--budget", "45")
        self.assertEqual(self.or_.calls, 1)                     # and doesn't hammer the API again today

    def test_minute_429_is_retried_and_every_attempt_counts(self):
        seed_outputs(self.results, self.rows)

        def flaky(payload, n):
            if n == 1:
                return 429, {"error": {"code": 429, "message": "Too many requests, slow down"}}
            return self.or_.good(payload, n)

        self.or_.behaviour = flaky
        self.run_cli("judge", "--batch-size", "1")
        self.assertEqual(self.or_.calls, 2)
        q = json.loads((self.results / "quota.json").read_text())
        self.assertEqual(sum(q.values()), 2)                    # the failed attempt consumed quota too

    def test_garbage_output_is_retried_next_run_then_given_up(self):
        seed_outputs(self.results, self.rows)
        self.or_.behaviour = lambda p, n: MockOpenRouter.ok("Sorry, I can't help with that.")
        for _ in range(3):
            self.run_cli("judge", "--batch-size", "1", "--max-attempts", "2", "--only", "q01")
        self.assertEqual(self.or_.calls, 2)                     # third run: given up, no request
        self.assertFalse(any(j["ok"] for j in self.judgments() if j["id"] == "q01"))

    def test_multi_item_call_with_missing_item_leaves_only_that_one_pending(self):
        seed_outputs(self.results, self.rows)

        def drop_last(payload, n):
            ids, counts = MockOpenRouter.ids_and_ctx(payload)
            if n == 1:
                ids, counts = ids[:-1], counts[:-1]
            return MockOpenRouter.ok(json.dumps({"results": [self.or_.record(i, c) for i, c in zip(ids, counts)]}))

        self.or_.behaviour = drop_last
        self.run_cli("judge", "--items-per-call", "3", "--batch-size", "3", "--only", "q01,q02,q03")
        self.assertEqual(self.or_.calls, 1)                     # 3 items judged with ONE request
        done = {j["id"] for j in self.judgments() if j["ok"]}
        self.assertEqual(done, {"q01", "q02"})
        self.run_cli("judge", "--items-per-call", "3", "--only", "q01,q02,q03")
        self.assertEqual(self.or_.calls, 2)                     # just the missing one
        self.assertEqual({j["id"] for j in self.judgments() if j["ok"]}, {"q01", "q02", "q03"})

    def test_changed_answer_invalidates_old_judgment(self):
        seed_outputs(self.results, self.rows)
        self.run_cli("judge", "--only", "q01")
        self.assertEqual(self.or_.calls, 1)
        self.run_cli("judge", "--only", "q01")
        self.assertEqual(self.or_.calls, 1)                     # unchanged -> cached
        outs = run_eval.read_jsonl(self.results / "pipeline_outputs.jsonl")
        for o in outs:
            if o["id"] == "q01":
                o["answer"] = "a brand new answer"
        (self.results / "pipeline_outputs.jsonl").write_text("\n".join(json.dumps(o) for o in outs))
        self.run_cli("judge", "--only", "q01")
        self.assertEqual(self.or_.calls, 2)                     # re-judged

    def test_fatal_auth_error_exits_nonzero(self):
        seed_outputs(self.results, self.rows)
        self.or_.behaviour = lambda p, n: (401, {"error": {"code": 401, "message": "No auth credentials found"}})
        code, out = self.run_cli("judge", "--batch-size", "1")
        self.assertEqual(code, 2)
        self.assertEqual(self.or_.calls, 1)

    def test_dry_run_sends_nothing(self):
        seed_outputs(self.results, self.rows)
        code, out = self.run_cli("judge", "--dry-run")
        self.assertEqual(self.or_.calls, 0)
        self.assertIn("dry-run", out)


class TestGenerateAndReport(Base):
    def test_generate_resume_and_error_handling(self):
        backend = MockBackend(fail_ids={"question 2"})
        try:
            code, _ = self.run_cli("generate", "--backend-url", backend.url)
            outs = run_eval.latest_by_id(run_eval.read_jsonl(self.results / "pipeline_outputs.jsonl"))
            self.assertEqual(outs["q01"]["status"], "answered")
            self.assertEqual(outs["q01"]["contexts"], ["Full parent text"])   # prefers full_text over excerpt
            self.assertEqual(outs["q02"]["status"], "error")
            self.assertEqual(outs["u01"]["status"], "insufficient_context")
            first_calls = len(backend.chat_calls)
            backend.fail_ids.clear()
            self.run_cli("generate", "--backend-url", backend.url)
            self.assertEqual(len(backend.chat_calls), first_calls + 1)        # only the failed one is redone
        finally:
            backend.close()

    def test_generate_reports_unreachable_backend(self):
        code, out = self.run_cli("generate", "--backend-url", "http://127.0.0.1:9")
        self.assertEqual(code, 2)
        self.assertIn("Cannot reach", out)

    def test_end_to_end_report(self):
        seed_outputs(self.results, self.rows, refuse_ids={"q06"})
        self.run_cli("judge")
        code, out = self.run_cli("report")
        self.assertEqual(code, 0)
        md = (self.results / "report.md").read_text(encoding="utf-8")
        self.assertIn("RAG Evaluation Report", md)
        self.assertIn("False-refusal rate", md)
        self.assertIn("q06", md)                                              # flagged under Needs attention
        csv_text = (self.results / "scores.csv").read_text(encoding="utf-8")
        self.assertEqual(len(csv_text.strip().splitlines()), 1 + len(self.rows))

    def test_report_with_nothing_judged_does_not_crash(self):
        seed_outputs(self.results, self.rows)
        code, _ = self.run_cli("report")
        self.assertEqual(code, 0)
        self.assertIn("not judged yet", (self.results / "report.md").read_text(encoding="utf-8"))

    def test_status(self):
        seed_outputs(self.results, self.rows)
        code, out = self.run_cli("status")
        self.assertEqual(code, 0)
        self.assertIn("6 need LLM", out)


if __name__ == "__main__":
    unittest.main()
