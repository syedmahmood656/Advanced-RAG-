#!/usr/bin/env python3
"""
Batch-friendly, resumable RAG evaluation for the OpenRouter FREE tier.

Typical workflow (every step can be interrupted and re-run safely):

  python eval/run_eval.py status              # where am I? how many calls are needed?
  python eval/run_eval.py generate            # 1) ask the RAG backend every test question (no OpenRouter calls)
  python eval/run_eval.py judge               # 2) LLM-judge in a quota-aware batch (resume tomorrow if needed)
  python eval/run_eval.py report              # 3) scores.csv + report.md

  python eval/run_eval.py list-free-models    # free model ids rotate - pick one, pin it in eval/.env
  python eval/run_eval.py check-key           # OpenRouter's own view of your limits

Why this shape?  Free OpenRouter models allow 20 requests/min and 50 requests/day
(until you ever buy $10 of credits). So the judge uses ONE request per question,
paces itself, counts every attempt, stops cleanly at the budget and resumes later.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import judge as J  # noqa: E402
import local_metrics as L  # noqa: E402
from openrouter_client import (  # noqa: E402
    DailyQuotaExhausted, FatalAPIError, OpenRouterClient, QuotaTracker, TransientAPIError,
    key_info, list_free_models,
)
from report import aggregate, build_rows, write_csv, write_markdown  # noqa: E402

DONE_STATUSES = ("answered", "insufficient_context")


# ----------------------------------------------------------------------------- io
def load_env_file(path: Path) -> None:
    """Tiny .env loader (no dependency). Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a half-written last line after a crash must not break resuming
    return rows


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def latest_by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows if "id" in r}


def load_testset(path: Path, only: Optional[str] = None) -> list[dict]:
    items = read_jsonl(path)
    if not items:
        sys.exit(f"Test set not found or empty: {path}")
    if only:
        wanted = {x.strip() for x in only.split(",")}
        items = [i for i in items if i["id"] in wanted]
    return items


class Paths:
    def __init__(self, results_dir: Path):
        self.dir = results_dir
        self.outputs = results_dir / "pipeline_outputs.jsonl"
        self.judgments = results_dir / "judgments.jsonl"
        self.quota = results_dir / "quota.json"
        self.csv = results_dir / "scores.csv"
        self.md = results_dir / "report.md"


def output_hash(item: dict, out: dict) -> str:
    """Fingerprint of everything the judgment depends on - re-generated answers invalidate old judgments."""
    blob = json.dumps(
        [item["question"], item.get("ground_truth", ""), out.get("answer", ""), out.get("contexts", []), out.get("status")],
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------------ generate
def cmd_generate(args, paths: Paths) -> int:
    testset = load_testset(Path(args.testset), args.only)
    done = latest_by_id(read_jsonl(paths.outputs))
    pending = [t for t in testset if args.force or done.get(t["id"], {}).get("status") not in DONE_STATUSES]
    if args.limit:
        pending = pending[: args.limit]
    if not pending:
        print("Nothing to generate - all test questions already have pipeline outputs (use --force to redo).")
        return 0

    try:
        requests.get(f"{args.backend_url}/health", timeout=10).raise_for_status()
    except requests.RequestException as exc:
        print(f"Cannot reach the RAG backend at {args.backend_url} ({exc.__class__.__name__}).\n"
              "Start it first, e.g.:  cd backend && uvicorn main:app --port 8000")
        return 2

    print(f"Generating {len(pending)} answer(s) from {args.backend_url} (sequential: a local LLM can't run in parallel)")
    consecutive_errors = 0
    for n, item in enumerate(pending, 1):
        t0 = time.time()
        try:
            resp = requests.post(f"{args.backend_url}/chat", json={"question": item["question"]}, timeout=args.timeout)
            resp.raise_for_status()
            data = resp.json()
            cites = data.get("citations", [])
            record = {
                "id": item["id"],
                "status": data.get("status", "answered"),
                "answer": data.get("answer", ""),
                "contexts": [c.get("full_text") or c.get("excerpt", "") for c in cites],
                "sources": [c.get("source", "") for c in cites],
                "retries": data.get("retries"),
                "final_query": data.get("final_query"),
                "latency_s": round(time.time() - t0, 1),
                "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            }
            consecutive_errors = 0
            print(f"[{n}/{len(pending)}] {item['id']}  {record['status']}  {record['latency_s']}s")
        except (requests.RequestException, ValueError) as exc:
            record = {"id": item["id"], "status": "error", "error": f"{exc.__class__.__name__}: {exc}"[:300]}
            consecutive_errors += 1
            print(f"[{n}/{len(pending)}] {item['id']}  ERROR {record['error']}")
        append_jsonl(paths.outputs, record)
        if consecutive_errors >= 3:
            print("3 errors in a row - stopping. Fix the backend, then re-run (finished questions are kept).")
            return 2
    print(f"Done. Next:  python eval/run_eval.py judge")
    return 0


# --------------------------------------------------------------------------- judge
def rule_scores(item: dict, out: dict) -> Optional[dict]:
    """Cases the judge LLM isn't needed for - resolved locally, costing zero requests."""
    if not item.get("answerable", True):
        refused = L.looks_like_refusal(out.get("answer", ""), out.get("status", ""))
        return {"refused": refused, "refusal_correct": refused}
    if out.get("status") == "insufficient_context":
        return {"refused": True, "false_refusal": True, "answer_correctness": 0.0, "verdict": "incorrect",
                "note": "pipeline refused although the answer is in the corpus"}
    return None


def build_client(args, paths: Paths) -> OpenRouterClient:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set. Copy eval/.env.example to eval/.env and fill it in.")
    fallbacks = [m.strip() for m in (args.fallbacks or "").split(",") if m.strip()]
    return OpenRouterClient(
        api_key=key, model=args.model, fallbacks=fallbacks, rpm=args.rpm,
        quota=QuotaTracker(paths.quota, args.budget), max_retries=args.max_retries,
        base_url=args.base_url, backoff_base=args.backoff_base, rate_limit_wait=args.rate_limit_wait,
    )


def collect_judge_work(testset, outputs, all_judgments, args):
    latest = latest_by_id(all_judgments)
    rule_items, llm_items, given_up = [], [], []
    for item in testset:
        out = outputs.get(item["id"])
        if not out or out.get("status") not in DONE_STATUSES:
            continue
        h = output_hash(item, out)
        prev = latest.get(item["id"])
        if prev and prev.get("ok") and prev.get("output_hash") == h:
            continue
        attempts = sum(1 for r in all_judgments if r.get("id") == item["id"] and r.get("output_hash") == h and not r.get("ok"))
        scores = rule_scores(item, out)
        if scores is not None:
            rule_items.append((item, out, h, scores))
        elif attempts >= args.max_attempts:
            given_up.append(item["id"])
        else:
            llm_items.append((item, out, h, attempts))
    return rule_items, llm_items, given_up


def cmd_judge(args, paths: Paths) -> int:
    testset = load_testset(Path(args.testset), args.only)
    outputs = latest_by_id(read_jsonl(paths.outputs))
    all_judgments = read_jsonl(paths.judgments)
    rule_items, llm_items, given_up = collect_judge_work(testset, outputs, all_judgments, args)

    quota = QuotaTracker(paths.quota, args.budget)
    batch = llm_items[: args.batch_size]
    calls_needed = math.ceil(len(batch) / args.items_per_call) if batch else 0
    print(f"Judge plan: {len(rule_items)} rule-based (free) · {len(llm_items)} need the LLM "
          f"(this batch: {len(batch)} item(s) = ~{calls_needed} request(s)) · "
          f"quota today: {quota.used_today()}/{args.budget} used")
    if given_up:
        print(f"Skipping {len(given_up)} item(s) that failed {args.max_attempts}x: {', '.join(given_up)} "
              "(raise --max-attempts to retry them)")
    if args.dry_run:
        print("--dry-run: nothing sent.")
        return 0

    now = lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    for item, out, h, scores in rule_items:
        append_jsonl(paths.judgments, {"id": item["id"], "ok": True, "method": "rule", "output_hash": h,
                                       "judge_model": None, "judged_at": now(), "scores": scores})
    if not batch:
        print("Nothing needs the LLM judge. Run:  python eval/run_eval.py report")
        return 0
    if quota.remaining() <= 0:
        print("Today's request budget is used up. Resume later with the same command (progress is saved).")
        return 0

    client = build_client(args, paths)
    done = failed = 0
    stop_reason = None
    groups = [batch[i: i + args.items_per_call] for i in range(0, len(batch), args.items_per_call)]
    for g_no, group in enumerate(groups, 1):
        ids = [it["id"] for it, _, _, _ in group]
        payload_items = [{"id": it["id"], "question": it["question"], "ground_truth": it.get("ground_truth", ""),
                          "answer": out.get("answer", ""), "contexts": out.get("contexts", [])}
                         for it, out, _, _ in group]
        messages = J.build_prompt(payload_items, ctx_chars=args.ctx_chars)

        def fail_group(reason: str, only: Optional[list[str]] = None):
            nonlocal failed
            for it, _, h, _ in group:
                if only is None or it["id"] in only:
                    failed += 1
                    append_jsonl(paths.judgments, {"id": it["id"], "ok": False, "output_hash": h,
                                                   "error": reason[:300], "judged_at": now()})

        try:
            res = client.chat(messages, max_tokens=args.max_tokens + 300 * len(group))
        except DailyQuotaExhausted as exc:
            stop_reason = f"daily quota reached ({exc})"
            break
        except FatalAPIError as exc:
            print(f"FATAL: {exc}")
            return 2
        except TransientAPIError as exc:
            print(f"[call {g_no}/{len(groups)}] {', '.join(ids)}  FAILED: {exc}")
            fail_group(str(exc))
            continue

        try:
            parsed = J.parse_response(res.text, ids)
        except ValueError as exc:
            print(f"[call {g_no}/{len(groups)}] {', '.join(ids)}  unparseable judge output ({exc})")
            fail_group(f"unparseable: {exc}")
            continue

        for it, out, h, _ in group:
            raw = parsed.get(it["id"])
            if raw is None:
                fail_group("item missing from judge response", only=[it["id"]])
                print(f"[call {g_no}/{len(groups)}] {it['id']}  missing in response")
                continue
            try:
                scores = J.score_record(raw, len(out.get("contexts", [])))
            except ValueError as exc:
                fail_group(f"invalid record: {exc}", only=[it["id"]])
                print(f"[call {g_no}/{len(groups)}] {it['id']}  invalid record ({exc})")
                continue
            done += 1
            append_jsonl(paths.judgments, {"id": it["id"], "ok": True, "method": "llm", "output_hash": h,
                                           "judge_model": res.model, "judged_at": now(), "scores": scores})
            print(f"[call {g_no}/{len(groups)}] {it['id']}  {scores['verdict']:<9} "
                  f"faith={scores['faithfulness'] if scores['faithfulness'] is None else round(scores['faithfulness'], 2)} "
                  f"recall={scores['context_recall'] if scores['context_recall'] is None else round(scores['context_recall'], 2)} "
                  f"| quota {quota.used_today()}/{args.budget}")

    remaining = len(llm_items) - done
    print(f"\nJudged {done}, failed {failed}, still pending {remaining}. "
          f"Quota used today: {quota.used_today()}/{args.budget}.")
    if stop_reason:
        print(f"Stopped early: {stop_reason}. Progress is saved - re-run `judge` after the daily reset.")
    elif remaining:
        print("Run `judge` again to continue with the next batch.")
    else:
        print("All done. Next:  python eval/run_eval.py report")
    return 0


# ---------------------------------------------------------------- report / status
def cmd_report(args, paths: Paths) -> int:
    testset = load_testset(Path(args.testset), args.only)
    outputs = latest_by_id(read_jsonl(paths.outputs))
    judgments = latest_by_id([j for j in read_jsonl(paths.judgments)])
    # only trust a judgment if it still matches the current answer + reference
    valid = {}
    for item in testset:
        out, jd = outputs.get(item["id"]), judgments.get(item["id"])
        if out and jd and jd.get("ok") and jd.get("output_hash") == output_hash(item, out):
            valid[item["id"]] = jd
    rows = build_rows(testset, outputs, valid, with_semantic=not args.no_semantic)
    agg = aggregate(rows)
    quota = QuotaTracker(paths.quota, args.budget)
    paths.dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, paths.csv)
    write_markdown(rows, agg, paths.md, {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "quota_used": quota.used_today(), "quota_budget": args.budget,
    })
    print(f"Wrote {paths.md}\nWrote {paths.csv}")
    for k in ("answer_correctness", "faithfulness", "context_recall", "context_precision", "source_hit"):
        v = agg.get(k)
        print(f"  {k:<20} {'–' if v is None else f'{v:.2f}'}")
    return 0


def cmd_status(args, paths: Paths) -> int:
    testset = load_testset(Path(args.testset), args.only)
    outputs = latest_by_id(read_jsonl(paths.outputs))
    all_j = read_jsonl(paths.judgments)
    rule_items, llm_items, given_up = collect_judge_work(testset, outputs, all_j, args)
    generated = sum(1 for t in testset if outputs.get(t["id"], {}).get("status") in DONE_STATUSES)
    quota = QuotaTracker(paths.quota, args.budget)
    calls = math.ceil(len(llm_items) / args.items_per_call) if llm_items else 0
    print(f"Test set:            {len(testset)} questions")
    print(f"Pipeline outputs:    {generated}/{len(testset)} generated")
    print(f"Judging pending:     {len(llm_items)} need LLM (~{calls} requests), {len(rule_items)} rule-based/free, "
          f"{len(given_up)} given up")
    print(f"Quota today (UTC):   {quota.used_today()}/{args.budget} used -> {quota.remaining()} left")
    if calls:
        days = math.ceil(calls / max(1, args.budget))
        print(f"Estimate:            {calls} request(s) at {args.rpm} RPM ≈ {calls * 60 / args.rpm / 60:.1f} min; "
              f"{days} day(s) of quota")
    return 0


def cmd_list_free(args, paths: Paths) -> int:
    try:
        models = list_free_models(os.environ.get("OPENROUTER_API_KEY", ""), args.base_url)
    except requests.RequestException as exc:
        print(f"Could not fetch model list: {exc}")
        return 2
    print(f"{len(models)} free model(s) right now (largest context first). Pin one in eval/.env as OPENROUTER_JUDGE_MODEL:")
    for m in models:
        print(f"  {m['id']:<60} ctx={m['context']}")
    return 0


def cmd_check_key(args, paths: Paths) -> int:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("OPENROUTER_API_KEY not set.")
        return 2
    try:
        print(json.dumps(key_info(key, args.base_url), indent=2))
    except requests.RequestException as exc:
        print(f"Request failed: {exc}")
        return 2
    return 0


# ------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["generate", "judge", "report", "status", "list-free-models", "check-key"])
    p.add_argument("--testset", default=str(HERE / "testset.jsonl"))
    p.add_argument("--results-dir", default=str(HERE / "results"))
    p.add_argument("--only", help="comma-separated question ids, e.g. q01,q05")
    # generate
    p.add_argument("--backend-url", default=env("EVAL_BACKEND_URL", env("BACKEND_URL", "http://localhost:8000")))
    p.add_argument("--timeout", type=float, default=900, help="seconds to wait per /chat call (local LLMs are slow)")
    p.add_argument("--limit", type=int, default=0, help="generate: max questions this run")
    p.add_argument("--force", action="store_true", help="generate: redo questions that already have outputs")
    # judge / quota
    p.add_argument("--batch-size", type=int, default=int(env("EVAL_BATCH_SIZE", 20)), help="judge: max ITEMS per run")
    p.add_argument("--items-per-call", type=int, default=int(env("EVAL_ITEMS_PER_CALL", 1)),
                   help="judge: items packed into one request (1 = best quality; 2-3 stretches a tiny quota)")
    p.add_argument("--budget", type=int, default=int(env("OPENROUTER_DAILY_BUDGET", 45)),
                   help="max requests per UTC day (free limit is 50; keep a margin)")
    p.add_argument("--rpm", type=float, default=float(env("OPENROUTER_RPM", 15)), help="requests/min (free limit is 20)")
    p.add_argument("--model", default=env("OPENROUTER_JUDGE_MODEL", "openrouter/free"))
    p.add_argument("--fallbacks", default=env("OPENROUTER_FALLBACK_MODELS", ""), help="comma-separated fallback model ids")
    p.add_argument("--max-retries", type=int, default=2, help="retries per request (each one costs quota)")
    p.add_argument("--max-attempts", type=int, default=3, help="give up on an item after this many failed judge calls")
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--ctx-chars", type=int, default=1500, help="judge: max characters shown per retrieved context")
    p.add_argument("--base-url", default=env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
    p.add_argument("--backoff-base", type=float, default=5.0, help=argparse.SUPPRESS)
    p.add_argument("--rate-limit-wait", type=float, default=60.0, help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true", help="judge: show the plan, send nothing")
    p.add_argument("--no-semantic", action="store_true", help="report: skip the sentence-transformers metric")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    load_env_file(HERE / ".env")
    args = build_parser().parse_args(argv)
    if args.items_per_call < 1 or args.batch_size < 1:
        sys.exit("--items-per-call and --batch-size must be >= 1")
    paths = Paths(Path(args.results_dir))
    handler = {
        "generate": cmd_generate, "judge": cmd_judge, "report": cmd_report, "status": cmd_status,
        "list-free-models": cmd_list_free, "check-key": cmd_check_key,
    }[args.command]
    return handler(args, paths)


if __name__ == "__main__":
    sys.exit(main())
