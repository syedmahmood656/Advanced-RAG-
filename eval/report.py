"""Merge test set + pipeline outputs + judgments (+ free local metrics) into scores.csv and report.md."""
from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Optional

import local_metrics as L

JUDGE_COLS = [
    "answer_correctness", "faithfulness", "context_recall", "context_precision",
    "context_relevance", "answer_fact_coverage",
]
LOCAL_COLS = ["source_hit", "lex_context_recall", "lex_answer_coverage", "lex_grounding", "token_f1", "semantic_sim"]


def _fmt(v, digits: int = 2) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _mean(values) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def build_rows(testset: list[dict], outputs: dict, judgments: dict, with_semantic: bool = True) -> list[dict]:
    rows = []
    for item in testset:
        out, jd = outputs.get(item["id"]), judgments.get(item["id"])
        row = {
            "id": item["id"],
            "question": item["question"],
            "answerable": item.get("answerable", True),
            "generated": bool(out and out.get("status") in ("answered", "insufficient_context")),
            "status": out.get("status") if out else None,
            "latency_s": out.get("latency_s") if out else None,
            "retries": out.get("retries") if out else None,
            "judged": bool(jd and jd.get("ok")),
            "judge_method": jd.get("method") if jd and jd.get("ok") else None,
            "judge_model": jd.get("judge_model") if jd and jd.get("ok") else None,
        }
        scores = (jd or {}).get("scores", {}) if jd and jd.get("ok") else {}
        for col in JUDGE_COLS + ["verdict", "note", "refused", "refusal_correct", "false_refusal"]:
            row[col] = scores.get(col)
        if out and row["generated"] and row["answerable"] and out.get("status") == "answered":
            row.update(L.compute_local(item, out, with_semantic=with_semantic))
        else:
            for col in LOCAL_COLS:
                row[col] = None
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    cols = ["id", "answerable", "status", "latency_s", "retries", "judge_method", "judge_model",
            *JUDGE_COLS, "verdict", "refused", "refusal_correct", "false_refusal", *LOCAL_COLS, "note", "question"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _diagnosis(agg: dict) -> list[str]:
    tips = []
    rec, faith, cov = agg.get("context_recall"), agg.get("faithfulness"), agg.get("answer_fact_coverage")
    if rec is not None and rec < 0.7:
        tips.append("**Retrieval is missing facts** (context recall < 0.70). Look at chunk sizes, `RETRIEVE_TOP_K`/`RERANK_TOP_N`, and whether the relevance grader is dropping good chunks.")
    if rec is not None and cov is not None and rec >= 0.7 and cov < rec - 0.2:
        tips.append("**Facts were retrieved but not used** (recall high, answer coverage much lower). The generation step (prompt or small model) is the bottleneck.")
    if faith is not None and faith < 0.8:
        tips.append("**Answers contain unsupported claims** (faithfulness < 0.80). Tighten the generation prompt; check what the self-check actually sees.")
    if agg.get("false_refusal_rate") is not None and agg["false_refusal_rate"] > 0.1:
        tips.append("**Too many false refusals** on answerable questions. The relevance grader / query refinement is too strict or retrieval is failing.")
    if agg.get("refusal_accuracy") is not None and agg["refusal_accuracy"] < 1.0:
        tips.append("**The system answers out-of-scope questions** instead of refusing. The 'no web fallback' guarantee is leaking.")
    if agg.get("source_hit") is not None and agg["source_hit"] < 0.9:
        tips.append("**Wrong document surfaced** for some questions (source hit < 0.90): a dense/sparse retrieval problem rather than a generation one.")
    return tips or ["No red flags by the simple rules above - read the per-question table for details."]


def aggregate(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"] and r["generated"]]
    una = [r for r in rows if not r["answerable"] and r["generated"]]
    agg = {c: _mean(r[c] for r in ans) for c in JUDGE_COLS + LOCAL_COLS}
    agg["source_hit"] = _mean(1.0 if r["source_hit"] else 0.0 for r in ans if r["source_hit"] is not None)
    agg["false_refusal_rate"] = (
        sum(1 for r in ans if r["status"] == "insufficient_context") / len(ans) if ans else None
    )
    agg["refusal_accuracy"] = _mean(1.0 if r["refusal_correct"] else 0.0 for r in una if r["refusal_correct"] is not None)
    lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    agg["latency_mean"] = statistics.fmean(lat) if lat else None
    agg["latency_max"] = max(lat) if lat else None
    agg["retries_mean"] = _mean(r["retries"] for r in rows)
    agg["n_answerable"], agg["n_unanswerable"] = len(ans), len(una)
    return agg


def write_markdown(rows: list[dict], agg: dict, path: Path, meta: dict) -> None:
    L_ = []
    L_.append("# RAG Evaluation Report\n")
    L_.append(f"_Generated {meta['generated_at']}_\n")
    models = sorted({r["judge_model"] for r in rows if r["judge_model"]})
    n_total = len(rows)
    n_gen = sum(r["generated"] for r in rows)
    n_judged = sum(r["judged"] for r in rows)
    L_.append(f"- Questions in test set: **{n_total}** (answered by pipeline: **{n_gen}**, judged: **{n_judged}**)")
    L_.append(f"- Judge model(s) actually used: {', '.join(models) if models else '–'}")
    L_.append(f"- Judge API requests used today (local counter): {meta['quota_used']}/{meta['quota_budget']}")
    if n_judged < n_gen:
        L_.append(f"- ⚠️ **{n_gen - n_judged} item(s) not judged yet** - scores below only cover judged items. "
                  "Re-run `python eval/run_eval.py judge` (tomorrow if the daily quota is used up).")
    L_.append("")

    L_.append("## Summary (answerable questions)\n")
    L_.append("| Area | Metric | Score | Source |")
    L_.append("|---|---|---|---|")
    table = [
        ("Retrieval", "Source hit (right document retrieved)", agg["source_hit"], "free"),
        ("Retrieval", "Context recall", agg["context_recall"], "LLM judge"),
        ("Retrieval", "Context precision", agg["context_precision"], "LLM judge"),
        ("Retrieval", "Context relevance", agg["context_relevance"], "LLM judge"),
        ("Retrieval", "Lexical context recall", agg["lex_context_recall"], "free"),
        ("Generation", "Answer correctness", agg["answer_correctness"], "LLM judge"),
        ("Generation", "Answer fact coverage", agg["answer_fact_coverage"], "LLM judge"),
        ("Generation", "Faithfulness (no hallucination)", agg["faithfulness"], "LLM judge"),
        ("Generation", "Lexical grounding", agg["lex_grounding"], "free"),
        ("Generation", "Token F1 vs. reference", agg["token_f1"], "free"),
        ("Generation", "Semantic similarity vs. reference", agg["semantic_sim"], "free"),
        ("Behaviour", "False-refusal rate (lower is better)", agg["false_refusal_rate"], "free"),
        ("Behaviour", f"Correct refusal on out-of-scope Qs (n={agg['n_unanswerable']})", agg["refusal_accuracy"], "free"),
    ]
    for area, name, val, src in table:
        L_.append(f"| {area} | {name} | {_fmt(val)} | {src} |")
    L_.append("")
    L_.append(f"Latency per question: mean {_fmt(agg['latency_mean'], 1)} s, max {_fmt(agg['latency_max'], 1)} s · "
              f"mean query-refinement loops: {_fmt(agg['retries_mean'])}\n")

    L_.append("## Diagnosis\n")
    for tip in _diagnosis(agg):
        L_.append(f"- {tip}")
    L_.append("")

    L_.append("## Per-question results\n")
    L_.append("| id | status | correct | faithful | ctx recall | ctx prec | source | refusal ok | latency s |")
    L_.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L_.append(
            f"| {r['id']} | {_fmt(r['status'])} | {_fmt(r['answer_correctness'])} | {_fmt(r['faithfulness'])} | "
            f"{_fmt(r['context_recall'])} | {_fmt(r['context_precision'])} | {_fmt(r['source_hit'])} | "
            f"{_fmt(r['refusal_correct'])} | {_fmt(r['latency_s'], 0)} |"
        )
    L_.append("")

    bad = [r for r in rows if r["generated"] and (
        (r["answerable"] and (r["answer_correctness"] is not None and r["answer_correctness"] < 1.0 or r["false_refusal"]))
        or (not r["answerable"] and r["refusal_correct"] is False))]
    L_.append("## Needs attention\n")
    if not bad:
        L_.append("Nothing flagged. 🎉\n")
    for r in bad:
        why = "answered an out-of-scope question" if not r["answerable"] else (
            "refused although the answer exists" if r["false_refusal"] else f"verdict **{r['verdict']}**")
        L_.append(f"- **{r['id']}** - {why}. Judge note: _{r['note'] or '–'}_  \n  Q: {r['question'][:140]}")
    L_.append("")

    pending = [r for r in rows if not r["generated"]]
    if pending:
        L_.append("## Not generated yet\n")
        L_.append(", ".join(r["id"] for r in pending) + "  → run `python eval/run_eval.py generate`\n")

    L_.append("## How to read this\n")
    L_.append("- *Context recall* low → retrieval problem. *Faithfulness* low → generation problem. "
              "Both fine but *correctness* low → reference/judge disagreement; read the note.\n"
              "- LLM-judge scores from a free model are noisy: trust trends over decimals, and pin one judge model "
              "for runs you want to compare.\n"
              "- 'free' metrics match words, not meaning - a second opinion, not ground truth.")
    path.write_text("\n".join(L_), encoding="utf-8")
