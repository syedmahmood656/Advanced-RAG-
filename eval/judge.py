"""
LLM-as-judge, redesigned for a 50-requests/day budget.

Ragas needs roughly 8-12 separate LLM calls PER QUESTION (it asks one question per
claim / per context / per generated question). Here ONE call returns raw *counts and
booleans* for every metric at once, and the scores are computed in plain Python.
That is ~10x cheaper in requests, and counts/booleans are far easier for small free
models to get right than free-form scores.

Metrics (all in [0, 1]) - see README "Evaluation" for plain-English meanings:
  faithfulness        claims in the answer supported by the retrieved context
  context_recall      reference-answer facts that appear in the retrieved context
  context_precision   are the relevant contexts ranked first? (average precision@k)
  context_relevance   fraction of retrieved contexts that were relevant
  answer_fact_coverage reference facts correctly stated in the answer
  answer_correctness  verdict mapped to 1 / 0.5 / 0
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

SYSTEM_PROMPT = (
    "You are a strict, careful evaluator of a retrieval-augmented question answering system. "
    "You reply with ONLY valid JSON - no explanations outside the JSON, no markdown fences."
)

TASK_PROMPT = """For EACH item below, evaluate the system's ANSWER using the numbered CONTEXTS it retrieved and the REFERENCE answer (ground truth).

Fill these fields for every item:
- "answer_claims_total": number of distinct factual claims in the ANSWER (integer, 0 if the answer makes no claims)
- "answer_claims_supported": how many of those claims are directly supported by the CONTEXTS (integer, never more than total)
- "reference_facts_total": number of distinct key facts in the REFERENCE (integer, at least 1)
- "reference_facts_in_contexts": how many REFERENCE facts can be found in the CONTEXTS (integer, never more than total)
- "reference_facts_in_answer": how many REFERENCE facts are correctly stated in the ANSWER (integer, never more than total)
- "context_relevant": a list of true/false, EXACTLY one entry per context and in the same order; true if that context contains information useful for answering the question
- "verdict": "correct" if the ANSWER conveys the reference facts without contradicting them, "partial" if it only covers some, "incorrect" if it is wrong, contradicts the reference, or misses the point
- "note": at most 20 words naming the main problem, or "ok"

Return exactly this shape, one entry per item, with each id copied exactly:
{{"results": [{{"id": "<id>", "answer_claims_total": 0, "answer_claims_supported": 0, "reference_facts_total": 1, "reference_facts_in_contexts": 0, "reference_facts_in_answer": 0, "context_relevant": [true], "verdict": "correct", "note": "ok"}}]}}

{items}"""

VERDICT_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + " ...[truncated]"


def build_prompt(items: list[dict], ctx_chars: int = 1500, answer_chars: int = 1500) -> list[dict]:
    """items: [{id, question, ground_truth, answer, contexts:[str,...]}]"""
    blocks = []
    for it in items:
        ctx = "\n".join(f"[{i}] {_clip(c, ctx_chars)}" for i, c in enumerate(it["contexts"], 1))
        blocks.append(
            f"### ITEM id={it['id']}\n"
            f"QUESTION: {it['question']}\n"
            f"REFERENCE: {it['ground_truth']}\n"
            f"ANSWER: {_clip(it['answer'], answer_chars)}\n"
            f"CONTEXTS ({len(it['contexts'])}):\n{ctx}\n"
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TASK_PROMPT.format(items="\n".join(blocks))},
    ]


# --------------------------------------------------------------------------- parsing
def extract_json(text: str) -> Any:
    """Pull a JSON value out of messy model output (think-tags, fences, chatter)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"```(?:json)?", "", text)
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no valid JSON found in judge output")


def parse_response(text: str, expected_ids: list[str]) -> dict[str, dict]:
    """Return {id: raw_record} for the expected ids that the judge actually answered."""
    data = extract_json(text)
    if isinstance(data, dict) and "results" in data:
        records = data["results"]
    elif isinstance(data, dict) and "answer_claims_total" in data and len(expected_ids) == 1:
        records = [{"id": expected_ids[0], **data}]  # model dropped the wrapper
    elif isinstance(data, list):
        records = data
    else:
        raise ValueError("judge JSON has an unexpected shape")

    out: dict[str, dict] = {}
    for rec in records if isinstance(records, list) else []:
        if isinstance(rec, dict) and str(rec.get("id")) in expected_ids:
            out[str(rec["id"])] = rec
    if len(expected_ids) == 1 and not out and records and isinstance(records[0], dict):
        out[expected_ids[0]] = records[0]  # single item, model mangled the id
    return out


# --------------------------------------------------------------------------- scoring
def _count(value: Any, lo: int = 0, hi: Optional[int] = None) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = int(value)
    if v < lo:
        return None
    return min(v, hi) if hi is not None else v


def average_precision(relevant: list[bool]) -> float:
    """Ragas-style context precision: reward relevant contexts appearing early."""
    hits, total = 0, 0.0
    for k, rel in enumerate(relevant, 1):
        if rel:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def score_record(raw: dict, n_contexts: int) -> dict:
    """Validate one raw judge record and compute metrics. Raises ValueError if unusable."""
    verdict = str(raw.get("verdict", "")).strip().lower()
    if verdict not in VERDICT_SCORES:
        raise ValueError(f"missing/invalid verdict: {raw.get('verdict')!r}")
    gt_total = _count(raw.get("reference_facts_total"), lo=1)
    if gt_total is None:
        raise ValueError("missing/invalid reference_facts_total")

    claims = _count(raw.get("answer_claims_total"))
    supported = _count(raw.get("answer_claims_supported"), hi=claims) if claims is not None else None
    in_ctx = _count(raw.get("reference_facts_in_contexts"), hi=gt_total)
    in_ans = _count(raw.get("reference_facts_in_answer"), hi=gt_total)

    rel = raw.get("context_relevant")
    rel_ok = isinstance(rel, list) and len(rel) == n_contexts and all(isinstance(x, bool) for x in rel)

    return {
        "faithfulness": (supported / claims) if claims and supported is not None else None,
        "context_recall": (in_ctx / gt_total) if in_ctx is not None else None,
        "answer_fact_coverage": (in_ans / gt_total) if in_ans is not None else None,
        "context_precision": average_precision(rel) if rel_ok else None,
        "context_relevance": (sum(rel) / len(rel)) if rel_ok and rel else None,
        "answer_correctness": VERDICT_SCORES[verdict],
        "verdict": verdict,
        "note": str(raw.get("note", ""))[:200],
    }
