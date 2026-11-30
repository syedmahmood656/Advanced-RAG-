"""
Metrics that need ZERO LLM calls (so they never touch your OpenRouter quota).

They are cruder than the LLM judge (they match words, not meaning), so treat them as a
cheap second opinion and as a safety net when the daily quota runs out.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Optional

_STOP = set(
    """a an the and or but if then of to in on at by for with from as is are was were be been being
it its this that these those he she they them his her their we you i not no do does did has have had
which who whom whose what when where why how into out up down over under than so such can could
would should will shall may might also about after before during while there here""".split()
)

REFUSAL_MARKERS = (
    "couldn't find information",
    "could not find information",
    "not contain",
    "no information",
    "insufficient",
    "cannot be determined",
    "does not provide",
    "doesn't provide",
    "not mentioned",
)


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOP]


def token_f1(prediction: str, reference: str) -> float:
    p, r = Counter(tokens(prediction)), Counter(tokens(reference))
    if not p or not r:
        return 0.0
    overlap = sum((p & r).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def lexical_context_recall(reference: str, contexts: list[str]) -> Optional[float]:
    """Share of the reference answer's content words present anywhere in the contexts."""
    ref = set(tokens(reference))
    if not ref:
        return None
    ctx = set(tokens(" ".join(contexts)))
    return len(ref & ctx) / len(ref)


def lexical_answer_coverage(reference: str, answer: str) -> Optional[float]:
    """Share of the reference answer's content words present in the answer."""
    ref = set(tokens(reference))
    if not ref:
        return None
    return len(ref & set(tokens(answer))) / len(ref)


def lexical_grounding(answer: str, contexts: list[str]) -> Optional[float]:
    """Share of the answer's content words that also occur in the contexts (faithfulness proxy)."""
    ans = set(tokens(answer))
    if not ans:
        return None
    ctx = set(tokens(" ".join(contexts)))
    return len(ans & ctx) / len(ans)


def source_hit(sources: list[str], expected_source: Optional[str]) -> Optional[bool]:
    """Did retrieval surface the right document? (needs `expected_source` in the test set)"""
    if not expected_source:
        return None
    needle = expected_source.lower()
    return any(needle in (s or "").lower() for s in sources)


def looks_like_refusal(answer: str, status: str) -> bool:
    if status == "insufficient_context":
        return True
    low = (answer or "").lower()
    return any(m in low for m in REFUSAL_MARKERS) and len(low) < 400


_model = None
_model_failed = False


def semantic_similarity(a: str, b: str, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Optional[float]:
    """Cosine similarity with the same MiniLM embedder as the project. None if unavailable."""
    global _model, _model_failed
    if _model_failed:
        return None
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(model_name)
        except Exception:  # not installed / offline - silently skip this metric
            _model_failed = True
            return None
    from sentence_transformers import util

    emb = _model.encode([a, b], convert_to_tensor=True, normalize_embeddings=True)
    return float(util.cos_sim(emb[0], emb[1]))


def compute_local(item: dict, out: dict, with_semantic: bool = True) -> dict:
    """item = test-set row, out = pipeline output row. Returns the free metrics."""
    contexts = out.get("contexts", [])
    gt, ans = item.get("ground_truth", ""), out.get("answer", "")
    metrics = {
        "source_hit": source_hit(out.get("sources", []), item.get("expected_source")),
        "lex_context_recall": lexical_context_recall(gt, contexts),
        "lex_answer_coverage": lexical_answer_coverage(gt, ans),
        "lex_grounding": lexical_grounding(ans, contexts),
        "token_f1": token_f1(ans, gt),
    }
    metrics["semantic_sim"] = semantic_similarity(ans, gt) if with_semantic and gt and ans else None
    return metrics
