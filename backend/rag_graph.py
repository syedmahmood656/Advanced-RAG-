"""
LangGraph orchestration for the NotebookLM-style RAG pipeline.

Flow:
  transform_query -> hybrid_retrieve -> rerank -> grade_relevance
      -> [enough relevant chunks]   -> generate -> self_check_faithfulness -> END
      -> [not enough, retries left] -> refine_query -> hybrid_retrieve (loop)
      -> [not enough, out of retries] -> insufficient_context -> END

Deliberately NO web-search fallback: if the uploaded PDFs/TXTs don't contain the
answer, the system says so explicitly rather than reaching outside the corpus.
"""
import json
import re
import threading  # <--- Added to handle LlamaCpp concurrency

from typing import TypedDict, List, Dict
from accelerate import state
from langgraph.graph import StateGraph, END
from sentence_transformers import CrossEncoder
from qdrant_client import models

from config import settings
from vector_store import qdrant
from ingestion import dense_embedder, sparse_embedder, get_parent, extract_text
from llm import llm

reranker = CrossEncoder(settings.RERANKER_MODEL)

# <--- Create a global lock to prevent LlamaCpp access violations --->
llama_lock = threading.Lock()


class RAGState(TypedDict):
    original_question: str
    question: str
    chunks: List[Dict]          # reranked, relevance-graded child chunks (with parent text attached)
    answer: str
    citations: List[Dict]
    retries: int
    status: str                 # "answered" | "insufficient_context"


# ---------------------------------------------------------------------------
# Node: query transformation (lightweight rewrite for retrieval)
# ---------------------------------------------------------------------------
def transform_query(state: RAGState) -> RAGState:
    prompt = (
        "Rewrite this question to be maximally specific for searching a set of "
        "uploaded PDF/text documents. Return ONLY the rewritten question, nothing else.\n"
        f"Question: {state['original_question']}"
    )
    
    # <--- Wrapped in lock --->
    with llama_lock:
        rewritten = llm.invoke(prompt).content.strip()
        
    state["question"] = rewritten or state["original_question"]
    return state


# ---------------------------------------------------------------------------
# Node: hybrid retrieval (dense + sparse -> Qdrant native RRF fusion)
# ---------------------------------------------------------------------------
def hybrid_retrieve(state: RAGState) -> RAGState:
    query = state["question"]
    dense_vec = dense_embedder.embed_query(query)
    sparse_vec = list(sparse_embedder.embed([query]))[0].as_object()

    results = qdrant.query_points(
        collection_name=settings.COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=dense_vec, using="dense", limit=settings.RETRIEVE_TOP_K),
            models.Prefetch(query=sparse_vec, using="sparse", limit=settings.RETRIEVE_TOP_K),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=settings.RETRIEVE_TOP_K,
    )
    state["chunks"] = [
        {"text": p.payload["text"], "parent_id": p.payload["parent_id"], "source": p.payload["source"]}
        for p in results.points
    ]
    return state


# ---------------------------------------------------------------------------
# Node: cross-encoder reranking
# ---------------------------------------------------------------------------
def rerank(state: RAGState) -> RAGState:
    if not state["chunks"]:
        return state
    pairs = [(state["question"], c["text"]) for c in state["chunks"]]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(state["chunks"], scores), key=lambda x: x[1], reverse=True)
    state["chunks"] = [c for c, _ in ranked[: settings.RERANK_TOP_N]]
    return state


# ---------------------------------------------------------------------------
# Node: LLM relevance grading (Corrective-RAG style filter)
# ---------------------------------------------------------------------------

def _parse_relevant_indices(raw: str, n: int) -> list[int]:
    match = re.search(r"\[.*?\]", raw, re.DOTALL)
    if not match:
        return []
    try:
        indices = json.loads(match.group(0))
        return [i for i in indices if isinstance(i, int) and 1 <= i <= n]
    except (json.JSONDecodeError, TypeError):
        return []


BATCH_GRADE_PROMPT = (
    "Question: {q}\n\nFor each numbered excerpt below, reply on its own line with "
    "just the number and yes/no for whether it helps answer the question.\n\n{excerpts}"
)


def grade_relevance(state: RAGState) -> RAGState:
    if not state["chunks"]:
        return state
    excerpts = "\n\n".join(f"{i+1}. {c['text']}" for i, c in enumerate(state["chunks"]))
    verdict_text = llm.invoke(BATCH_GRADE_PROMPT.format(q=state["question"], excerpts=excerpts)).content
    graded = []
    for i, c in enumerate(state["chunks"]):
        line = next((l for l in verdict_text.splitlines() if l.strip().startswith(str(i + 1))), "")
        if "yes" in line.lower():
            graded.append(c)
    state["chunks"] = graded
    return state


def route_after_grading(state: RAGState) -> str:
    if len(state["chunks"]) >= settings.MIN_RELEVANT_CHUNKS:
        return "generate"
    if state["retries"] < settings.MAX_QUERY_REFINEMENTS:
        return "refine_query"
    return "insufficient_context"


def refine_query(state: RAGState) -> RAGState:
    prompt = (
        "The previous search query did not surface relevant results from the documents. "
        "Propose a broader or differently-phrased version of this question. Return ONLY the new question.\n"
        f"Original question: {state['original_question']}\nPrevious attempt: {state['question']}"
    )
    
    # <--- Wrapped in lock --->
    with llama_lock:
        state["question"] = llm.invoke(prompt).content.strip()
        
    state["retries"] += 1
    return state


# ---------------------------------------------------------------------------
# Node: insufficient context (explicit refusal — NO web fallback)
# ---------------------------------------------------------------------------
def insufficient_context(state: RAGState) -> RAGState:
    state["answer"] = (
        "I couldn't find information about this in the uploaded documents. "
        "Try rephrasing the question, or upload a document that covers this topic."
    )
    state["citations"] = []
    state["status"] = "insufficient_context"
    return state


# ---------------------------------------------------------------------------
# Node: grounded generation with parent-context expansion + citations
# ---------------------------------------------------------------------------
GENERATE_PROMPT = (
    "Answer the question using ONLY the context below. Every claim must be traceable to the "
    "context. Cite sources inline using [source: <filename>]. If the context is insufficient "
    "for part of the question, say so explicitly rather than guessing.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)


def generate(state: RAGState) -> RAGState:
    # Small-to-big: expand each retrieved child chunk to its parent for full context
    seen_parents = {}
    for c in state["chunks"]:
        if c["parent_id"] not in seen_parents:
            parent = get_parent(c["parent_id"])
            seen_parents[c["parent_id"]] = {"text": parent.get("text", c["text"]), "source": c["source"]}

    context = "\n\n---\n\n".join(f"[source: {p['source']}]\n{p['text']}" for p in seen_parents.values())
    prompt = GENERATE_PROMPT.format(context=context, question=state["original_question"])
    
    # <--- Wrapped in lock --->
    with llama_lock:
        state["answer"] = llm.invoke(prompt).content
        
    state["citations"] = [
        {"source": p["source"], "excerpt": p["text"][:300], "full_text": p["text"]}
        for p in seen_parents.values()
    ]    
    state["status"] = "answered"
    return state


# ---------------------------------------------------------------------------
# Node: faithfulness self-check (regenerate if unsupported claims detected)
# ---------------------------------------------------------------------------
FAITHFULNESS_PROMPT = (
    "Context:\n{context}\n\nAnswer:\n{answer}\n\n"
    "Does every factual claim in the Answer come directly from the Context? "
    "Reply with exactly one word: grounded or hallucinated."
)


def self_check_faithfulness(state: RAGState) -> RAGState:
    if state["status"] != "answered":
        return state
    context = "\n\n".join(c["excerpt"] for c in state["citations"])
    
    # <--- Wrapped in lock --->
    with llama_lock:
        verdict = llm.invoke(FAITHFULNESS_PROMPT.format(context=context, answer=state["answer"])).content.lower()
        
    if "hallucinated" in verdict:
        correction_prompt = (
            f"Your previous answer contained claims not supported by the context. "
            f"Regenerate the answer using ONLY this context, and explicitly note any gaps.\n\n"
            f"Context:\n{context}\n\nQuestion: {state['original_question']}"
        )
        
        # <--- Wrapped in lock --->
        with llama_lock:
            state["answer"] = llm.invoke(correction_prompt).content
            
    return state


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("transform_query", transform_query)
    graph.add_node("hybrid_retrieve", hybrid_retrieve)
    graph.add_node("rerank", rerank)
    graph.add_node("grade_relevance", grade_relevance)
    graph.add_node("refine_query", refine_query)
    graph.add_node("insufficient_context", insufficient_context)
    graph.add_node("generate", generate)
    graph.add_node("self_check_faithfulness", self_check_faithfulness)

    graph.set_entry_point("transform_query")
    graph.add_edge("transform_query", "hybrid_retrieve")
    graph.add_edge("hybrid_retrieve", "rerank")
    graph.add_edge("rerank", "grade_relevance")
    graph.add_conditional_edges(
        "grade_relevance",
        route_after_grading,
        {"generate": "generate", "refine_query": "refine_query", "insufficient_context": "insufficient_context"},
    )
    graph.add_edge("refine_query", "hybrid_retrieve")
    graph.add_edge("generate", "self_check_faithfulness")
    graph.add_edge("self_check_faithfulness", END)
    graph.add_edge("insufficient_context", END)

    return graph.compile()


rag_app = build_graph()


def ask(question: str) -> Dict:
    result = rag_app.invoke({
        "original_question": question,
        "question": question,
        "chunks": [],
        "answer": "",
        "citations": [],
        "retries": 0,
        "status": "",
    })
    # "retries" / "final_query" are extra diagnostics used by eval/run_eval.py (the UI ignores them)
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "status": result["status"],
        "retries": result["retries"],
        "final_query": result["question"],
    }