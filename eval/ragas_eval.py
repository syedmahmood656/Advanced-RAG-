"""
Offline evaluation of the RAG pipeline using Ragas.

Run this against a LIVE backend (docker-compose up first), with a small
hand-written test set of questions covering your uploaded documents.

    python eval/ragas_eval.py

Results are printed as a table and, if LangSmith env vars are set in the
backend's .env, individual pipeline traces are also visible in your
LangSmith project for debugging exactly which node produced a bad answer.
"""

import sys
import os
import requests
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, context_recall, faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")
HF_TOKEN = os.environ.get("HF_TOKEN")

# ---------------------------------------------------------------------------
# EDIT THIS: your evaluation set.
# ground_truth is optional but required for context_recall to be meaningful.
# ---------------------------------------------------------------------------
TEST_SET = [
    {"question": "What is the main contribution of the paper?", "ground_truth": ""},
    {"question": "What dataset was used for evaluation?", "ground_truth": ""},
    {"question": "What are the reported limitations?", "ground_truth": ""},
]



def run_pipeline(question: str) -> dict:
    resp = requests.post(f"{BACKEND_URL}/chat", json={"question": question})
    resp.raise_for_status()
    data = resp.json()
    return {
        "answer": data["answer"],
        "contexts": [c["excerpt"] for c in data.get("citations", [])] or ["(no context retrieved)"],
    }



def main():
    if not HF_TOKEN:
        print("Set HF_TOKEN env var (free HuggingFace token) to run the Ragas judge model.")
        sys.exit(1)

    judge_llm = LangchainLLMWrapper(
        ChatHuggingFace(llm=HuggingFaceEndpoint(
            repo_id="Qwen/Qwen2.5-7B-Instruct", huggingfacehub_api_token=HF_TOKEN, temperature=0
        ))
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )

    records = []
    for item in TEST_SET:
        result = run_pipeline(item["question"])
        records.append({
            "question": item["question"],
            "answer": result["answer"],
            "contexts": result["contexts"],
            "ground_truth": item["ground_truth"] or result["answer"],  # fallback if no reference written yet
        })

    dataset = Dataset.from_list(records)

    scores = evaluate(
        dataset,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    print(scores.to_pandas().to_string())



if __name__ == "__main__":
    main()
