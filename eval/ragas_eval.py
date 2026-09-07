"""
$env:JUDGE_BACKEND="colab_remote"
$env:COLAB_JUDGE_URL="https://xxxx.ngrok-free.app"   # from the Colab notebook's last cell
$env:BACKEND_URL="http://localhost:8000"
python eval/ragas_eval.py
"""

"""
Offline evaluation of the RAG pipeline using Ragas.

    python eval/ragas_eval.py

Three independent JUDGE_BACKEND options (the judge model is separate from the
RAG pipeline's own LLM_BACKEND in backend/llm.py):

  local_gguf        -> fully offline, runs on your machine via llama.cpp (weak on
                        structured output at small sizes, but zero setup)
  hf_inference_api   -> HuggingFace's free Inference API (needs HF_TOKEN w/ credits)
  colab_remote       -> a bigger model (e.g. Qwen2.5-7B) hosted on a free Colab GPU
                        via Ollama, tunneled out with ngrok — much more reliable at
                        following Ragas's structured-output prompts. Requires the
                        Colab notebook to be running; see COLAB_JUDGE_URL below.
"""
import sys
from unittest.mock import MagicMock

# Trick ragas into ignoring the missing VertexAI module
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()


import sys
import types
import langchain_community.chat_models

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from ragas.run_config import RunConfig

import sys
from unittest.mock import MagicMock
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()

# --- Your existing code starts here ---
import langchain_community.chat_models
# ...

# --- START MONKEY PATCH ---
# Trick Ragas into ignoring the missing VertexAI module
mock_vertexai = types.ModuleType("langchain_community.chat_models.vertexai")
mock_vertexai.ChatVertexAI = type("ChatVertexAI", (object,), {})

sys.modules["langchain_community.chat_models.vertexai"] = mock_vertexai
langchain_community.chat_models.vertexai = mock_vertexai
# --- END MONKEY PATCH ---

# Now you can safely import your evaluation tools:
from ragas import evaluate

import os
import requests
from datasets import Dataset
from huggingface_hub import hf_hub_download
from ragas import evaluate
from ragas.metrics import context_precision, context_recall, faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.chat_models import ChatLlamaCpp
from langchain_openai import ChatOpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("httpx").setLevel(logging.INFO)
logging.getLogger("openai").setLevel(logging.DEBUG)

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")
HF_TOKEN = os.environ.get("HF_TOKEN")

JUDGE_BACKEND = os.environ.get("JUDGE_BACKEND", "colab_remote")

# local_gguf settings
LOCAL_JUDGE_GGUF_REPO = os.environ.get("LOCAL_JUDGE_GGUF_REPO", "Qwen/Qwen2.5-1.5B-Instruct-GGUF")
LOCAL_JUDGE_GGUF_FILE = os.environ.get("LOCAL_JUDGE_GGUF_FILE", "qwen2.5-1.5b-instruct-q4_k_m.gguf")

# hf_inference_api settings
HF_JUDGE_MODEL = os.environ.get("HF_JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# colab_remote settings — paste the ngrok URL printed by the Colab notebook here,
# or set it as an env var before running: export COLAB_JUDGE_URL=https://xxxx.ngrok-free.app
COLAB_JUDGE_URL = os.environ.get("COLAB_JUDGE_URL", "")
COLAB_JUDGE_MODEL = os.environ.get("COLAB_JUDGE_MODEL", "qwen2.5:7b-instruct")

# ---------------------------------------------------------------------------
# EDIT THIS: your evaluation set. ground_truth is optional but required for
# context_recall to be meaningful.
# ---------------------------------------------------------------------------
TEST_SET = [
    #{"question": "What is the official motto of the Mossad, and from which book and verse of the Bible was it chosen?", "ground_truth": "The Mossad's motto is “Without stratagems would a people fall, and deliverance is in a wise counsel,” which was chosen from Proverbs 11:14"},
    #{"question": "What was the exact street address of the decrepit hovel in Argentina where Adolf Eichmann lived in hiding under a false identity?", "ground_truth": "His hideout was located at 4261 Calle Chacabuco, Olivos, Buenos Aires"},
    {"question": "What did Adolf Eichmann drink in his prison cell in Israel on the night of his execution?", "ground_truth": " After writing letters to his family, Eichmann drank half a bottle of red Carmel wine"},
    {"question": "Following a sweep of secret Jewish networks in Baghdad, what specific inventory of weapons did the Iraqi police uncover hidden beneath the flagstones of the Mas'uda Shemtov synagogue?", "ground_truth": "The police discovered a huge cache containing 436 grenades, 33 machine pistols, 186 revolvers, 97 machine-gun chargers, 32 commando daggers, and 25,000 cartridges"},
    #{"question": "How did the Israeli spy Elie Cohen explain away a sheet of paper filled with secret grids and letters on his table when Syrian lieutenant Zaher Al-Din paid him a surprise visit?", "ground_truth": " Elie Cohen casually dismissed them as 'just crosswords' to avoid revealing his radio transmission code"},
    #{"question": "What was the name of the abandoned beach resort close to Port Sudan that the Mossad leased as a front to smuggle Ethiopian Jews out of refugee camps?", "ground_truth": "The resort was called 'Arous'"},
    #{"question": "What unique world record was broken on an El Al Boeing 747 flight during the emergency evacuation of Ethiopian Jews in Operation Solomon?", "ground_truth": "The plane took off from Addis Ababa carrying 1,087 passengers but landed in Israel with 1,088 because a baby was born during the flight"},
    #{"question": "To which South American capital city did key Mossad agents (including Rafi Eitan, Avraham Shalom, and Zvi Malkin) fly to seek temporary cover immediately after the plane carrying captured Adolf Eichmann successfully took off from Buenos Aires?", "ground_truth": "They flew to Santiago, Chile, planning to return to Buenos Aires later for a secondary operation to capture Nazi doctor Josef Mengele"},
    #{"question": "Why did the Mossad hit team undress and stand in only their undergarments (drawers) inside the Montevideo safe house while waiting to execute Latvian Nazi criminal Herberts Cukurs?", "ground_truth": "They undressed because they knew they could not overcome the physically powerful Cukurs without a violent, bloody struggle, and they wanted to prevent their clothes from being soiled by his blood"},
    #{"question": "How did the Mossad dispose of the body of the naval officer and Egyptian spy Avner (Alexander) Israel after he died of an overdose of sedatives aboard an Israeli cargo plane?", "ground_truth": "On the orders of ramsad Isser Harel, Avner Israel’s body was kept on the aircraft, flown far from the Israeli coast, and thrown from the plane into the Mediterranean Sea"},
    #{"question": "In which book and specific volume by Maulana Maududi was the detailed plan and explanation for forming the Jamaat first presented", "ground_truth": "It was presented in the second volume of his book Muslaman aur Maujooda Siyasi Kashmokash (Muslims and the Present Political Struggle)"},
    #{"question": "On 3 Shabaan during the first Ijtema, what did Maulana Maududi ask each member of the Jamaat individually", "ground_truth": " He called each member individually and asked which department of the Jamaat they felt inclined or comfortable to work for"},
    #{"question": "When the early assembly debated for hours and could not reach a unanimous decision on a particular problem, how many people did they elect to form a resolving council", "ground_truth": "They unanimously elected a council of seven people whose decision everyone agreed to accept"},
    {"question": "When dedicating his books to the Darul Islam institution in 1938, which two specific books did Maulana Maududi exclude", "ground_truth": " He excluded Al Jihad Fil Islam and Risala e Deeniyat (in both Urdu and English"},
    #{"question": "What are the three distinct phases of education planned under the Jamaat's Taalim o Tarbiyat (Education & Training) department", "ground_truth": " The phases are Asasi (Primary), Mutawassit (Secondary), and Aali (Higher"},
]


def run_pipeline(question: str) -> dict:
    resp = requests.post(f"{BACKEND_URL}/chat", json={"question": question})
    resp.raise_for_status()
    data = resp.json()
    return {
        "answer": data["answer"],
        #"contexts": [c["excerpt"] for c in data.get("citations", [])] or ["(no context retrieved)"],
        "contexts": [c.get("full_text", c["excerpt"]) for c in data.get("citations", [])] or ["(no context retrieved)"],
    }


def build_judge_llm():
    if JUDGE_BACKEND == "colab_remote":
        if not COLAB_JUDGE_URL:
            print(
                "JUDGE_BACKEND=colab_remote requires COLAB_JUDGE_URL — copy the ngrok URL "
                "printed by your Colab notebook and set it: export COLAB_JUDGE_URL=https://xxxx.ngrok-free.app"
            )
            sys.exit(1)
        chat = ChatOpenAI(
            base_url=f"{COLAB_JUDGE_URL.rstrip('/')}/v1",
            api_key="ollama",  # Ollama ignores the key but the client requires a non-empty string
            model=COLAB_JUDGE_MODEL,
            temperature=0,
            default_headers={"ngrok-skip-browser-warning": "true"},  # bypasses ngrok's free-tier warning interstitial
        )
        return LangchainLLMWrapper(chat)

    elif JUDGE_BACKEND == "local_gguf":
        print(f"Loading local GGUF judge '{LOCAL_JUDGE_GGUF_REPO}' — cached after first download...")
        model_path = hf_hub_download(repo_id=LOCAL_JUDGE_GGUF_REPO, filename=LOCAL_JUDGE_GGUF_FILE)
        chat = ChatLlamaCpp(model_path=model_path, n_ctx=4096, n_threads=4, temperature=0, max_tokens=512, verbose=False)
        return LangchainLLMWrapper(chat)

    elif JUDGE_BACKEND == "hf_inference_api":
        if not HF_TOKEN:
            print("JUDGE_BACKEND=hf_inference_api requires HF_TOKEN with remaining credits.")
            sys.exit(1)
        endpoint = HuggingFaceEndpoint(repo_id=HF_JUDGE_MODEL, huggingfacehub_api_token=HF_TOKEN, temperature=0)
        return LangchainLLMWrapper(ChatHuggingFace(llm=endpoint))

    raise ValueError(f"Unknown JUDGE_BACKEND: {JUDGE_BACKEND}")

def main():
    judge_llm = build_judge_llm()
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )

    def _run_one(item):
        t0 = time.time()
        print(f"→ asking: {item['question'][:70]}...")
        result = run_pipeline(item["question"])
        print(f"  done in {time.time() - t0:.1f}s")
        return {
            "question": item["question"],
            "answer": result["answer"],
            "contexts": result["contexts"],
            "ground_truth": item["ground_truth"] or result["answer"],
        }

    with ThreadPoolExecutor(max_workers=4) as executor:
        records = list(executor.map(_run_one, TEST_SET))

    dataset = Dataset.from_list(records)
    run_config = RunConfig(timeout=180, max_retries=2, max_workers=1, log_tenacity=True)
    scores = evaluate(
        dataset,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=run_config,
    )
    print(scores.to_pandas().to_string())


if __name__ == "__main__":
    main()