"""
LLM factory. Two free backends, switched via LLM_BACKEND env variable
to switch b/w models just change the variable - LLM_BACKEND in config.py file

  hf_inference_api   -> HuggingFace's free serverless Inference API.
                        No GPU needed, but requires a free HF account + token
                        (huggingface.co/settings/tokens). Rate-limited on the free tier.

  local_transformers -> Fully offline, runs the model inside this container/machine.
                         No token needed. Needs enough RAM/VRAM for the chosen model
                         (defaults to a small 1.5B model so it runs on modest hardware).
"""

# get_llm() — factory that returns either an HF Inference API chat model or a local transformers pipeline, based on the LLM_BACKEND setting. Called once; the result (llm) is reused everywhere.

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from huggingface_hub import hf_hub_download
from langchain_community.chat_models import ChatLlamaCpp

from config import settings


def get_llm():
    if settings.LLM_BACKEND == "gemini":
        if not settings.GOOGLE_API_KEY:
            raise RuntimeError(
                "LLM_BACKEND=gemini requires GOOGLE_API_KEY to be set in your environment/settings."
            )
        return ChatGoogleGenerativeAI(
            model=getattr(settings, "GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.1,
            max_output_tokens=800,
        )

    elif settings.LLM_BACKEND == "hf_inference_api":
        if not settings.HF_TOKEN:
            raise RuntimeError(
                "LLM_BACKEND=hf_inference_api requires a free HF_TOKEN env var. "
                "Get one at https://huggingface.co/settings/tokens, or set "
                "LLM_BACKEND=local_transformers to run fully offline instead."
            )
        endpoint = HuggingFaceEndpoint(
            repo_id=settings.HF_LLM_MODEL,
            huggingfacehub_api_token=settings.HF_TOKEN,
            temperature=0.1,
            max_new_tokens=800,
        )
        return ChatHuggingFace(llm=endpoint)

    elif settings.LLM_BACKEND == "local_transformers":
        tokenizer = AutoTokenizer.from_pretrained(
            settings.LOCAL_LLM_MODEL, 
            local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            settings.LOCAL_LLM_MODEL, 
            device_map="auto",
            local_files_only=True
        )
        pipe = pipeline(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=800,
            temperature=0.1,
            do_sample=False,
        )
        return ChatHuggingFace(llm=HuggingFacePipeline(pipeline=pipe))

    elif settings.LLM_BACKEND == "local_gguf":
        model_path = hf_hub_download(
            repo_id=settings.LOCAL_LLM_GGUF_REPO,
            filename=settings.LOCAL_LLM_GGUF_FILE,
            local_files_only=True,
        )
        return ChatLlamaCpp(
            model_path=model_path,
            n_gpu_layers=getattr(settings, "LOCAL_LLM_GPU_LAYERS", 0),
            n_ctx=settings.LOCAL_LLM_CTX,
            n_threads=settings.LOCAL_LLM_THREADS,
            temperature=0.1,
            max_tokens=800,
            verbose=False,
        )
    elif settings.LLM_BACKEND == "openrouter":
        from langchain_openai import ChatOpenAI
        if not settings.OPENROUTER_API_KEY:
            raise RuntimeError("LLM_BACKEND=openrouter requires OPENROUTER_API_KEY in backend/.env")
        return ChatOpenAI(
            model=settings.OPENROUTER_MODEL,
            api_key=settings.OPENROUTER_API_KEY,
            base_url=settings.OPENROUTER_BASE_URL,
            temperature=0.1,
            max_tokens=800,
            max_retries=1,   # the library default is 2, and every retry spends free-tier quota
            timeout=120,
        )

    raise ValueError(f"unknown llm {settings.LLM_BACKEND}")


def extract_text(response) -> str:
    """
    Normalize an LLM response's .content to a plain string.

    HuggingFace backends always return .content as a str. Gemini (via
    ChatGoogleGenerativeAI) sometimes returns .content as a list of parts
    instead — e.g. [{"type": "text", "text": "..."}] or ["...", "..."].
    Every call site should go through this instead of touching .content directly.
    """
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(part.get("text", ""))
        return "".join(parts)
    return str(content)


# Singleton — loaded once at app startup, reused across requests
llm = get_llm()