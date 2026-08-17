"""
LLM factory. Two free backends, switched via LLM_BACKEND env variable
to switch b/w models just change the variable - LLM_BACKEND in config.py file

  hf_inference_api  -> HuggingFace's free serverless Inference API.
                       No GPU needed, but requires a free HF account + token
                       (huggingface.co/settings/tokens). Rate-limited on the free tier.

  local_transformers -> Fully offline, runs the model inside this container/machine.
                        No token needed. Needs enough RAM/VRAM for the chosen model
                        (defaults to a small 1.5B model so it runs on modest hardware).
"""

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline 

from configs import settings


def get_llm():
    if settings.LLM_BACKEND == "hf_inference_api":
        if not settings.HF_TOKEN:
            raise RuntimeError(
            "LLM_BACKEND=hf_inference_api requires a free HF_TOKEN env var. "
            "Get one at https://huggingface.co/settings/tokens, or set "
            "LLM_BACKEND=local_transformers to run fully offline instead."
            )
        endpoint = HuggingFaceEndpoint(
            repo_id=settings.HF_LLM_MODEL,
            huggingfacehub_api_token= settings.HF_TOKEN,
            temperature=0.1,
            max_new_tokens=800,
        )
        return ChatHuggingFace(llm=endpoint)
    elif settings.LLM_BACKEND == "local_transformers":
        tokenizer = AutoTokenizer.from_pretrained(settings.LOCAL_LLM_MODEL)
        model = AutoModelForCausalLM.from_pretrained(settings.LOCAL_LLM_MODEL,device_map = "auto")
        pipe = pipeline(
            model=model,
                        tokenizer=tokenizer,
                        max_new_tokens=800,
                        temperature=0.1,
                        do_sample=False,
        )
        return ChatHuggingFace(llm = HuggingFacePipeline(pipeline=pipe))

    raise ValueError (f"unknown llm {settings.LLM_BACKEND} ")



# Singleton — loaded once at app startup, reused across requests
llm = get_llm()