from pydantic_settings import BaseSettings
import os
from dotenv import load_dotenv
load_dotenv()

class Settings(BaseSettings):
    # vector database configuration
    QDRANT_MODE: str = "embedded"
    QDRANT_PATH: str = "./qdrant_local_data"

    QDRANT_URL: str = "http://localhost:6333"
    COLLECTION_NAME: str = "notebooklm_docs"

    ENABLE_SELF_CHECK: bool = True

    # Embeddings (HuggingFace, matches request: sentence-transformers/all-MiniLM-L6-v2) 
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384  # native output size of all-MiniLM-L6-v2 - the dimension of the embedding vectors

    # Reranker (lightweight HF cross-encoder, same "family" as the embedder) 
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM backend switch 
    # "hf_inference_api": free HuggingFace Inference API, needs a free HF_TOKEN, no local GPU needed
    # "local_transformers": fully offline, runs entirely on your machine/container
    LLM_BACKEND: str = "hf_inference_api"
    HF_TOKEN: str = ""
    GOOGLE_API_KEY:str = ""
    GEMINI_MODEL: str = "gemini-3.6-flash"
    HF_LLM_MODEL: str = "Qwen/Qwen2.5-7B-Instruct"          # used if LLM_BACKEND=hf_inference_api
    LOCAL_LLM_MODEL: str = "Qwen/Qwen2.5-1.5B-Instruct"      # used if LLM_BACKEND=local_transformers

     #Chunking (Parent-Child / Small-to-Big)
    PARENT_CHUNK_SIZE: int = 2000
    PARENT_CHUNK_OVERLAP: int = 200
    CHILD_CHUNK_SIZE: int = 350
    CHILD_CHUNK_OVERLAP: int = 50

    # Retrieval
    RETRIEVE_TOP_K: int = 10      # candidates pulled from hybrid RRF search
    RERANK_TOP_N: int = 3         # kept after cross-encoder reranking
    MIN_RELEVANT_CHUNKS: int = 1  # below this, CRAG routes to "insufficient context"
    MAX_QUERY_REFINEMENTS: int = 2

    # Storage
    UPLOAD_DIR: str = "/app/data"

    # LangSmith 
    LANGCHAIN_TRACING_V2: bool = False # replce this with true if you want to enable LangChain tracing
    LANGCHAIN_API_KEY: str = "" # paste your LangChain API key here if you want to enable tracing
    LANGCHAIN_PROJECT: str = "notebooklm-rag" 
    
    class Config:
        env_file = ".env"

settings = Settings()