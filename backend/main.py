import os
import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from config import settings

# Optional LangSmith tracing — only activates if these env vars are set.
# LangSmith is a free-tier hosted service (not local), so this is opt-in.
if settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT

from ingestion import index_document, list_sources, ensure_collection, clear_all_documents
from rag_graph import ask

app = FastAPI(title="NotebookLM-style RAG API")

Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".txt"}

@app.on_event("startup")
def startup():
    ensure_collection()

class ChatRequest(BaseModel):
    question: str

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Only .pdf and .txt files are accepted (got '{ext}').")

    dest_path = Path(settings.UPLOAD_DIR) / file.filename
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    result = index_document(str(dest_path), file.filename)
    return {"status": "indexed", **result}

@app.get("/documents")
def get_documents():
    return {"sources": list_sources()}

@app.delete("/documents")
def delete_documents():
    clear_all_documents()
    return {"status": "cleared"}


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")
    return ask(req.question)


@app.get("/health")
def health():
    return {"status": "ok", "llm_backend": settings.LLM_BACKEND}