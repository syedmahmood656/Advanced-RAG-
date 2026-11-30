"""
Ingestion pipeline for the NotebookLM-style RAG system.

 it only accepts ONLY .pdf and .txt files (no other formats).
 It implements Parent-Child (small-to-big) chunking:
  - "parent" chunks are large sections stored in a local JSON docstore
  - "child" chunks are small, embedded, and indexed in Qdrant for precise retrieval
At query time, retrieval hits children; generation is fed their parent for full context.
"""

import json
import os
import uuid
from pathlib import Path    
from typing import List, Dict

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from fastembed import SparseTextEmbedding
from qdrant_client import models 
from vector_store import qdrant

from config import settings


# Models (loaded once, reused across requests) these are loaded from the configs.py file and are used for embedding and chunking the text data. ones refer configs.py for the settings of the models and chunking parameters.

# declare the dense and sparse embedders using the settings from configs.py
dense_embedder = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
sparse_embedder = SparseTextEmbedding("Qdrant/bm25")  # free, local, no HF token needed

# declare the parent and child splitters using the settings from configs.py
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.PARENT_CHUNK_SIZE, chunk_overlap=settings.PARENT_CHUNK_OVERLAP)

# declare the child splitter using the settings from configs.py
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.CHILD_CHUNK_SIZE, chunk_overlap=settings.CHILD_CHUNK_OVERLAP)   


# declare the parent store path using the settings from configs.py
PARENT_STORE_PATH = Path(settings.UPLOAD_DIR) / "parent_store.json"
PARENT_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)


"""the below code is used to extract text from the uploaded files. it only accepts .pdf and .txt files. if the file type is not supported, it raises a ValueError."""

def extract_text(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        doc = fitz.open(file_path)
        return "\n".join(page.get_text() for page in doc)
    elif ext == ".txt":
        return Path(file_path).read_text(encoding="utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Only .pdf and .txt are accepted.")


# Chunking happend here where the extracted text is split into parent and child chunks.
# splits the text into ~2000-char parent sections, then each parent into ~350-char child chunks; tags every child with its parent_id

def build_parent_child_chunks(text: str, source_name: str) -> tuple[List[Dict], List[Dict]]:
    parents = []
    children = []
    for parent_text in parent_splitter.split_text(text):
        parent_id = str(uuid.uuid4())
        parents.append({"parent_id": parent_id, "text": parent_text, "source": source_name})
        for child_text in child_splitter.split_text(parent_text):
            children.append({"child_id": str(uuid.uuid4()),"parent_id": parent_id, "text": child_text, "source": source_name})
    return parents, children


# Local parent docstore (JSON — you can swap it for SQLite/Redis for heavier workloads)
# reads parent_store.json off disk into a dict.
def _load_parent_store() -> dict:  # this function loads the parent store
    if PARENT_STORE_PATH.exists():
        return json.loads(PARENT_STORE_PATH.read_text())
    return {}

# writes the updated parent dict back to parent_store.json.
def _save_parent_store(store: dict) -> None: # this fucntion saves the loaded parent data
    PARENT_STORE_PATH.write_text(json.dumps(store))

#looks up one parent chunk's full text by id (used later, at generation time).
def get_parent(parent_id: str) -> Dict: # this returns the parent id
    return _load_parent_store().get(parent_id, {})


# Qdrant collection (dense + sparse vectors in one collection)
# Qdrant acts as the specialized search engine (vector database) for the small "child" chunks of text.
"""
Here is exactly what Qdrant does in this pipeline:

Sets up the search index (ensure_collection): It creates a collection configured for hybrid search—meaning it prepares storage for both dense vectors (for meaning/semantics) and sparse vectors (for exact keyword matching).

Stores the search points (qdrant.upsert): For every small snippet of text (child chunk), Qdrant stores:

  - The mathematical embeddings (vectors) generated from the text.

  - The chunk's text and metadata (payload).

  - A reference ID (parent_id) pointing back to the larger parent section stored in the JSON file.

creates the Qdrant collection (with dense + sparse named vector fields) if it doesn't already exist.
"""

def ensure_collection():
    existing = [c.name for c in qdrant.get_collections().collections]
    if settings.COLLECTION_NAME not in existing:
        qdrant.create_collection(
            collection_name=settings.COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(size=settings.EMBEDDING_DIM, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )


def list_sources() -> List[str]: #returns the deduplicated list of filenames currently indexed, read from the parent store.
    store = _load_parent_store()
    return sorted({p["source"] for p in store.values()})


# Full ingestion pipeline for one uploaded file
# the orchestrator: calls extract_text → build_parent_child_chunks → saves parents via _save_parent_store → embeds children (dense + sparse) → upserts them into Qdrant.
def index_document(file_path : str, source_name : str) -> Dict:
    ensure_collection()

    text = extract_text(file_path)
    parents, children = build_parent_child_chunks(text,source_name)

    # Persist parents
    store = _load_parent_store()
    for p in parents:
        store[p["parent_id"]] = p
    _save_parent_store(store)

    # Embed + upsert children
    child_texts = [c["text"] for c in children]
    dense_vecs = dense_embedder.embed_documents(child_texts)
    sparse_vecs = list(sparse_embedder.embed(child_texts))

    points = [
            models.PointStruct(
                id=children[i]["child_id"],
                vector={"dense": dense_vecs[i], "sparse": sparse_vecs[i].as_object()},
                payload={
                    "text": children[i]["text"],
                    "parent_id": children[i]["parent_id"],
                    "source": source_name,
                },
            )
            for i in range(len(children))
        ]
    if points:
        qdrant.upsert(collection_name=settings.COLLECTION_NAME, points=points)

    return {"source": source_name, "parents_indexed": len(parents), "children_indexed": len(children)}


def clear_all_documents() -> None:
    """Wipe everything: Qdrant vectors, parent store, and uploaded files."""
    # 1. Drop the Qdrant collection (all child-chunk vectors)
    existing = [c.name for c in qdrant.get_collections().collections]
    if settings.COLLECTION_NAME in existing:
        qdrant.delete_collection(settings.COLLECTION_NAME)

    # 2. Remove the parent chunk store
    if PARENT_STORE_PATH.exists():
        PARENT_STORE_PATH.unlink()

    # 3. Remove the uploaded raw files
    for f in Path(settings.UPLOAD_DIR).glob("*"):
        if f.suffix.lower() in {".pdf", ".txt"}:
            f.unlink()

    # 4. Recreate an empty collection so searches don't error
    ensure_collection()
