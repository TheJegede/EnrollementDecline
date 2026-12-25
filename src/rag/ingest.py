"""RAG ingestion pipeline — Phase 4.

Walk data/corpus/ markdown files, chunk, embed, persist to ChromaDB at data/vector_db/.
Repeated text is stored once. Safe to re-run: skips chunks already in the store and
removes those no longer in the corpus.
Also exports a FAISS pickle as Streamlit Cloud fallback.
"""
from __future__ import annotations

import hashlib
import pickle
import re
from pathlib import Path
from urllib.parse import unquote

import chromadb
import faiss
import numpy as np

from src.rag.embedding import EMBEDDING_DIM, chunk_documents, embed_texts
from src.utils import CORPUS_DIR, VECTOR_DB_DIR

COLLECTION_NAME = "admissions_corpus"
BATCH_SIZE = 256


def _get_client(vector_db_dir: Path) -> chromadb.PersistentClient:
    vector_db_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(vector_db_dir))


def _get_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        # the default search_ef of 10 in chromadb 0.5 misses some of the closest chunks
        metadata={"hnsw:space": "cosine", "hnsw:search_ef": 200, "hnsw:construction_ef": 200},
    )


def _source_preference(meta: dict) -> tuple:
    """Sort key: which address to cite when several pages share the same text."""
    source = meta["source"]
    return (not source.startswith("https"), "?" in source, len(source), source)


def drop_repeats(chunks: list[str], metas: list[dict]) -> tuple[list[str], list[dict]]:
    """Keep the first copy of each chunk, ignoring the '# Source:' line each page starts with."""
    first: dict[str, tuple[str, dict]] = {}
    for chunk, meta in zip(chunks, metas):
        first.setdefault(re.sub(r"\A# Source: .*\n+", "", chunk), (chunk, meta))
    return [c for c, _ in first.values()], [m for _, m in first.values()]


def ingest_corpus(
    corpus_dir: Path | None = None,
    vector_db_dir: Path | None = None,
    reset: bool = False,
) -> int:
    """Ingest all markdown files from corpus_dir into ChromaDB. Returns total chunk count."""
    corpus_dir = Path(corpus_dir or CORPUS_DIR)
    vector_db_dir = Path(vector_db_dir or VECTOR_DB_DIR)

    client = _get_client(vector_db_dir)

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print("Existing collection deleted.")
        except Exception:
            pass

    collection = _get_collection(client)
    existing_ids = set(collection.get(include=[])["ids"])

    md_files = sorted(corpus_dir.glob("*.md"))
    texts, metas = [], []
    for path in md_files:
        content = path.read_text(encoding="utf-8", errors="ignore").strip()
        if len(content) < 200:
            continue
        source = unquote(path.stem)
        texts.append(content)
        metas.append({"source": source, "filename": path.name})

    print(f"Loaded {len(texts)} documents from corpus.")
    if not texts:
        print("Nothing to ingest — store left unchanged.")
        return len(existing_ids)

    docs = sorted(zip(texts, metas), key=lambda doc: _source_preference(doc[1]))
    all_chunks, all_metas = chunk_documents([t for t, _ in docs], [m for _, m in docs])
    chunks, chunk_metas = drop_repeats(all_chunks, all_metas)
    print(f"Split into {len(all_chunks)} chunks, {len(chunks)} after removing repeats.")

    new_chunks, new_metas, new_ids = [], [], []
    current_ids = set()
    for chunk, meta in zip(chunks, chunk_metas):
        chunk_id = hashlib.md5(
            (meta.get("source", "") + "|" + str(meta.get("chunk_index", 0)) + "|" + chunk[:80]).encode()
        ).hexdigest()
        current_ids.add(chunk_id)
        if chunk_id not in existing_ids:
            new_chunks.append(chunk)
            new_metas.append(meta)
            new_ids.append(chunk_id)

    stale_ids = existing_ids - current_ids
    if stale_ids:
        collection.delete(ids=list(stale_ids))
        print(f"Removed {len(stale_ids)} old or repeated chunks.")

    if not new_chunks and not stale_ids:
        total = len(existing_ids)
        print(f"Already up to date — {total} chunks in store.")
        return total

    for i in range(0, len(new_chunks), BATCH_SIZE):
        b_chunks = new_chunks[i : i + BATCH_SIZE]
        b_metas = new_metas[i : i + BATCH_SIZE]
        b_ids = new_ids[i : i + BATCH_SIZE]
        b_embeddings = embed_texts(b_chunks)
        collection.add(
            ids=b_ids,
            documents=b_chunks,
            embeddings=b_embeddings,
            metadatas=b_metas,
        )
        print(f"  Batch {i // BATCH_SIZE + 1}: added {len(b_chunks)} chunks.")

    total = len(current_ids)
    print(f"Done. Total chunks in store: {total}")

    export_faiss(collection, vector_db_dir)
    return total


def export_faiss(
    collection: chromadb.Collection | None = None,
    vector_db_dir: Path | None = None,
) -> None:
    """Export ChromaDB collection to FAISS flat-IP index + metadata pickle."""
    vector_db_dir = Path(vector_db_dir or VECTOR_DB_DIR)

    if collection is None:
        client = _get_client(vector_db_dir)
        collection = _get_collection(client)

    result = collection.get(include=["documents", "embeddings", "metadatas"])
    docs = result["documents"]
    embeddings = result["embeddings"]
    metas = result["metadatas"]

    if not docs:
        print("Collection empty — skipping FAISS export.")
        return

    mat = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(mat)

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(mat)

    faiss.write_index(index, str(vector_db_dir / "faiss.index"))
    with open(vector_db_dir / "faiss_meta.pkl", "wb") as f:
        pickle.dump(
            {"texts": docs, "sources": [m.get("source", "") for m in metas]}, f
        )
    print(f"FAISS index exported: {index.ntotal} vectors.")


if __name__ == "__main__":
    ingest_corpus()
