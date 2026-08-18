"""Incrementally ingest PDF files from ./data into a persistent FAISS index."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
INDEX_DIR = Path(os.getenv("FAISS_INDEX_DIR", BASE_DIR / "faiss_index"))
MANIFEST_PATH = INDEX_DIR / "manifest.json"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {"version": 1, "embedding_model": EMBEDDING_MODEL, "files": {}}
    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    saved_config = (
        manifest.get("embedding_model"),
        manifest.get("chunk_size", CHUNK_SIZE),
        manifest.get("chunk_overlap", CHUNK_OVERLAP),
    )
    current_config = (EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP)
    if saved_config != current_config:
        raise RuntimeError(
            "Embedding or chunking settings differ from the saved index. "
            f"Saved: {saved_config}; current: {current_config}. "
            "Delete faiss_index/ to rebuild it with the new settings."
        )
    return manifest


def load_vectorstore(embeddings: OpenAIEmbeddings) -> FAISS | None:
    if not (INDEX_DIR / "index.faiss").exists():
        return None
    return FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        # The pickle belongs to this locally created index. Never load an index
        # directory received from an untrusted source.
        allow_dangerous_deserialization=True,
    )


def split_pdf(path: Path, source: str):
    pages = PyPDFLoader(str(path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    for chunk_number, chunk in enumerate(chunks):
        chunk.metadata.update(
            {
                "source": source,
                "filename": path.name,
                "chunk": chunk_number,
            }
        )
    return chunks


def chunk_ids(source: str, file_hash: str, count: int) -> list[str]:
    return [
        hashlib.sha256(f"{source}:{file_hash}:{number}".encode()).hexdigest()
        for number in range(count)
    ]


def main() -> int:
    if not os.getenv("OPENAI_API_KEY"):
        logging.error("OPENAI_API_KEY is missing. Add it to .env or the environment.")
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(DATA_DIR.rglob("*.pdf"))
    current = {
        path.relative_to(DATA_DIR).as_posix(): {"path": path, "sha256": sha256_file(path)}
        for path in pdf_files
    }

    # The manifest is the source of truth for incremental IDs. If it is missing
    # while FAISS files remain, the index cannot be updated safely: rebuilding
    # prevents duplicate deterministic IDs and stale chunks.
    index_exists = (INDEX_DIR / "index.faiss").exists() or (INDEX_DIR / "index.pkl").exists()
    if index_exists and not MANIFEST_PATH.exists():
        logging.warning("manifest.json is missing while FAISS files exist; rebuilding the index.")
        (INDEX_DIR / "index.faiss").unlink(missing_ok=True)
        (INDEX_DIR / "index.pkl").unlink(missing_ok=True)

    manifest = load_manifest()
    previous: dict[str, Any] = manifest.get("files", {})
    changed = {
        source
        for source, item in current.items()
        if source not in previous or previous[source].get("sha256") != item["sha256"]
    }
    removed = set(previous) - set(current)

    if not changed and not removed:
        logging.info("Index is up to date: %d PDF file(s).", len(current))
        return 0

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = load_vectorstore(embeddings)

    stale_ids = [
        chunk_id
        for source in sorted(changed | removed)
        for chunk_id in previous.get(source, {}).get("chunk_ids", [])
    ]
    if vectorstore is not None and stale_ids:
        vectorstore.delete(ids=stale_ids)

    next_files = {
        source: item for source, item in previous.items() if source not in changed | removed
    }
    added_chunks = 0
    for source in sorted(changed):
        item = current[source]
        documents = split_pdf(item["path"], source)
        ids = chunk_ids(source, item["sha256"], len(documents))
        if documents:
            if vectorstore is None:
                vectorstore = FAISS.from_documents(documents, embeddings, ids=ids)
            else:
                vectorstore.add_documents(documents, ids=ids)
        next_files[source] = {
            "sha256": item["sha256"],
            "chunk_ids": ids,
            "chunks": len(documents),
        }
        added_chunks += len(documents)
        logging.info("Processed %s: %d chunk(s).", source, len(documents))

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if vectorstore is not None:
        vectorstore.save_local(str(INDEX_DIR))
    elif (INDEX_DIR / "index.faiss").exists():
        # This case only occurs when every indexed document was removed.
        (INDEX_DIR / "index.faiss").unlink()
        (INDEX_DIR / "index.pkl").unlink(missing_ok=True)

    manifest = {
        "version": 1,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "files": next_files,
    }
    with MANIFEST_PATH.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    logging.info(
        "Done: %d new/changed file(s), %d removed, %d embedded chunk(s).",
        len(changed),
        len(removed),
        added_chunks,
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        sys.exit(main())
    except Exception:
        logging.exception("Ingestion failed")
        sys.exit(1)