"""RAG "library": split text into chunks, embed them with OpenAI, store and search them in Pinecone.

main.py (the "front desk") calls ingest() from POST /ingest and search() from POST /ask.
"""

import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

# One model for both ingest and query: vectors from different models can't be compared.
# Fixed in code (not an env var) so it can't drift, and so it always matches the index dimension.
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
PRICE_EMBEDDING_PER_M = 0.02  # USD per 1M tokens for text-embedding-3-small

# Chunking, configurable via env vars. Size and overlap are in characters.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))  # shared between neighbouring chunks
TOP_K = int(os.getenv("TOP_K", "4"))  # how many chunks to retrieve per question

UPSERT_BATCH = 100  # vectors per Pinecone request (stays well under its 2 MB limit)

_index = None


def is_configured() -> bool:
    return bool(os.getenv("PINECONE_API_KEY") and os.getenv("PINECONE_INDEX_NAME"))


def _get_index():
    """Connect to the Pinecone index once, creating it (free serverless tier) if it doesn't exist."""
    global _index
    if _index is None:
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        name = os.environ["PINECONE_INDEX_NAME"]
        if not pc.has_index(name):
            pc.create_index(
                name=name,
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        _index = pc.Index(name)
    return _index


def health() -> dict:
    """Debug check: is Pinecone configured and reachable, and how many vectors are stored?"""
    if not is_configured():
        return {
            "pinecone": "not_configured",
            "detail": "Set PINECONE_API_KEY and PINECONE_INDEX_NAME.",
        }
    try:
        stats = _get_index().describe_index_stats()
    except Exception as e:  # report any connection/auth problem instead of crashing
        return {"pinecone": "error", "detail": f"{type(e).__name__}: {e}"}
    return {
        "pinecone": "ok",
        "index": os.environ["PINECONE_INDEX_NAME"],
        "dimension": stats.dimension,
        "vector_count": stats.total_vector_count,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


def chunk_text(text: str) -> list[str]:
    """Split text into ~CHUNK_SIZE-character pieces, preferring paragraph, then line, then word breaks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return [c for c in splitter.split_text(text) if c.strip()]


def embed(client: OpenAI, texts: list[str]) -> tuple[list[list[float]], int]:
    """Turn texts into vectors. Returns (vectors, tokens_used)."""
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data], resp.usage.total_tokens


def embedding_cost(tokens: int) -> float:
    return tokens * PRICE_EMBEDDING_PER_M / 1_000_000


def list_documents() -> list[dict]:
    """All stored documents with their chunk counts, from the vector IDs ('<document_id>#<chunk>')."""
    counts: dict[str, int] = {}
    for page in _get_index().list():
        ids = page if isinstance(page, list) else [v.id for v in page.vectors]
        for vid in ids:
            doc_id = vid.rsplit("#", 1)[0]
            counts[doc_id] = counts.get(doc_id, 0) + 1
    return [{"document_id": d, "chunks": n} for d, n in sorted(counts.items())]


def _delete_document(index, document_id: str) -> None:
    """Remove all chunks of a document (IDs are '<document_id>#<chunk_index>')."""
    for page in index.list(prefix=f"{document_id}#"):
        ids = page if isinstance(page, list) else [v.id for v in page.vectors]
        if ids:
            index.delete(ids=ids)


def ingest(
    client: OpenAI, text: str, document_id: str, source: str, extra_metadata: dict
) -> tuple[int, int]:
    """Chunk, embed and store a document. Returns (chunks_indexed, tokens_used).

    Re-ingesting the same document_id replaces its old chunks completely.
    """
    chunks = chunk_text(text)
    if not chunks:
        return 0, 0
    vectors, tokens = embed(client, chunks)

    index = _get_index()
    _delete_document(index, document_id)
    records = [
        {
            "id": f"{document_id}#{i}",
            "values": vec,
            "metadata": {
                **extra_metadata,
                "document_id": document_id,
                "chunk_index": i,
                "source": source,
                "text": chunk,  # stored so /ask can show the matching passage
            },
        }
        for i, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]
    for start in range(0, len(records), UPSERT_BATCH):
        index.upsert(vectors=records[start : start + UPSERT_BATCH])
    return len(chunks), tokens


import re  # noqa: E402

# Prompt-injection guard: text inside documents that tries to give orders to the AI.
INJECTION_PATTERN = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts)"
    r"|disregard (all |any |the )?(previous|prior|above|your) (instructions|rules)"
    r"|instructions? (for|to) the (ai|assistant|model)"
    r"|you are now\b|new system prompt|from now on,? (tell|say|answer)",
    re.IGNORECASE,
)


def is_suspicious(text: str) -> bool:
    """True if a passage looks like it is trying to instruct the AI (prompt injection)."""
    return bool(INJECTION_PATTERN.search(text))


def search(
    client: OpenAI, question: str, top_k: int = TOP_K, document_ids: list[str] | None = None
) -> tuple[list[dict], int]:
    """Find the chunks most similar to the question. Returns (matches, tokens_used).

    Scores are cosine similarity: closer to 1 means more similar.
    If document_ids is given, only chunks from those documents are searched
    (a Pinecone metadata filter, applied before ranking).
    """
    [vector], tokens = embed(client, [question])
    query = {"vector": vector, "top_k": top_k, "include_metadata": True}
    if document_ids:
        query["filter"] = {"document_id": {"$in": list(document_ids)}}
    result = _get_index().query(**query)
    matches = [
        {
            "text": m.metadata["text"],
            "source": m.metadata.get("source", "unknown"),
            "document_id": m.metadata.get("document_id", ""),
            "chunk_index": int(m.metadata.get("chunk_index", 0)),
            "score": round(float(m.score), 3),
            "suspicious": is_suspicious(m.metadata["text"]),
        }
        for m in result.matches
        if m.metadata and "text" in m.metadata
    ]
    return matches, tokens
