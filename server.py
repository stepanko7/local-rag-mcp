"""Local RAG MCP server backed by Qdrant and a BGE-M3 FastAPI embedding service.

The MCP server is exposed over Streamable HTTP, mounted on a FastAPI app:
    GET  /health   -> service health check
    /mcp           -> MCP Streamable HTTP endpoint

Run with:
    uvicorn server:app --host 0.0.0.0 --port 8007
    # or: uv run local-rag-mcp

Environment variables:
    BGE_M3_URL          Base URL of the BGE-M3 service (default: http://localhost:7997)
    QDRANT_URL          Qdrant URL (default: http://localhost:6333)
    QDRANT_READ_ONLY_API_KEY  Optional read-only Qdrant API key (preferred; server only reads)
    QDRANT_API_KEY      Optional Qdrant API key (fallback if no read-only key is set)
    QDRANT_COLLECTION   Collection name (default: local_docs_rag_bgem3)
    BGE_M3_TIMEOUT      Embedding request timeout in seconds (default: 120)
    HOST                Bind host for `local-rag-mcp` (default: 0.0.0.0)
    PORT                Bind port for `local-rag-mcp` (default: 8007)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import httpx
import uvicorn
from fastapi import FastAPI
from fastmcp import Context, FastMCP
from pydantic import Field
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    Prefetch,
    Range,
    SparseVector,
)

DEFAULT_BGE_M3_URL = "http://localhost:7997"
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION_NAME = "local_docs_rag_bgem3"
DEFAULT_TOP_K = 5
MAX_TOP_K = 50
DEFAULT_TIMEOUT = 120.0

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


@dataclass(frozen=True)
class Settings:
    bge_m3_url: str
    qdrant_url: str
    qdrant_api_key: str | None
    collection_name: str
    embedding_timeout: float

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            bge_m3_url=os.getenv("BGE_M3_URL", DEFAULT_BGE_M3_URL).rstrip("/"),
            qdrant_url=os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL),
            # The MCP server is read-only, so prefer the least-privilege key.
            qdrant_api_key=(
                os.getenv("QDRANT_READ_ONLY_API_KEY")
                or os.getenv("QDRANT_API_KEY")
                or None
            ),
            collection_name=os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION_NAME),
            embedding_timeout=float(
                os.getenv("BGE_M3_TIMEOUT", str(DEFAULT_TIMEOUT))
            ),
        )


@dataclass
class AppContext:
    settings: Settings
    http: httpx.AsyncClient
    qdrant: AsyncQdrantClient


@asynccontextmanager
async def lifespan(_server: FastMCP):
    settings = Settings.from_env()
    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        prefer_grpc=True,
    )
    async with httpx.AsyncClient(
        base_url=settings.bge_m3_url,
        timeout=settings.embedding_timeout,
    ) as http:
        try:
            yield {"app": AppContext(settings=settings, http=http, qdrant=qdrant)}
        finally:
            await qdrant.close()


server = FastMCP(
    name="local-rag-mcp",
    instructions=(
        "You have access to a local technical book and document knowledge base. "
        "Workflow: (1) Call `list_sources` if you need to check what files exist "
        "or get exact `source` paths. (2) Call `search_knowledge_base` with "
        "specific technical keywords or query. (3) If a relevant chunk cuts off "
        "mid-explanation or mid-code block, call `get_surrounding_chunks` using "
        "that chunk's `source` and `chunk_index` rather than running duplicate "
        "searches. Always cite the `source` filename and `page` number when "
        "answering."
    ),
    lifespan=lifespan,
)


def _app(ctx: Context) -> AppContext:
    return ctx.lifespan_context["app"]


async def _embed_query(app: AppContext, query: str) -> tuple[list[float], SparseVector]:
    try:
        response = await app.http.post(
            "/embeddings",
            json={
                "input": [query],
                "return_dense": True,
                "return_sparse": True,
                "return_colbert": False,
            },
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"BGE-M3 embedding request failed: {exc}") from exc

    try:
        item = response.json()["data"][0]
        dense = [float(v) for v in item["dense"]]
        sparse_data = item["sparse"]
        sparse = SparseVector(
            indices=[int(i) for i in sparse_data["indices"]],
            values=[float(v) for v in sparse_data["values"]],
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "BGE-M3 service returned an unexpected /embeddings response"
        ) from exc

    return dense, sparse


async def _ensure_collection(app: AppContext) -> None:
    collection = app.settings.collection_name
    if not await app.qdrant.collection_exists(collection):
        raise RuntimeError(
            f"Qdrant collection '{collection}' does not exist. "
            "Run `localrag --ingest` to index documents first."
        )


def _chunk_text(payload: dict[str, Any]) -> str:
    """Extract chunk text from a Qdrant payload.

    The localRAG index stores chunks in `page_content` (LangChain convention);
    `text` is accepted as a fallback for other ingestion pipelines.
    """
    return payload.get("page_content") or payload.get("text") or ""


@server.tool
async def search_knowledge_base(
    query: Annotated[
        str,
        Field(
            description=(
                "Natural language question or specific technical "
                "keywords/symbols to search for (e.g., 'LangGraph checkpoint "
                "persistence' or 'FFTW plan execution')."
            )
        ),
    ],
    ctx: Context,
    top_k: Annotated[
        int,
        Field(
            default=DEFAULT_TOP_K,
            ge=1,
            le=MAX_TOP_K,
            description=(
                "Number of top matching chunks to return. Use 5 for focused "
                "questions, 8-12 for broad comparisons."
            ),
        ),
    ] = DEFAULT_TOP_K,
    source: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Optional exact `source` path to restrict search to one "
                "document. Must match a `source` value returned by "
                "`list_sources`. Leave null to search all documents."
            ),
        ),
    ] = None,
) -> list[dict[str, Any]]:
    """Perform hybrid dense + sparse search across indexed documents.

    Dense BGE-M3 embeddings and sparse lexical weights are queried in parallel
    and fused with Reciprocal Rank Fusion (RRF) by Qdrant.

    WHEN TO USE:
    - Primary tool for finding facts, explanations, formulas, or code examples
      in the knowledge base.
    - Each returned item includes `source`, `page`, `chunk_index`, `score`, and
      `text`.
    - If a returned `text` snippet is incomplete at the start or end, pass its
      `source` and `chunk_index` to `get_surrounding_chunks`.
    """
    query = query.strip()
    if not query:
        raise ValueError("query must not be empty")

    app = _app(ctx)
    await _ensure_collection(app)
    dense, sparse = await _embed_query(app, query)

    query_filter = (
        Filter(
            must=[
                FieldCondition(
                    key="metadata.source",
                    match=MatchValue(value=source),
                )
            ]
        )
        if source
        else None
    )

    result = await app.qdrant.query_points(
        collection_name=app.settings.collection_name,
        prefetch=[
            Prefetch(
                using=DENSE_VECTOR_NAME,
                query=dense,
                filter=query_filter,
                limit=top_k,
            ),
            Prefetch(
                using=SPARSE_VECTOR_NAME,
                query=sparse,
                filter=query_filter,
                limit=top_k,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    )

    hits: list[dict[str, Any]] = []
    for point in result.points:
        payload = point.payload or {}
        metadata = payload.get("metadata") or {}
        hits.append(
            {
                "text": _chunk_text(payload),
                "score": float(point.score),
                "source": metadata.get("source"),
                "page": metadata.get("page"),
                "chunk_index": metadata.get("chunk_index"),
            }
        )
    return hits


def find_overlap_kmp(merged: str, nxt: str, min_overlap: int = 20) -> int:
    """Return the longest suffix of `merged` matching a prefix of `nxt`.

    Uses the Knuth-Morris-Pratt prefix function so the overlap is found in
    O(len(nxt)) time instead of repeatedly slicing and comparing strings.

    Args:
        merged: Text accumulated so far.
        nxt: Next chunk to append.
        min_overlap: Minimum overlap length to accept; shorter matches return 0.

    Returns:
        Overlap length in characters, or 0 if no overlap of at least
        `min_overlap` characters exists.
    """
    if not merged or not nxt:
        return 0

    # Only the tail of `merged` up to len(nxt) can possibly overlap the prefix
    # of `nxt`; anything earlier is too far away to match a full prefix.
    tail = merged[-len(nxt):]
    if len(tail) < min_overlap:
        return 0

    # Build the KMP prefix table for `nxt + sentinel + tail`. The sentinel
    # (NUL) does not occur in normal text, so a prefix match cannot cross the
    # boundary from `tail` back into `nxt`. The final prefix-table value is
    # therefore the longest prefix of `nxt` that is also a suffix of `tail`.
    combined = nxt + "\x00" + tail
    lps = [0] * len(combined)

    j = 0
    for i in range(1, len(combined)):
        # Fall back along the prefix chain until characters match.
        while j > 0 and combined[i] != combined[j]:
            j = lps[j - 1]
        if combined[i] == combined[j]:
            j += 1
        lps[i] = j

    overlap = lps[-1]
    return overlap if overlap >= min_overlap else 0


def stitch_overlapping_chunks(chunks: list[str], min_overlap: int = 20) -> str:
    """Merge consecutive overlapping chunks into one continuous passage.

    Overlapping chunks from the text splitter are de-duplicated using KMP
    overlap detection. Chunks that do not overlap by at least `min_overlap`
    characters are joined with a blank line.
    """
    if not chunks:
        return ""

    merged = chunks[0]
    for nxt in chunks[1:]:
        overlap = find_overlap_kmp(merged, nxt, min_overlap)
        if overlap > 0:
            # Skip the duplicated prefix already present at the end of `merged`.
            merged += nxt[overlap:]
        else:
            merged += "\n\n" + nxt

    return merged


@server.tool
async def get_surrounding_chunks(
    source: Annotated[
        str,
        Field(
            description=(
                "Exact `source` path from a `search_knowledge_base` result or "
                "`list_sources`."
            )
        ),
    ],
    chunk_index: Annotated[
        int,
        Field(
            ge=0,
            description=(
                "The `chunk_index` of the target chunk returned by "
                "`search_knowledge_base`."
            ),
        ),
    ],
    ctx: Context,
    window: Annotated[
        int,
        Field(
            default=2,
            ge=0,
            le=100,
            description=(
                "Number of chunks to fetch before AND after `chunk_index` "
                "(e.g., window=2 returns up to 5 stitched chunks)."
            ),
        ),
    ] = 2,
) -> dict[str, Any]:
    """Retrieve and stitch adjacent chunks around a chunk into one passage.

    Overlapping chunk boundaries are merged using KMP overlap detection so
    duplicated text is not repeated.

    WHEN TO USE:
    - Use immediately after `search_knowledge_base` when a relevant chunk
      starts or ends mid-sentence, mid-proof, or mid-code block.
    - Prefer this over running multiple similar search queries to reconstruct
      a single section.
    """
    app = _app(ctx)
    await _ensure_collection(app)

    chunk_range = Range(
        gte=max(0, chunk_index - window),
        lte=chunk_index + window,
    )
    points, _ = await app.qdrant.scroll(
        collection_name=app.settings.collection_name,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="metadata.source",
                    match=MatchValue(value=source),
                ),
                FieldCondition(
                    key="metadata.chunk_index",
                    range=chunk_range,
                ),
            ]
        ),
        limit=(window * 2) + 1,
        with_payload=True,
        with_vectors=False,
    )

    # `scroll` does not guarantee ordering, so sort by chunk index before
    # stitching the passage back together in document order.
    payloads = sorted(
        (point.payload or {} for point in points),
        key=lambda payload: (payload.get("metadata") or {}).get("chunk_index", 0),
    )
    if not payloads:
        return {
            "error": (
                f"No chunks found for source={source!r} in range "
                f"{chunk_range.gte}-{chunk_range.lte}"
            )
        }

    chunks = [_chunk_text(payload) for payload in payloads]
    pages = sorted(
        {
            metadata["page"]
            for payload in payloads
            if (metadata := payload.get("metadata") or {}).get("page") is not None
        }
    )
    first_index = (payloads[0].get("metadata") or {}).get("chunk_index")
    last_index = (payloads[-1].get("metadata") or {}).get("chunk_index")

    return {
        "source": source,
        "chunk_range": f"{first_index}-{last_index}",
        "pages": pages,
        "merged_text": stitch_overlapping_chunks(chunks),
    }


@server.tool
async def list_sources(ctx: Context) -> list[dict[str, Any]]:
    """List all indexed documents with their chunk counts.

    Returns exact `source` values that can be passed to
    `search_knowledge_base(source=...)` or `get_surrounding_chunks`.

    WHEN TO USE:
    - Call this first when you do not know which books or files are in the
      database.
    - Call this before passing `source` to `search_knowledge_base` so you use
      an exact, valid source path.
    - Do NOT guess filenames; always verify them here.
    """
    app = _app(ctx)
    await _ensure_collection(app)

    facet = await app.qdrant.facet(
        collection_name=app.settings.collection_name,
        key="metadata.source",
        limit=100_000,
    )
    return sorted(
        (
            {"source": str(hit.value), "chunks": int(hit.count)}
            for hit in facet.hits
        ),
        key=lambda item: item["source"],
    )


# Streamable HTTP MCP app, mounted on FastAPI at `/mcp`.
# FastAPI uses the MCP app's lifespan so the MCP session manager and our
# embedding/Qdrant clients start and shut down together.
mcp_app = server.http_app(path="/mcp")
app = FastAPI(
    title="Local RAG MCP Service",
    description="MCP server exposing hybrid dense + sparse retrieval over a local Qdrant index.",
    lifespan=mcp_app.lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    """Basic liveness check for container/orchestrator probes."""
    return {"status": "ok"}


app.mount("/", mcp_app)


def main() -> None:
    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8007")),
    )


if __name__ == "__main__":
    main()
