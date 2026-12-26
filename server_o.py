import httpx
from fastapi import FastAPI
from fastmcp import FastMCP
from qdrant_client import AsyncQdrantClient, models
from pydantic import Field
from typing import Annotated

# 1. Initialize FastMCP
mcp = FastMCP(
    name="LocalRAG",
    instructions=(
        "You have access to a local technical book and document knowledge base. "
        "Workflow: (1) Call `list_documents` if you need to check what files exist or get exact `source` names. "
        "(2) Call `search_knowledge_base` with specific technical keywords. "
        "(3) If a relevant chunk cuts off mid-explanation or mid-code block, call `get_surrounding_chunks` "
        "using that chunk's `source` and `chunk_index` rather than running duplicate searches. "
        "Always cite the `source` filename and `page` number when answering."
    ),
)

# 2. Initialize async clients for Qdrant and your local embedding endpoint
qdrant = AsyncQdrantClient(url="http://localhost:6333")
COLLECTION_NAME = "local_docs_rag_bgem3"
EMBED_URL = "http://localhost:7997/embeddings"


async def get_query_embeddings(text: str) -> dict:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            EMBED_URL,
            json={"input": [text], "return_dense": True, "return_sparse": True},
        )
        resp.raise_for_status()
        return resp.json()["data"][0]


@mcp.tool()
async def list_documents() -> list[dict]:
    """
    List all indexed documents in the local RAG database along with their chunk counts.

    WHEN TO USE:
    - Call this FIRST when you do not know which books or files are in the database.
    - Call this before passing `source_filter` to `search_knowledge_base` so you use an exact, valid filename.
    - Do NOT guess filenames; always verify them here.
    """
    facets = await qdrant.facet(
        collection_name=COLLECTION_NAME,
        key="source",
        limit=100,
    )
    return [{"source": hit.value, "chunk_count": hit.count} for hit in facets.hits]


@mcp.tool()
async def search_knowledge_base(
    query: Annotated[
        str,
        Field(
            description=(
                "Natural language question or specific technical keywords/symbols to search for "
                "(e.g., 'LangGraph checkpoint persistence' or 'FFTW plan execution')."
            )
        ),
    ],
    limit: Annotated[
        int,
        Field(
            default=5,
            ge=1,
            le=15,
            description="Number of top matching chunks to return. Use 5 for focused questions, 8-12 for broad comparisons.",
        ),
    ] = 5,
    source_filter: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "Optional exact `source` string (e.g., 'python_concurrency.pdf') to restrict search to one document. "
                "Must match a `source` value returned by `list_documents`. Leave null to search all documents."
            ),
        ),
    ] = None,
) -> list[dict]:
    """
    Perform hybrid semantic + keyword search across indexed books and documents.

    WHEN TO USE:
    - Primary tool for finding facts, explanations, formulas, or code examples in the knowledge base.
    - Each returned item includes `source`, `page`, `chunk_index`, and `text`.
    - If a returned `text` snippet is incomplete at the start or end, pass its `source` and `chunk_index` to `get_surrounding_chunks`.
    """
    emb = await get_query_embeddings(query)

    query_filter = None
    if source_filter:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=source_filter),
                )
            ]
        )

    results = await qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=emb["dense"],
                using="dense",
                limit=limit * 2,
                filter=query_filter,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=emb["sparse"]["indices"],
                    values=emb["sparse"]["values"],
                ),
                using="sparse",
                limit=limit * 2,
                filter=query_filter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    )

    return [
        {
            "score": round(point.score, 4),
            "source": (point.payload or {}).get("source"),
            "page": (point.payload or {}).get("page"),
            "chunk_index": (point.payload or {}).get("chunk_index"),
            "text": (point.payload or {}).get("page_content")
            or (point.payload or {}).get("text"),
        }
        for point in results.points
    ]


@mcp.tool()
async def get_surrounding_chunks(
    source: Annotated[
        str,
        Field(description="Exact `source` filename from a `search_knowledge_base` result."),
    ],
    chunk_index: Annotated[
        int,
        Field(ge=0, description="The `chunk_index` of the target chunk returned by `search_knowledge_base`."),
    ],
    window: Annotated[
        int,
        Field(
            default=2,
            ge=1,
            le=100,
            description="Number of chunks to fetch before AND after `chunk_index` (e.g., window=2 returns up to 5 stitched chunks).",
        ),
    ] = 2,
) -> dict:
    """
    Retrieve and stitch adjacent chunks before and after a specific `chunk_index` into one continuous passage.

    WHEN TO USE:
    - Use this immediately after `search_knowledge_base` when a relevant chunk starts or ends mid-sentence, mid-proof, or mid-code block.
    - Prefer this over running multiple similar search queries to reconstruct a single section.
    """
    points, _ = await qdrant.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(key="source", match=models.MatchValue(value=source)),
                models.FieldCondition(
                    key="chunk_index",
                    range=models.Range(
                        gte=max(0, chunk_index - window),
                        lte=chunk_index + window,
                    ),
                ),
            ]
        ),
        limit=(window * 2) + 1,
        with_payload=True,
    )

    sorted_points = sorted(points, key=lambda p: (p.payload or {}).get("chunk_index", 0))
    if not sorted_points:
        return {"error": "No chunks found"}

    texts = [
        (p.payload or {}).get("page_content") or (p.payload or {}).get("text", "")
        for p in sorted_points
    ]
    pages = sorted({p.payload.get("page") for p in sorted_points if p.payload.get("page") is not None})

    return {
        "source": source,
        "chunk_range": f"{sorted_points[0].payload.get('chunk_index')}-{sorted_points[-1].payload.get('chunk_index')}",
        "pages": pages,
        "merged_text": stitch_overlapping_chunks(texts),
    }

# @mcp.tool()
# async def get_surrounding_chunks(
#     source: str,
#     chunk_index: int,
#     window: int = 2,
# ) -> list[dict]:
#     """Fetch adjacent chunks before and after a specific chunk_index in a document."""
#     points, _ = await qdrant.scroll(
#         collection_name=COLLECTION_NAME,
#         scroll_filter=models.Filter(
#             must=[
#                 models.FieldCondition(key="source", match=models.MatchValue(value=source)),
#                 models.FieldCondition(
#                     key="chunk_index",
#                     range=models.Range(
#                         gte=max(0, chunk_index - window),
#                         lte=chunk_index + window,
#                     ),
#                 ),
#             ]
#         ),
#         limit=(window * 2) + 1,
#         with_payload=True,
#     )
#
#     sorted_points = sorted(points, key=lambda p: (p.payload or {}).get("chunk_index", 0))
#     return [
#         {
#             "chunk_index": p.payload.get("chunk_index"),
#             "page": p.payload.get("page"),
#             "text": p.payload.get("page_content") or p.payload.get("text"),
#         }
#         for p in sorted_points
#     ]



def find_overlap_kmp(merged: str, nxt: str, min_overlap: int = 20) -> int:
    """Find the longest suffix of `merged` matching a prefix of `nxt` in O(len(nxt)) time using KMP (Knuth-Morris-Pratt)."""
    # Only the tail of `merged` up to len(nxt) can possibly overlap
    tail = merged[-len(nxt):]
    if len(tail) < min_overlap:
        return 0

    # Combine with a sentinel char that never appears in normal text
    combined = nxt + "\x00" + tail
    lps = [0] * len(combined)

    # Standard KMP prefix-function build
    j = 0
    for i in range(1, len(combined)):
        while j > 0 and combined[i] != combined[j]:
            j = lps[j - 1]
        if combined[i] == combined[j]:
            j += 1
        lps[i] = j

    overlap = lps[-1]
    return overlap if overlap >= min_overlap else 0


def stitch_overlapping_chunks(chunks: list[str], min_overlap: int = 20) -> str:
    if not chunks:
        return ""

    merged = chunks[0]
    for nxt in chunks[1:]:
        overlap = find_overlap_kmp(merged, nxt, min_overlap)
        if overlap > 0:
            merged += nxt[overlap:]
        else:
            merged += "\n\n" + nxt

    return merged



# 3. Create the Streamable HTTP ASGI app and mount it onto FastAPI
mcp_app = mcp.http_app(path="/")
app = FastAPI(title="Local RAG MCP Service", lifespan=mcp_app.lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


# Exposes the MCP server at http://localhost:8000/mcp
app.mount("/mcp", mcp_app)

