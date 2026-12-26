
from fastmcp import FastMCP
from pydantic import Field
from typing import Annotated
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

@mcp.tool()
async def list_documents() -> list[dict]:
    """
    List all indexed documents in the local RAG database along with their chunk counts.

    WHEN TO USE:
    - Call this FIRST when you do not know which books or files are in the database.
    - Call this before passing `source_filter` to `search_knowledge_base` so you use an exact, valid filename.
    - Do NOT guess filenames; always verify them here.
    """
    ...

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
    ...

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
    ...

