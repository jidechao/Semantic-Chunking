"""Search API routes.

Performance optimized with dependency injection and async API calls.
"""

from fastapi import APIRouter, Depends, HTTPException, Request

from app.models.schemas import SearchRequest, SearchResponse
from app.core.embedding import QwenEmbedding
from app.core.dependencies import get_embedding_client
from app.db.vector_store import VectorStore


router = APIRouter()


@router.post("", response_model=SearchResponse)
async def search_documents(
    request: Request, 
    search_request: SearchRequest,
    embedding_client: QwenEmbedding = Depends(get_embedding_client)
):
    """
    Search for relevant document chunks.
    
    Uses semantic search to find the most relevant chunks based on the query.
    Uses dependency injection for singleton embedding client.
    Uses async embedding to avoid blocking the event loop.
    """
    try:
        # Generate query embedding (async)
        query_embedding = await embedding_client.embed_query_async(search_request.query)
        
        # Search in vector store
        milvus_client = request.app.state.milvus_client
        vector_store = VectorStore(milvus_client)
        
        results = vector_store.search(
            query_embedding=query_embedding.tolist(),
            top_k=search_request.top_k,
            doc_ids=search_request.doc_ids
        )
        
        return SearchResponse(
            query=search_request.query,
            results=results,
            total=len(results)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

