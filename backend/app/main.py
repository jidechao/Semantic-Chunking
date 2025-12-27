"""FastAPI application entry point."""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api.routes import documents, search, chat, websocket
from app.db.milvus_client import MilvusClient
from app.db.vector_store import rebuild_document_store_from_milvus
from app.models.schemas import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    os.makedirs(settings.upload_dir, exist_ok=True)
    
    # Initialize Milvus connection
    milvus_client = MilvusClient()
    app.state.milvus_client = milvus_client
    
    try:
        milvus_client.connect()
        milvus_client.create_collection_if_not_exists()
        print("[OK] Milvus connected and collection ready")
        
        # Rebuild document metadata from Milvus (persistence fix)
        collection = milvus_client.get_collection()
        if collection:
            doc_count = rebuild_document_store_from_milvus(collection)
            print(f"[OK] Document store restored: {doc_count} documents")
    except Exception as e:
        print(f"[ERROR] Milvus connection failed: {e}")
    
    yield
    
    # Shutdown
    try:
        milvus_client.disconnect()
        print("[OK] Milvus disconnected")
    except Exception:
        pass


app = FastAPI(
    title="Semantic Chunking RAG API",
    description="基于先Embedding再Chunking的语义分块RAG系统",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(documents.router, prefix="/api/documents", tags=["Documents"])
app.include_router(search.router, prefix="/api/search", tags=["Search"])
app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])
app.include_router(websocket.router, prefix="/ws", tags=["WebSocket"])


@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    milvus_connected = False
    try:
        if hasattr(app.state, 'milvus_client'):
            milvus_connected = app.state.milvus_client.is_connected()
    except Exception:
        pass
    
    return HealthResponse(
        status="healthy" if milvus_connected else "degraded",
        milvus_connected=milvus_connected,
        version="1.0.0"
    )


@app.get("/api/health", response_model=HealthResponse)
async def api_health_check():
    """API health check endpoint."""
    return await health_check()

