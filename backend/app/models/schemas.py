"""Pydantic models for API request/response schemas."""

from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime
from enum import Enum


class DocumentStatus(str, Enum):
    """Document processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ChunkInfo(BaseModel):
    """Information about a single chunk."""
    chunk_id: str
    content: str
    token_count: int
    sentence_count: int
    start_index: int
    end_index: int
    similarity_score: Optional[float] = None


class DocumentInfo(BaseModel):
    """Document metadata."""
    doc_id: str
    filename: str
    file_type: str
    file_size: int
    status: DocumentStatus
    chunk_count: int = 0
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class DocumentUploadResponse(BaseModel):
    """Response after document upload."""
    doc_id: str
    filename: str
    message: str
    status: DocumentStatus


class DocumentListResponse(BaseModel):
    """Response for document list."""
    documents: List[DocumentInfo]
    total: int


class ChunkListResponse(BaseModel):
    """Response for chunk list of a document."""
    doc_id: str
    filename: str
    chunks: List[ChunkInfo]
    total: int


class SearchRequest(BaseModel):
    """Search request schema."""
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_ids: Optional[List[str]] = None  # Filter by specific documents


class SearchResult(BaseModel):
    """Single search result."""
    chunk_id: str
    doc_id: str
    filename: str
    content: str
    chunk_index: int = 0
    score: float


class SearchResponse(BaseModel):
    """Search response schema."""
    query: str
    results: List[SearchResult]
    total: int


class ChatMessage(BaseModel):
    """Single chat message in history."""
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    """Chat request schema."""
    question: str = Field(..., min_length=1, max_length=2000)
    doc_ids: Optional[List[str]] = None  # Filter by specific documents
    top_k: int = Field(default=5, ge=1, le=20)
    stream: bool = False
    history: Optional[List[ChatMessage]] = None  # Previous conversation history
    history_summary: Optional[str] = None  # Summary of older history (beyond N rounds)


class ChatResponse(BaseModel):
    """Chat response schema."""
    question: str
    answer: str
    sources: List[SearchResult]
    history_summary: Optional[str] = None  # Updated summary for next request


class ChunkingConfig(BaseModel):
    """Configuration for semantic chunking."""
    max_chunk_size: int = Field(default=512, ge=64, le=2048)
    init_threshold: float = Field(default=0.8, ge=0.5, le=1.0)
    new_sentence_threshold: float = Field(default=0.85, ge=0.5, le=1.0)
    overlap_ratio: float = Field(default=0.2, ge=0.0, le=0.5)


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    milvus_connected: bool
    version: str = "1.0.0"


class ProgressMessage(BaseModel):
    """WebSocket progress message for async document processing."""
    doc_id: str
    filename: str
    status: Literal["pending", "processing", "completed", "failed"]
    stage: int = Field(..., ge=1, le=5, description="Processing stage 1-5")
    stage_name: str = Field(..., description="Human-readable stage name")
    progress: float = Field(..., ge=0, le=100, description="Overall progress 0-100")
    message: str = Field(default="", description="Status message")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    chunk_count: int = Field(default=0, description="Number of chunks created")


class AsyncUploadResponse(BaseModel):
    """Response for async document upload."""
    doc_id: str
    filename: str
    status: DocumentStatus = DocumentStatus.PENDING
    message: str = "文档已提交，正在后台处理"
    websocket_url: str = Field(..., description="WebSocket URL for progress updates")

