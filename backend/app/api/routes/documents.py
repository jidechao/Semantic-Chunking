"""Document management API routes."""

import os
import asyncio
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Request, Form, BackgroundTasks
from fastapi.responses import FileResponse
import aiofiles

from app.config import settings
from app.models.schemas import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentInfo,
    DocumentStatus,
    ChunkListResponse,
    ChunkInfo,
    ChunkingConfig,
    AsyncUploadResponse
)
from app.core.document_parser import DocumentParser
from app.core.semantic_chunker import SemanticChunker
from app.core.task_manager import (
    task_manager,
    TaskStatus,
    ProcessingStage,
)
from app.db.vector_store import VectorStore, generate_doc_id
from app.db.milvus_client import MilvusClient


router = APIRouter()


async def process_document_async(
    doc_id: str,
    filename: str,
    file_path: str,
    milvus_client: MilvusClient,
    max_chunk_size: Optional[int] = None,
    init_threshold: Optional[float] = None,
    new_sentence_threshold: Optional[float] = None,
    drift_band: Optional[float] = None,
    overlap_ratio: Optional[float] = None,
    enable_window_resampling: Optional[bool] = None,
    window_ranges: Optional[str] = None,
):
    """
    Async background task for document processing.
    Updates progress through task_manager and broadcasts via WebSocket.
    """
    try:
        # Stage 1: File save (already done, just update progress)
        task_manager.update_progress(
            doc_id=doc_id,
            stage=ProcessingStage.FILE_SAVE,
            stage_progress=100,
            message="文件保存完成",
            status=TaskStatus.PROCESSING
        )
        await task_manager.broadcast_progress(doc_id)
        await asyncio.sleep(0.1)  # Small delay for UI update
        
        # Stage 2: Document parsing
        task_manager.update_progress(
            doc_id=doc_id,
            stage=ProcessingStage.PARSING,
            stage_progress=0,
            message="开始解析文档..."
        )
        await task_manager.broadcast_progress(doc_id)
        
        parser = DocumentParser()
        text = parser.parse(file_path)
        
        if not text.strip():
            raise ValueError("文档为空或无法解析")
        
        task_manager.update_progress(
            doc_id=doc_id,
            stage=ProcessingStage.PARSING,
            stage_progress=100,
            message=f"文档解析完成，共 {len(text)} 字符"
        )
        await task_manager.broadcast_progress(doc_id)
        await asyncio.sleep(0.1)
        
        # Stage 3: Semantic chunking
        task_manager.update_progress(
            doc_id=doc_id,
            stage=ProcessingStage.CHUNKING,
            stage_progress=0,
            message="开始语义分块..."
        )
        await task_manager.broadcast_progress(doc_id)
        
        chunker = SemanticChunker()
        chunks = chunker.chunk_with_config(
            text=text,
            doc_id=doc_id,
            max_chunk_size=max_chunk_size,
            init_threshold=init_threshold,
            new_sentence_threshold=new_sentence_threshold,
            drift_band=drift_band,
            overlap_ratio=overlap_ratio,
            enable_window_resampling=enable_window_resampling,
            window_ranges=window_ranges,
        )
        
        # Observability: chunking stats
        try:
            total_windows = sum(len(getattr(c, "windows", []) or []) for c in chunks)
            print(
                f"[ChunkingStats] doc_id={doc_id} "
                f"sentences={chunker.stats.get('sentences')} chunks={len(chunks)} "
                f"windows={total_windows} "
                f"reject_threshold={chunker.stats.get('threshold_reject')} "
                f"reject_drift={chunker.stats.get('drift_reject')} "
                f"reject_size={chunker.stats.get('size_reject')}"
            )
        except Exception:
            pass
        
        if not chunks:
            raise ValueError("无法创建语义分块")
        
        task_manager.update_progress(
            doc_id=doc_id,
            stage=ProcessingStage.CHUNKING,
            stage_progress=100,
            message=f"语义分块完成，共 {len(chunks)} 个块"
        )
        await task_manager.broadcast_progress(doc_id)
        await asyncio.sleep(0.1)
        
        # Stage 4: Embedding (handled inside VectorStore.add_document)
        task_manager.update_progress(
            doc_id=doc_id,
            stage=ProcessingStage.EMBEDDING,
            stage_progress=0,
            message="开始向量化 Embedding..."
        )
        await task_manager.broadcast_progress(doc_id)
        
        # Note: The actual embedding happens in add_document
        # We update progress after completion
        task_manager.update_progress(
            doc_id=doc_id,
            stage=ProcessingStage.EMBEDDING,
            stage_progress=50,
            message=f"正在处理 {len(chunks)} 个块的 Embedding..."
        )
        await task_manager.broadcast_progress(doc_id)
        
        # Stage 5: Store in Milvus
        task_manager.update_progress(
            doc_id=doc_id,
            stage=ProcessingStage.STORING,
            stage_progress=0,
            message="准备存储到向量数据库..."
        )
        await task_manager.broadcast_progress(doc_id)
        
        vector_store = VectorStore(milvus_client)
        num_chunks = vector_store.add_document(
            doc_id=doc_id,
            filename=filename,
            chunks=chunks
        )
        
        # Complete
        task_manager.complete_task(
            doc_id=doc_id,
            chunk_count=num_chunks,
            message=f"处理完成！共创建 {num_chunks} 个语义块"
        )
        await task_manager.broadcast_progress(doc_id)
        
        print(f"[AsyncUpload] Document {doc_id} processed successfully: {num_chunks} chunks")
        
    except Exception as e:
        error_msg = str(e)
        print(f"[AsyncUpload] Document {doc_id} failed: {error_msg}")
        
        # Clean up file on error
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception:
            pass
        
        task_manager.fail_task(doc_id, error_msg)
        await task_manager.broadcast_progress(doc_id)


@router.post("/upload/async", response_model=AsyncUploadResponse)
async def upload_document_async(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    max_chunk_size: Optional[int] = Form(None),
    init_threshold: Optional[float] = Form(None),
    new_sentence_threshold: Optional[float] = Form(None),
    drift_band: Optional[float] = Form(None),
    overlap_ratio: Optional[float] = Form(None),
    enable_window_resampling: Optional[bool] = Form(None),
    window_ranges: Optional[str] = Form(None),
):
    """
    Upload a document for async processing.
    
    Returns immediately with doc_id and WebSocket URL for progress tracking.
    Connect to the WebSocket endpoint to receive real-time progress updates.
    
    Processing stages:
    1. File save (0-10%)
    2. Document parsing (10-30%)
    3. Semantic chunking (30-60%)
    4. Embedding vectorization (60-90%)
    5. Store to Milvus (90-100%)
    """
    # Validate file type
    parser = DocumentParser()
    if not any(file.filename.lower().endswith(ext) for ext in parser.get_supported_extensions()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {parser.get_supported_extensions()}"
        )
    
    # Generate document ID
    doc_id = generate_doc_id()
    
    # Create task in task manager
    task_manager.create_task(doc_id, file.filename)
    task_manager.update_progress(
        doc_id=doc_id,
        stage=ProcessingStage.FILE_SAVE,
        stage_progress=0,
        message="正在保存文件...",
        status=TaskStatus.PROCESSING
    )
    
    # Save file to disk
    os.makedirs(settings.upload_dir, exist_ok=True)
    file_path = os.path.join(settings.upload_dir, f"{doc_id}_{file.filename}")
    
    try:
        async with aiofiles.open(file_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)
    except Exception as e:
        task_manager.fail_task(doc_id, f"文件保存失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    # Get Milvus client from app state
    milvus_client = request.app.state.milvus_client
    
    # Schedule background processing
    background_tasks.add_task(
        process_document_async,
        doc_id=doc_id,
        filename=file.filename,
        file_path=file_path,
        milvus_client=milvus_client,
        max_chunk_size=max_chunk_size,
        init_threshold=init_threshold,
        new_sentence_threshold=new_sentence_threshold,
        drift_band=drift_band,
        overlap_ratio=overlap_ratio,
        enable_window_resampling=enable_window_resampling,
        window_ranges=window_ranges,
    )
    
    # Return immediately with WebSocket URL
    ws_url = f"/ws/documents/{doc_id}"
    
    return AsyncUploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        status=DocumentStatus.PENDING,
        message="文档已提交，正在后台处理",
        websocket_url=ws_url
    )


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    max_chunk_size: Optional[int] = Form(None),
    init_threshold: Optional[float] = Form(None),
    new_sentence_threshold: Optional[float] = Form(None),
    drift_band: Optional[float] = Form(None),
    overlap_ratio: Optional[float] = Form(None),
    enable_window_resampling: Optional[bool] = Form(None),
    window_ranges: Optional[str] = Form(None),
):
    """
    Upload and process a document (synchronous).
    
    For large files, consider using /upload/async endpoint instead.
    
    The document will be:
    1. Saved to disk
    2. Parsed to extract text
    3. Chunked using semantic chunking
    4. Stored in vector database
    """
    # Validate file type
    parser = DocumentParser()
    if not any(file.filename.lower().endswith(ext) for ext in parser.get_supported_extensions()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {parser.get_supported_extensions()}"
        )
    
    # Generate document ID
    doc_id = generate_doc_id()
    
    # Save file to disk
    os.makedirs(settings.upload_dir, exist_ok=True)
    file_path = os.path.join(settings.upload_dir, f"{doc_id}_{file.filename}")
    
    try:
        async with aiofiles.open(file_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    try:
        # Parse document
        text = parser.parse(file_path)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="Document is empty or could not be parsed")
        
        # Initialize chunker
        chunker = SemanticChunker()
        
        # Chunk document with optional custom config
        chunks = chunker.chunk_with_config(
            text=text,
            doc_id=doc_id,
            max_chunk_size=max_chunk_size,
            init_threshold=init_threshold,
            new_sentence_threshold=new_sentence_threshold,
            drift_band=drift_band,
            overlap_ratio=overlap_ratio,
            enable_window_resampling=enable_window_resampling,
            window_ranges=window_ranges,
        )

        # Observability: chunking stats
        try:
            total_windows = sum(len(getattr(c, "windows", []) or []) for c in chunks)
            print(
                f"[ChunkingStats] doc_id={doc_id} "
                f"sentences={chunker.stats.get('sentences')} chunks={len(chunks)} "
                f"windows={total_windows} "
                f"reject_threshold={chunker.stats.get('threshold_reject')} "
                f"reject_drift={chunker.stats.get('drift_reject')} "
                f"reject_size={chunker.stats.get('size_reject')}"
            )
        except Exception:
            pass
        
        if not chunks:
            raise HTTPException(status_code=400, detail="Failed to create chunks from document")
        
        # Store in vector database
        milvus_client = request.app.state.milvus_client
        vector_store = VectorStore(milvus_client)
        
        num_chunks = vector_store.add_document(
            doc_id=doc_id,
            filename=file.filename,
            chunks=chunks
        )
        
        return DocumentUploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            message=f"Document processed successfully. Created {num_chunks} semantic chunks.",
            status=DocumentStatus.COMPLETED
        )
        
    except HTTPException:
        raise
    except Exception as e:
        # Clean up file on error
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")


@router.get("/{doc_id}/status")
async def get_document_status(doc_id: str):
    """
    Get the processing status of a document.
    
    Useful for polling if WebSocket is not available.
    """
    task = task_manager.get_task(doc_id)
    if task:
        from app.core.task_manager import STAGE_NAMES
        return {
            "doc_id": task.doc_id,
            "filename": task.filename,
            "status": task.status.value,
            "stage": task.stage.value,
            "stage_name": STAGE_NAMES[task.stage],
            "progress": round(task.progress, 1),
            "message": task.message,
            "error": task.error,
            "chunk_count": task.chunk_count,
        }
    
    # Task not in memory - might be completed, check vector store
    return {
        "doc_id": doc_id,
        "status": "unknown",
        "message": "任务未找到，可能已完成或不存在"
    }


@router.get("", response_model=DocumentListResponse)
async def list_documents(request: Request):
    """List all uploaded documents."""
    milvus_client = request.app.state.milvus_client
    vector_store = VectorStore(milvus_client)
    
    docs = vector_store.list_documents()
    
    documents = []
    for doc in docs:
        # Handle created_at: may be None (rebuilt from Milvus), string, or datetime
        created_at_raw = doc.get("created_at")
        created_at = None
        if created_at_raw:
            if isinstance(created_at_raw, str):
                try:
                    created_at = datetime.fromisoformat(created_at_raw)
                except ValueError:
                    created_at = None
            elif isinstance(created_at_raw, datetime):
                created_at = created_at_raw
        
        documents.append(DocumentInfo(
            doc_id=doc["doc_id"],
            filename=doc["filename"],
            file_type=doc["filename"].split(".")[-1] if "." in doc["filename"] else "unknown",
            file_size=0,  # Would need to store this during upload
            status=DocumentStatus(doc.get("status", "completed")),
            chunk_count=doc.get("chunk_count", 0),
            created_at=created_at
        ))
    
    return DocumentListResponse(
        documents=documents,
        total=len(documents)
    )


@router.get("/{doc_id}/chunks", response_model=ChunkListResponse)
async def get_document_chunks(request: Request, doc_id: str):
    """Get all chunks of a document."""
    milvus_client = request.app.state.milvus_client
    vector_store = VectorStore(milvus_client)
    
    doc = vector_store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    chunks_data = vector_store.get_document_chunks(doc_id)
    
    chunks = []
    for chunk in chunks_data:
        chunks.append(ChunkInfo(
            chunk_id=chunk["id"],
            content=chunk["content"],
            token_count=chunk["token_count"],
            sentence_count=chunk["sentence_count"],
            start_index=0,
            end_index=0
        ))
    
    return ChunkListResponse(
        doc_id=doc_id,
        filename=doc["filename"],
        chunks=chunks,
        total=len(chunks)
    )


@router.delete("/{doc_id}")
async def delete_document(request: Request, doc_id: str):
    """Delete a document and its chunks."""
    milvus_client = request.app.state.milvus_client
    vector_store = VectorStore(milvus_client)
    
    if not vector_store.document_exists(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Delete from vector store
    vector_store.delete_document(doc_id)
    
    # Remove from task manager if exists
    task_manager.remove_task(doc_id)
    
    # Try to delete file from disk
    try:
        for filename in os.listdir(settings.upload_dir):
            if filename.startswith(f"{doc_id}_"):
                os.remove(os.path.join(settings.upload_dir, filename))
                break
    except Exception:
        pass  # File deletion is not critical
    
    return {"message": "Document deleted successfully", "doc_id": doc_id}


@router.get("/{doc_id}/file")
async def get_document_file(doc_id: str):
    """
    Get the original document file for preview.
    
    Returns the file with appropriate content-type for browser viewing.
    """
    # Find the file on disk directly (no need to check in-memory store)
    file_path = None
    original_filename = None
    
    try:
        for filename in os.listdir(settings.upload_dir):
            if filename.startswith(f"{doc_id}_"):
                file_path = os.path.join(settings.upload_dir, filename)
                # Extract original filename (remove doc_id_ prefix)
                original_filename = filename[len(doc_id) + 1:]
                break
    except Exception:
        pass
    
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    # Determine content type
    ext = os.path.splitext(original_filename)[1].lower()
    content_type_map = {
        '.pdf': 'application/pdf',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        '.doc': 'application/msword',
        '.html': 'text/html',
        '.htm': 'text/html',
        '.md': 'text/markdown',
        '.txt': 'text/plain',
    }
    media_type = content_type_map.get(ext, 'application/octet-stream')
    
    return FileResponse(
        path=file_path,
        filename=original_filename,
        media_type=media_type,
        headers={
            "Content-Disposition": f"inline; filename=\"{original_filename}\"",
            "Access-Control-Expose-Headers": "Content-Disposition"
        }
    )
