"""WebSocket routes for real-time document processing progress."""

import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.task_manager import task_manager, TaskStatus, STAGE_NAMES


router = APIRouter()


@router.websocket("/documents/{doc_id}")
async def document_progress_websocket(websocket: WebSocket, doc_id: str):
    """
    WebSocket endpoint for real-time document processing progress.
    
    Client connects after uploading a document to receive progress updates.
    The connection stays open until processing completes or fails.
    
    Message format (JSON):
    {
        "doc_id": "abc123",
        "filename": "document.pdf",
        "status": "processing",
        "stage": 2,
        "stage_name": "文档解析",
        "progress": 25.5,
        "message": "正在解析第3页...",
        "error": null,
        "chunk_count": 0
    }
    """
    await websocket.accept()
    
    # Subscribe to task updates
    await task_manager.subscribe(doc_id, websocket)
    
    try:
        # Send initial state if task exists
        task = task_manager.get_task(doc_id)
        if task:
            await websocket.send_json({
                "doc_id": task.doc_id,
                "filename": task.filename,
                "status": task.status.value,
                "stage": task.stage.value,
                "stage_name": STAGE_NAMES[task.stage],
                "progress": round(task.progress, 1),
                "message": task.message,
                "error": task.error,
                "chunk_count": task.chunk_count,
            })
        else:
            # Task not found - might be completed before WS connected
            await websocket.send_json({
                "doc_id": doc_id,
                "filename": "",
                "status": "not_found",
                "stage": 0,
                "stage_name": "",
                "progress": 0,
                "message": "任务未找到，可能已完成或不存在",
                "error": None,
                "chunk_count": 0,
            })
        
        # Keep connection alive and listen for client messages
        # The actual progress updates are pushed via task_manager.broadcast_progress()
        while True:
            try:
                # Wait for client ping/messages with timeout
                # This also detects client disconnect
                data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=30.0  # 30 second timeout for keep-alive
                )
                
                # Handle ping messages
                if data == "ping":
                    await websocket.send_text("pong")
                
                # Check if task is done
                task = task_manager.get_task(doc_id)
                if task and task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                    # Send final status and close
                    await websocket.send_json({
                        "doc_id": task.doc_id,
                        "filename": task.filename,
                        "status": task.status.value,
                        "stage": task.stage.value,
                        "stage_name": STAGE_NAMES[task.stage],
                        "progress": round(task.progress, 1),
                        "message": task.message,
                        "error": task.error,
                        "chunk_count": task.chunk_count,
                    })
                    break
                    
            except asyncio.TimeoutError:
                # Send keep-alive ping
                try:
                    await websocket.send_text("ping")
                except Exception:
                    break
                    
    except WebSocketDisconnect:
        pass
    finally:
        # Cleanup subscription
        await task_manager.unsubscribe(doc_id, websocket)

