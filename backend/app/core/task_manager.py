"""Task manager for async document processing with progress tracking."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Callable, Any
from fastapi import WebSocket


class TaskStatus(str, Enum):
    """Document processing task status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ProcessingStage(int, Enum):
    """Document processing stages with progress ranges."""
    FILE_SAVE = 1       # 0-10%
    PARSING = 2         # 10-30%
    CHUNKING = 3        # 30-60%
    EMBEDDING = 4       # 60-90%
    STORING = 5         # 90-100%


STAGE_NAMES = {
    ProcessingStage.FILE_SAVE: "文件保存",
    ProcessingStage.PARSING: "文档解析",
    ProcessingStage.CHUNKING: "语义分块",
    ProcessingStage.EMBEDDING: "向量化 Embedding",
    ProcessingStage.STORING: "存储到 Milvus",
}

STAGE_PROGRESS_RANGES = {
    ProcessingStage.FILE_SAVE: (0, 10),
    ProcessingStage.PARSING: (10, 30),
    ProcessingStage.CHUNKING: (30, 60),
    ProcessingStage.EMBEDDING: (60, 90),
    ProcessingStage.STORING: (90, 100),
}


@dataclass
class TaskState:
    """State of a document processing task."""
    doc_id: str
    filename: str
    status: TaskStatus = TaskStatus.PENDING
    stage: ProcessingStage = ProcessingStage.FILE_SAVE
    progress: float = 0.0
    message: str = ""
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    chunk_count: int = 0


class TaskManager:
    """
    Singleton task manager for tracking document processing progress.
    Supports WebSocket subscribers for real-time progress updates.
    """
    _instance: Optional["TaskManager"] = None
    
    def __new__(cls) -> "TaskManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._tasks: Dict[str, TaskState] = {}
        self._subscribers: Dict[str, List[WebSocket]] = {}
        self._lock = asyncio.Lock()
    
    def create_task(self, doc_id: str, filename: str) -> TaskState:
        """Create a new task for document processing."""
        task = TaskState(doc_id=doc_id, filename=filename)
        self._tasks[doc_id] = task
        return task
    
    def get_task(self, doc_id: str) -> Optional[TaskState]:
        """Get task state by doc_id."""
        return self._tasks.get(doc_id)
    
    def update_progress(
        self,
        doc_id: str,
        stage: ProcessingStage,
        stage_progress: float = 0.0,
        message: str = "",
        status: Optional[TaskStatus] = None,
        chunk_count: int = 0,
    ) -> Optional[TaskState]:
        """
        Update task progress.
        
        Args:
            doc_id: Document ID
            stage: Current processing stage
            stage_progress: Progress within current stage (0-100)
            message: Status message
            status: Override task status
            chunk_count: Number of chunks created (for final stats)
        
        Returns:
            Updated task state or None if task not found
        """
        task = self._tasks.get(doc_id)
        if not task:
            return None
        
        # Calculate overall progress based on stage
        stage_start, stage_end = STAGE_PROGRESS_RANGES[stage]
        stage_range = stage_end - stage_start
        overall_progress = stage_start + (stage_progress / 100.0) * stage_range
        
        task.stage = stage
        task.progress = min(overall_progress, 100.0)
        task.message = message
        task.updated_at = datetime.now()
        
        if status:
            task.status = status
        elif task.status == TaskStatus.PENDING:
            task.status = TaskStatus.PROCESSING
        
        if chunk_count > 0:
            task.chunk_count = chunk_count
        
        return task
    
    def complete_task(self, doc_id: str, chunk_count: int = 0, message: str = "处理完成") -> Optional[TaskState]:
        """Mark task as completed."""
        task = self._tasks.get(doc_id)
        if not task:
            return None
        
        task.status = TaskStatus.COMPLETED
        task.progress = 100.0
        task.stage = ProcessingStage.STORING
        task.message = message
        task.chunk_count = chunk_count
        task.updated_at = datetime.now()
        return task
    
    def fail_task(self, doc_id: str, error: str) -> Optional[TaskState]:
        """Mark task as failed."""
        task = self._tasks.get(doc_id)
        if not task:
            return None
        
        task.status = TaskStatus.FAILED
        task.error = error
        task.message = f"处理失败: {error}"
        task.updated_at = datetime.now()
        return task
    
    def remove_task(self, doc_id: str) -> bool:
        """Remove task from manager (cleanup after client disconnect)."""
        if doc_id in self._tasks:
            del self._tasks[doc_id]
            return True
        return False
    
    # WebSocket subscriber management
    async def subscribe(self, doc_id: str, websocket: WebSocket) -> None:
        """Subscribe a WebSocket to task updates."""
        async with self._lock:
            if doc_id not in self._subscribers:
                self._subscribers[doc_id] = []
            self._subscribers[doc_id].append(websocket)
    
    async def unsubscribe(self, doc_id: str, websocket: WebSocket) -> None:
        """Unsubscribe a WebSocket from task updates."""
        async with self._lock:
            if doc_id in self._subscribers:
                try:
                    self._subscribers[doc_id].remove(websocket)
                    if not self._subscribers[doc_id]:
                        del self._subscribers[doc_id]
                except ValueError:
                    pass
    
    async def broadcast_progress(self, doc_id: str) -> None:
        """Broadcast progress update to all subscribers of a task."""
        task = self._tasks.get(doc_id)
        if not task:
            return
        
        subscribers = self._subscribers.get(doc_id, [])
        if not subscribers:
            return
        
        message = {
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
        
        # Send to all subscribers, remove disconnected ones
        disconnected = []
        for ws in subscribers:
            try:
                await ws.send_json(message)
            except Exception:
                disconnected.append(ws)
        
        # Cleanup disconnected subscribers
        for ws in disconnected:
            await self.unsubscribe(doc_id, ws)
    
    def get_all_tasks(self) -> List[TaskState]:
        """Get all active tasks."""
        return list(self._tasks.values())


# Global task manager instance
task_manager = TaskManager()

