"""Chat/QA API routes (RAG with neighbor-chunk expansion + multi-turn history + query cache).

Performance optimized with:
- Dependency injection for singleton clients
- Async API calls to avoid blocking event loop
"""

import json
import logging
from typing import AsyncGenerator, Dict, List, Set, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.models.schemas import ChatRequest, ChatResponse, SearchResult
from app.core.embedding import QwenEmbedding
from app.core.llm import QwenLLM
from app.core.reranker import DashScopeReranker
from app.db.vector_store import VectorStore
from app.core.query_cache import get_query_cache, SemanticQueryCache
from app.core.intent_classifier import IntentClassifier, IntentType
from app.core.dependencies import (
    get_embedding_client,
    get_llm_client,
    get_intent_classifier,
    get_reranker
)
from app.config import settings

logger = logging.getLogger(__name__)


def _compress_chunks(llm: QwenLLM, question: str, chunks: List[dict], max_sentences: int) -> List[dict]:
    """
    Compress chunks using the configured compression mode.
    
    Modes:
    - one-by-one: call LLM once per chunk (original behavior)
    - batch: single LLM call for all chunks (faster TTFT)
    
    Falls back to one-by-one if mode is invalid.
    """
    mode = getattr(settings, "chat_compression_mode", "one-by-one").lower().strip()
    
    if mode == "batch":
        logger.info(f"[Compression] Using batch mode for {len(chunks)} chunks")
        return llm.compress_context_batch(
            question=question,
            chunks=chunks,
            max_sentences=max_sentences
        )
    else:
        # Default to one-by-one (also handles invalid values)
        if mode != "one-by-one":
            logger.warning(f"[Compression] Unknown mode '{mode}', falling back to one-by-one")
        return llm.compress_context(
            question=question,
            chunks=chunks,
            max_sentences=max_sentences
        )


def _normalize_newlines_compact(text: str) -> str:
    """
    让答案更紧凑：
    - 单个换行 \\n -> 空格
    - 连续 2+ 换行 -> 段落分隔 \\n\\n
    """
    if not text:
        return text

    text = str(text).replace("\r\n", "\n").replace("\r", "\n")

    out: List[str] = []
    nl = 0
    for ch in text:
        if ch == "\n":
            nl += 1
            continue
        if nl:
            out.append("\n\n" if nl >= 2 else " ")
            nl = 0
        out.append(ch)

    if nl:
        out.append("\n\n" if nl >= 2 else " ")

    return "".join(out).strip()


def _normalize_token_stream(token: object, state: Dict[str, int]) -> str:
    """
    SSE 流式 token 归一化（跨 token 识别连续换行）：
    - 单个 \\n -> 空格
    - 连续 2+ \\n -> \\n\\n

    state['nl'] 用于保存跨 token 的换行累计数量。
    """
    if token is None:
        return ""

    # 防御：有时 token 可能不是 str
    if isinstance(token, dict):
        token = token.get("text", "") or token.get("content", "") or str(token)
    token = str(token).replace("\r\n", "\n").replace("\r", "\n")

    out: List[str] = []
    nl = int(state.get("nl", 0))

    for ch in token:
        if ch == "\n":
            nl += 1
            continue
        if nl:
            out.append("\n\n" if nl >= 2 else " ")
            nl = 0
        out.append(ch)

    state["nl"] = nl
    return "".join(out)


def _flush_token_stream_newlines(state: Dict[str, int]) -> str:
    """在流式结束时把尾部残留换行 flush 出来。"""
    nl = int(state.get("nl", 0))
    state["nl"] = 0
    if nl >= 2:
        return "\n\n"
    if nl == 1:
        return " "
    return ""

# Initialize query cache with embedding function
def _init_cache(embedding_client: QwenEmbedding = None):
    """Initialize query cache with embedding function."""
    try:
        cache = get_query_cache()
        if embedding_client is None:
            embedding_client = get_embedding_client()
        cache.set_embedding_func(embedding_client.embed_texts)
        return cache
    except Exception as e:
        logger.warning(f"[QueryCache] Failed to initialize: {e}")
        return None

router = APIRouter()


def _process_history(
    history: List[dict],
    history_summary: str,
    max_rounds: int,
    llm: QwenLLM,
    enable_summary: bool
) -> Tuple[List[dict], str]:
    """
    Process conversation history:
    - Keep recent N rounds as-is
    - Summarize older rounds if needed
    
    Args:
        history: Full conversation history
        history_summary: Existing summary of older history
        max_rounds: Maximum rounds to keep in full
        llm: LLM instance for summarization
        enable_summary: Whether to auto-summarize older history
        
    Returns:
        Tuple of (recent_history, updated_summary)
    """
    if not history:
        return [], history_summary or ""
    
    # One round = 2 messages (user + assistant)
    max_messages = max_rounds * 2
    
    if len(history) <= max_messages:
        # All history fits within limit
        return history, history_summary or ""
    
    # Split history
    older_history = history[:-max_messages]
    recent_history = history[-max_messages:]
    
    # Generate or update summary
    updated_summary = history_summary or ""
    if enable_summary and older_history:
        # Combine existing summary with older history to summarize
        if updated_summary:
            # Prepend existing summary context
            older_with_context = [{"role": "system", "content": f"之前的摘要：{updated_summary}"}] + older_history
            updated_summary = llm.summarize_history(older_with_context)
        else:
            updated_summary = llm.summarize_history(older_history)
    
    return recent_history, updated_summary


@router.post("", response_model=ChatResponse)
async def chat(
    request: Request, 
    chat_request: ChatRequest,
    llm: QwenLLM = Depends(get_llm_client),
    embedding_client: QwenEmbedding = Depends(get_embedding_client),
    intent_classifier: IntentClassifier = Depends(get_intent_classifier)
):
    """
    RAG-based question answering with query cache.
    
    1. Check cache for similar queries
    2. Rewrite query (resolve references)
    3. Search for relevant chunks
    4. Build context from retrieved chunks
    5. Generate answer using LLM
    6. Cache the result
    
    Uses dependency injection for singleton clients to avoid repeated instantiation.
    Uses async methods to avoid blocking the event loop.
    """
    try:
        # Step 0: Prepare history
        history_dicts = []
        if chat_request.history:
            history_dicts = [{"role": m.role, "content": m.content} for m in chat_request.history]
        
        # Step 0.1: Intent classification (route to RAG or direct LLM)
        if settings.chat_enable_intent_classify:
            intent_result = intent_classifier.classify(
                question=chat_request.question,
                history=history_dicts,
                doc_ids=chat_request.doc_ids
            )
            
            # If intent doesn't require RAG, respond directly
            if not intent_result.requires_rag:
                logger.info(f"[IntentClassify] Bypassing RAG: {intent_result.intent.value} "
                           f"(confidence={intent_result.confidence:.2f})")
                
                # Generate direct response without RAG context (async)
                answer = await llm.generate_direct_async(
                    question=chat_request.question,
                    history=history_dicts,
                    temperature=0.7,
                    max_tokens=2000
                )
                
                return ChatResponse(
                    question=chat_request.question,
                    answer=_normalize_newlines_compact(answer),
                    sources=[],  # No document sources for direct responses
                    history_summary=chat_request.history_summary
                )
        
        # Step 0.5: Check cache (only for new queries without history context)
        cache = _init_cache(embedding_client)
        query_embedding = None
        if cache and settings.enable_query_cache and not history_dicts:
            # Compute embedding for cache lookup (async)
            query_embedding = await embedding_client.embed_query_async(chat_request.question)
            cached = cache.get(
                question=chat_request.question,
                doc_ids=chat_request.doc_ids,
                query_embedding=query_embedding
            )
            if cached:
                logger.info(f"[QueryCache] Returning cached result (similarity={cached.get('similarity', 0):.4f})")
                return ChatResponse(
                    question=chat_request.question,
                    answer=cached["answer"] + "\n\n_(来自缓存)_",
                    sources=[SearchResult(**s) for s in cached["sources"]],
                    history_summary=None
                )
        
        # Step 1: Query rewrite (resolve references like "it", "this document")
        search_query = chat_request.question
        if settings.chat_enable_query_rewrite and history_dicts:
            rewritten = await llm.rewrite_query_async(
                question=chat_request.question,
                history=history_dicts,
                history_summary=chat_request.history_summary
            )
            if rewritten and rewritten != chat_request.question:
                logger.info(f"[QueryRewrite] '{chat_request.question}' -> '{rewritten}'")
                search_query = rewritten
        
        # Step 2: Multi-query decomposition (for complex questions)
        queries = [search_query]
        if settings.chat_enable_multi_query:
            decomposed = await llm.decompose_query_async(search_query, settings.chat_multi_query_max)
            if len(decomposed) > 1:
                logger.info(f"[MultiQuery] Decomposed into {len(decomposed)} sub-queries: {decomposed}")
                queries = decomposed
        
        # Step 3: Search for relevant chunks
        milvus_client = request.app.state.milvus_client
        vector_store = VectorStore(milvus_client)
        
        if len(queries) == 1:
            # Single query: use original path (no batch overhead) - async embedding
            query_embedding = await embedding_client.embed_query_async(queries[0])
            search_results = vector_store.search(
                query_embedding=query_embedding.tolist(),
                top_k=chat_request.top_k,
                doc_ids=chat_request.doc_ids,
                query_text=queries[0]
            )
        else:
            # Multi-query: batch embedding + batch search (1 API call each) - async
            logger.info(f"[MultiQuery] Batch embedding {len(queries)} queries")
            query_embeddings = await embedding_client.embed_texts_async(queries)
            search_results = vector_store.search_batch(
                query_embeddings=[e.tolist() for e in query_embeddings],
                query_texts=queries,
                top_k=chat_request.top_k,
                doc_ids=chat_request.doc_ids
            )
        
        if not search_results:
            return ChatResponse(
                question=chat_request.question,
                answer="抱歉，没有找到相关的文档内容来回答您的问题。请先上传相关文档。",
                sources=[]
            )
        
        # Step 4: Build context (expand neighbor chunks)
        neighbor_k = 1
        per_doc_indices: Dict[str, Set[int]] = {}
        # Track scores for each (doc_id, chunk_index) pair
        chunk_scores: Dict[Tuple[str, int], float] = {}
        
        for r in search_results:
            doc_id = r.doc_id
            idx = int(r.chunk_index)
            per_doc_indices.setdefault(doc_id, set()).add(idx)
            chunk_scores[(doc_id, idx)] = r.score  # Original search score
            
            # Add neighbor indices with slightly reduced scores
            for d in range(1, neighbor_k + 1):
                neighbor_idx_before = idx - d
                neighbor_idx_after = idx + d
                per_doc_indices[doc_id].add(neighbor_idx_before)
                per_doc_indices[doc_id].add(neighbor_idx_after)
                # Neighbors inherit parent's score with small decay
                decay = 0.95 ** d
                if (doc_id, neighbor_idx_before) not in chunk_scores:
                    chunk_scores[(doc_id, neighbor_idx_before)] = r.score * decay
                if (doc_id, neighbor_idx_after) not in chunk_scores:
                    chunk_scores[(doc_id, neighbor_idx_after)] = r.score * decay

        all_chunks: List[dict] = []
        for doc_id, idxs in per_doc_indices.items():
            idxs = {i for i in idxs if i >= 0}
            rows = vector_store.get_chunks_by_indices(doc_id, idxs)
            if not rows:
                # Fallback: use raw search results
                for result in [x for x in search_results if x.doc_id == doc_id]:
                    all_chunks.append({
                        "content": result.content,
                        "filename": result.filename,
                        "chunk_index": result.chunk_index,
                        "doc_id": result.doc_id,
                        "chunk_id": result.chunk_id,
                        "score": result.score
                    })
            else:
                # Add score to each row from chunk_scores mapping
                for row in rows:
                    row_idx = row.get("chunk_index", 0)
                    row["score"] = chunk_scores.get((doc_id, row_idx), 0.0)
                    row["chunk_id"] = row.get("id", f"{doc_id}_chunk_{row_idx}")
                all_chunks.extend(rows)
        
        # Step 5: Contextual compression (extract relevant sentences only)
        if settings.chat_enable_compression and all_chunks:
            original_len = sum(len(c.get('content', '')) for c in all_chunks)
            all_chunks = _compress_chunks(
                llm=llm,
                question=chat_request.question,
                chunks=all_chunks,
                max_sentences=settings.chat_compression_max_sentences
            )
            compressed_len = sum(len(c.get('content', '')) for c in all_chunks)
            if original_len > 0:
                logger.info(f"[Compression] {original_len} -> {compressed_len} chars ({100*compressed_len//original_len}%)")
        
        # Build context string with citation numbers [1], [2], etc.
        context_parts: List[str] = []
        for i, chunk in enumerate(all_chunks, 1):
            filename = chunk.get("filename", "")
            chunk_idx = chunk.get("chunk_index", 0)
            content = chunk.get("content", "")
            # Add citation number for LLM to reference
            context_parts.append(f"[来源{i}] {filename} (Chunk #{chunk_idx})\n{content}")

        context = "\n\n---\n\n".join(context_parts)
        
        # Step 4: Process history for LLM context
        recent_history, updated_summary = _process_history(
            history=history_dicts,
            history_summary=chat_request.history_summary,
            max_rounds=settings.chat_history_rounds,
            llm=llm,
            enable_summary=settings.chat_enable_summary
        )
        
        # Step 5: Generate answer with history context (async)
        answer = await llm.generate_async(
            question=chat_request.question,
            context=context,
            history=recent_history,
            history_summary=updated_summary
        )
        # Normalize newlines for better UX
        answer = _normalize_newlines_compact(answer)
        
        # Convert all_chunks to SearchResult format for consistent citation numbering
        # This ensures the sources match the [1], [2], etc. citations in the answer
        expanded_sources = [
            SearchResult(
                chunk_id=chunk.get("chunk_id", f"{chunk.get('doc_id', '')}_chunk_{chunk.get('chunk_index', 0)}"),
                doc_id=chunk.get("doc_id", ""),
                filename=chunk.get("filename", ""),
                content=chunk.get("content", ""),
                score=chunk.get("score", 0.0),
                chunk_index=chunk.get("chunk_index", 0)
            )
            for chunk in all_chunks
        ]
        
        response = ChatResponse(
            question=chat_request.question,
            answer=answer,
            sources=expanded_sources,
            history_summary=updated_summary if updated_summary else None
        )
        
        # Cache the result (only for new queries without history context)
        if cache and settings.enable_query_cache and not history_dicts:
            cache.set(
                question=chat_request.question,
                answer=answer,
                sources=[s.model_dump() for s in expanded_sources],
                doc_ids=chat_request.doc_ids,
                query_embedding=query_embedding
            )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


@router.get("/cache/stats")
async def cache_stats():
    """Get cache statistics."""
    cache = _init_cache()
    if cache is None:
        return {"status": "disabled", "message": "Query cache is not available"}
    return cache.stats()


@router.delete("/cache")
async def clear_cache():
    """Clear all cached queries."""
    cache = _init_cache()
    if cache is None:
        return {"status": "error", "message": "Query cache is not available"}
    success = cache.clear()
    return {"status": "success" if success else "error"}


@router.post("/stream")
async def chat_stream(
    request: Request, 
    chat_request: ChatRequest,
    llm: QwenLLM = Depends(get_llm_client),
    embedding_client: QwenEmbedding = Depends(get_embedding_client),
    intent_classifier: IntentClassifier = Depends(get_intent_classifier)
):
    """
    RAG-based question answering with streaming response.
    
    SSE Events:
    - data: <token>        - Streamed answer tokens
    - data: [SOURCES]<json> - JSON array of sources
    - data: [DONE]         - Stream complete
    - data: [ERROR]<msg>   - Error occurred
    
    Uses dependency injection for singleton clients and async methods.
    """
    # Capture dependencies for use in generator
    _llm = llm
    _embedding_client = embedding_client
    _intent_classifier = intent_classifier
    _milvus_client = request.app.state.milvus_client
    
    async def generate() -> AsyncGenerator[str, None]:
        try:
            # Step 0: Prepare history
            history_dicts = []
            if chat_request.history:
                history_dicts = [{"role": m.role, "content": m.content} for m in chat_request.history]
            
            # Step 0.1: Intent classification (route to RAG or direct LLM)
            if settings.chat_enable_intent_classify:
                intent_result = _intent_classifier.classify(
                    question=chat_request.question,
                    history=history_dicts,
                    doc_ids=chat_request.doc_ids
                )
                
                # If intent doesn't require RAG, stream direct response
                if not intent_result.requires_rag:
                    logger.info(f"[IntentClassify] Bypassing RAG (stream): {intent_result.intent.value} "
                               f"(confidence={intent_result.confidence:.2f})")
                    
                    # Send mode indicator for frontend
                    yield f"data: [MODE]direct\n\n"
                    
                    # Stream direct response without RAG context (async generator)
                    nl_state: Dict[str, int] = {"nl": 0}
                    async for token in _llm.generate_direct_stream_async(
                        question=chat_request.question,
                        history=history_dicts,
                        temperature=0.7,
                        max_tokens=2000
                    ):
                        normalized = _normalize_token_stream(token, nl_state)
                        if normalized:
                            yield f"data: {normalized}\n\n"
                    
                    # Flush any trailing newlines
                    flush = _flush_token_stream_newlines(nl_state)
                    if flush:
                        yield f"data: {flush}\n\n"
                    
                    # No sources for direct responses
                    yield "data: [SOURCES][]\n\n"
                    yield "data: [DONE]\n\n"
                    return
            
            # Send mode indicator for frontend (RAG mode)
            yield "data: [MODE]rag\n\n"
            
            # Step 1: Query rewrite (resolve references) - async
            search_query = chat_request.question
            if settings.chat_enable_query_rewrite and history_dicts:
                rewritten = await _llm.rewrite_query_async(
                    question=chat_request.question,
                    history=history_dicts,
                    history_summary=chat_request.history_summary
                )
                if rewritten and rewritten != chat_request.question:
                    logger.info(f"[QueryRewrite] '{chat_request.question}' -> '{rewritten}'")
                    search_query = rewritten
            
            # Step 2: Multi-query decomposition (for complex questions) - async
            queries = [search_query]
            if settings.chat_enable_multi_query:
                decomposed = await _llm.decompose_query_async(search_query, settings.chat_multi_query_max)
                if len(decomposed) > 1:
                    logger.info(f"[MultiQuery] Decomposed into {len(decomposed)} sub-queries: {decomposed}")
                    queries = decomposed
            
            # Step 3: Search for relevant chunks
            vector_store = VectorStore(_milvus_client)
            
            if len(queries) == 1:
                # Single query: use original path (no batch overhead) - async embedding
                query_embedding = await _embedding_client.embed_query_async(queries[0])
                search_results = vector_store.search(
                    query_embedding=query_embedding.tolist(),
                    top_k=chat_request.top_k,
                    doc_ids=chat_request.doc_ids,
                    query_text=queries[0]
                )
            else:
                # Multi-query: batch embedding + batch search (1 API call each) - async
                logger.info(f"[MultiQuery] Batch embedding {len(queries)} queries")
                query_embeddings = await _embedding_client.embed_texts_async(queries)
                search_results = vector_store.search_batch(
                    query_embeddings=[e.tolist() for e in query_embeddings],
                    query_texts=queries,
                    top_k=chat_request.top_k,
                    doc_ids=chat_request.doc_ids
                )
            
            if not search_results:
                yield "data: 抱歉，没有找到相关的文档内容来回答您的问题。\n\n"
                yield "data: [SOURCES][]\n\n"
                yield "data: [DONE]\n\n"
                return
            
            # Step 4: Build context (expand neighbor chunks)
            neighbor_k = 1
            per_doc_indices: Dict[str, Set[int]] = {}
            # Track scores for each (doc_id, chunk_index) pair
            chunk_scores: Dict[Tuple[str, int], float] = {}
            
            for r in search_results:
                doc_id = r.doc_id
                idx = int(r.chunk_index)
                per_doc_indices.setdefault(doc_id, set()).add(idx)
                chunk_scores[(doc_id, idx)] = r.score  # Original search score
                
                # Add neighbor indices with slightly reduced scores
                for d in range(1, neighbor_k + 1):
                    neighbor_idx_before = idx - d
                    neighbor_idx_after = idx + d
                    per_doc_indices[doc_id].add(neighbor_idx_before)
                    per_doc_indices[doc_id].add(neighbor_idx_after)
                    # Neighbors inherit parent's score with small decay
                    decay = 0.95 ** d
                    if (doc_id, neighbor_idx_before) not in chunk_scores:
                        chunk_scores[(doc_id, neighbor_idx_before)] = r.score * decay
                    if (doc_id, neighbor_idx_after) not in chunk_scores:
                        chunk_scores[(doc_id, neighbor_idx_after)] = r.score * decay

            all_chunks: List[dict] = []
            for doc_id, idxs in per_doc_indices.items():
                idxs = {i for i in idxs if i >= 0}
                rows = vector_store.get_chunks_by_indices(doc_id, idxs)
                if not rows:
                    for result in [x for x in search_results if x.doc_id == doc_id]:
                        all_chunks.append({
                            "content": result.content,
                            "filename": result.filename,
                            "chunk_index": result.chunk_index,
                            "doc_id": result.doc_id,
                            "chunk_id": result.chunk_id,
                            "score": result.score
                        })
                else:
                    # Add score to each row from chunk_scores mapping
                    for row in rows:
                        row_idx = row.get("chunk_index", 0)
                        row["score"] = chunk_scores.get((doc_id, row_idx), 0.0)
                        row["chunk_id"] = row.get("id", f"{doc_id}_chunk_{row_idx}")
                    all_chunks.extend(rows)
            
            # Step 5: Contextual compression
            if settings.chat_enable_compression and all_chunks:
                original_len = sum(len(c.get('content', '')) for c in all_chunks)
                all_chunks = _compress_chunks(
                    llm=llm,
                    question=chat_request.question,
                    chunks=all_chunks,
                    max_sentences=settings.chat_compression_max_sentences
                )
                compressed_len = sum(len(c.get('content', '')) for c in all_chunks)
                if original_len > 0:
                    logger.info(f"[Compression] {original_len} -> {compressed_len} chars ({100*compressed_len//original_len}%)")
            
            # Build context string with citation numbers [1], [2], etc.
            context_parts: List[str] = []
            for i, chunk in enumerate(all_chunks, 1):
                filename = chunk.get("filename", "")
                chunk_idx = chunk.get("chunk_index", 0)
                content = chunk.get("content", "")
                # Add citation number for LLM to reference
                context_parts.append(f"[来源{i}] {filename} (Chunk #{chunk_idx})\n{content}")

            context = "\n\n---\n\n".join(context_parts)
            
            # Step 6: Process history for LLM context
            recent_history, updated_summary = _process_history(
                history=history_dicts,
                history_summary=chat_request.history_summary,
                max_rounds=settings.chat_history_rounds,
                llm=_llm,
                enable_summary=settings.chat_enable_summary
            )
            
            # Step 5: Stream answer tokens with history context (async generator)
            nl_state: Dict[str, int] = {"nl": 0}
            async for token in _llm.generate_stream_async(
                question=chat_request.question,
                context=context,
                history=recent_history,
                history_summary=updated_summary
            ):
                token_norm = _normalize_token_stream(token, nl_state)
                # Escape newlines in token for SSE format
                escaped_token = token_norm.replace('\n', '\\n')
                yield f"data: {escaped_token}\n\n"

            # Flush pending newlines at end of stream
            tail = _flush_token_stream_newlines(nl_state)
            if tail:
                escaped_tail = tail.replace("\n", "\\n")
                yield f"data: {escaped_tail}\n\n"
            
            # Step 5: Send sources as JSON (use all_chunks to match citation numbers)
            sources_json = json.dumps([
                {
                    "chunk_id": chunk.get("chunk_id", f"{chunk.get('doc_id', '')}_chunk_{chunk.get('chunk_index', 0)}"),
                    "doc_id": chunk.get("doc_id", ""),
                    "filename": chunk.get("filename", ""),
                    "content": chunk.get("content", ""),
                    "chunk_index": chunk.get("chunk_index", 0),
                    "score": chunk.get("score", 0.0)
                }
                for chunk in all_chunks
            ], ensure_ascii=False)
            yield f"data: [SOURCES]{sources_json}\n\n"
            
            # Step 6: Send history summary if updated
            if updated_summary:
                yield f"data: [HISTORY_SUMMARY]{updated_summary}\n\n"
            
            # Step 5: Signal completion
            yield "data: [DONE]\n\n"
            
        except Exception as e:
            import traceback
            logger.error(f"[SSE] Error: {e}\n{traceback.format_exc()}")
            yield f"data: [ERROR] {str(e)}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        }
    )

