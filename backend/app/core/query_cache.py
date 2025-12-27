"""
Redis-based semantic query cache.

Uses query embeddings to find similar cached queries and return cached results.
This avoids redundant LLM calls for semantically similar questions.
"""

import json
import time
import hashlib
import logging
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from app.config import settings

logger = logging.getLogger(__name__)

# Redis client (lazy initialization with retry)
_redis_client = None
_redis_last_attempt = 0
_REDIS_RETRY_INTERVAL = 30  # Retry connection every 30 seconds


def get_redis_client():
    """
    Get or create Redis client with connection retry.
    
    Features:
    - Lazy initialization
    - Auto-retry every 30 seconds if connection failed
    - Graceful fallback: returns None if Redis unavailable
    """
    global _redis_client, _redis_last_attempt
    import time as _time
    
    now = _time.time()
    
    # If we have a client, verify it's still connected
    if _redis_client is not None:
        try:
            _redis_client.ping()
            return _redis_client
        except Exception:
            logger.warning("[QueryCache] Redis connection lost, will retry")
            _redis_client = None
    
    # Rate limit retry attempts
    if now - _redis_last_attempt < _REDIS_RETRY_INTERVAL:
        return None
    
    _redis_last_attempt = now
    
    try:
        import redis
        client = redis.from_url(
            settings.redis_url,
            decode_responses=False,  # We need bytes for embeddings
            socket_connect_timeout=2,  # Fast fail on connection
            socket_timeout=5
        )
        # Test connection
        client.ping()
        _redis_client = client
        logger.info(f"[QueryCache] Connected to Redis: {settings.redis_url}")
        return _redis_client
    except Exception as e:
        logger.warning(f"[QueryCache] Redis unavailable: {e} (will retry in {_REDIS_RETRY_INTERVAL}s)")
        return None


class SemanticQueryCache:
    """
    Semantic query cache using Redis.
    
    Strategy:
    1. Store query embeddings and results in Redis
    2. For new queries, compute embedding and find similar cached queries
    3. If similarity > threshold, return cached result
    4. Otherwise, execute query and cache the result
    
    Data structures:
    - cache:queries:{hash} -> JSON {question, answer, sources, embedding, timestamp}
    - cache:index -> Sorted set of query hashes by timestamp (for LRU eviction)
    """
    
    CACHE_PREFIX = "cache:queries:"
    INDEX_KEY = "cache:query_index"
    
    def __init__(
        self,
        similarity_threshold: float = None,
        ttl_seconds: int = None,
        max_entries: int = None
    ):
        self.similarity_threshold = similarity_threshold or settings.cache_similarity_threshold
        self.ttl_seconds = ttl_seconds or settings.cache_ttl_seconds
        self.max_entries = max_entries or settings.cache_max_entries
        self._embedding_func = None
    
    def set_embedding_func(self, func):
        """Set the embedding function to use for query vectors."""
        self._embedding_func = func
    
    def _get_query_hash(self, question: str, doc_ids: List[str] = None) -> str:
        """Generate a hash key for a query."""
        key_parts = [question.strip().lower()]
        if doc_ids:
            key_parts.extend(sorted(doc_ids))
        key_str = "|".join(key_parts)
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def _serialize_embedding(self, embedding: np.ndarray) -> bytes:
        """Serialize embedding to bytes."""
        return embedding.astype(np.float32).tobytes()
    
    def _deserialize_embedding(self, data: bytes, dim: int) -> np.ndarray:
        """Deserialize embedding from bytes."""
        return np.frombuffer(data, dtype=np.float32).reshape(-1)
    
    def get(
        self,
        question: str,
        doc_ids: List[str] = None,
        query_embedding: np.ndarray = None
    ) -> Optional[Dict[str, Any]]:
        """
        Try to get a cached result for a similar query.
        
        Args:
            question: The user's question
            doc_ids: Optional document IDs to filter by
            query_embedding: Pre-computed embedding of the question
            
        Returns:
            Cached result dict if found, None otherwise
        """
        if not settings.enable_query_cache:
            return None
        
        redis_client = get_redis_client()
        if redis_client is None:
            return None
        
        try:
            # Get all cached query keys
            cache_keys = redis_client.zrange(self.INDEX_KEY, 0, -1)
            if not cache_keys:
                return None
            
            # Compute query embedding if not provided
            if query_embedding is None:
                if self._embedding_func is None:
                    logger.warning("[QueryCache] No embedding function set, skipping cache lookup")
                    return None
                query_embedding = self._embedding_func([question])[0]
            
            best_match = None
            best_similarity = 0.0
            
            # Find most similar cached query
            for key in cache_keys:
                if isinstance(key, bytes):
                    key = key.decode('utf-8')
                
                cache_key = f"{self.CACHE_PREFIX}{key}"
                cached_data = redis_client.hgetall(cache_key)
                
                if not cached_data:
                    continue
                
                # Check doc_ids match
                cached_doc_ids = json.loads(cached_data.get(b'doc_ids', b'[]').decode())
                if doc_ids:
                    if set(cached_doc_ids) != set(doc_ids):
                        continue
                
                # Compare embeddings
                cached_embedding = self._deserialize_embedding(
                    cached_data.get(b'embedding', b''),
                    settings.embedding_dimension
                )
                
                similarity = self._cosine_similarity(query_embedding, cached_embedding)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = cached_data
            
            # Check if best match exceeds threshold
            if best_match and best_similarity >= self.similarity_threshold:
                logger.info(
                    f"[QueryCache] HIT! similarity={best_similarity:.4f} >= {self.similarity_threshold}"
                )
                
                # Update access time for LRU
                query_hash = best_match.get(b'hash', b'').decode()
                if query_hash:
                    redis_client.zadd(self.INDEX_KEY, {query_hash: time.time()})
                
                return {
                    "question": best_match.get(b'question', b'').decode('utf-8'),
                    "answer": best_match.get(b'answer', b'').decode('utf-8'),
                    "sources": json.loads(best_match.get(b'sources', b'[]').decode('utf-8')),
                    "cached": True,
                    "similarity": best_similarity
                }
            
            logger.debug(
                f"[QueryCache] MISS (best_similarity={best_similarity:.4f} < {self.similarity_threshold})"
            )
            return None
            
        except Exception as e:
            logger.error(f"[QueryCache] Error during cache lookup: {e}")
            return None
    
    def set(
        self,
        question: str,
        answer: str,
        sources: List[Dict],
        doc_ids: List[str] = None,
        query_embedding: np.ndarray = None
    ) -> bool:
        """
        Cache a query result.
        
        Args:
            question: The user's question
            answer: The generated answer
            sources: List of source chunks
            doc_ids: Optional document IDs
            query_embedding: Pre-computed embedding of the question
            
        Returns:
            True if cached successfully
        """
        if not settings.enable_query_cache:
            return False
        
        redis_client = get_redis_client()
        if redis_client is None:
            return False
        
        try:
            # Compute embedding if not provided
            if query_embedding is None:
                if self._embedding_func is None:
                    logger.warning("[QueryCache] No embedding function set, skipping cache store")
                    return False
                query_embedding = self._embedding_func([question])[0]
            
            query_hash = self._get_query_hash(question, doc_ids)
            cache_key = f"{self.CACHE_PREFIX}{query_hash}"
            
            # Prepare data
            cache_data = {
                'hash': query_hash,
                'question': question,
                'answer': answer,
                'sources': json.dumps(sources, ensure_ascii=False),
                'doc_ids': json.dumps(doc_ids or [], ensure_ascii=False),
                'embedding': self._serialize_embedding(query_embedding),
                'timestamp': str(time.time())
            }
            
            # Store in Redis
            redis_client.hset(cache_key, mapping=cache_data)
            redis_client.expire(cache_key, self.ttl_seconds)
            
            # Update index
            redis_client.zadd(self.INDEX_KEY, {query_hash: time.time()})
            
            # LRU eviction if needed
            self._evict_if_needed(redis_client)
            
            logger.info(f"[QueryCache] Cached query: {question[:50]}...")
            return True
            
        except Exception as e:
            logger.error(f"[QueryCache] Error during cache store: {e}")
            return False
    
    def _evict_if_needed(self, redis_client):
        """Evict oldest entries if cache exceeds max size."""
        try:
            cache_size = redis_client.zcard(self.INDEX_KEY)
            if cache_size > self.max_entries:
                # Remove oldest entries
                to_remove = cache_size - self.max_entries
                oldest_keys = redis_client.zrange(self.INDEX_KEY, 0, to_remove - 1)
                
                for key in oldest_keys:
                    if isinstance(key, bytes):
                        key = key.decode('utf-8')
                    redis_client.delete(f"{self.CACHE_PREFIX}{key}")
                    redis_client.zrem(self.INDEX_KEY, key)
                
                logger.info(f"[QueryCache] Evicted {to_remove} old entries")
        except Exception as e:
            logger.error(f"[QueryCache] Error during eviction: {e}")
    
    def clear(self) -> bool:
        """Clear all cached queries."""
        redis_client = get_redis_client()
        if redis_client is None:
            return False
        
        try:
            # Get all cache keys
            cache_keys = redis_client.zrange(self.INDEX_KEY, 0, -1)
            for key in cache_keys:
                if isinstance(key, bytes):
                    key = key.decode('utf-8')
                redis_client.delete(f"{self.CACHE_PREFIX}{key}")
            
            redis_client.delete(self.INDEX_KEY)
            logger.info("[QueryCache] Cache cleared")
            return True
        except Exception as e:
            logger.error(f"[QueryCache] Error during cache clear: {e}")
            return False
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        redis_client = get_redis_client()
        if redis_client is None:
            return {"status": "disconnected"}
        
        try:
            cache_size = redis_client.zcard(self.INDEX_KEY)
            return {
                "status": "connected",
                "entries": cache_size,
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "similarity_threshold": self.similarity_threshold
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}


# Global cache instance
_cache_instance: Optional[SemanticQueryCache] = None


def get_query_cache() -> SemanticQueryCache:
    """Get or create the global query cache instance."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = SemanticQueryCache()
    return _cache_instance

