"""Qwen Embedding integration using DashScope SDK.

Supports both synchronous (SDK) and asynchronous (httpx) API calls.
"""

from typing import List, Union
import asyncio
import hashlib
import time
import numpy as np
import httpx
import dashscope
from dashscope import TextEmbedding

from app.config import settings

# DashScope Embedding API constants
DASHSCOPE_EMBEDDING_URL = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
DASHSCOPE_EMBEDDING_BATCH_SIZE = 10
DASHSCOPE_MAX_TEXT_LENGTH = 8000


class QwenEmbedding:
    """
    Qwen Embedding client using Alibaba Cloud DashScope.
    Uses text-embedding-v3 model for high-quality embeddings.
    """
    
    def __init__(self, api_key: str = None, model: str = None):
        """
        Initialize embedding client.
        
        Args:
            api_key: DashScope API key (defaults to settings)
            model: Embedding model name (defaults to settings)
        """
        self.api_key = api_key or settings.dashscope_api_key
        self.model = model or settings.embedding_model
        self.dimension = settings.embedding_dimension
        self.provider = getattr(settings, "embedding_provider", "qwen").lower().strip()
        self.max_retries = int(getattr(settings, "embedding_max_retries", 3))
        self.retry_backoff_sec = float(getattr(settings, "embedding_retry_backoff_sec", 1.0))
        self.fallback_provider = getattr(settings, "embedding_fallback_provider", "hash").lower().strip()
        
        # Set API key and optional custom URL
        if self.provider == "qwen":
            dashscope.api_key = self.api_key
            # Set custom API URL if configured
            if hasattr(settings, 'embedding_api_url') and settings.embedding_api_url:
                dashscope.base_http_api_url = settings.embedding_api_url
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as numpy array
        """
        embeddings = self.embed_texts([text])
        return embeddings[0]
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            Array of embedding vectors, shape (n_texts, dimension)
        """
        if not texts:
            return np.array([])

        # Local hash embedding provider (for offline / acceptance testing)
        if self.provider == "hash":
            return self._hash_embed_texts(texts)
        
        # DashScope text-embedding-v3 限制批量大小为 10
        all_embeddings = []
        
        for i in range(0, len(texts), DASHSCOPE_EMBEDDING_BATCH_SIZE):
            batch = texts[i:i + DASHSCOPE_EMBEDDING_BATCH_SIZE]
            batch_embeddings = self._embed_batch(batch)
            all_embeddings.extend(batch_embeddings)
        
        return np.array(all_embeddings)
    
    def _clean_texts(self, texts: List[str]) -> List[str]:
        """Clean and prepare texts for embedding."""
        cleaned_texts = []
        for text in texts:
            # Handle case where text might be dict instead of string
            if isinstance(text, dict):
                text = text.get('text', '') or text.get('content', '') or str(text)
            text = str(text).strip() if text else ""
            if not text:
                text = " "  # Use space for empty text
            # Limit text length to avoid API errors
            if len(text) > DASHSCOPE_MAX_TEXT_LENGTH:
                text = text[:DASHSCOPE_MAX_TEXT_LENGTH]
            cleaned_texts.append(text)
        return cleaned_texts
    
    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts (synchronous)."""
        cleaned_texts = self._clean_texts(texts)
        
        last_err = None
        for attempt in range(1, max(1, self.max_retries) + 1):
            try:
                response = TextEmbedding.call(
                    model=self.model,
                    input=cleaned_texts,
                    dimension=self.dimension
                )
                
                if response.status_code == 200:
                    embeddings = [item['embedding'] for item in response.output['embeddings']]
                    return embeddings
                else:
                    raise Exception(f"Embedding API error: {response.code} - {response.message}")
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * attempt)
                    continue
                break

        # Fallback if configured
        if self.fallback_provider == "hash":
            return self._hash_embed_texts(cleaned_texts).tolist()

        raise Exception(f"Failed to generate embeddings: {str(last_err)}")
    
    async def _embed_batch_async(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts (asynchronous using httpx)."""
        cleaned_texts = self._clean_texts(texts)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "input": {
                "texts": cleaned_texts
            },
            "parameters": {
                "dimension": self.dimension
            }
        }
        
        last_err = None
        for attempt in range(1, max(1, self.max_retries) + 1):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        DASHSCOPE_EMBEDDING_URL,
                        headers=headers,
                        json=payload
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        embeddings = [item['embedding'] for item in data['output']['embeddings']]
                        return embeddings
                    else:
                        raise Exception(f"Embedding API error: {response.status_code} - {response.text}")
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff_sec * attempt)
                    continue
                break
        
        # Fallback if configured
        if self.fallback_provider == "hash":
            return self._hash_embed_texts(cleaned_texts).tolist()
        
        raise Exception(f"Failed to generate embeddings: {str(last_err)}")

    def _hash_embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Deterministic local embeddings by hashing text.
        NOTE: This is NOT semantic, only for offline pipeline validation.
        """
        vecs = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8", errors="ignore")).digest()
            # Expand to desired dimension deterministically
            buf = bytearray()
            cur = h
            while len(buf) < self.dimension * 4:
                buf.extend(cur)
                cur = hashlib.sha256(cur).digest()
            arr = np.frombuffer(bytes(buf[: self.dimension * 4]), dtype=np.uint32).astype(np.float32)
            # Normalize to unit vector
            arr = arr - arr.mean()
            norm = np.linalg.norm(arr) + 1e-10
            vecs.append(arr / norm)
        return np.stack(vecs, axis=0)
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a query.
        This is an alias for embed_text but can be customized for query-specific processing.
        
        Args:
            query: Query text
            
        Returns:
            Query embedding vector
        """
        return self.embed_text(query)
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score (-1 to 1)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def batch_cosine_similarity(self, query_vec: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """
        Calculate cosine similarity between a query and multiple vectors.
        
        Args:
            query_vec: Query vector, shape (dimension,)
            vectors: Matrix of vectors, shape (n, dimension)
            
        Returns:
            Array of similarity scores, shape (n,)
        """
        if len(vectors) == 0:
            return np.array([])
        
        # Normalize vectors
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        vectors_norm = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10)
        
        # Calculate similarities
        similarities = np.dot(vectors_norm, query_norm)
        
        return similarities
    
    # =========================================================================
    # Async Methods (for use in FastAPI async handlers)
    # =========================================================================
    
    async def embed_text_async(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text (async).
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as numpy array
        """
        embeddings = await self.embed_texts_async([text])
        return embeddings[0]
    
    async def embed_texts_async(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts (async).
        
        Uses httpx for true async HTTP calls, avoiding event loop blocking.
        
        Args:
            texts: List of input texts
            
        Returns:
            Array of embedding vectors, shape (n_texts, dimension)
        """
        if not texts:
            return np.array([])
        
        # Local hash embedding provider (for offline / acceptance testing)
        if self.provider == "hash":
            return self._hash_embed_texts(texts)
        
        # Process in batches
        all_embeddings = []
        
        for i in range(0, len(texts), DASHSCOPE_EMBEDDING_BATCH_SIZE):
            batch = texts[i:i + DASHSCOPE_EMBEDDING_BATCH_SIZE]
            batch_embeddings = await self._embed_batch_async(batch)
            all_embeddings.extend(batch_embeddings)
        
        return np.array(all_embeddings)
    
    async def embed_query_async(self, query: str) -> np.ndarray:
        """
        Generate embedding for a query (async).
        
        Args:
            query: Query text
            
        Returns:
            Query embedding vector
        """
        return await self.embed_text_async(query)

