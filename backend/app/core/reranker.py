"""DashScope Reranker integration for search result refinement.

Supports both synchronous (requests) and asynchronous (httpx) API calls.
"""

import asyncio
import time
from typing import List, Dict, Any, Optional
import requests
import httpx

from app.config import settings


class DashScopeReranker:
    """
    Reranker using Alibaba Cloud DashScope gte-rerank-v2 API.
    
    Ref: https://help.aliyun.com/zh/model-studio/text-rerank-api
    """
    
    def __init__(
        self,
        api_key: str = None,
        api_url: str = None,
        model: str = None,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0
    ):
        """
        Initialize reranker.
        
        Args:
            api_key: DashScope API key (defaults to settings)
            api_url: Rerank API URL (defaults to settings.rerank_api_url)
            model: Rerank model name (defaults to settings.rerank_model)
            max_retries: Max retry attempts
            retry_backoff_sec: Backoff time between retries
        """
        self.api_key = api_key or settings.dashscope_api_key
        self.api_url = api_url or settings.rerank_api_url
        self.model = model or settings.rerank_model
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: int = 5,
        return_documents: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Rerank documents by relevance to query.
        
        Args:
            query: Query text
            documents: List of document texts to rerank
            top_n: Number of top results to return
            return_documents: Whether to include document text in response
            
        Returns:
            List of dicts with keys: index, relevance_score, document (optional)
            Sorted by relevance_score descending.
        """
        if not documents:
            return []
        
        if not self.api_key:
            # No API key, return original order with dummy scores
            return [
                {"index": i, "relevance_score": 1.0 - i * 0.01, "document": doc}
                for i, doc in enumerate(documents[:top_n])
            ]
        
        # Limit documents to 500 (API max)
        docs_to_rerank = documents[:500]
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "input": {
                "query": query,
                "documents": docs_to_rerank
            },
            "parameters": {
                "return_documents": return_documents,
                "top_n": min(top_n, len(docs_to_rerank))
            }
        }
        
        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code == 200:
                    data = response.json()
                    # Response format: {"output": {"results": [...]}}
                    results = data.get("output", {}).get("results", [])
                    # Normalize output
                    normalized = []
                    for item in results:
                        normalized.append({
                            "index": item.get("index", 0),
                            "relevance_score": item.get("relevance_score", 0.0),
                            "document": item.get("document", {}).get("text", "")
                            if isinstance(item.get("document"), dict)
                            else item.get("document", "")
                        })
                    return normalized
                else:
                    last_error = f"Rerank API error: {response.status_code} - {response.text}"
                    
            except Exception as e:
                last_error = str(e)
            
            # Backoff before retry
            if attempt < self.max_retries - 1:
                time.sleep(self.retry_backoff_sec * (attempt + 1))
        
        # All retries failed, return original order
        print(f"[Reranker] All retries failed: {last_error}, returning original order")
        return [
            {"index": i, "relevance_score": 1.0 - i * 0.01, "document": doc}
            for i, doc in enumerate(documents[:top_n])
        ]
    
    # =========================================================================
    # Async Methods (for use in FastAPI async handlers)
    # =========================================================================
    
    async def rerank_async(
        self,
        query: str,
        documents: List[str],
        top_n: int = 5,
        return_documents: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Rerank documents by relevance to query (async).
        
        Uses httpx for true async HTTP calls.
        
        Args:
            query: Query text
            documents: List of document texts to rerank
            top_n: Number of top results to return
            return_documents: Whether to include document text in response
            
        Returns:
            List of dicts with keys: index, relevance_score, document (optional)
            Sorted by relevance_score descending.
        """
        if not documents:
            return []
        
        if not self.api_key:
            # No API key, return original order with dummy scores
            return [
                {"index": i, "relevance_score": 1.0 - i * 0.01, "document": doc}
                for i, doc in enumerate(documents[:top_n])
            ]
        
        # Limit documents to 500 (API max)
        docs_to_rerank = documents[:500]
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "input": {
                "query": query,
                "documents": docs_to_rerank
            },
            "parameters": {
                "return_documents": return_documents,
                "top_n": min(top_n, len(docs_to_rerank))
            }
        }
        
        last_error = None
        for attempt in range(self.max_retries):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        self.api_url,
                        headers=headers,
                        json=payload
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        # Response format: {"output": {"results": [...]}}
                        results = data.get("output", {}).get("results", [])
                        # Normalize output
                        normalized = []
                        for item in results:
                            normalized.append({
                                "index": item.get("index", 0),
                                "relevance_score": item.get("relevance_score", 0.0),
                                "document": item.get("document", {}).get("text", "")
                                if isinstance(item.get("document"), dict)
                                else item.get("document", "")
                            })
                        return normalized
                    else:
                        last_error = f"Rerank API error: {response.status_code} - {response.text}"
                        
            except Exception as e:
                last_error = str(e)
            
            # Backoff before retry
            if attempt < self.max_retries - 1:
                await asyncio.sleep(self.retry_backoff_sec * (attempt + 1))
        
        # All retries failed, return original order
        print(f"[Reranker] All retries failed: {last_error}, returning original order")
        return [
            {"index": i, "relevance_score": 1.0 - i * 0.01, "document": doc}
            for i, doc in enumerate(documents[:top_n])
        ]


# Singleton instance
_reranker: Optional[DashScopeReranker] = None


def get_reranker() -> DashScopeReranker:
    """Get or create reranker singleton."""
    global _reranker
    if _reranker is None:
        _reranker = DashScopeReranker()
    return _reranker

