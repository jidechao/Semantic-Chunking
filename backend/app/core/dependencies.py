"""Dependency injection module for FastAPI.

Provides singleton instances of core clients to avoid repeated initialization
and enable proper dependency injection in route handlers.
"""

from functools import lru_cache
from typing import Generator

from app.core.embedding import QwenEmbedding
from app.core.llm import QwenLLM
from app.core.intent_classifier import IntentClassifier
from app.core.reranker import DashScopeReranker


@lru_cache()
def get_embedding_client() -> QwenEmbedding:
    """
    Get singleton embedding client.
    
    Uses lru_cache to ensure only one instance is created.
    
    Returns:
        QwenEmbedding instance
    """
    return QwenEmbedding()


@lru_cache()
def get_llm_client() -> QwenLLM:
    """
    Get singleton LLM client.
    
    Uses lru_cache to ensure only one instance is created.
    
    Returns:
        QwenLLM instance
    """
    return QwenLLM()


@lru_cache()
def get_intent_classifier() -> IntentClassifier:
    """
    Get singleton intent classifier.
    
    Uses lru_cache to ensure only one instance is created.
    
    Returns:
        IntentClassifier instance
    """
    return IntentClassifier()


@lru_cache()
def get_reranker() -> DashScopeReranker:
    """
    Get singleton reranker client.
    
    Uses lru_cache to ensure only one instance is created.
    
    Returns:
        DashScopeReranker instance
    """
    return DashScopeReranker()


def clear_caches() -> None:
    """
    Clear all cached instances.
    
    Useful for testing or when configuration changes.
    """
    get_embedding_client.cache_clear()
    get_llm_client.cache_clear()
    get_intent_classifier.cache_clear()
    get_reranker.cache_clear()

