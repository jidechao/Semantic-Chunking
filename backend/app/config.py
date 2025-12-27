"""Application configuration management."""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    dashscope_api_key: str = ""
    
    # Milvus / Zilliz Cloud Configuration
    milvus_uri: str = ""  # Zilliz Cloud URI (e.g., https://xxx.zillizcloud.com)
    milvus_token: str = ""  # Zilliz Cloud API Token
    milvus_host: str = "localhost"  # For local Milvus (fallback)
    milvus_port: int = 19530  # For local Milvus (fallback)
    milvus_collection_name: str = "semantic_chunks"
    
    @property
    def use_zilliz_cloud(self) -> bool:
        """Check if using Zilliz Cloud based on URI presence."""
        return bool(self.milvus_uri and self.milvus_token)
    
    # Embedding Configuration
    # qwen: 通义千问 DashScope Embedding
    # hash: 本地 hash 向量（仅用于无网络/验收，不保证语义质量）
    embedding_provider: str = "qwen"
    embedding_model: str = "text-embedding-v3"
    embedding_dimension: int = 1024
    embedding_api_url: str = ""  # Custom DashScope API URL (empty = use SDK default)
    embedding_max_retries: int = 3
    embedding_retry_backoff_sec: float = 1.0
    embedding_fallback_provider: str = "hash"
    
    # Reranker Configuration
    enable_rerank: bool = True
    rerank_api_url: str = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    rerank_model: str = "gte-rerank-v2"  # or "qwen3-rerank"
    rerank_top_n: int = 5  # Final top-N after reranking
    rerank_candidate_multiplier: int = 4  # Retrieve top_k * multiplier, then rerank
    
    # LLM Configuration
    llm_model: str = "qwen-turbo"
    
    # Multi-turn Chat Configuration
    chat_history_rounds: int = 5  # Keep recent N rounds in full, summarize older ones
    chat_enable_summary: bool = True  # Auto-summarize older history
    chat_enable_query_rewrite: bool = True  # Rewrite query to resolve references before retrieval
    chat_enable_multi_query: bool = True  # Decompose complex questions into sub-queries
    
    # Intent Classification (route queries to RAG or direct LLM)
    chat_enable_intent_classify: bool = True  # Enable intent classification before RAG
    chat_intent_llm_fallback: bool = True  # Use LLM to classify when rules are uncertain
    chat_multi_query_max: int = 3  # Maximum number of sub-queries to generate
    chat_enable_compression: bool = True  # Extract only relevant sentences from chunks
    chat_compression_max_sentences: int = 5  # Max sentences to extract per chunk
    # one-by-one: call LLM once per chunk; batch: single LLM call for all chunks
    chat_compression_mode: str = "one-by-one"
    
    # Semantic Chunking Configuration
    max_chunk_size: int = 512  # Maximum tokens per chunk
    init_threshold: float = 0.8  # Initial similarity threshold
    new_sentence_threshold: float = 0.85  # Threshold for adding new sentences
    chunk_overlap_ratio: float = 0.2  # Overlap ratio between adjacent chunks
    drift_band: float = 0.2  # Max-Min drift band: require (max_sim - min_sim) <= drift_band
    
    # Two-Pass Chunking (coarse -> fine)
    enable_two_pass: bool = True
    two_pass_coarse_threshold: float = 0.65  # Looser threshold for first pass
    two_pass_refine_min_sentences: int = 5  # Only refine chunks with >= N sentences
    two_pass_refine_threshold: float = 0.9  # Stricter threshold for second pass
    
    # Structure-aware chunking (don't split across headings)
    enable_heading_boundary: bool = True  # Treat [H1]-[H6] markers as hard boundaries
    heading_boundary_max_level: int = 3  # Only H1-H3 are hard boundaries (H4+ soft)
    
    # Hybrid retrieval (BM25 + Vector)
    enable_hybrid_search: bool = True
    hybrid_bm25_weight: float = 0.4  # Weight for BM25 in RRF fusion
    hybrid_vector_weight: float = 0.6  # Weight for vector in RRF fusion
    hybrid_rrf_k: int = 60  # RRF constant
    
    # Vector Index Configuration (HNSW)
    # Index type: HNSW (recommended), IVF_FLAT, AUTOINDEX (cloud)
    vector_index_type: str = "HNSW"
    # HNSW parameters
    hnsw_m: int = 16  # Max connections per node (4-64, higher=better recall, more memory)
    hnsw_ef_construction: int = 200  # Build-time search depth (8-512, higher=better index quality)
    hnsw_ef: int = 64  # Search-time depth (1-32768, higher=better recall, slower)
    # IVF parameters (fallback)
    ivf_nlist: int = 1024  # Number of clusters for IVF index
    
    # Redis Query Cache
    enable_query_cache: bool = True
    redis_url: str = "redis://localhost:6379/0"  # Redis connection URL
    cache_similarity_threshold: float = 0.95  # Similarity threshold for cache hit
    cache_ttl_seconds: int = 3600  # Cache TTL (1 hour)
    cache_max_entries: int = 1000  # Max cached queries (LRU eviction)

    # Sliding window resampling (long-distance dependency)
    enable_window_resampling: bool = True
    # Window ranges as fractions over sentence positions, e.g. "0-0.5,0.25-0.75,0.5-1.0"
    window_ranges: str = "0-0.5,0.25-0.75,0.5-1.0"
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    
    # File Upload
    upload_dir: str = "./uploads"
    max_file_size: int = 50 * 1024 * 1024  # 50MB
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

