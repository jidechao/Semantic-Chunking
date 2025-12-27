"""Milvus vector database client.

Supports both local Milvus and Zilliz Cloud.
Includes a lightweight schema migration strategy: if an existing collection
doesn't contain required fields for window resampling, a new collection with
suffix `_v3` is created and used.

v3 Schema adds:
- sparse_vector field for native BM25 full-text search
- BM25 Function to auto-generate sparse vectors from content
- Jieba tokenizer for Chinese text
"""

from typing import Optional, Set
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    Function,
    FunctionType,
    utility
)

from app.config import settings


class MilvusClient:
    """
    Milvus vector database client for managing connections and collections.
    Supports both local Milvus and Zilliz Cloud.
    """
    
    def __init__(
        self,
        uri: str = None,
        token: str = None,
        host: str = None,
        port: int = None,
        collection_name: str = None
    ):
        """
        Initialize Milvus client.
        
        Args:
            uri: Zilliz Cloud URI (takes precedence over host/port)
            token: Zilliz Cloud API token
            host: Milvus server host (for local deployment)
            port: Milvus server port (for local deployment)
            collection_name: Name of the collection
        """
        # Zilliz Cloud configuration
        self.uri = uri or settings.milvus_uri
        self.token = token or settings.milvus_token
        
        # Local Milvus fallback
        self.host = host or settings.milvus_host
        self.port = port or settings.milvus_port
        
        self.collection_name = collection_name or settings.milvus_collection_name
        self.dimension = settings.embedding_dimension
        self.use_cloud = settings.use_zilliz_cloud
        
        self._connected = False
        self._collection: Optional[Collection] = None
    
    def connect(self, alias: str = "default") -> None:
        """
        Connect to Milvus server or Zilliz Cloud.
        
        Args:
            alias: Connection alias
        """
        try:
            if self.use_cloud:
                # Connect to Zilliz Cloud
                connections.connect(
                    alias=alias,
                    uri=self.uri,
                    token=self.token
                )
                self._connected = True
                print(f"[OK] Connected to Zilliz Cloud: {self.uri}")
            else:
                # Connect to local Milvus
                connections.connect(
                    alias=alias,
                    host=self.host,
                    port=self.port
                )
                self._connected = True
                print(f"[OK] Connected to local Milvus at {self.host}:{self.port}")
        except Exception as e:
            self._connected = False
            raise Exception(f"Failed to connect to Milvus: {str(e)}")
    
    def disconnect(self, alias: str = "default") -> None:
        """Disconnect from Milvus server."""
        try:
            connections.disconnect(alias)
            self._connected = False
        except Exception:
            pass
    
    def is_connected(self) -> bool:
        """Check if connected to Milvus."""
        try:
            if self._connected:
                # Verify connection is still alive
                utility.list_collections()
                return True
        except Exception:
            self._connected = False
        return False
    
    def create_collection_if_not_exists(self) -> Collection:
        """
        Create collection if it doesn't exist.
        
        v3 Schema includes:
        - Dense vector (embedding) for semantic search
        - Sparse vector (sparse_vector) for BM25 full-text search
        - BM25 Function with Jieba tokenizer for Chinese
        
        Returns:
            Collection object
        """
        # v3 required fields include sparse_vector for native BM25
        required_fields: Set[str] = {
            "id",
            "doc_id",
            "filename",
            "chunk_index",
            "chunk_type",
            "window_start",
            "window_end",
            "content",
            "token_count",
            "sentence_count",
            "embedding",
            "sparse_vector",  # NEW: for native BM25
        }

        if utility.has_collection(self.collection_name):
            existing = Collection(self.collection_name)
            try:
                existing_fields = {f.name for f in existing.schema.fields}
            except Exception:
                existing_fields = set()

            if required_fields.issubset(existing_fields):
                self._collection = existing
                self._collection.load()
                print(f"Loaded existing collection: {self.collection_name}")
                return self._collection

            # Schema mismatch: keep old collection untouched, create a new one
            new_name = f"{self.collection_name}_v3"
            print(
                f"[WARN] Collection schema mismatch for `{self.collection_name}`. "
                f"Creating and using `{new_name}` for native BM25 + hybrid search."
            )
            self.collection_name = new_name
            if utility.has_collection(self.collection_name):
                self._collection = Collection(self.collection_name)
                self._collection.load()
                print(f"Loaded existing v3 collection: {self.collection_name}")
                return self._collection
        
        # Define schema (v3) - with native BM25 support
        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.VARCHAR,
                is_primary=True,
                max_length=200
            ),
            FieldSchema(
                name="doc_id",
                dtype=DataType.VARCHAR,
                max_length=100
            ),
            FieldSchema(
                name="filename",
                dtype=DataType.VARCHAR,
                max_length=500
            ),
            FieldSchema(
                name="chunk_index",
                dtype=DataType.INT64
            ),
            FieldSchema(
                name="chunk_type",
                dtype=DataType.VARCHAR,
                max_length=20
            ),
            FieldSchema(
                name="window_start",
                dtype=DataType.INT64
            ),
            FieldSchema(
                name="window_end",
                dtype=DataType.INT64
            ),
            # Content field with Jieba analyzer for BM25
            FieldSchema(
                name="content",
                dtype=DataType.VARCHAR,
                max_length=65535,
                enable_analyzer=True,  # Enable text analysis for BM25
                enable_match=True,     # Enable text matching
                analyzer_params={
                    "type": "chinese"  # Use built-in Chinese analyzer (Jieba + cnalphanumonly)
                }
            ),
            FieldSchema(
                name="token_count",
                dtype=DataType.INT64
            ),
            FieldSchema(
                name="sentence_count",
                dtype=DataType.INT64
            ),
            # Dense vector for semantic search
            FieldSchema(
                name="embedding",
                dtype=DataType.FLOAT_VECTOR,
                dim=self.dimension
            ),
            # Sparse vector for BM25 full-text search (auto-generated by BM25 function)
            FieldSchema(
                name="sparse_vector",
                dtype=DataType.SPARSE_FLOAT_VECTOR
            )
        ]
        
        schema = CollectionSchema(fields=fields, description="Semantic chunks collection (v3) with native BM25")
        
        # Add BM25 function to auto-generate sparse vectors from content
        bm25_function = Function(
            name="bm25_function",
            function_type=FunctionType.BM25,
            input_field_names=["content"],
            output_field_names=["sparse_vector"]
        )
        schema.add_function(bm25_function)
        
        # Create collection
        self._collection = Collection(
            name=self.collection_name,
            schema=schema
        )
        
        # Create index for dense vector field
        if self.use_cloud:
            # Zilliz Cloud: use AUTOINDEX (managed by cloud)
            dense_index_params = {
                "metric_type": "COSINE",
                "index_type": "AUTOINDEX"
            }
        elif settings.vector_index_type.upper() == "HNSW":
            # HNSW: best for high-recall scenarios
            # M: max connections per node (higher = better recall, more memory)
            # efConstruction: build-time search depth (higher = better quality)
            dense_index_params = {
                "metric_type": "COSINE",
                "index_type": "HNSW",
                "params": {
                    "M": settings.hnsw_m,
                    "efConstruction": settings.hnsw_ef_construction
                }
            }
            print(f"[Index] Using HNSW: M={settings.hnsw_m}, efConstruction={settings.hnsw_ef_construction}")
        else:
            # IVF_FLAT: good balance of speed and accuracy
            dense_index_params = {
                "metric_type": "COSINE",
                "index_type": "IVF_FLAT",
                "params": {"nlist": settings.ivf_nlist}
            }
            print(f"[Index] Using IVF_FLAT: nlist={settings.ivf_nlist}")
        
        self._collection.create_index(
            field_name="embedding",
            index_params=dense_index_params
        )
        
        # Create index for sparse vector field (BM25)
        sparse_index_params = {
            "metric_type": "BM25",
            "index_type": "SPARSE_INVERTED_INDEX"
        }
        self._collection.create_index(
            field_name="sparse_vector",
            index_params=sparse_index_params
        )
        
        # Load collection into memory
        self._collection.load()
        
        print(f"Created new v3 collection with native BM25: {self.collection_name}")
        return self._collection
    
    def get_collection(self) -> Collection:
        """Get the collection object."""
        if self._collection is None:
            self._collection = self.create_collection_if_not_exists()
        return self._collection
    
    def drop_collection(self) -> None:
        """Drop the collection."""
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            self._collection = None
            print(f"Dropped collection: {self.collection_name}")

