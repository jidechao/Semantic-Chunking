"""Tests for semantic chunking algorithm."""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch

# Test the sentence splitter
class TestSentenceSplitter:
    """Test cases for sentence splitter."""
    
    def test_chinese_sentence_split(self):
        """Test Chinese text splitting."""
        from app.core.sentence_splitter import SentenceSplitter
        
        splitter = SentenceSplitter()
        text = "这是第一句话。这是第二句话！这是第三句话？"
        sentences = splitter.split(text)
        
        assert len(sentences) == 3
        assert "这是第一句话。" in sentences
        assert "这是第二句话！" in sentences
        assert "这是第三句话？" in sentences
    
    def test_english_sentence_split(self):
        """Test English text splitting."""
        from app.core.sentence_splitter import SentenceSplitter
        
        splitter = SentenceSplitter()
        text = "This is the first sentence. This is the second sentence! This is the third sentence?"
        sentences = splitter.split(text)
        
        assert len(sentences) == 3
    
    def test_mixed_language(self):
        """Test mixed Chinese and English text."""
        from app.core.sentence_splitter import SentenceSplitter
        
        splitter = SentenceSplitter()
        text = "这是中文句子。This is English. 又是中文！"
        sentences = splitter.split(text)
        
        assert len(sentences) >= 2  # Should handle mixed text
    
    def test_abbreviations(self):
        """Test that abbreviations don't cause incorrect splits."""
        from app.core.sentence_splitter import SentenceSplitter
        
        splitter = SentenceSplitter()
        text = "Dr. Smith went to the U.S. last week. He met Mr. Jones there."
        sentences = splitter.split(text)
        
        # Should be 2 sentences, not split on Dr. or U.S. or Mr.
        assert len(sentences) == 2


class TestSemanticChunker:
    """Test cases for semantic chunker."""
    
    def test_chunk_creation(self):
        """Test basic chunk creation."""
        from app.core.semantic_chunker import SemanticChunker, Chunk
        
        # Mock the embedding client
        mock_embedding = MagicMock()
        mock_embedding.embed_texts.return_value = np.random.rand(5, 1024)
        
        chunker = SemanticChunker(
            embedding_client=mock_embedding,
            max_chunk_size=100,
            new_sentence_threshold=0.5  # Low threshold to ensure grouping
        )
        
        # Test with simple text
        text = "第一句话。第二句话。第三句话。第四句话。第五句话。"
        chunks = chunker.chunk_text(text, "test_doc")
        
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)
    
    def test_max_chunk_size_respected(self):
        """Test that chunks don't exceed max size."""
        from app.core.semantic_chunker import SemanticChunker
        
        mock_embedding = MagicMock()
        # Return similar embeddings to encourage grouping
        similar_embeddings = np.ones((10, 1024)) + np.random.rand(10, 1024) * 0.01
        mock_embedding.embed_texts.return_value = similar_embeddings
        
        chunker = SemanticChunker(
            embedding_client=mock_embedding,
            max_chunk_size=50,  # Very small chunk size
            new_sentence_threshold=0.99  # Very high threshold
        )
        
        text = "这是一个很长的句子用于测试。" * 20
        chunks = chunker.chunk_text(text, "test_doc")
        
        # Each chunk should not significantly exceed max size
        for chunk in chunks:
            # Allow some flexibility due to tokenization
            assert chunk.token_count <= 100  # 2x buffer


class TestDocumentParser:
    """Test cases for document parser."""
    
    def test_supported_extensions(self):
        """Test getting supported extensions."""
        from app.core.document_parser import DocumentParser
        
        parser = DocumentParser()
        extensions = parser.get_supported_extensions()
        
        assert '.pdf' in extensions
        assert '.docx' in extensions
        assert '.html' in extensions
        assert '.md' in extensions
        assert '.txt' in extensions
    
    def test_get_parser_for_pdf(self):
        """Test parser selection for PDF."""
        from app.core.document_parser import DocumentParser, PDFParser
        
        parser = DocumentParser()
        pdf_parser = parser.get_parser("test.pdf")
        
        assert isinstance(pdf_parser, PDFParser)
    
    def test_unsupported_extension(self):
        """Test handling unsupported file types."""
        from app.core.document_parser import DocumentParser
        
        parser = DocumentParser()
        unsupported_parser = parser.get_parser("test.xyz")
        
        assert unsupported_parser is None


# Run with: pytest backend/tests/test_semantic_chunker.py -v

