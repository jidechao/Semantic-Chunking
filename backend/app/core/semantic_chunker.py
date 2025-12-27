"""Max-Min Semantic Chunking Algorithm Implementation (drift_band variant)."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import tiktoken

import re

from app.config import settings
from app.core.embedding import QwenEmbedding
from app.core.sentence_splitter import SentenceSplitter

# Heading marker pattern: [H1], [H2], ..., [H6]
HEADING_PATTERN = re.compile(r'^\[H([1-6])\]\s*')


@dataclass
class ChunkWindow:
    """Sliding window resampling artifact for a chunk."""
    window_id: str
    chunk_index: int
    start_sentence: int
    end_sentence: int
    content: str
    embedding: np.ndarray


@dataclass
class Chunk:
    """Represents a semantic chunk."""
    chunk_id: str
    chunk_index: int
    content: str
    sentences: List[str]
    embeddings: np.ndarray
    token_count: int
    sentence_count: int
    start_index: int
    end_index: int
    chunk_embedding: Optional[np.ndarray] = None
    windows: List[ChunkWindow] = field(default_factory=list)


class SemanticChunker:
    """
    Max-Min Semantic Chunking Algorithm.
    
    Core idea: Treat chunking as a time-series clustering problem.
    1. Embed each sentence independently
    2. Iterate through sentences in order
    3. For each new sentence, calculate similarity with current chunk
    4. If similarity >= threshold and chunk not full, add to current chunk
    5. Otherwise, start a new chunk
    """
    
    def __init__(
        self,
        embedding_client: QwenEmbedding = None,
        max_chunk_size: int = None,
        init_threshold: float = None,
        new_sentence_threshold: float = None,
        overlap_ratio: float = None,
        drift_band: float = None,
        enable_window_resampling: bool = None,
        window_ranges: str = None,
        enable_two_pass: bool = None,
    ):
        """
        Initialize semantic chunker.
        
        Args:
            embedding_client: Qwen embedding client
            max_chunk_size: Maximum tokens per chunk
            init_threshold: Initial similarity threshold (first two sentences)
            new_sentence_threshold: Threshold for adding new sentences
            overlap_ratio: Overlap ratio between adjacent chunks
            enable_two_pass: Enable two-pass chunking (coarse -> fine)
        """
        self.embedding_client = embedding_client or QwenEmbedding()
        self.sentence_splitter = SentenceSplitter()
        
        self.max_chunk_size = max_chunk_size or settings.max_chunk_size
        self.init_threshold = init_threshold or settings.init_threshold
        self.new_sentence_threshold = new_sentence_threshold or settings.new_sentence_threshold
        self.overlap_ratio = overlap_ratio or settings.chunk_overlap_ratio
        self.drift_band = drift_band if drift_band is not None else settings.drift_band

        self.enable_window_resampling = (
            enable_window_resampling
            if enable_window_resampling is not None
            else getattr(settings, "enable_window_resampling", True)
        )
        self.window_ranges = window_ranges if window_ranges is not None else getattr(settings, "window_ranges", "0-0.5,0.25-0.75,0.5-1.0")
        
        # Two-pass chunking settings
        self.enable_two_pass = (
            enable_two_pass
            if enable_two_pass is not None
            else getattr(settings, "enable_two_pass", True)
        )
        self.two_pass_coarse_threshold = getattr(settings, "two_pass_coarse_threshold", 0.65)
        self.two_pass_refine_min_sentences = getattr(settings, "two_pass_refine_min_sentences", 5)
        self.two_pass_refine_threshold = getattr(settings, "two_pass_refine_threshold", 0.9)
        
        # Structure-aware chunking (heading boundaries)
        self.enable_heading_boundary = getattr(settings, "enable_heading_boundary", True)
        self.heading_boundary_max_level = getattr(settings, "heading_boundary_max_level", 3)

        # Stats for observability
        self.stats = {
            "sentences": 0,
            "chunks": 0,
            "threshold_reject": 0,
            "size_reject": 0,
            "drift_reject": 0,
            "two_pass_refined": 0,  # Chunks that were refined in second pass
            "heading_splits": 0,  # Splits caused by heading boundaries
        }
        
        # Token counter
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Fallback: rough estimate (1 token ≈ 4 chars for English, 1.5 for Chinese)
            chinese_chars = len([c for c in text if '\u4e00' <= c <= '\u9fff'])
            other_chars = len(text) - chinese_chars
            return int(chinese_chars / 1.5 + other_chars / 4)
    
    def chunk_text(self, text: str, doc_id: str = "") -> List[Chunk]:
        """
        Chunk text using Max-Min semantic algorithm.
        
        Args:
            text: Input text to chunk
            doc_id: Document ID for chunk ID generation
            
        Returns:
            List of Chunk objects
        """
        # Step 1: Split into sentences
        sentences_with_indices = self.sentence_splitter.split_with_indices(text)
        
        if not sentences_with_indices:
            return []
        
        sentences = [s[0] for s in sentences_with_indices]
        indices = [(s[1], s[2]) for s in sentences_with_indices]
        self.stats["sentences"] = len(sentences)
        
        # Step 2: Embed all sentences
        print(f"Embedding {len(sentences)} sentences...")
        embeddings = self.embedding_client.embed_texts(sentences)
        
        # Step 3: Apply Max-Min clustering algorithm
        if self.enable_two_pass:
            # Two-pass: coarse first, then refine large chunks
            chunks = self._two_pass_clustering(sentences, embeddings, indices, doc_id)
        else:
            chunks = self._max_min_clustering(sentences, embeddings, indices, doc_id)
        self.stats["chunks"] = len(chunks)
        
        # Step 4: Apply overlap if needed
        if self.overlap_ratio > 0:
            chunks = self._apply_overlap(chunks)
        
        # Step 5: Generate chunk embeddings (average of sentence embeddings)
        for chunk in chunks:
            if len(chunk.embeddings) > 0:
                chunk.chunk_embedding = np.mean(chunk.embeddings, axis=0)

        # Step 6: Sliding window resampling (optional)
        if self.enable_window_resampling:
            for chunk in chunks:
                chunk.windows = self._generate_windows_for_chunk(chunk, doc_id)
        
        return chunks
    
    def _max_min_clustering(
        self,
        sentences: List[str],
        embeddings: np.ndarray,
        indices: List[tuple],
        doc_id: str
    ) -> List[Chunk]:
        """
        Apply Max-Min clustering algorithm.
        
        For each new sentence:
        - Calculate max similarity with current chunk sentences
        - If max_sim >= threshold and chunk not exceeding size, add to chunk
        - Otherwise, start new chunk
        """
        if len(sentences) == 0:
            return []
        
        chunks = []
        chunk_counter = 0
        
        # Initialize first chunk
        current_sentences = [sentences[0]]
        current_embeddings = [embeddings[0]]
        current_indices = [indices[0]]
        current_tokens = self.count_tokens(sentences[0])
        
        for i in range(1, len(sentences)):
            sentence = sentences[i]
            embedding = embeddings[i]
            idx = indices[i]
            sentence_tokens = self.count_tokens(sentence)
            
            # Check if this sentence is a heading (structure boundary)
            is_heading_boundary = False
            if self.enable_heading_boundary:
                heading_match = HEADING_PATTERN.match(sentence)
                if heading_match:
                    heading_level = int(heading_match.group(1))
                    if heading_level <= self.heading_boundary_max_level:
                        is_heading_boundary = True
                        self.stats["heading_splits"] += 1
            
            would_exceed_size = (current_tokens + sentence_tokens) > self.max_chunk_size
            if would_exceed_size:
                self.stats["size_reject"] += 1

            # Similarity stats
            similarities = cosine_similarity([embedding], current_embeddings)[0]
            max_sim = float(similarities.max())
            min_sim = float(similarities.min())

            # Threshold selection
            if len(current_embeddings) == 1:
                threshold = self.init_threshold
                passes_drift = True  # drift band not applied for the second sentence
            else:
                threshold = self.new_sentence_threshold
                passes_drift = (max_sim - min_sim) <= self.drift_band

            passes_threshold = max_sim >= threshold
            if not passes_threshold:
                self.stats["threshold_reject"] += 1
            if len(current_embeddings) > 1 and not passes_drift:
                self.stats["drift_reject"] += 1

            # Heading boundary forces a new chunk
            if is_heading_boundary:
                passes_threshold = False  # Force new chunk

            if passes_threshold and passes_drift and not would_exceed_size:
                # Add to current chunk
                current_sentences.append(sentence)
                current_embeddings.append(embedding)
                current_indices.append(idx)
                current_tokens += sentence_tokens
            else:
                # Save current chunk and start new one
                chunk = self._create_chunk(
                    chunk_id=f"{doc_id}_chunk_{chunk_counter}",
                    chunk_index=chunk_counter,
                    sentences=current_sentences,
                    embeddings=np.array(current_embeddings),
                    indices=current_indices,
                    token_count=current_tokens
                )
                chunks.append(chunk)
                chunk_counter += 1
                
                # Start new chunk
                current_sentences = [sentence]
                current_embeddings = [embedding]
                current_indices = [idx]
                current_tokens = sentence_tokens
        
        # Don't forget the last chunk
        if current_sentences:
            chunk = self._create_chunk(
                chunk_id=f"{doc_id}_chunk_{chunk_counter}",
                chunk_index=chunk_counter,
                sentences=current_sentences,
                embeddings=np.array(current_embeddings),
                indices=current_indices,
                token_count=current_tokens
            )
            chunks.append(chunk)
        
        return chunks
    
    def _two_pass_clustering(
        self,
        sentences: List[str],
        embeddings: np.ndarray,
        indices: List[tuple],
        doc_id: str
    ) -> List[Chunk]:
        """
        Two-pass clustering: coarse first, then refine large chunks.
        
        Pass 1: Use looser threshold to create larger chunks (capture "distant relatives")
        Pass 2: Refine chunks with many sentences using stricter threshold
        """
        if len(sentences) == 0:
            return []
        
        # === Pass 1: Coarse clustering with looser threshold ===
        coarse_chunks = self._max_min_clustering_with_params(
            sentences=sentences,
            embeddings=embeddings,
            indices=indices,
            doc_id=doc_id,
            init_threshold=self.two_pass_coarse_threshold,
            new_sentence_threshold=self.two_pass_coarse_threshold,
            drift_band=1.0,  # Disable drift check in coarse pass
            max_chunk_size=self.max_chunk_size * 2,  # Allow larger chunks in coarse pass
        )
        
        print(f"[TwoPass] Pass 1: {len(coarse_chunks)} coarse chunks")
        
        # === Pass 2: Refine large chunks ===
        final_chunks: List[Chunk] = []
        chunk_counter = 0
        
        for coarse_chunk in coarse_chunks:
            # Only refine chunks with enough sentences
            if coarse_chunk.sentence_count >= self.two_pass_refine_min_sentences:
                # Refine this chunk using stricter threshold
                refined = self._max_min_clustering_with_params(
                    sentences=coarse_chunk.sentences,
                    embeddings=coarse_chunk.embeddings,
                    indices=[(coarse_chunk.start_index, coarse_chunk.end_index)] * len(coarse_chunk.sentences),
                    doc_id=doc_id,
                    init_threshold=self.two_pass_refine_threshold,
                    new_sentence_threshold=self.two_pass_refine_threshold,
                    drift_band=self.drift_band,
                    max_chunk_size=self.max_chunk_size,
                )
                
                if len(refined) > 1:
                    self.stats["two_pass_refined"] += 1
                    print(f"[TwoPass] Refined chunk {coarse_chunk.chunk_index}: {coarse_chunk.sentence_count} sentences -> {len(refined)} sub-chunks")
                
                # Renumber and add refined chunks
                for sub_chunk in refined:
                    sub_chunk.chunk_id = f"{doc_id}_chunk_{chunk_counter}"
                    sub_chunk.chunk_index = chunk_counter
                    final_chunks.append(sub_chunk)
                    chunk_counter += 1
            else:
                # Keep chunk as-is
                coarse_chunk.chunk_id = f"{doc_id}_chunk_{chunk_counter}"
                coarse_chunk.chunk_index = chunk_counter
                final_chunks.append(coarse_chunk)
                chunk_counter += 1
        
        print(f"[TwoPass] Pass 2: {len(final_chunks)} final chunks (refined {self.stats['two_pass_refined']} chunks)")
        
        return final_chunks
    
    def _max_min_clustering_with_params(
        self,
        sentences: List[str],
        embeddings: np.ndarray,
        indices: List[tuple],
        doc_id: str,
        init_threshold: float,
        new_sentence_threshold: float,
        drift_band: float,
        max_chunk_size: int,
    ) -> List[Chunk]:
        """
        Apply Max-Min clustering with custom parameters.
        Used by two-pass clustering for different thresholds.
        """
        if len(sentences) == 0:
            return []
        
        chunks = []
        chunk_counter = 0
        
        # Initialize first chunk
        current_sentences = [sentences[0]]
        current_embeddings = [embeddings[0]]
        current_indices = [indices[0]]
        current_tokens = self.count_tokens(sentences[0])
        
        for i in range(1, len(sentences)):
            sentence = sentences[i]
            embedding = embeddings[i]
            idx = indices[i]
            sentence_tokens = self.count_tokens(sentence)
            
            # Check if this sentence is a heading (structure boundary)
            is_heading_boundary = False
            if self.enable_heading_boundary:
                heading_match = HEADING_PATTERN.match(sentence)
                if heading_match:
                    heading_level = int(heading_match.group(1))
                    if heading_level <= self.heading_boundary_max_level:
                        is_heading_boundary = True
            
            would_exceed_size = (current_tokens + sentence_tokens) > max_chunk_size
            
            # Similarity stats
            similarities = cosine_similarity([embedding], current_embeddings)[0]
            max_sim = float(similarities.max())
            min_sim = float(similarities.min())
            
            # Threshold selection
            if len(current_embeddings) == 1:
                threshold = init_threshold
                passes_drift = True
            else:
                threshold = new_sentence_threshold
                passes_drift = (max_sim - min_sim) <= drift_band
            
            passes_threshold = max_sim >= threshold
            
            # Heading boundary forces a new chunk
            if is_heading_boundary:
                passes_threshold = False
            
            if passes_threshold and passes_drift and not would_exceed_size:
                # Add to current chunk
                current_sentences.append(sentence)
                current_embeddings.append(embedding)
                current_indices.append(idx)
                current_tokens += sentence_tokens
            else:
                # Save current chunk and start new one
                chunk = self._create_chunk(
                    chunk_id=f"{doc_id}_chunk_{chunk_counter}",
                    chunk_index=chunk_counter,
                    sentences=current_sentences,
                    embeddings=np.array(current_embeddings),
                    indices=current_indices,
                    token_count=current_tokens
                )
                chunks.append(chunk)
                chunk_counter += 1
                
                # Start new chunk
                current_sentences = [sentence]
                current_embeddings = [embedding]
                current_indices = [idx]
                current_tokens = sentence_tokens
        
        # Don't forget the last chunk
        if current_sentences:
            chunk = self._create_chunk(
                chunk_id=f"{doc_id}_chunk_{chunk_counter}",
                chunk_index=chunk_counter,
                sentences=current_sentences,
                embeddings=np.array(current_embeddings),
                indices=current_indices,
                token_count=current_tokens
            )
            chunks.append(chunk)
        
        return chunks
    
    def _create_chunk(
        self,
        chunk_id: str,
        chunk_index: int,
        sentences: List[str],
        embeddings: np.ndarray,
        indices: List[tuple],
        token_count: int
    ) -> Chunk:
        """Create a Chunk object."""
        content = " ".join(sentences)
        start_index = indices[0][0] if indices else 0
        end_index = indices[-1][1] if indices else 0
        
        return Chunk(
            chunk_id=chunk_id,
            chunk_index=chunk_index,
            content=content,
            sentences=sentences,
            embeddings=embeddings,
            token_count=token_count,
            sentence_count=len(sentences),
            start_index=start_index,
            end_index=end_index
        )
    
    def _apply_overlap(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Apply overlap between adjacent chunks.
        Adds sentences from previous chunk to beginning of current chunk.
        """
        if len(chunks) <= 1 or self.overlap_ratio <= 0:
            return chunks
        
        overlapped_chunks = [chunks[0]]
        
        for i in range(1, len(chunks)):
            current_chunk = chunks[i]
            prev_chunk = chunks[i - 1]
            
            # Token-based overlap (more stable than sentence-count based)
            target_overlap_tokens = max(1, int(prev_chunk.token_count * self.overlap_ratio))
            overlap_sentences, overlap_embeddings = self._select_tail_by_tokens(
                prev_chunk.sentences,
                prev_chunk.embeddings,
                target_overlap_tokens,
            )
            
            # Create new chunk with overlap
            new_sentences = overlap_sentences + current_chunk.sentences
            new_embeddings = np.vstack([overlap_embeddings, current_chunk.embeddings])
            new_content = " ".join(new_sentences)
            new_token_count = self.count_tokens(new_content)
            
            new_chunk = Chunk(
                chunk_id=current_chunk.chunk_id,
                chunk_index=current_chunk.chunk_index,
                content=new_content,
                sentences=new_sentences,
                embeddings=new_embeddings,
                token_count=new_token_count,
                sentence_count=len(new_sentences),
                start_index=max(0, current_chunk.start_index - len(" ".join(overlap_sentences))),
                end_index=current_chunk.end_index
            )
            
            overlapped_chunks.append(new_chunk)
        
        return overlapped_chunks

    def _select_tail_by_tokens(
        self,
        sentences: List[str],
        embeddings: np.ndarray,
        target_tokens: int,
    ) -> Tuple[List[str], np.ndarray]:
        """Select tail sentences whose token sum is close to target_tokens."""
        if not sentences:
            return [], np.empty((0,))

        selected = []
        selected_embeds = []
        token_sum = 0

        for s, e in zip(reversed(sentences), reversed(list(embeddings))):
            selected.append(s)
            selected_embeds.append(e)
            token_sum += self.count_tokens(s)
            if token_sum >= target_tokens:
                break

        selected = list(reversed(selected))
        selected_embeds = np.array(list(reversed(selected_embeds)))
        return selected, selected_embeds

    def _parse_window_ranges(self) -> List[Tuple[float, float]]:
        """Parse window ranges string from settings."""
        raw = self.window_ranges or "0-0.5,0.25-0.75,0.5-1.0"
        ranges: List[Tuple[float, float]] = []
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            a, b = part.split("-", 1)
            start = float(a)
            end = float(b)
            if start < 0 or end > 1 or start >= end:
                continue
            ranges.append((start, end))
        return ranges or [(0.0, 1.0)]

    def _generate_windows_for_chunk(self, chunk: Chunk, doc_id: str) -> List[ChunkWindow]:
        """Generate sliding-window embeddings for a chunk (by sentence positions)."""
        if chunk.sentence_count <= 1:
            return []

        ranges = self._parse_window_ranges()
        windows: List[ChunkWindow] = []
        n = chunk.sentence_count

        for w_idx, (start_f, end_f) in enumerate(ranges):
            start_i = int(round(start_f * (n - 1)))
            end_i = int(round(end_f * (n - 1)))
            if end_i <= start_i:
                end_i = min(n - 1, start_i + 1)

            # end_i is inclusive; slice end is exclusive
            sent_slice = chunk.sentences[start_i : end_i + 1]
            emb_slice = chunk.embeddings[start_i : end_i + 1]
            if len(sent_slice) == 0:
                continue

            content = " ".join(sent_slice)
            emb = np.mean(emb_slice, axis=0)
            windows.append(
                ChunkWindow(
                    window_id=f"{doc_id}_chunk_{chunk.chunk_index}_win_{w_idx}",
                    chunk_index=chunk.chunk_index,
                    start_sentence=start_i,
                    end_sentence=end_i,
                    content=content,
                    embedding=emb,
                )
            )

        return windows
    
    def chunk_with_config(
        self,
        text: str,
        doc_id: str,
        max_chunk_size: int = None,
        init_threshold: float = None,
        new_sentence_threshold: float = None,
        overlap_ratio: float = None,
        drift_band: float = None,
        enable_window_resampling: bool = None,
        window_ranges: str = None,
        enable_two_pass: bool = None,
    ) -> List[Chunk]:
        """
        Chunk text with custom configuration.
        
        Args:
            text: Input text
            doc_id: Document ID
            max_chunk_size: Override max chunk size
            init_threshold: Override init threshold
            new_sentence_threshold: Override new sentence threshold
            overlap_ratio: Override overlap ratio
            enable_two_pass: Override two-pass chunking setting
            
        Returns:
            List of Chunk objects
        """
        # Temporarily override settings
        orig_max_chunk_size = self.max_chunk_size
        orig_init_threshold = self.init_threshold
        orig_new_sentence_threshold = self.new_sentence_threshold
        orig_overlap_ratio = self.overlap_ratio
        orig_drift_band = self.drift_band
        orig_enable_window_resampling = self.enable_window_resampling
        orig_window_ranges = self.window_ranges
        orig_enable_two_pass = self.enable_two_pass
        
        try:
            if max_chunk_size is not None:
                self.max_chunk_size = max_chunk_size
            if init_threshold is not None:
                self.init_threshold = init_threshold
            if new_sentence_threshold is not None:
                self.new_sentence_threshold = new_sentence_threshold
            if overlap_ratio is not None:
                self.overlap_ratio = overlap_ratio
            if drift_band is not None:
                self.drift_band = drift_band
            if enable_window_resampling is not None:
                self.enable_window_resampling = enable_window_resampling
            if window_ranges is not None:
                self.window_ranges = window_ranges
            if enable_two_pass is not None:
                self.enable_two_pass = enable_two_pass
            
            return self.chunk_text(text, doc_id)
        finally:
            # Restore original settings
            self.max_chunk_size = orig_max_chunk_size
            self.init_threshold = orig_init_threshold
            self.new_sentence_threshold = orig_new_sentence_threshold
            self.overlap_ratio = orig_overlap_ratio
            self.drift_band = orig_drift_band
            self.enable_window_resampling = orig_enable_window_resampling
            self.window_ranges = orig_window_ranges
            self.enable_two_pass = orig_enable_two_pass

