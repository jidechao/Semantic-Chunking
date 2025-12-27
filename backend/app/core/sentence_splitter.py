"""Sentence splitter supporting Chinese and English text with enhanced rules."""

import re
from typing import List, Tuple


class SentenceSplitter:
    """
    Enhanced sentence splitter that handles both Chinese and English text.
    
    Key improvements for Chinese:
    - Handles ellipsis (……, ...) correctly
    - Protects content inside quotes (不切分引号内的句号)
    - Protects standard/spec numbers (GB/T 1.1, ISO 9001)
    - Handles semicolon as optional sentence boundary
    """
    
    def __init__(self):
        # Chinese sentence ending punctuation (prioritize multi-char patterns)
        # Note: 。！？ are standard endings; ；is optional (softer boundary)
        self.chinese_endings_strong = ['……', '...', '。', '！', '？']
        self.chinese_endings_weak = ['；']  # Semicolon as softer boundary
        
        # Patterns to protect from splitting
        self.protect_patterns = [
            # Standard numbers: GB/T 1.1-2020, GB/T44555—2024, ISO 9001:2015
            (r'(GB/?T?\s*\d+(?:\.\d+)?(?:—|[-–])\d+)', '__GBSTD__'),
            (r'(GB/?T?\s*\d+(?:\.\d+)?)', '__GBNUM__'),
            (r'(ISO\s*\d+(?::\d+)?)', '__ISO__'),
            # Decimal numbers: 3.14, 0.5
            (r'(\d+\.\d+)', '__DECIMAL__'),
            # Version numbers: v1.0, V2.3.1
            (r'([vV]\d+(?:\.\d+)+)', '__VERSION__'),
            # Date formats: 2024.08.23, 2024-08-23
            (r'(\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2})', '__DATE__'),
        ]
        
        # Common abbreviations that should not split sentences
        self.abbreviations = {
            'Mr.', 'Mrs.', 'Ms.', 'Dr.', 'Prof.', 'Jr.', 'Sr.',
            'Inc.', 'Ltd.', 'Corp.', 'Co.', 'vs.', 'etc.', 'e.g.', 'i.e.',
            'U.S.', 'U.K.', 'U.N.', 'E.U.', 'Ph.D.', 'M.D.',
            'No.', 'Vol.', 'pp.', 'Fig.', 'Tab.',
        }
        
        # Minimum sentence length (characters)
        self.min_sentence_length = 5
    
    def split(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Input text to split
            
        Returns:
            List of sentences
        """
        if not text or not text.strip():
            return []
        
        # First, split by paragraphs
        paragraphs = self._split_paragraphs(text)
        
        sentences = []
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # Detect if paragraph is primarily Chinese or English
            if self._is_chinese_dominant(paragraph):
                para_sentences = self._split_chinese(paragraph)
            else:
                para_sentences = self._split_english(paragraph)
            
            sentences.extend(para_sentences)
        
        # Filter out very short sentences and clean up
        sentences = [s.strip() for s in sentences if len(s.strip()) >= self.min_sentence_length]
        
        return sentences
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        # Split by double newlines or single newlines with significant gaps
        paragraphs = re.split(r'\n\s*\n|\n{2,}', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _is_chinese_dominant(self, text: str) -> bool:
        """Check if text is primarily Chinese."""
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        total_chars = len(re.findall(r'\S', text))
        
        if total_chars == 0:
            return False
        
        return chinese_chars / total_chars > 0.3
    
    def _protect_text(self, text: str) -> Tuple[str, dict]:
        """
        Protect special patterns from being split.
        
        Returns:
            (protected_text, restoration_dict)
        """
        protected = text
        restorations = {}
        counter = 0
        
        # Protect quoted content (Chinese quotes: ""、''；English quotes: "", '')
        # Match content inside quotes and replace with placeholders
        quote_patterns = [
            (r'"([^"]*)"', '\u201c', '\u201d'),  # Chinese double quotes ""
            (r'\u2018([^\u2019]*)\u2019', '\u2018', '\u2019'),  # Chinese single quotes ''
            (r'"([^"]*)"', '"', '"'),      # English double quotes
            (r"'([^']*)'", "'", "'"),      # English single quotes
        ]
        
        for pattern, open_q, close_q in quote_patterns:
            matches = list(re.finditer(pattern, protected))
            for match in reversed(matches):  # Reverse to preserve indices
                placeholder = f"__QUOTE{counter}__"
                restorations[placeholder] = match.group(0)
                protected = protected[:match.start()] + placeholder + protected[match.end():]
                counter += 1
        
        # Protect other patterns
        for pattern, placeholder_base in self.protect_patterns:
            matches = list(re.finditer(pattern, protected))
            for match in reversed(matches):
                placeholder = f"{placeholder_base}{counter}__"
                restorations[placeholder] = match.group(0)
                protected = protected[:match.start()] + placeholder + protected[match.end():]
                counter += 1
        
        return protected, restorations
    
    def _restore_text(self, text: str, restorations: dict) -> str:
        """Restore protected patterns."""
        result = text
        for placeholder, original in restorations.items():
            result = result.replace(placeholder, original)
        return result
    
    def _split_chinese(self, text: str) -> List[str]:
        """
        Split Chinese text into sentences with enhanced handling.
        
        Handles:
        - Ellipsis (……, ...)
        - Quoted content protection
        - Standard numbers (GB/T xxx)
        """
        # Step 1: Protect special patterns
        protected, restorations = self._protect_text(text)
        
        # Step 2: Split by sentence endings (longest match first)
        # Build regex pattern for strong endings
        endings = self.chinese_endings_strong + self.chinese_endings_weak
        # Escape special regex chars and sort by length (longest first)
        escaped = [re.escape(e) for e in sorted(endings, key=len, reverse=True)]
        pattern = '(' + '|'.join(escaped) + ')'
        
        parts = re.split(pattern, protected)
        
        sentences = []
        current = ""
        
        for part in parts:
            # Check if this part is an ending punctuation
            is_ending = any(part == e for e in endings)
            
            if is_ending:
                # Add punctuation to current sentence
                current += part
                if current.strip():
                    sentences.append(current.strip())
                current = ""
            else:
                current += part
        
        # Add remaining text if any
        if current.strip():
            sentences.append(current.strip())
        
        # Step 3: Restore protected content
        sentences = [self._restore_text(s, restorations) for s in sentences]
        
        return sentences
    
    def _split_english(self, text: str) -> List[str]:
        """Split English text into sentences."""
        # Step 1: Protect special patterns
        protected, restorations = self._protect_text(text)
        
        # Step 2: Protect abbreviations
        for i, abbr in enumerate(self.abbreviations):
            placeholder = f"__ABBR{i}__"
            protected = protected.replace(abbr, placeholder)
            restorations[placeholder] = abbr
        
        # Step 3: Split by sentence endings
        sentences = re.split(r'(?<=[.!?])\s+', protected)
        
        # Step 4: Restore protected text
        result = []
        for sentence in sentences:
            restored = self._restore_text(sentence, restorations)
            if restored.strip():
                result.append(restored.strip())
        
        return result
    
    def split_with_indices(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Split text into sentences and return with character indices.
        
        Returns:
            List of tuples: (sentence, start_index, end_index)
        """
        sentences = self.split(text)
        result = []
        
        current_pos = 0
        for sentence in sentences:
            # Find the sentence in the original text
            # Use a cleaned version for matching
            search_text = sentence.strip()
            start = text.find(search_text, current_pos)
            
            if start == -1:
                # Try finding with first few chars (fuzzy matching)
                prefix = search_text[:min(20, len(search_text))]
                start = text.find(prefix, current_pos)
                if start == -1:
                    start = current_pos
            
            end = start + len(search_text)
            result.append((sentence, start, end))
            current_pos = end
        
        return result
