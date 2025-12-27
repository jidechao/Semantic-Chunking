"""Multi-format document parser supporting PDF, Word, HTML, and Markdown."""

import os
import re
from abc import ABC, abstractmethod
from typing import Optional
from pathlib import Path

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from bs4 import BeautifulSoup
import markdown


class BaseParser(ABC):
    """Abstract base class for document parsers."""
    
    @abstractmethod
    def parse(self, file_path: str) -> str:
        """Parse document and return text content."""
        pass
    
    @abstractmethod
    def supports(self, file_extension: str) -> bool:
        """Check if parser supports the given file extension."""
        pass


class PDFParser(BaseParser):
    """PDF document parser using PyMuPDF."""
    
    def parse(self, file_path: str) -> str:
        """Extract text from PDF file."""
        text_parts = []
        
        with fitz.open(file_path) as doc:
            for page in doc:
                text = page.get_text("text")
                if text.strip():
                    text_parts.append(text)
        
        return "\n\n".join(text_parts)
    
    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.pdf']


class WordParser(BaseParser):
    """Word document parser using python-docx."""
    
    def parse(self, file_path: str) -> str:
        """Extract text from Word document."""
        doc = DocxDocument(file_path)
        text_parts = []
        
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)
        
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    if cell.text.strip():
                        row_text.append(cell.text.strip())
                if row_text:
                    text_parts.append(" | ".join(row_text))
        
        return "\n\n".join(text_parts)
    
    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.docx', '.doc']


class HTMLParser(BaseParser):
    """HTML document parser using BeautifulSoup with structure preservation."""
    
    def parse(self, file_path: str) -> str:
        """Extract text from HTML file, preserving heading structure."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return self.parse_html_content(content)
    
    def parse_html_content(self, content: str) -> str:
        """Parse HTML content with heading markers."""
        soup = BeautifulSoup(content, 'lxml')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Extract text with heading markers
        text_parts = []
        for element in soup.descendants:
            if element.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                level = int(element.name[1])
                heading_text = element.get_text(strip=True)
                if heading_text:
                    # Add heading marker: [H1], [H2], etc.
                    text_parts.append(f"\n[H{level}] {heading_text}\n")
            elif element.name == 'p':
                para_text = element.get_text(strip=True)
                if para_text:
                    text_parts.append(para_text)
            elif element.name in ['li']:
                li_text = element.get_text(strip=True)
                if li_text:
                    text_parts.append(f"• {li_text}")
        
        # If no structured content found, fall back to plain text extraction
        if not text_parts:
            text = soup.get_text(separator='\n')
            lines = (line.strip() for line in text.splitlines())
            text_parts = [line for line in lines if line]
        
        return '\n'.join(text_parts)
    
    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.html', '.htm']


class MarkdownParser(BaseParser):
    """Markdown document parser with structure preservation."""
    
    def parse(self, file_path: str) -> str:
        """Extract text from Markdown file, preserving heading structure."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Option 1: Parse markdown directly to preserve heading markers
        text_parts = []
        for line in content.split('\n'):
            stripped = line.strip()
            
            # Detect markdown headings (# to ######)
            if stripped.startswith('#'):
                # Count heading level
                level = 0
                for char in stripped:
                    if char == '#':
                        level += 1
                    else:
                        break
                if 1 <= level <= 6:
                    heading_text = stripped[level:].strip()
                    if heading_text:
                        text_parts.append(f"\n[H{level}] {heading_text}\n")
                        continue
            
            # Regular content
            if stripped:
                text_parts.append(stripped)
        
        return '\n'.join(text_parts)
    
    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.md', '.markdown']


class TextParser(BaseParser):
    """Plain text file parser."""
    
    def parse(self, file_path: str) -> str:
        """Read plain text file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() in ['.txt', '.text']


class DocumentParser:
    """Main document parser that delegates to specific parsers based on file type."""
    
    def __init__(self):
        self.parsers = [
            PDFParser(),
            WordParser(),
            HTMLParser(),
            MarkdownParser(),
            TextParser(),
        ]
    
    def get_parser(self, file_path: str) -> Optional[BaseParser]:
        """Get appropriate parser for the file."""
        ext = Path(file_path).suffix
        for parser in self.parsers:
            if parser.supports(ext):
                return parser
        return None
    
    def parse(self, file_path: str) -> str:
        """Parse document and return text content."""
        parser = self.get_parser(file_path)
        if parser is None:
            raise ValueError(f"Unsupported file type: {Path(file_path).suffix}")
        
        text = parser.parse(file_path)
        
        # Clean up the text
        text = self._clean_text(text)
        
        return text
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Replace multiple newlines with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Replace multiple spaces with single space
        text = re.sub(r' {2,}', ' ', text)
        
        # Strip leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        return text.strip()
    
    def get_supported_extensions(self) -> list:
        """Get list of supported file extensions."""
        return ['.pdf', '.docx', '.doc', '.html', '.htm', '.md', '.markdown', '.txt', '.text']

