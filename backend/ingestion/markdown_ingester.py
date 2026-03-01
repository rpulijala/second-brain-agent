import logging
import os
from pathlib import Path
from typing import Optional

import tiktoken

logger = logging.getLogger(__name__)


class MarkdownIngester:
    """Reads markdown files, chunks them, and prepares for extraction."""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)
    
    def read_file(self, file_path: str) -> Optional[str]:
        """Read a markdown file and return its contents."""
        path = Path(file_path)
        
        if not path.exists():
            logger.error(f"File not found: {file_path}")
            return None
        
        if not path.suffix.lower() in [".md", ".markdown", ".txt"]:
            logger.warning(f"File may not be markdown: {file_path}")
        
        try:
            content = path.read_text(encoding="utf-8")
            logger.info(f"Read {len(content)} characters from {file_path}")
            return content
        except Exception as e:
            logger.error(f"Failed to read file {file_path}: {e}")
            return None
    
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text string."""
        return len(self.encoding.encode(text))
    
    def chunk_text(self, text: str) -> list[str]:
        """
        Split text into chunks based on token count.
        Uses paragraph boundaries when possible.
        """
        if not text:
            return []
        
        # Split by paragraphs first
        paragraphs = text.split("\n\n")
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_tokens = self.count_tokens(para)
            
            # If single paragraph exceeds chunk size, split it further
            if para_tokens > self.chunk_size:
                # Flush current chunk first
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk = []
                    current_tokens = 0
                
                # Split large paragraph by sentences
                sentences = self._split_into_sentences(para)
                for sentence in sentences:
                    sent_tokens = self.count_tokens(sentence)
                    if current_tokens + sent_tokens > self.chunk_size and current_chunk:
                        chunks.append(" ".join(current_chunk))
                        # Keep overlap
                        overlap_text = " ".join(current_chunk)
                        overlap_tokens = self.count_tokens(overlap_text)
                        if overlap_tokens > self.chunk_overlap:
                            current_chunk = [current_chunk[-1]] if current_chunk else []
                            current_tokens = self.count_tokens(" ".join(current_chunk))
                        else:
                            current_chunk = []
                            current_tokens = 0
                    current_chunk.append(sentence)
                    current_tokens += sent_tokens
            
            # Normal case: paragraph fits
            elif current_tokens + para_tokens > self.chunk_size and current_chunk:
                chunks.append("\n\n".join(current_chunk))
                # Keep some overlap
                if current_chunk and self.count_tokens(current_chunk[-1]) <= self.chunk_overlap:
                    current_chunk = [current_chunk[-1]]
                    current_tokens = self.count_tokens(current_chunk[-1])
                else:
                    current_chunk = []
                    current_tokens = 0
                current_chunk.append(para)
                current_tokens += para_tokens
            else:
                current_chunk.append(para)
                current_tokens += para_tokens
        
        # Don't forget the last chunk
        if current_chunk:
            chunks.append("\n\n".join(current_chunk))
        
        logger.info(f"Split text into {len(chunks)} chunks")
        return chunks
    
    def _split_into_sentences(self, text: str) -> list[str]:
        """Simple sentence splitter."""
        import re
        # Split on sentence-ending punctuation followed by space
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def ingest(self, file_path: str) -> dict:
        """
        Full ingestion pipeline for a markdown file.
        Returns dict with content, chunks, and metadata.
        """
        content = self.read_file(file_path)
        if content is None:
            return {"success": False, "error": "Failed to read file"}
        
        chunks = self.chunk_text(content)
        
        # Extract title from first heading or filename
        title = self._extract_title(content, file_path)
        
        return {
            "success": True,
            "source": file_path,
            "source_type": "markdown",
            "title": title,
            "content": content,
            "chunks": chunks,
            "total_tokens": self.count_tokens(content),
            "chunk_count": len(chunks)
        }
    
    def _extract_title(self, content: str, file_path: str) -> str:
        """Extract title from content or filename."""
        # Try to find first heading
        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("# "):
                return line[2:].strip()
        
        # Fall back to filename
        return Path(file_path).stem.replace("_", " ").title()


def get_markdown_ingester() -> MarkdownIngester:
    """Factory function for MarkdownIngester."""
    return MarkdownIngester()
