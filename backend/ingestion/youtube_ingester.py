import logging
import re
from typing import Optional

import tiktoken

logger = logging.getLogger(__name__)


class YouTubeIngester:
    """Fetches YouTube transcripts, chunks them, and prepares for extraction."""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)
    
    def extract_video_id(self, url: str) -> Optional[str]:
        """Extract video ID from various YouTube URL formats."""
        # Remove shell escape backslashes that may be present
        url = url.replace('\\', '')
        
        patterns = [
            r'(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([a-zA-Z0-9_-]{11})',
            r'youtube\.com/v/([a-zA-Z0-9_-]{11})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        
        # Maybe it's already just a video ID
        if re.match(r'^[a-zA-Z0-9_-]{11}$', url):
            return url
        
        logger.error(f"Could not extract video ID from: {url}")
        return None
    
    def fetch_transcript(self, video_id: str) -> Optional[str]:
        """Fetch transcript for a YouTube video."""
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            
            ytt_api = YouTubeTranscriptApi()
            fetched_transcript = ytt_api.fetch(video_id)
            
            # Combine all transcript segments
            full_text = " ".join([snippet.text for snippet in fetched_transcript])
            
            logger.info(f"Fetched transcript for video {video_id}: {len(full_text)} characters")
            return full_text
            
        except Exception as e:
            logger.error(f"Failed to fetch transcript for {video_id}: {e}")
            return None
    
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text string."""
        return len(self.encoding.encode(text))
    
    def chunk_text(self, text: str) -> list[str]:
        """Split transcript text into chunks based on token count."""
        if not text:
            return []
        
        # Split by sentences (transcripts often lack paragraph structure)
        sentences = self._split_into_sentences(text)
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sent_tokens = self.count_tokens(sentence)
            
            if current_tokens + sent_tokens > self.chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                
                # Keep overlap
                overlap_sentences = []
                overlap_tokens = 0
                for s in reversed(current_chunk):
                    s_tokens = self.count_tokens(s)
                    if overlap_tokens + s_tokens <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_tokens += s_tokens
                    else:
                        break
                
                current_chunk = overlap_sentences
                current_tokens = overlap_tokens
            
            current_chunk.append(sentence)
            current_tokens += sent_tokens
        
        # Don't forget the last chunk
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        logger.info(f"Split transcript into {len(chunks)} chunks")
        return chunks
    
    def _split_into_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        # YouTube transcripts often have poor punctuation, so we also split on common patterns
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        
        # Split on sentence-ending punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Further split very long "sentences" (common in transcripts)
        result = []
        for sent in sentences:
            if self.count_tokens(sent) > 100:
                # Split on commas or conjunctions for very long segments
                parts = re.split(r',\s+(?:and|but|so|because|however)\s+', sent)
                result.extend(parts)
            else:
                result.append(sent)
        
        return [s.strip() for s in result if s.strip()]
    
    def ingest(self, url: str) -> dict:
        """
        Full ingestion pipeline for a YouTube video.
        Returns dict with content, chunks, and metadata.
        """
        video_id = self.extract_video_id(url)
        if not video_id:
            return {"success": False, "error": "Invalid YouTube URL"}
        
        transcript = self.fetch_transcript(video_id)
        if transcript is None:
            return {"success": False, "error": "Failed to fetch transcript"}
        
        chunks = self.chunk_text(transcript)
        
        return {
            "success": True,
            "source": url,
            "source_type": "youtube",
            "video_id": video_id,
            "content": transcript,
            "chunks": chunks,
            "total_tokens": self.count_tokens(transcript),
            "chunk_count": len(chunks)
        }
    
    def ingest_from_text(self, url: str, transcript_text: str) -> dict:
        """
        Ingest from provided transcript text (for testing/seeding).
        """
        video_id = self.extract_video_id(url) or url
        chunks = self.chunk_text(transcript_text)
        
        return {
            "success": True,
            "source": url,
            "source_type": "youtube",
            "video_id": video_id,
            "content": transcript_text,
            "chunks": chunks,
            "total_tokens": self.count_tokens(transcript_text),
            "chunk_count": len(chunks)
        }


def get_youtube_ingester() -> YouTubeIngester:
    """Factory function for YouTubeIngester."""
    return YouTubeIngester()
