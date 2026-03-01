import logging
from typing import Optional

from backend.ingestion.markdown_ingester import get_markdown_ingester, MarkdownIngester
from backend.ingestion.youtube_ingester import get_youtube_ingester, YouTubeIngester
from backend.agents.extractor import get_entity_extractor, EntityExtractor
from backend.graph.neo4j_client import (
    get_neo4j_client, 
    Neo4jClient, 
    Entity, 
    Relationship, 
    Source
)
from backend.rag.vector_store import get_vector_store, VectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Orchestrates the full ingestion flow: read → chunk → extract → store."""
    
    def __init__(
        self,
        markdown_ingester: Optional[MarkdownIngester] = None,
        youtube_ingester: Optional[YouTubeIngester] = None,
        extractor: Optional[EntityExtractor] = None,
        neo4j_client: Optional[Neo4jClient] = None,
        vector_store: Optional[VectorStore] = None
    ):
        self.markdown_ingester = markdown_ingester or get_markdown_ingester()
        self.youtube_ingester = youtube_ingester or get_youtube_ingester()
        self.extractor = extractor or get_entity_extractor()
        self.neo4j = neo4j_client or get_neo4j_client()
        self.vector_store = vector_store or get_vector_store()
    
    def ingest_markdown(self, file_path: str, force: bool = False) -> dict:
        """
        Ingest a markdown file into the knowledge graph.
        
        Args:
            file_path: Path to the markdown file
            force: If True, re-ingest even if source exists
            
        Returns:
            Dict with ingestion results
        """
        logger.info(f"Starting markdown ingestion: {file_path}")
        
        # Check if already ingested (idempotent)
        if not force and self.neo4j.source_exists(file_path):
            logger.info(f"Source already ingested: {file_path}")
            return {
                "success": True,
                "skipped": True,
                "message": "Source already ingested"
            }
        
        # Step 1: Read and chunk
        ingest_result = self.markdown_ingester.ingest(file_path)
        if not ingest_result["success"]:
            return ingest_result
        
        chunks = ingest_result["chunks"]
        logger.info(f"Chunked into {len(chunks)} pieces")
        
        # Step 2: Extract entities and relationships
        extraction = self.extractor.extract_from_chunks(chunks, source=file_path)
        logger.info(
            f"Extracted {len(extraction.entities)} entities, "
            f"{len(extraction.relationships)} relationships"
        )
        
        # Step 3: Store in Neo4j
        self._store_in_graph(extraction, file_path, "markdown")
        
        # Step 4: Store chunks in vector store
        self.vector_store.add_chunks(chunks, source=file_path)
        
        return {
            "success": True,
            "source": file_path,
            "source_type": "markdown",
            "chunks": len(chunks),
            "entities": len(extraction.entities),
            "relationships": len(extraction.relationships)
        }
    
    def ingest_youtube(self, url: str, force: bool = False) -> dict:
        """
        Ingest a YouTube video transcript into the knowledge graph.
        
        Args:
            url: YouTube video URL
            force: If True, re-ingest even if source exists
            
        Returns:
            Dict with ingestion results
        """
        logger.info(f"Starting YouTube ingestion: {url}")
        
        # Check if already ingested (idempotent)
        if not force and self.neo4j.source_exists(url):
            logger.info(f"Source already ingested: {url}")
            return {
                "success": True,
                "skipped": True,
                "message": "Source already ingested"
            }
        
        # Step 1: Fetch and chunk transcript
        ingest_result = self.youtube_ingester.ingest(url)
        if not ingest_result["success"]:
            return ingest_result
        
        chunks = ingest_result["chunks"]
        logger.info(f"Chunked into {len(chunks)} pieces")
        
        # Step 2: Extract entities and relationships
        extraction = self.extractor.extract_from_chunks(chunks, source=url)
        logger.info(
            f"Extracted {len(extraction.entities)} entities, "
            f"{len(extraction.relationships)} relationships"
        )
        
        # Step 3: Store in Neo4j
        self._store_in_graph(extraction, url, "youtube")
        
        # Step 4: Store chunks in vector store
        self.vector_store.add_chunks(chunks, source=url)
        
        return {
            "success": True,
            "source": url,
            "source_type": "youtube",
            "video_id": ingest_result.get("video_id"),
            "chunks": len(chunks),
            "entities": len(extraction.entities),
            "relationships": len(extraction.relationships)
        }
    
    def ingest_youtube_from_text(
        self, 
        url: str, 
        transcript_text: str, 
        force: bool = False
    ) -> dict:
        """
        Ingest a YouTube video from provided transcript text (for seeding).
        """
        logger.info(f"Starting YouTube ingestion from text: {url}")
        
        if not force and self.neo4j.source_exists(url):
            logger.info(f"Source already ingested: {url}")
            return {
                "success": True,
                "skipped": True,
                "message": "Source already ingested"
            }
        
        ingest_result = self.youtube_ingester.ingest_from_text(url, transcript_text)
        if not ingest_result["success"]:
            return ingest_result
        
        chunks = ingest_result["chunks"]
        extraction = self.extractor.extract_from_chunks(chunks, source=url)
        
        self._store_in_graph(extraction, url, "youtube")
        self.vector_store.add_chunks(chunks, source=url)
        
        return {
            "success": True,
            "source": url,
            "source_type": "youtube",
            "chunks": len(chunks),
            "entities": len(extraction.entities),
            "relationships": len(extraction.relationships)
        }
    
    def _store_in_graph(self, extraction, source_path: str, source_type: str) -> None:
        """Store extracted entities and relationships in Neo4j."""
        # Ensure constraints exist
        self.neo4j.create_constraints()
        
        # Create source node
        source = Source(url_or_path=source_path, source_type=source_type)
        self.neo4j.create_source(source)
        
        # Create entities
        for ent in extraction.entities:
            entity = Entity(
                name=ent.name,
                type=ent.type,
                description=ent.description,
                source=source_path
            )
            self.neo4j.create_entity(entity)
            self.neo4j.link_entity_to_source(ent.name, source_path)
        
        # Create relationships
        for rel in extraction.relationships:
            relationship = Relationship(
                source_entity=rel.source_entity,
                target_entity=rel.target_entity,
                relationship_type=rel.relationship_type,
                strength=rel.strength
            )
            self.neo4j.create_relationship(relationship)
        
        logger.info(f"Stored graph data for source: {source_path}")
    
    def ingest(self, source_type: str, path_or_url: str, force: bool = False) -> dict:
        """
        Generic ingestion entry point.
        
        Args:
            source_type: "markdown" or "youtube"
            path_or_url: File path or YouTube URL
            force: If True, re-ingest even if source exists
        """
        if source_type == "markdown":
            return self.ingest_markdown(path_or_url, force=force)
        elif source_type == "youtube":
            return self.ingest_youtube(path_or_url, force=force)
        else:
            return {"success": False, "error": f"Unknown source type: {source_type}"}


def get_ingestion_pipeline() -> IngestionPipeline:
    """Factory function for IngestionPipeline."""
    return IngestionPipeline()
