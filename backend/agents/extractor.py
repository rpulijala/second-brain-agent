import logging
from typing import Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from backend.models import get_extraction_llm

logger = logging.getLogger(__name__)


class ExtractedEntity(BaseModel):
    """An entity extracted from text."""
    name: str = Field(description="The name of the entity, lowercase and normalized")
    type: str = Field(description="The type of entity: Concept, Tool, Person, Practice, or Topic")
    description: str = Field(description="A brief description of what this entity is")


class ExtractedRelationship(BaseModel):
    """A relationship between two entities."""
    source_entity: str = Field(description="The name of the source entity")
    target_entity: str = Field(description="The name of the target entity")
    relationship_type: str = Field(
        description="The type of relationship (e.g., IMPLEMENTS, USES, RELATES_TO, PART_OF, ENABLES, REQUIRES)"
    )
    strength: int = Field(
        description="The strength of the relationship from 1 (weak) to 5 (strong)",
        ge=1,
        le=5
    )


class ExtractionResult(BaseModel):
    """The complete extraction result from a text chunk."""
    entities: list[ExtractedEntity] = Field(
        default_factory=list,
        description="List of entities extracted from the text"
    )
    relationships: list[ExtractedRelationship] = Field(
        default_factory=list,
        description="List of relationships between entities"
    )


EXTRACTION_SYSTEM_PROMPT = """You are a knowledge graph extraction agent. Your task is to extract entities and relationships from text to build a personal knowledge graph.

## Entity Types
- **Concept**: Abstract ideas, principles, or theories (e.g., "resilience", "observability", "periodization")
- **Tool**: Software, frameworks, or technologies (e.g., "Kubernetes", "LangGraph", "Neo4j")
- **Person**: Named individuals (e.g., "Elon Musk", "Andrew Ng")
- **Practice**: Methodologies, techniques, or habits (e.g., "chaos engineering", "test-driven development", "long runs")
- **Topic**: Broad subject areas or domains (e.g., "machine learning", "financial planning", "marathon training")

## Relationship Types
- **IMPLEMENTS**: One entity implements or realizes another (e.g., "liveness probes" IMPLEMENTS "resilience")
- **USES**: One entity uses or depends on another (e.g., "LangGraph" USES "LLM")
- **RELATES_TO**: General relationship between entities
- **PART_OF**: One entity is a component of another (e.g., "VO2 max" PART_OF "fitness metrics")
- **ENABLES**: One entity enables or facilitates another (e.g., "circuit breakers" ENABLES "fault tolerance")
- **REQUIRES**: One entity requires another (e.g., "chaos engineering" REQUIRES "observability")

## Guidelines
1. Extract meaningful entities that represent knowledge worth remembering
2. Normalize entity names to lowercase
3. Create relationships only when there's a clear connection in the text
4. Assign relationship strength based on how strongly the connection is stated (1=mentioned, 5=core relationship)
5. Prefer specific entities over generic ones
6. Don't extract trivial or overly common entities (e.g., "example", "thing", "way")
"""

EXTRACTION_USER_PROMPT = """Extract entities and relationships from the following text chunk:

---
{text}
---

Extract all meaningful entities and their relationships. Be thorough but precise."""


class EntityExtractor:
    """Agent for extracting entities and relationships from text using structured outputs."""
    
    def __init__(self):
        self.llm = get_extraction_llm()
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", EXTRACTION_SYSTEM_PROMPT),
            ("user", EXTRACTION_USER_PROMPT)
        ])
        # Create structured output chain
        self.chain = self.prompt | self.llm.with_structured_output(ExtractionResult)
    
    def extract(self, text: str, source: Optional[str] = None) -> ExtractionResult:
        """
        Extract entities and relationships from a text chunk.
        
        Args:
            text: The text to extract from
            source: Optional source identifier for logging
            
        Returns:
            ExtractionResult with entities and relationships
        """
        if not text or len(text.strip()) < 50:
            logger.debug(f"Skipping extraction for short text: {len(text)} chars")
            return ExtractionResult()
        
        try:
            result = self.chain.invoke({"text": text})
            
            # Normalize entity names
            for entity in result.entities:
                entity.name = entity.name.lower().strip()
            for rel in result.relationships:
                rel.source_entity = rel.source_entity.lower().strip()
                rel.target_entity = rel.target_entity.lower().strip()
            
            logger.info(
                f"Extracted {len(result.entities)} entities and "
                f"{len(result.relationships)} relationships"
                f"{f' from {source}' if source else ''}"
            )
            return result
            
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return ExtractionResult()
    
    def extract_from_chunks(
        self, 
        chunks: list[str], 
        source: Optional[str] = None
    ) -> ExtractionResult:
        """
        Extract entities and relationships from multiple chunks and merge results.
        
        Args:
            chunks: List of text chunks
            source: Optional source identifier
            
        Returns:
            Merged ExtractionResult
        """
        all_entities: dict[str, ExtractedEntity] = {}
        all_relationships: list[ExtractedRelationship] = []
        
        for i, chunk in enumerate(chunks):
            logger.debug(f"Processing chunk {i+1}/{len(chunks)}")
            result = self.extract(chunk, source=f"{source}:chunk_{i}" if source else None)
            
            # Merge entities (keep the one with longer description)
            for entity in result.entities:
                if entity.name in all_entities:
                    existing = all_entities[entity.name]
                    if len(entity.description) > len(existing.description):
                        all_entities[entity.name] = entity
                else:
                    all_entities[entity.name] = entity
            
            # Add relationships (will dedupe later)
            all_relationships.extend(result.relationships)
        
        # Deduplicate relationships (keep highest strength)
        rel_map: dict[tuple, ExtractedRelationship] = {}
        for rel in all_relationships:
            key = (rel.source_entity, rel.target_entity, rel.relationship_type)
            if key in rel_map:
                if rel.strength > rel_map[key].strength:
                    rel_map[key] = rel
            else:
                rel_map[key] = rel
        
        merged = ExtractionResult(
            entities=list(all_entities.values()),
            relationships=list(rel_map.values())
        )
        
        logger.info(
            f"Merged extraction: {len(merged.entities)} unique entities, "
            f"{len(merged.relationships)} unique relationships from {len(chunks)} chunks"
        )
        return merged


def get_entity_extractor() -> EntityExtractor:
    """Factory function for EntityExtractor."""
    return EntityExtractor()
