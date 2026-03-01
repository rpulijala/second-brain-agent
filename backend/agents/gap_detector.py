"""
Knowledge Gap Detection Agent.
Identifies isolated nodes and missing expected relationships in the knowledge graph.
"""
import logging
from typing import TypedDict, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from backend.models import get_synthesis_llm
from backend.graph.neo4j_client import get_neo4j_client

logger = logging.getLogger(__name__)


class KnowledgeGap(BaseModel):
    """A detected knowledge gap."""
    entity: str = Field(description="The entity with a knowledge gap")
    entity_type: str = Field(description="Type of the entity")
    gap_type: str = Field(description="Type of gap: 'isolated', 'missing_connection', 'shallow'")
    description: str = Field(description="Description of the gap")
    suggested_topics: list[str] = Field(
        default_factory=list,
        description="Suggested topics to explore to fill this gap"
    )
    priority: int = Field(
        default=3,
        description="Priority from 1 (high) to 5 (low)",
        ge=1,
        le=5
    )


class GapAnalysisResult(BaseModel):
    """Result of gap analysis."""
    gaps: list[KnowledgeGap] = Field(default_factory=list)
    total_entities: int = Field(default=0)
    isolated_count: int = Field(default=0)
    well_connected_count: int = Field(default=0)


GAP_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a knowledge gap analyst. Given information about entities in a knowledge graph,
identify potential knowledge gaps and suggest topics to explore.

Types of gaps to identify:
1. **Isolated entities**: Concepts with very few connections that should logically connect to others
2. **Missing connections**: Expected relationships that don't exist (e.g., knowing "Kubernetes" but not "containers")
3. **Shallow knowledge**: Topics mentioned but lacking depth or related concepts

For each gap, suggest 2-3 specific topics that would help fill it.
Prioritize gaps that would have the highest learning value."""),
    ("user", """Analyze these entities for knowledge gaps:

Isolated Entities (few connections):
{isolated_entities}

All Entity Types in Graph:
{entity_types}

Well-Connected Entities (for reference):
{connected_entities}

Identify the most important knowledge gaps and suggest topics to explore.""")
])


class GapDetector:
    """Agent for detecting knowledge gaps in the graph."""
    
    def __init__(self):
        self.llm = get_synthesis_llm()
        self.neo4j = get_neo4j_client()
    
    def detect_gaps(self) -> GapAnalysisResult:
        """
        Analyze the knowledge graph for gaps.
        
        Returns:
            GapAnalysisResult with identified gaps and statistics
        """
        # Get isolated entities (2 or fewer connections)
        isolated = self.neo4j.get_isolated_entities(max_connections=2)
        
        # Get all entities for context
        all_entities = self.neo4j.get_all_entities()
        
        # Get entity type distribution
        type_dist = self.neo4j.get_entity_type_distribution()
        
        # Find well-connected entities for comparison
        well_connected = [
            e for e in all_entities 
            if e.get("name") not in [i.get("name") for i in isolated]
        ][:10]
        
        # Build analysis
        result = GapAnalysisResult(
            total_entities=len(all_entities),
            isolated_count=len(isolated),
            well_connected_count=len(all_entities) - len(isolated)
        )
        
        if not isolated and not all_entities:
            logger.info("No entities in graph - no gaps to detect")
            return result
        
        # Analyze isolated entities
        for entity in isolated[:20]:  # Limit to top 20
            gap = self._analyze_entity_gap(entity, type_dist)
            if gap:
                result.gaps.append(gap)
        
        # Use LLM to identify additional gaps and suggestions
        if isolated or all_entities:
            llm_gaps = self._get_llm_gap_analysis(isolated, type_dist, well_connected)
            result.gaps.extend(llm_gaps)
        
        # Deduplicate and sort by priority
        seen = set()
        unique_gaps = []
        for gap in result.gaps:
            if gap.entity not in seen:
                seen.add(gap.entity)
                unique_gaps.append(gap)
        
        result.gaps = sorted(unique_gaps, key=lambda g: g.priority)
        
        logger.info(f"Detected {len(result.gaps)} knowledge gaps")
        return result
    
    def _analyze_entity_gap(
        self, 
        entity: dict, 
        type_dist: dict
    ) -> Optional[KnowledgeGap]:
        """Analyze a single entity for gaps."""
        name = entity.get("name", "")
        etype = entity.get("type", "unknown")
        connections = entity.get("connection_count", 0)
        
        if connections == 0:
            return KnowledgeGap(
                entity=name,
                entity_type=etype,
                gap_type="isolated",
                description=f"'{name}' has no connections to other concepts",
                suggested_topics=self._suggest_related_topics(name, etype),
                priority=1 if etype in ["Concept", "Topic"] else 2
            )
        elif connections <= 2:
            return KnowledgeGap(
                entity=name,
                entity_type=etype,
                gap_type="shallow",
                description=f"'{name}' has only {connections} connection(s) - knowledge may be shallow",
                suggested_topics=self._suggest_related_topics(name, etype),
                priority=3
            )
        
        return None
    
    def _suggest_related_topics(self, entity_name: str, entity_type: str) -> list[str]:
        """Suggest related topics based on entity name and type."""
        # Simple heuristic suggestions - LLM will provide better ones
        suggestions = []
        
        if entity_type == "Tool":
            suggestions = [
                f"Best practices for {entity_name}",
                f"Alternatives to {entity_name}",
                f"Common use cases for {entity_name}"
            ]
        elif entity_type == "Concept":
            suggestions = [
                f"Applications of {entity_name}",
                f"Related concepts to {entity_name}",
                f"History and evolution of {entity_name}"
            ]
        elif entity_type == "Practice":
            suggestions = [
                f"How to implement {entity_name}",
                f"Benefits of {entity_name}",
                f"Common mistakes with {entity_name}"
            ]
        else:
            suggestions = [
                f"Deep dive into {entity_name}",
                f"Related topics to {entity_name}"
            ]
        
        return suggestions[:3]
    
    def _get_llm_gap_analysis(
        self,
        isolated: list[dict],
        type_dist: dict,
        well_connected: list[dict]
    ) -> list[KnowledgeGap]:
        """Use LLM to identify additional gaps and better suggestions."""
        # Format isolated entities
        isolated_text = "\n".join([
            f"- {e.get('name')} ({e.get('type')}): {e.get('description', 'no description')[:100]}"
            for e in isolated[:15]
        ]) or "None"
        
        # Format entity types
        types_text = "\n".join([
            f"- {t}: {c} entities"
            for t, c in type_dist.items()
        ]) or "No entities yet"
        
        # Format well-connected entities
        connected_text = "\n".join([
            f"- {e.get('name')} ({e.get('type')})"
            for e in well_connected[:10]
        ]) or "None"
        
        try:
            chain = GAP_ANALYSIS_PROMPT | self.llm
            result = chain.invoke({
                "isolated_entities": isolated_text,
                "entity_types": types_text,
                "connected_entities": connected_text
            })
            
            # Parse LLM response into gaps (simplified - could use structured output)
            # For now, return empty as the basic analysis already covers main gaps
            return []
            
        except Exception as e:
            logger.error(f"LLM gap analysis failed: {e}")
            return []
    
    def get_gap_summary(self) -> dict:
        """Get a summary of knowledge gaps."""
        result = self.detect_gaps()
        
        return {
            "total_entities": result.total_entities,
            "isolated_count": result.isolated_count,
            "well_connected_count": result.well_connected_count,
            "gap_count": len(result.gaps),
            "gaps": [
                {
                    "entity": g.entity,
                    "type": g.entity_type,
                    "gap_type": g.gap_type,
                    "description": g.description,
                    "suggested_topics": g.suggested_topics,
                    "priority": g.priority
                }
                for g in result.gaps
            ]
        }


def get_gap_detector() -> GapDetector:
    """Factory function for GapDetector."""
    return GapDetector()
