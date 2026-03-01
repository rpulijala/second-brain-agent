"""
Learning Path Suggestion Agent.
Generates ordered learning paths based on existing knowledge and target topics.
"""
import logging
from typing import TypedDict, Optional

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate

from backend.models import get_synthesis_llm
from backend.graph.neo4j_client import get_neo4j_client
from backend.graph.traversal import get_graph_traversal

logger = logging.getLogger(__name__)


class LearningStep(BaseModel):
    """A single step in a learning path."""
    topic: str = Field(description="The topic to learn")
    why_important: str = Field(description="Why this step matters for reaching the goal")
    prerequisites: list[str] = Field(
        default_factory=list,
        description="What you should know before this step"
    )
    suggested_resources: list[str] = Field(
        default_factory=list,
        description="Types of resources to explore (e.g., 'tutorial', 'documentation', 'video')"
    )
    estimated_effort: str = Field(
        default="medium",
        description="Estimated effort: 'quick', 'medium', 'deep-dive'"
    )
    status: str = Field(
        default="to_learn",
        description="Status: 'already_know', 'bridge', 'to_learn'"
    )


class LearningPath(BaseModel):
    """A complete learning path."""
    target_topic: str = Field(description="The goal topic")
    steps: list[LearningStep] = Field(default_factory=list)
    total_steps: int = Field(default=0)
    already_know_count: int = Field(default=0)
    to_learn_count: int = Field(default=0)


class LearningPathState(TypedDict):
    """State for the learning path generation pipeline."""
    target_topic: str
    existing_knowledge: list[dict]
    related_entities: list[dict]
    path_to_target: dict
    learning_path: Optional[LearningPath]
    error: Optional[str]


LEARNING_PATH_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a learning path architect. Given a target topic and the user's existing knowledge,
create an optimal learning path that builds from what they know to what they want to learn.

Guidelines:
1. Start with concepts the user already knows (mark as 'already_know')
2. Identify bridge concepts that connect known topics to the target (mark as 'bridge')
3. Add new concepts needed to understand the target (mark as 'to_learn')
4. Order steps so each builds on previous knowledge
5. Keep the path focused - typically 4-8 steps
6. Suggest appropriate resource types for each step

Return a structured learning path with clear steps."""),
    ("user", """Target Topic: {target_topic}

User's Existing Knowledge (entities in their knowledge graph):
{existing_knowledge}

Related Concepts Found:
{related_concepts}

Path from Known Concepts to Target (if found):
{path_info}

Create a learning path from what they know to the target topic.""")
])


class LearningPathAgent:
    """Agent for generating personalized learning paths."""
    
    def __init__(self):
        self.llm = get_synthesis_llm()
        self.neo4j = get_neo4j_client()
        self.traversal = get_graph_traversal()
        
        # Build the LangGraph pipeline
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine."""
        workflow = StateGraph(LearningPathState)
        
        workflow.add_node("gather_knowledge", self._gather_existing_knowledge)
        workflow.add_node("find_connections", self._find_connections)
        workflow.add_node("generate_path", self._generate_learning_path)
        
        workflow.set_entry_point("gather_knowledge")
        workflow.add_edge("gather_knowledge", "find_connections")
        workflow.add_edge("find_connections", "generate_path")
        workflow.add_edge("generate_path", END)
        
        return workflow.compile()
    
    def _gather_existing_knowledge(self, state: LearningPathState) -> dict:
        """Gather the user's existing knowledge from the graph."""
        # Get all entities as existing knowledge
        all_entities = self.neo4j.get_all_entities()
        
        # Search for entities related to the target topic
        target = state["target_topic"]
        related = self.neo4j.search_entities(target, limit=10)
        
        logger.info(f"Found {len(all_entities)} total entities, {len(related)} related to target")
        
        return {
            "existing_knowledge": all_entities[:50],  # Limit for context
            "related_entities": related
        }
    
    def _find_connections(self, state: LearningPathState) -> dict:
        """Find paths between existing knowledge and target topic."""
        target = state["target_topic"].lower()
        related = state.get("related_entities", [])
        existing = state.get("existing_knowledge", [])
        
        path_info = {"found": False, "paths": []}
        
        # Check if target exists in graph
        target_entity = self.neo4j.get_entity(target)
        
        if target_entity:
            # Find paths from well-connected entities to target
            for entity in existing[:10]:
                if entity.get("name") != target:
                    path = self.traversal.find_path_between(
                        entity.get("name", ""),
                        target,
                        max_hops=4
                    )
                    if path.get("nodes"):
                        path_info["found"] = True
                        path_info["paths"].append({
                            "from": entity.get("name"),
                            "to": target,
                            "nodes": [n.get("name") for n in path.get("nodes", [])],
                            "length": len(path.get("nodes", []))
                        })
                        if len(path_info["paths"]) >= 3:
                            break
        
        # Also get neighborhood of related entities
        neighborhoods = []
        for ent in related[:5]:
            neighborhood = self.traversal.get_knowledge_neighborhood(ent.get("name", ""))
            if neighborhood.get("center"):
                neighborhoods.append(neighborhood)
        
        path_info["neighborhoods"] = neighborhoods
        
        logger.info(f"Found {len(path_info.get('paths', []))} paths to target")
        
        return {"path_to_target": path_info}
    
    def _generate_learning_path(self, state: LearningPathState) -> dict:
        """Generate the learning path using LLM."""
        target = state["target_topic"]
        existing = state.get("existing_knowledge", [])
        related = state.get("related_entities", [])
        path_info = state.get("path_to_target", {})
        
        # Format existing knowledge
        existing_text = "\n".join([
            f"- {e.get('name')} ({e.get('type')}): {e.get('description', '')[:80]}"
            for e in existing[:20]
        ]) or "No existing knowledge in graph"
        
        # Format related concepts
        related_text = "\n".join([
            f"- {e.get('name')} ({e.get('type')})"
            for e in related
        ]) or "No directly related concepts found"
        
        # Format path info
        if path_info.get("found"):
            paths = path_info.get("paths", [])
            path_text = "\n".join([
                f"- Path from '{p['from']}': {' → '.join(p['nodes'])}"
                for p in paths[:3]
            ])
        else:
            path_text = "No direct path found - this may be a new topic area"
        
        try:
            # Generate path with LLM
            chain = LEARNING_PATH_PROMPT | self.llm
            result = chain.invoke({
                "target_topic": target,
                "existing_knowledge": existing_text,
                "related_concepts": related_text,
                "path_info": path_text
            })
            
            # Parse the response into a structured learning path
            learning_path = self._parse_learning_path(target, result.content, existing)
            
            return {"learning_path": learning_path}
            
        except Exception as e:
            logger.error(f"Learning path generation failed: {e}")
            return {
                "learning_path": LearningPath(
                    target_topic=target,
                    steps=[],
                    total_steps=0
                ),
                "error": str(e)
            }
    
    def _parse_learning_path(
        self, 
        target: str, 
        llm_response: str,
        existing: list[dict]
    ) -> LearningPath:
        """Parse LLM response into structured learning path."""
        existing_names = {e.get("name", "").lower() for e in existing}
        
        # Simple parsing - extract steps from the response
        steps = []
        lines = llm_response.split("\n")
        
        current_step = None
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for numbered steps or bullet points
            if any(line.startswith(f"{i}.") or line.startswith(f"{i})") for i in range(1, 20)):
                if current_step:
                    steps.append(current_step)
                
                # Extract topic from the line
                topic = line.split(".", 1)[-1].split(")", 1)[-1].strip()
                topic = topic.split(":")[0].strip()  # Remove any description after colon
                
                # Determine status
                status = "to_learn"
                if topic.lower() in existing_names:
                    status = "already_know"
                elif any(word in line.lower() for word in ["bridge", "connect", "link"]):
                    status = "bridge"
                
                current_step = LearningStep(
                    topic=topic,
                    why_important="",
                    status=status,
                    suggested_resources=["documentation", "tutorial"]
                )
            elif current_step and line.startswith("-"):
                # This might be a detail about the current step
                detail = line[1:].strip()
                if "why" in detail.lower() or "important" in detail.lower():
                    current_step.why_important = detail
                elif "resource" in detail.lower():
                    current_step.suggested_resources.append(detail)
        
        if current_step:
            steps.append(current_step)
        
        # If parsing didn't work well, create a basic path
        if not steps:
            steps = [
                LearningStep(
                    topic=target,
                    why_important="This is your target learning goal",
                    status="to_learn",
                    suggested_resources=["documentation", "tutorial", "video"],
                    estimated_effort="deep-dive"
                )
            ]
        
        # Count statuses
        already_know = sum(1 for s in steps if s.status == "already_know")
        to_learn = sum(1 for s in steps if s.status in ["to_learn", "bridge"])
        
        return LearningPath(
            target_topic=target,
            steps=steps,
            total_steps=len(steps),
            already_know_count=already_know,
            to_learn_count=to_learn
        )
    
    def generate_path(self, target_topic: str) -> dict:
        """
        Generate a learning path for a target topic.
        
        Args:
            target_topic: The topic to learn
            
        Returns:
            Dict with learning path and metadata
        """
        initial_state: LearningPathState = {
            "target_topic": target_topic,
            "existing_knowledge": [],
            "related_entities": [],
            "path_to_target": {},
            "learning_path": None,
            "error": None
        }
        
        final_state = self.graph.invoke(initial_state)
        
        learning_path = final_state.get("learning_path")
        
        if learning_path:
            return {
                "target_topic": target_topic,
                "total_steps": learning_path.total_steps,
                "already_know": learning_path.already_know_count,
                "to_learn": learning_path.to_learn_count,
                "steps": [
                    {
                        "topic": s.topic,
                        "why_important": s.why_important,
                        "prerequisites": s.prerequisites,
                        "suggested_resources": s.suggested_resources,
                        "estimated_effort": s.estimated_effort,
                        "status": s.status
                    }
                    for s in learning_path.steps
                ],
                "error": final_state.get("error")
            }
        
        return {
            "target_topic": target_topic,
            "total_steps": 0,
            "steps": [],
            "error": final_state.get("error") or "Failed to generate learning path"
        }


def get_learning_path_agent() -> LearningPathAgent:
    """Factory function for LearningPathAgent."""
    return LearningPathAgent()
