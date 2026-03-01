"""
Query Agent using LangGraph StateGraph.
Handles natural language queries by combining graph traversal and vector search.
"""
import logging
from typing import TypedDict, Optional, Annotated
from operator import add

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate

from backend.models import get_extraction_llm, get_synthesis_llm
from backend.graph.neo4j_client import get_neo4j_client
from backend.graph.traversal import get_graph_traversal
from backend.rag.vector_store import get_vector_store

logger = logging.getLogger(__name__)


# Pydantic models for structured extraction
class QueryEntities(BaseModel):
    """Entities extracted from a user query."""
    entities: list[str] = Field(
        default_factory=list,
        description="Key entities/concepts mentioned in the query"
    )
    intent: str = Field(
        description="The user's intent: 'lookup', 'explore', 'compare', or 'synthesize'"
    )


# State definition for the query pipeline
class QueryState(TypedDict):
    """State for the query agent pipeline."""
    question: str
    extracted_entities: list[str]
    intent: str
    graph_context: list[dict]
    vector_context: list[dict]
    answer: str
    sources: list[str]
    error: Optional[str]


# Prompts
ENTITY_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a query analyzer. Extract key entities and concepts from the user's question.
Also determine the user's intent:
- lookup: Looking for specific information about a topic
- explore: Wanting to understand connections and relationships
- compare: Comparing multiple concepts
- synthesize: Wanting a comprehensive overview combining multiple topics

Return entities as lowercase, normalized terms."""),
    ("user", "Question: {question}")
])

SYNTHESIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a knowledge synthesis agent. Your task is to answer the user's question 
based on the provided context from their personal knowledge graph and documents.

Guidelines:
- Synthesize information from both graph context (entities and relationships) and document chunks
- Be specific and cite sources when possible
- If the knowledge base doesn't contain relevant information, say so clearly
- Connect related concepts to provide deeper insights
- Keep the answer focused and relevant to the question"""),
    ("user", """Question: {question}

Graph Context (entities and relationships from knowledge graph):
{graph_context}

Document Context (relevant text chunks):
{vector_context}

Please provide a comprehensive answer based on the available knowledge.""")
])


class QueryAgent:
    """Agent for answering questions using graph traversal and vector search."""
    
    def __init__(self):
        self.extraction_llm = get_extraction_llm()
        self.synthesis_llm = get_synthesis_llm()
        self.neo4j = get_neo4j_client()
        self.traversal = get_graph_traversal()
        self.vector_store = get_vector_store()
        
        # Build the LangGraph pipeline
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine for query processing."""
        workflow = StateGraph(QueryState)
        
        # Add nodes
        workflow.add_node("extract_entities", self._extract_entities)
        workflow.add_node("search_graph", self._search_graph)
        workflow.add_node("search_vectors", self._search_vectors)
        workflow.add_node("synthesize", self._synthesize_answer)
        
        # Define edges
        workflow.set_entry_point("extract_entities")
        workflow.add_edge("extract_entities", "search_graph")
        workflow.add_edge("search_graph", "search_vectors")
        workflow.add_edge("search_vectors", "synthesize")
        workflow.add_edge("synthesize", END)
        
        return workflow.compile()
    
    def _extract_entities(self, state: QueryState) -> dict:
        """Extract entities and intent from the question."""
        try:
            chain = ENTITY_EXTRACTION_PROMPT | self.extraction_llm.with_structured_output(QueryEntities)
            result = chain.invoke({"question": state["question"]})
            
            logger.info(f"Extracted entities: {result.entities}, intent: {result.intent}")
            
            return {
                "extracted_entities": result.entities,
                "intent": result.intent
            }
        except Exception as e:
            logger.error(f"Entity extraction failed: {e}")
            return {
                "extracted_entities": [],
                "intent": "lookup",
                "error": str(e)
            }
    
    def _search_graph(self, state: QueryState) -> dict:
        """Search the knowledge graph for relevant entities and relationships."""
        entities = state.get("extracted_entities", [])
        
        if not entities:
            # Fall back to searching by question terms
            question_words = state["question"].lower().split()
            entities = [w for w in question_words if len(w) > 3][:5]
        
        graph_context = []
        seen_entities = set()
        
        for entity_name in entities:
            # Search for matching entities
            matches = self.neo4j.search_entities(entity_name, limit=5)
            
            for match in matches:
                if match.get("name") not in seen_entities:
                    seen_entities.add(match.get("name"))
                    
                    # Get relationships for this entity
                    relationships = self.neo4j.get_relationships_for_entity(match.get("name"))
                    
                    graph_context.append({
                        "entity": match,
                        "relationships": relationships[:10]  # Limit relationships
                    })
        
        # Also get connected entities (2 hops)
        if entities:
            related = self.traversal.find_related_knowledge(entities[:3], max_hops=2)
            for ent in related.get("entities", [])[:10]:
                if ent.get("name") not in seen_entities:
                    seen_entities.add(ent.get("name"))
                    graph_context.append({
                        "entity": ent,
                        "relationships": []
                    })
        
        logger.info(f"Found {len(graph_context)} entities in graph")
        
        return {"graph_context": graph_context}
    
    def _search_vectors(self, state: QueryState) -> dict:
        """Search vector store for relevant document chunks."""
        question = state["question"]
        
        # Search for similar chunks
        chunks = self.vector_store.search(question, n_results=5)
        
        vector_context = []
        sources = set()
        
        for chunk in chunks:
            vector_context.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "score": chunk["score"]
            })
            sources.add(chunk["source"])
        
        logger.info(f"Found {len(vector_context)} relevant chunks from {len(sources)} sources")
        
        return {
            "vector_context": vector_context,
            "sources": list(sources)
        }
    
    def _synthesize_answer(self, state: QueryState) -> dict:
        """Synthesize a final answer from graph and vector context."""
        # Format graph context
        graph_text = self._format_graph_context(state.get("graph_context", []))
        
        # Format vector context
        vector_text = self._format_vector_context(state.get("vector_context", []))
        
        if not graph_text and not vector_text:
            return {
                "answer": "I don't have any relevant information in my knowledge base to answer this question. "
                         "Try ingesting some documents related to this topic first."
            }
        
        try:
            chain = SYNTHESIS_PROMPT | self.synthesis_llm
            result = chain.invoke({
                "question": state["question"],
                "graph_context": graph_text or "No graph context available.",
                "vector_context": vector_text or "No document context available."
            })
            
            answer = result.content
            logger.info(f"Generated answer of {len(answer)} characters")
            
            return {"answer": answer}
            
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "error": str(e)
            }
    
    def _format_graph_context(self, graph_context: list[dict]) -> str:
        """Format graph context for the synthesis prompt."""
        if not graph_context:
            return ""
        
        lines = []
        for item in graph_context:
            entity = item.get("entity", {})
            name = entity.get("name", "unknown")
            etype = entity.get("type", "unknown")
            desc = entity.get("description", "")
            
            lines.append(f"• {name} ({etype}): {desc}")
            
            for rel in item.get("relationships", [])[:5]:
                rel_type = rel.get("relationship_type", "relates to")
                target = rel.get("target", "unknown")
                lines.append(f"  → {rel_type} → {target}")
        
        return "\n".join(lines)
    
    def _format_vector_context(self, vector_context: list[dict]) -> str:
        """Format vector context for the synthesis prompt."""
        if not vector_context:
            return ""
        
        lines = []
        for i, chunk in enumerate(vector_context, 1):
            source = chunk.get("source", "unknown")
            text = chunk.get("text", "")[:500]  # Truncate long chunks
            score = chunk.get("score", 0)
            
            lines.append(f"[{i}] (source: {source}, relevance: {score:.2f})")
            lines.append(text)
            lines.append("")
        
        return "\n".join(lines)
    
    def query(self, question: str) -> dict:
        """
        Process a natural language query.
        
        Args:
            question: The user's question
            
        Returns:
            Dict with answer, sources, and context
        """
        initial_state: QueryState = {
            "question": question,
            "extracted_entities": [],
            "intent": "",
            "graph_context": [],
            "vector_context": [],
            "answer": "",
            "sources": [],
            "error": None
        }
        
        # Run the graph
        final_state = self.graph.invoke(initial_state)
        
        return {
            "question": question,
            "answer": final_state.get("answer", ""),
            "entities": final_state.get("extracted_entities", []),
            "intent": final_state.get("intent", ""),
            "sources": final_state.get("sources", []),
            "graph_entities_found": len(final_state.get("graph_context", [])),
            "vector_chunks_found": len(final_state.get("vector_context", [])),
            "error": final_state.get("error")
        }


# Singleton instance
_agent: Optional[QueryAgent] = None


def get_query_agent() -> QueryAgent:
    """Get or create the QueryAgent singleton."""
    global _agent
    if _agent is None:
        _agent = QueryAgent()
    return _agent
