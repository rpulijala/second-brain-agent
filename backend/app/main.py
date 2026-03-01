"""
FastAPI backend for second-brain-agent.
Provides REST endpoints for ingestion, querying, gap detection, and learning paths.
"""
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.ingestion.pipeline import get_ingestion_pipeline
from backend.agents.query_agent import get_query_agent
from backend.agents.gap_detector import get_gap_detector
from backend.agents.learning_path import get_learning_path_agent
from backend.graph.neo4j_client import get_neo4j_client
from backend.rag.vector_store import get_vector_store

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for FastAPI app."""
    # Startup
    logger.info("Starting second-brain-agent API...")
    neo4j = get_neo4j_client()
    try:
        neo4j.connect()
        neo4j.create_constraints()
        logger.info("Neo4j connected and constraints created")
    except Exception as e:
        logger.warning(f"Neo4j connection failed on startup: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down second-brain-agent API...")
    neo4j.close()


app = FastAPI(
    title="Second Brain Agent API",
    description="AI-powered personal knowledge graph system with graph-based RAG",
    version="0.1.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class IngestRequest(BaseModel):
    source_type: str = Field(
        description="Type of source: 'markdown' or 'youtube'",
        examples=["markdown", "youtube"]
    )
    path_or_url: str = Field(
        description="File path for markdown or URL for YouTube",
        examples=["notes/kubernetes_resilience.md", "https://youtube.com/watch?v=xxx"]
    )
    force: bool = Field(
        default=False,
        description="Force re-ingestion even if source exists"
    )


class IngestResponse(BaseModel):
    success: bool
    source: Optional[str] = None
    source_type: Optional[str] = None
    chunks: Optional[int] = None
    entities: Optional[int] = None
    relationships: Optional[int] = None
    skipped: Optional[bool] = None
    message: Optional[str] = None
    error: Optional[str] = None


class QueryRequest(BaseModel):
    question: str = Field(
        description="Natural language question to ask",
        examples=["What do I know about resilience?", "How does Kubernetes handle failures?"]
    )


class QueryResponse(BaseModel):
    question: str
    answer: str
    entities: list[str] = []
    intent: Optional[str] = None
    sources: list[str] = []
    graph_entities_found: int = 0
    vector_chunks_found: int = 0
    error: Optional[str] = None


class LearnRequest(BaseModel):
    topic: str = Field(
        description="Topic to generate a learning path for",
        examples=["chaos engineering", "graph databases", "marathon training"]
    )


class LearningStepResponse(BaseModel):
    topic: str
    why_important: str
    prerequisites: list[str] = []
    suggested_resources: list[str] = []
    estimated_effort: str
    status: str


class LearnResponse(BaseModel):
    target_topic: str
    total_steps: int
    already_know: int = 0
    to_learn: int = 0
    steps: list[LearningStepResponse] = []
    error: Optional[str] = None


class GapResponse(BaseModel):
    entity: str
    type: str
    gap_type: str
    description: str
    suggested_topics: list[str] = []
    priority: int


class GapsResponse(BaseModel):
    total_entities: int
    isolated_count: int
    well_connected_count: int
    gap_count: int
    gaps: list[GapResponse] = []


class StatsResponse(BaseModel):
    entity_count: int
    relationship_count: int
    source_count: int
    entity_types: dict[str, int] = {}
    vector_store: dict = {}


# Endpoints
@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "ok", "service": "second-brain-agent"}


@app.get("/health")
async def health():
    """Detailed health check."""
    neo4j = get_neo4j_client()
    neo4j_ok = neo4j.verify_connection()
    
    return {
        "status": "healthy" if neo4j_ok else "degraded",
        "neo4j": "connected" if neo4j_ok else "disconnected"
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest):
    """
    Ingest a document into the knowledge graph.
    
    Supports markdown files and YouTube videos.
    """
    logger.info(f"Ingesting {request.source_type}: {request.path_or_url}")
    
    if request.source_type not in ["markdown", "youtube"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid source_type: {request.source_type}. Must be 'markdown' or 'youtube'"
        )
    
    try:
        pipeline = get_ingestion_pipeline()
        result = pipeline.ingest(
            source_type=request.source_type,
            path_or_url=request.path_or_url,
            force=request.force
        )
        
        return IngestResponse(**result)
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query the knowledge graph with a natural language question.
    
    Combines graph traversal and vector search to synthesize an answer.
    """
    logger.info(f"Query: {request.question}")
    
    try:
        agent = get_query_agent()
        result = agent.query(request.question)
        
        return QueryResponse(**result)
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/gaps", response_model=GapsResponse)
async def get_gaps():
    """
    Detect knowledge gaps in the graph.
    
    Returns isolated entities and missing connections.
    """
    logger.info("Detecting knowledge gaps")
    
    try:
        detector = get_gap_detector()
        result = detector.get_gap_summary()
        
        return GapsResponse(**result)
        
    except Exception as e:
        logger.error(f"Gap detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/learn", response_model=LearnResponse)
async def learn(request: LearnRequest):
    """
    Generate a learning path for a topic.
    
    Creates an ordered path from existing knowledge to the target topic.
    """
    logger.info(f"Generating learning path for: {request.topic}")
    
    try:
        agent = get_learning_path_agent()
        result = agent.generate_path(request.topic)
        
        return LearnResponse(**result)
        
    except Exception as e:
        logger.error(f"Learning path generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get statistics about the knowledge graph.
    
    Returns entity counts, relationship counts, and type distributions.
    """
    logger.info("Getting graph stats")
    
    try:
        neo4j = get_neo4j_client()
        graph_stats = neo4j.get_graph_stats()
        type_dist = neo4j.get_entity_type_distribution()
        
        vector_store = get_vector_store()
        vector_stats = vector_store.get_stats()
        
        return StatsResponse(
            entity_count=graph_stats.get("entity_count", 0),
            relationship_count=graph_stats.get("relationship_count", 0),
            source_count=graph_stats.get("source_count", 0),
            entity_types=type_dist,
            vector_store=vector_stats
        )
        
    except Exception as e:
        logger.error(f"Stats retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/entities")
async def list_entities(limit: int = 50, entity_type: Optional[str] = None):
    """List entities in the knowledge graph."""
    try:
        neo4j = get_neo4j_client()
        entities = neo4j.get_all_entities()
        
        if entity_type:
            entities = [e for e in entities if e.get("type") == entity_type]
        
        return {"entities": entities[:limit], "total": len(entities)}
        
    except Exception as e:
        logger.error(f"Entity listing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/entities/{name}")
async def get_entity(name: str):
    """Get a specific entity and its relationships."""
    try:
        neo4j = get_neo4j_client()
        entity = neo4j.get_entity(name)
        
        if not entity:
            raise HTTPException(status_code=404, detail=f"Entity not found: {name}")
        
        relationships = neo4j.get_relationships_for_entity(name)
        connected = neo4j.get_connected_entities(name, hops=1)
        
        return {
            "entity": entity,
            "relationships": relationships,
            "connected_entities": connected
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Entity retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search")
async def search_entities(q: str, limit: int = 10):
    """Search for entities by name or description."""
    try:
        neo4j = get_neo4j_client()
        results = neo4j.search_entities(q, limit=limit)
        
        return {"query": q, "results": results, "count": len(results)}
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
