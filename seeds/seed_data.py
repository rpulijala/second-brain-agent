"""
Seed data script for second-brain-agent.
Ingests all sample notes and dummy YouTube transcripts.
"""
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from backend.ingestion.pipeline import get_ingestion_pipeline
from backend.graph.neo4j_client import get_neo4j_client

console = Console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Sample markdown files to ingest
MARKDOWN_FILES = [
    "notes/kubernetes_resilience.md",
    "notes/ai_agents_overview.md", 
    "notes/half_marathon_training.md",
    "notes/financial_planning.md",
]

# Dummy YouTube transcripts for seeding
YOUTUBE_SEEDS = [
    {
        "url": "https://youtube.com/watch?v=k8s_reliable_001",
        "title": "Building Reliable Kubernetes Deployments",
        "transcript": """
Welcome to this deep dive on building reliable Kubernetes deployments. I'm going to share 
patterns that have saved us countless production incidents.

Let's start with the basics. Every production deployment needs proper health checks. 
Liveness probes tell Kubernetes if your container is alive. If it fails, Kubernetes 
restarts the container. But here's the key insight - don't put dependency checks in 
your liveness probe. If your database goes down, you don't want every pod restarting 
simultaneously. That's a recipe for cascading failures.

Readiness probes are different. They control whether traffic routes to your pod. 
When a pod fails its readiness check, it's removed from the service endpoints but 
keeps running. This is perfect for graceful degradation scenarios.

Now let's talk about resource management. Setting proper CPU and memory requests 
is crucial. Requests guarantee resources for your pod. If you don't set them, 
Kubernetes might schedule your pod on a node that can't actually support it. 
Limits prevent runaway containers from affecting neighbors. I recommend setting 
limits at about 2x your requests to handle traffic bursts.

PodDisruptionBudgets are often overlooked but essential. They protect your 
application during voluntary disruptions like node drains. Set minAvailable to 
ensure you always have enough replicas running. Without PDBs, a cluster upgrade 
could take down all your pods at once.

For high availability, spread your pods across failure domains using pod 
anti-affinity rules. This ensures a single node or zone failure doesn't take 
down your entire service. Combine this with multiple replicas and you have 
a resilient deployment.

Finally, implement circuit breakers at the application level. When downstream 
services fail, fail fast instead of waiting for timeouts. Libraries like 
resilience4j make this straightforward. The circuit breaker pattern prevents 
cascade failures and helps your system recover gracefully.

Remember, reliability isn't a feature you add at the end. It's a practice you 
build into every deployment from day one. Start with health checks, add proper 
resource management, protect against disruptions, and implement graceful 
degradation. Your future self will thank you during the next incident.
"""
    },
    {
        "url": "https://youtube.com/watch?v=ai_memory_002",
        "title": "Introduction to AI Agent Memory Patterns",
        "transcript": """
Today we're exploring one of the most fascinating aspects of AI agents - memory. 
How do we give AI systems the ability to remember and learn from past interactions?

Traditional chatbots are stateless. Each conversation starts fresh with no memory 
of previous interactions. But real intelligence requires memory. Think about how 
you learn - you build on past experiences, remember what worked, and avoid 
repeating mistakes.

Let's break down the types of memory AI agents need. First is short-term memory, 
also called working memory. This is your conversation history - the context window 
that the LLM uses to understand the current interaction. Most LLMs have limited 
context windows, so we need strategies to manage this effectively.

Long-term memory is where things get interesting. We can categorize it into three types.
Episodic memory stores specific past interactions and their outcomes. Think of it as 
a journal of experiences. Vector databases like ChromaDB or Pinecone work well here - 
you embed past conversations and retrieve relevant ones when needed.

Semantic memory captures facts and relationships. This is where knowledge graphs 
shine. Instead of just storing text chunks, you extract entities and relationships 
and store them in a graph database like Neo4j. When answering questions, you can 
traverse the graph to find connected concepts that pure vector similarity might miss.

Procedural memory remembers how to do things - successful strategies, tool 
combinations, and workflows. This is less explored but incredibly powerful. 
Imagine an agent that remembers which tools worked well for similar tasks.

The architecture I recommend combines all three. Use a vector store for episodic 
memory and semantic search. Use a knowledge graph for structured facts and 
relationships. And maintain a simple key-value store for procedural patterns.

Retrieval-augmented generation, or RAG, is the foundation. But basic RAG has 
limitations. It treats all chunks equally and misses connections. Graph RAG 
addresses this by combining vector retrieval with graph traversal. You get 
the best of both worlds - semantic similarity and structural relationships.

Memory also enables reflection. Agents can review past actions, identify patterns, 
and improve their strategies. This is how you build agents that actually learn 
and get better over time.

The key insight is that memory isn't just storage - it's an active system that 
shapes how agents perceive and respond to new situations. Design your memory 
architecture thoughtfully, and your agents will be far more capable.
"""
    }
]


def seed_database(force: bool = False) -> dict:
    """
    Seed the database with sample data.
    
    Args:
        force: If True, re-ingest even if sources exist
        
    Returns:
        Summary of seeding results
    """
    pipeline = get_ingestion_pipeline()
    neo4j = get_neo4j_client()
    
    # Verify Neo4j connection
    console.print("[bold blue]Verifying Neo4j connection...[/bold blue]")
    if not neo4j.verify_connection():
        console.print("[bold red]Failed to connect to Neo4j![/bold red]")
        console.print("Make sure Neo4j is running: docker-compose up -d")
        return {"success": False, "error": "Neo4j connection failed"}
    
    console.print("[green]✓ Neo4j connected[/green]")
    
    # Create constraints
    neo4j.create_constraints()
    
    results = {
        "markdown": [],
        "youtube": [],
        "total_entities": 0,
        "total_relationships": 0
    }
    
    # Ingest markdown files
    console.print("\n[bold blue]Ingesting markdown files...[/bold blue]")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        for md_file in MARKDOWN_FILES:
            file_path = project_root / md_file
            task = progress.add_task(f"Processing {md_file}...", total=None)
            
            try:
                result = pipeline.ingest_markdown(str(file_path), force=force)
                results["markdown"].append({
                    "file": md_file,
                    "success": result.get("success", False),
                    "entities": result.get("entities", 0),
                    "relationships": result.get("relationships", 0),
                    "skipped": result.get("skipped", False)
                })
                
                if result.get("success") and not result.get("skipped"):
                    results["total_entities"] += result.get("entities", 0)
                    results["total_relationships"] += result.get("relationships", 0)
                    console.print(f"  [green]✓[/green] {md_file}: {result.get('entities', 0)} entities, {result.get('relationships', 0)} relationships")
                elif result.get("skipped"):
                    console.print(f"  [yellow]○[/yellow] {md_file}: already ingested")
                else:
                    console.print(f"  [red]✗[/red] {md_file}: {result.get('error', 'unknown error')}")
                    
            except Exception as e:
                console.print(f"  [red]✗[/red] {md_file}: {str(e)}")
                results["markdown"].append({
                    "file": md_file,
                    "success": False,
                    "error": str(e)
                })
            
            progress.remove_task(task)
    
    # Ingest YouTube transcripts
    console.print("\n[bold blue]Ingesting YouTube transcripts...[/bold blue]")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        for yt_seed in YOUTUBE_SEEDS:
            task = progress.add_task(f"Processing {yt_seed['title']}...", total=None)
            
            try:
                result = pipeline.ingest_youtube_from_text(
                    yt_seed["url"],
                    yt_seed["transcript"],
                    force=force
                )
                results["youtube"].append({
                    "url": yt_seed["url"],
                    "title": yt_seed["title"],
                    "success": result.get("success", False),
                    "entities": result.get("entities", 0),
                    "relationships": result.get("relationships", 0),
                    "skipped": result.get("skipped", False)
                })
                
                if result.get("success") and not result.get("skipped"):
                    results["total_entities"] += result.get("entities", 0)
                    results["total_relationships"] += result.get("relationships", 0)
                    console.print(f"  [green]✓[/green] {yt_seed['title']}: {result.get('entities', 0)} entities, {result.get('relationships', 0)} relationships")
                elif result.get("skipped"):
                    console.print(f"  [yellow]○[/yellow] {yt_seed['title']}: already ingested")
                else:
                    console.print(f"  [red]✗[/red] {yt_seed['title']}: {result.get('error', 'unknown error')}")
                    
            except Exception as e:
                console.print(f"  [red]✗[/red] {yt_seed['title']}: {str(e)}")
                results["youtube"].append({
                    "url": yt_seed["url"],
                    "title": yt_seed["title"],
                    "success": False,
                    "error": str(e)
                })
            
            progress.remove_task(task)
    
    # Print summary
    console.print("\n[bold green]Seeding complete![/bold green]")
    
    stats = neo4j.get_graph_stats()
    console.print(f"\n[bold]Graph Statistics:[/bold]")
    console.print(f"  Total entities: {stats.get('entity_count', 0)}")
    console.print(f"  Total relationships: {stats.get('relationship_count', 0)}")
    console.print(f"  Total sources: {stats.get('source_count', 0)}")
    
    type_dist = neo4j.get_entity_type_distribution()
    if type_dist:
        console.print(f"\n[bold]Entity Types:[/bold]")
        for etype, count in type_dist.items():
            console.print(f"  {etype}: {count}")
    
    results["success"] = True
    results["graph_stats"] = stats
    
    return results


def clear_database() -> None:
    """Clear all data from Neo4j and ChromaDB."""
    from backend.rag.vector_store import get_vector_store
    
    console.print("[bold yellow]Clearing all data...[/bold yellow]")
    
    neo4j = get_neo4j_client()
    neo4j.clear_all()
    console.print("  [green]✓[/green] Neo4j cleared")
    
    vector_store = get_vector_store()
    vector_store.clear_all()
    console.print("  [green]✓[/green] ChromaDB cleared")
    
    console.print("[bold green]Database cleared![/bold green]")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Seed the second-brain-agent database")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if sources exist")
    parser.add_argument("--clear", action="store_true", help="Clear all data before seeding")
    
    args = parser.parse_args()
    
    if args.clear:
        clear_database()
    
    seed_database(force=args.force)
