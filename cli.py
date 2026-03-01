#!/usr/bin/env python3
"""
CLI for second-brain-agent.
Provides commands for ingestion, querying, gap detection, and learning paths.
"""
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.ingestion.pipeline import get_ingestion_pipeline
from backend.agents.query_agent import get_query_agent
from backend.agents.gap_detector import get_gap_detector
from backend.agents.learning_path import get_learning_path_agent
from backend.graph.neo4j_client import get_neo4j_client
from backend.rag.vector_store import get_vector_store

app = typer.Typer(
    name="second-brain",
    help="AI-powered personal knowledge graph system",
    add_completion=False
)
console = Console()


@app.command()
def ingest(
    source: str = typer.Argument(..., help="Path to markdown file or YouTube URL"),
    youtube: bool = typer.Option(False, "--youtube", "-y", help="Treat source as YouTube URL"),
    force: bool = typer.Option(False, "--force", "-f", help="Force re-ingestion")
):
    """
    Ingest a document into the knowledge graph.
    
    Examples:
        python cli.py ingest notes/kubernetes_resilience.md
        python cli.py ingest --youtube https://youtube.com/watch?v=xxx
    """
    source_type = "youtube" if youtube else "markdown"
    
    console.print(f"[bold blue]Ingesting {source_type}:[/bold blue] {source}")
    
    try:
        pipeline = get_ingestion_pipeline()
        result = pipeline.ingest(source_type, source, force=force)
        
        if result.get("success"):
            if result.get("skipped"):
                console.print(f"[yellow]⚠ Already ingested:[/yellow] {result.get('message', 'Source exists')}")
            else:
                console.print("[green]✓ Ingestion complete![/green]")
                console.print(f"  Chunks: {result.get('chunks', 0)}")
                console.print(f"  Entities: {result.get('entities', 0)}")
                console.print(f"  Relationships: {result.get('relationships', 0)}")
        else:
            console.print(f"[red]✗ Ingestion failed:[/red] {result.get('error', 'Unknown error')}")
            raise typer.Exit(1)
            
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {str(e)}")
        raise typer.Exit(1)


@app.command()
def query(
    question: str = typer.Argument(..., help="Natural language question to ask")
):
    """
    Query the knowledge graph with a natural language question.
    
    Examples:
        python cli.py query "what do I know about resilience?"
        python cli.py query "how does Kubernetes handle failures?"
    """
    console.print(f"[bold blue]Question:[/bold blue] {question}\n")
    
    try:
        agent = get_query_agent()
        result = agent.query(question)
        
        # Display answer
        console.print(Panel(
            Markdown(result.get("answer", "No answer generated")),
            title="[bold green]Answer[/bold green]",
            border_style="green"
        ))
        
        # Display metadata
        console.print(f"\n[dim]Intent: {result.get('intent', 'unknown')}[/dim]")
        console.print(f"[dim]Entities found: {result.get('graph_entities_found', 0)} in graph, {result.get('vector_chunks_found', 0)} chunks[/dim]")
        
        if result.get("sources"):
            console.print(f"[dim]Sources: {', '.join(result['sources'][:3])}[/dim]")
        
        if result.get("error"):
            console.print(f"[yellow]Warning: {result['error']}[/yellow]")
            
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {str(e)}")
        raise typer.Exit(1)


@app.command()
def gaps():
    """
    Show knowledge gaps in the graph.
    
    Identifies isolated entities and missing connections.
    """
    console.print("[bold blue]Analyzing knowledge gaps...[/bold blue]\n")
    
    try:
        detector = get_gap_detector()
        result = detector.get_gap_summary()
        
        # Summary stats
        console.print(f"Total entities: {result.get('total_entities', 0)}")
        console.print(f"Well-connected: {result.get('well_connected_count', 0)}")
        console.print(f"Isolated/shallow: {result.get('isolated_count', 0)}")
        console.print(f"Gaps detected: {result.get('gap_count', 0)}\n")
        
        gaps_list = result.get("gaps", [])
        
        if not gaps_list:
            console.print("[green]No significant knowledge gaps detected![/green]")
            return
        
        # Display gaps table
        table = Table(title="Knowledge Gaps", show_header=True)
        table.add_column("Priority", style="cyan", width=8)
        table.add_column("Entity", style="bold")
        table.add_column("Type", style="dim")
        table.add_column("Gap Type", style="yellow")
        table.add_column("Suggested Topics", style="green")
        
        for gap in gaps_list[:15]:
            suggested = ", ".join(gap.get("suggested_topics", [])[:2])
            table.add_row(
                str(gap.get("priority", "-")),
                gap.get("entity", ""),
                gap.get("type", ""),
                gap.get("gap_type", ""),
                suggested[:50] + "..." if len(suggested) > 50 else suggested
            )
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {str(e)}")
        raise typer.Exit(1)


@app.command()
def learn(
    topic: str = typer.Argument(..., help="Topic to generate a learning path for")
):
    """
    Generate a learning path for a topic.
    
    Examples:
        python cli.py learn "chaos engineering"
        python cli.py learn "graph databases"
    """
    console.print(f"[bold blue]Generating learning path for:[/bold blue] {topic}\n")
    
    try:
        agent = get_learning_path_agent()
        result = agent.generate_path(topic)
        
        if result.get("error"):
            console.print(f"[yellow]Warning: {result['error']}[/yellow]\n")
        
        # Summary
        console.print(f"[bold]Target:[/bold] {result.get('target_topic', topic)}")
        console.print(f"Total steps: {result.get('total_steps', 0)}")
        console.print(f"Already know: {result.get('already_know', 0)}")
        console.print(f"To learn: {result.get('to_learn', 0)}\n")
        
        steps = result.get("steps", [])
        
        if not steps:
            console.print("[yellow]Could not generate a learning path. Try a different topic.[/yellow]")
            return
        
        # Display learning path
        for i, step in enumerate(steps, 1):
            status = step.get("status", "to_learn")
            status_icon = {
                "already_know": "[green]✓[/green]",
                "bridge": "[yellow]→[/yellow]",
                "to_learn": "[blue]○[/blue]"
            }.get(status, "○")
            
            console.print(f"{status_icon} [bold]{i}. {step.get('topic', 'Unknown')}[/bold]")
            
            if step.get("why_important"):
                console.print(f"   [dim]{step['why_important']}[/dim]")
            
            resources = step.get("suggested_resources", [])
            if resources:
                console.print(f"   [cyan]Resources: {', '.join(resources[:3])}[/cyan]")
            
            effort = step.get("estimated_effort", "medium")
            console.print(f"   [dim]Effort: {effort}[/dim]\n")
        
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {str(e)}")
        raise typer.Exit(1)


@app.command("graph-stats")
def graph_stats():
    """
    Show statistics about the knowledge graph.
    """
    console.print("[bold blue]Knowledge Graph Statistics[/bold blue]\n")
    
    try:
        neo4j = get_neo4j_client()
        
        # Verify connection
        if not neo4j.verify_connection():
            console.print("[red]✗ Cannot connect to Neo4j[/red]")
            console.print("Make sure Neo4j is running: docker-compose up -d")
            raise typer.Exit(1)
        
        stats = neo4j.get_graph_stats()
        type_dist = neo4j.get_entity_type_distribution()
        
        # Graph stats
        table = Table(title="Graph Overview", show_header=False)
        table.add_column("Metric", style="bold")
        table.add_column("Value", style="cyan")
        
        table.add_row("Entities", str(stats.get("entity_count", 0)))
        table.add_row("Relationships", str(stats.get("relationship_count", 0)))
        table.add_row("Sources", str(stats.get("source_count", 0)))
        
        console.print(table)
        
        # Entity type distribution
        if type_dist:
            console.print("\n[bold]Entity Types:[/bold]")
            for etype, count in sorted(type_dist.items(), key=lambda x: -x[1]):
                bar = "█" * min(count, 20)
                console.print(f"  {etype:12} {bar} {count}")
        
        # Vector store stats
        vector_store = get_vector_store()
        vector_stats = vector_store.get_stats()
        
        console.print(f"\n[bold]Vector Store:[/bold]")
        console.print(f"  Total chunks: {vector_stats.get('total_chunks', 0)}")
        console.print(f"  Unique sources: {vector_stats.get('unique_sources', 0)}")
        
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {str(e)}")
        raise typer.Exit(1)


@app.command()
def search(
    query: str = typer.Argument(..., help="Search term"),
    limit: int = typer.Option(10, "--limit", "-n", help="Maximum results")
):
    """
    Search for entities in the knowledge graph.
    """
    console.print(f"[bold blue]Searching for:[/bold blue] {query}\n")
    
    try:
        neo4j = get_neo4j_client()
        results = neo4j.search_entities(query, limit=limit)
        
        if not results:
            console.print("[yellow]No entities found matching your search.[/yellow]")
            return
        
        table = Table(title=f"Search Results ({len(results)} found)", show_header=True)
        table.add_column("Name", style="bold")
        table.add_column("Type", style="cyan")
        table.add_column("Description")
        
        for entity in results:
            desc = entity.get("description", "")[:60]
            if len(entity.get("description", "")) > 60:
                desc += "..."
            table.add_row(
                entity.get("name", ""),
                entity.get("type", ""),
                desc
            )
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {str(e)}")
        raise typer.Exit(1)


@app.command()
def seed(
    force: bool = typer.Option(False, "--force", "-f", help="Force re-ingestion"),
    clear: bool = typer.Option(False, "--clear", help="Clear database before seeding")
):
    """
    Seed the database with sample data.
    """
    from seeds.seed_data import seed_database, clear_database
    
    if clear:
        clear_database()
    
    seed_database(force=force)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind to"),
    reload: bool = typer.Option(False, "--reload", "-r", help="Enable auto-reload")
):
    """
    Start the FastAPI server.
    """
    import uvicorn
    
    console.print(f"[bold blue]Starting server at http://{host}:{port}[/bold blue]")
    uvicorn.run(
        "backend.app.main:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    app()
