"""
Command-line interface for code-graph-kb with hybrid RAG support
"""
import asyncio
from typing import Optional, List

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .agents.enhanced_parser_agent import EnhancedParserAgent
from .agents.orchestrator_agent import OrchestratorAgent
from .agents.query_agent import QueryAgent
from .agents.vector_search_agent import VectorSearchAgent
from .graph.neo4j_client import Neo4jClient
from .parsers.c_parser import CParser
from .visualization.server import start_viz_server

console = Console()
app = typer.Typer()


@app.command()
def build_hybrid(
    repo: str = typer.Option(..., '--repo', '-r', help='Path to repository'),
    language: str = typer.Option('c', '--language', '-l', help='Primary language'),
    patterns: Optional[List[str]] = typer.Option(None, '--patterns', '-p', help='File patterns'),
    max_files: Optional[int] = typer.Option(None, '--max-files', help='Maximum files'),
    parallel: bool = typer.Option(True, '--parallel/--sequential', help='Parallel processing'),
    batch_size: int = typer.Option(50, '--batch-size', help='Batch size for processing'),
    clear_all: bool = typer.Option(False, '--clear-all', help='Clear both Neo4j and PostgreSQL'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
    postgres_host: str = typer.Option('localhost', help='PostgreSQL host'),
    postgres_port: int = typer.Option(5432, help='PostgreSQL port'),
    postgres_db: str = typer.Option('codegraph', help='PostgreSQL database'),
    postgres_user: str = typer.Option('codeuser', help='PostgreSQL user'),
    postgres_password: str = typer.Option('codepass', help='PostgreSQL password'),
    embedding_model: str = typer.Option('nomic-embed-text', help='Embedding model'),
):
    """Build hybrid knowledge base with graph + vector embeddings"""
    console.print(f"[bold blue]Building hybrid knowledge base from {repo}[/bold blue]")
    console.print(f"[dim]Parallel: {parallel}, Batch size: {batch_size}[/dim]\n")

    async def _build_hybrid():
        # Initialize Neo4j
        neo4j = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
        await neo4j.connect()

        # Initialize Vector agent
        postgres_config = {
            'host': postgres_host,
            'port': postgres_port,
            'database': postgres_db,
            'user': postgres_user,
            'password': postgres_password
        }
        vector_agent = VectorSearchAgent(postgres_config, embedding_model, batch_size=batch_size)
        await vector_agent.connect()

        # Clear databases if requested
        if clear_all:
            console.print("[bold yellow]Clearing databases...[/bold yellow]")
            await neo4j.execute_write("MATCH (n) DETACH DELETE n")
            await vector_agent.pool.execute("TRUNCATE TABLE code_embeddings")
            console.print("[bold green]✓ Databases cleared[/bold green]\n")

        # Initialize parsers
        parsers = {}
        if language == 'c':
            parsers['.c'] = CParser()
            parsers['.h'] = CParser()

        # Create enhanced parser agent
        parser = EnhancedParserAgent(
            neo4j_client=neo4j,
            vector_agent=vector_agent,
            parsers=parsers,
            batch_size=batch_size,
            enable_embeddings=True
        )

        # Process repository
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Processing repository...", total=None)

            stats = await parser.process_repository(
                repo_path=repo,
                patterns=list(patterns) if patterns else None,
                max_files=max_files,
                parallel=parallel
            )

        # Display results
        table = Table(title="Hybrid Build Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Files Processed", str(stats.files_processed))
        table.add_row("Graph Nodes Created", str(stats.nodes_created))
        table.add_row("Graph Edges Created", str(stats.edges_created))
        table.add_row("Vector Embeddings Created", str(stats.embeddings_created))
        table.add_row("Errors", str(len(stats.errors)))

        console.print(table)

        if stats.errors:
            console.print("\n[bold red]Errors (showing first 10):[/bold red]")
            for error in stats.errors[:10]:
                console.print(f"  • {error}")

        # Show statistics
        console.print("\n[bold cyan]Database Statistics:[/bold cyan]")

        # Graph stats
        edge_query = "MATCH ()-[r]->() RETURN type(r) as type, count(r) as count ORDER BY count DESC LIMIT 10"
        edge_stats = await neo4j.execute_read(edge_query)

        if edge_stats:
            edge_table = Table(title="Top Edge Types")
            edge_table.add_column("Edge Type", style="cyan")
            edge_table.add_column("Count", style="green")
            for record in edge_stats:
                edge_table.add_column(record['type'], str(record['count']))
            console.print(edge_table)

        # Vector stats
        vector_stats = await vector_agent.get_statistics()
        vector_table = Table(title="Vector Store Statistics")
        vector_table.add_column("Metric", style="cyan")
        vector_table.add_column("Value", style="green")
        vector_table.add_row("Total Embeddings", str(vector_stats['total_embeddings']))
        vector_table.add_row("Embedding Dimension", str(vector_stats['embedding_dimension']))
        console.print(vector_table)

        await neo4j.close()
        await vector_agent.close()

    asyncio.run(_build_hybrid())


@app.command()
def query(
    question: str = typer.Argument(..., help='Natural language question'),
    model: str = typer.Option('qwen2.5-coder:7b', '--model', '-m', help='Ollama model'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
    show_cypher: bool = typer.Option(False, '--show-cypher', help='Show Cypher query'),
):
    """Query the knowledge graph (graph only)"""
    console.print(f"[bold blue]Query:[/bold blue] {question}\n")

    async def _query():
        db = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
        await db.connect()

        agent = QueryAgent(db, model=model)

        with console.status("[bold green]Thinking..."):
            result = await agent.answer_query(question)

        if show_cypher:
            console.print("[bold]Generated Cypher:[/bold]")
            console.print(f"[dim]{result.cypher_query}[/dim]\n")

        console.print("[bold]Answer:[/bold]")
        console.print(result.answer)

        if result.reasoning:
            console.print(f"\n[dim]Reasoning: {result.reasoning}[/dim]")

        console.print(f"\n[dim]Retrieved {len(result.graph_data)} records[/dim]")

        await db.close()

    asyncio.run(_query())


@app.command()
def query_hybrid(
    question: str = typer.Argument(..., help='Natural language question'),
    model: str = typer.Option('qwen2.5-coder:32b', '--model', '-m', help='Main LLM model'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
    postgres_host: str = typer.Option('localhost', help='PostgreSQL host'),
    postgres_port: int = typer.Option(5432, help='PostgreSQL port'),
    postgres_db: str = typer.Option('codegraph', help='PostgreSQL database'),
    postgres_user: str = typer.Option('codeuser', help='PostgreSQL user'),
    postgres_password: str = typer.Option('codepass', help='PostgreSQL password'),
):
    """Query using hybrid search (graph + vector)"""
    console.print(f"[bold blue]Hybrid Query:[/bold blue] {question}\n")

    async def _query_hybrid():
        # Initialize clients
        neo4j = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
        await neo4j.connect()

        postgres_config = {
            'host': postgres_host,
            'port': postgres_port,
            'database': postgres_db,
            'user': postgres_user,
            'password': postgres_password
        }
        vector_agent = VectorSearchAgent(postgres_config)
        await vector_agent.connect()

        # Create orchestrator
        orchestrator = OrchestratorAgent(neo4j, vector_agent, model=model)

        # Execute query
        with console.status("[bold green]Processing query..."):
            result = await orchestrator.process_query(question)

        # Display results
        console.print(f"[bold]Query Type:[/bold] [{result.query_type.value}]")
        console.print(f"[bold]Confidence:[/bold] {result.confidence:.0%}")
        console.print(f"[bold]Execution Time:[/bold] {result.execution_time:.2f}s\n")

        console.print("[bold]Answer:[/bold]")
        console.print(result.answer)

        if result.reasoning:
            console.print(f"\n[dim]Reasoning: {result.reasoning}[/dim]")

        # Show data sources
        console.print(f"\n[dim]Graph results: {len(result.graph_results)}, "
                     f"Vector results: {len(result.vector_results)}, "
                     f"Relevant nodes: {len(result.graph_nodes)}[/dim]")

        # Show top vector results if available
        if result.vector_results:
            console.print("\n[bold]Top Similar Code:[/bold]")
            for i, vr in enumerate(result.vector_results[:5], 1):
                console.print(f"  {i}. {vr.node_type} in {vr.file} (similarity: {vr.similarity:.2%})")

        await neo4j.close()
        await vector_agent.close()

    asyncio.run(_query_hybrid())


@app.command()
def search_vector(
    query: str = typer.Argument(..., help='Search query'),
    limit: int = typer.Option(20, '--limit', '-l', help='Max results'),
    node_types: Optional[List[str]] = typer.Option(None, '--type', '-t', help='Filter by node types'),
    postgres_host: str = typer.Option('localhost', help='PostgreSQL host'),
    postgres_port: int = typer.Option(5432, help='PostgreSQL port'),
    postgres_db: str = typer.Option('codegraph', help='PostgreSQL database'),
    postgres_user: str = typer.Option('codeuser', help='PostgreSQL user'),
    postgres_password: str = typer.Option('codepass', help='PostgreSQL password'),
):
    """Search vector database for semantically similar code"""
    console.print(f"[bold blue]Vector Search:[/bold blue] {query}\n")

    async def _search():
        postgres_config = {
            'host': postgres_host,
            'port': postgres_port,
            'database': postgres_db,
            'user': postgres_user,
            'password': postgres_password
        }
        vector_agent = VectorSearchAgent(postgres_config)
        await vector_agent.connect()

        with console.status("[bold green]Searching..."):
            results = await vector_agent.search(
                query=query,
                limit=limit,
                node_types=list(node_types) if node_types else None
            )

        if not results:
            console.print("[yellow]No results found[/yellow]")
            await vector_agent.close()
            return

        # Display results
        table = Table(title=f"Top {len(results)} Results")
        table.add_column("Rank", style="cyan")
        table.add_column("Type", style="blue")
        table.add_column("File", style="green")
        table.add_column("Similarity", style="magenta")

        for i, result in enumerate(results, 1):
            table.add_row(
                str(i),
                result.node_type,
                result.file,
                f"{result.similarity:.2%}"
            )

        console.print(table)

        await vector_agent.close()

    asyncio.run(_search())


@app.command()
def viz(
    port: int = typer.Option(8080, '--port', '-p', help='Port for web server'),
    hybrid: bool = typer.Option(False, '--hybrid', help='Enable hybrid query support'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
    postgres_host: Optional[str] = typer.Option(None, help='PostgreSQL host (for hybrid)'),
    postgres_port: int = typer.Option(5432, help='PostgreSQL port'),
    postgres_db: str = typer.Option('codegraph', help='PostgreSQL database'),
    postgres_user: str = typer.Option('codeuser', help='PostgreSQL user'),
    postgres_password: str = typer.Option('codepass', help='PostgreSQL password'),
):
    """Start visualization web server"""
    console.print(f"[bold blue]Starting visualization server on port {port}[/bold blue]")

    if hybrid:
        console.print("[bold cyan]Hybrid mode enabled:[/bold cyan] Graph + Vector search")
        postgres_config = {
            'host': postgres_host or 'localhost',
            'port': postgres_port,
            'database': postgres_db,
            'user': postgres_user,
            'password': postgres_password
        }
    else:
        console.print("[bold cyan]Graph-only mode[/bold cyan]")
        postgres_config = None

    console.print(f"\n[bold green]→[/bold green] Open http://localhost:{port} in your browser\n")

    start_viz_server(
        port=port,
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
        postgres_config=postgres_config
    )


@app.command()
def stats(
    hybrid: bool = typer.Option(False, '--hybrid', help='Show both graph and vector stats'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
    postgres_host: Optional[str] = typer.Option(None, help='PostgreSQL host'),
    postgres_port: int = typer.Option(5432, help='PostgreSQL port'),
    postgres_db: str = typer.Option('codegraph', help='PostgreSQL database'),
    postgres_user: str = typer.Option('codeuser', help='PostgreSQL user'),
    postgres_password: str = typer.Option('codepass', help='PostgreSQL password'),
):
    """Show database statistics"""

    async def _stats():
        # Neo4j stats
        db = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
        await db.connect()

        node_query = "MATCH (n) RETURN labels(n)[0] as label, count(n) as count ORDER BY count DESC"
        nodes = await db.execute_read(node_query)

        edge_query = "MATCH ()-[r]->() RETURN type(r) as type, count(r) as count ORDER BY count DESC"
        edges = await db.execute_read(edge_query)

        # Display node stats
        node_table = Table(title="Neo4j Node Statistics")
        node_table.add_column("Node Type", style="cyan")
        node_table.add_column("Count", style="green")

        for record in nodes:
            node_table.add_row(record['label'], str(record['count']))

        console.print(node_table)

        # Display edge stats
        edge_table = Table(title="Neo4j Edge Statistics")
        edge_table.add_column("Edge Type", style="cyan")
        edge_table.add_column("Count", style="green")

        for record in edges:
            edge_table.add_row(record['type'], str(record['count']))

        console.print(edge_table)

        await db.close()

        # Vector stats if hybrid mode
        if hybrid and postgres_host:
            postgres_config = {
                'host': postgres_host,
                'port': postgres_port,
                'database': postgres_db,
                'user': postgres_user,
                'password': postgres_password
            }
            vector_agent = VectorSearchAgent(postgres_config)
            await vector_agent.connect()

            vector_stats = await vector_agent.get_statistics()

            vector_table = Table(title="PostgreSQL Vector Statistics")
            vector_table.add_column("Metric", style="cyan")
            vector_table.add_column("Value", style="green")

            vector_table.add_row("Total Embeddings", str(vector_stats['total_embeddings']))
            vector_table.add_row("Unique Types", str(vector_stats['unique_types']))
            vector_table.add_row("Embedding Dimension", str(vector_stats['embedding_dimension']))

            console.print(vector_table)

            if vector_stats['type_distribution']:
                type_table = Table(title="Embedding Type Distribution")
                type_table.add_column("Type", style="cyan")
                type_table.add_column("Count", style="green")

                for node_type, count in vector_stats['type_distribution'].items():
                    type_table.add_row(node_type, str(count))

                console.print(type_table)

            await vector_agent.close()

    asyncio.run(_stats())


@app.command()
def clear(
    target: str = typer.Argument('all', help='What to clear: all, graph, vector'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
    postgres_host: str = typer.Option('localhost', help='PostgreSQL host'),
    postgres_port: int = typer.Option(5432, help='PostgreSQL port'),
    postgres_db: str = typer.Option('codegraph', help='PostgreSQL database'),
    postgres_user: str = typer.Option('codeuser', help='PostgreSQL user'),
    postgres_password: str = typer.Option('codepass', help='PostgreSQL password'),
    confirm: bool = typer.Option(False, '--confirm', help='Confirm deletion'),
):
    """Clear data from databases

    TARGET options:
        all     - Clear both Neo4j and PostgreSQL
        graph   - Clear only Neo4j
        vector  - Clear only PostgreSQL embeddings
    """
    if not confirm:
        console.print(f"[bold red]Warning:[/bold red] This will delete {target} data!")
        console.print("Use --confirm to proceed")
        return

    async def _clear():
        cleared = []

        if target in ('all', 'graph'):
            db = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
            await db.connect()

            with console.status("[bold red]Clearing Neo4j graph..."):
                await db.execute_write("MATCH (n) DETACH DELETE n")

            console.print("[bold green]✓ Neo4j graph cleared[/bold green]")
            cleared.append('graph')
            await db.close()

        if target in ('all', 'vector'):
            postgres_config = {
                'host': postgres_host,
                'port': postgres_port,
                'database': postgres_db,
                'user': postgres_user,
                'password': postgres_password
            }
            vector_agent = VectorSearchAgent(postgres_config)
            await vector_agent.connect()

            with console.status("[bold red]Clearing PostgreSQL embeddings..."):
                await vector_agent.pool.execute("TRUNCATE TABLE code_embeddings")

            console.print("[bold green]✓ PostgreSQL embeddings cleared[/bold green]")
            cleared.append('vector')
            await vector_agent.close()

        console.print(f"\n[bold blue]Cleared: {', '.join(cleared)}[/bold blue]")

    asyncio.run(_clear())


def main():
    """Entry point for CLI"""
    app()


if __name__ == '__main__':
    app()