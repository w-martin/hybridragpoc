"""
Command-line interface for code-graph-kb
"""
import asyncio
import typer
from typing import Optional, List
from rich.console import Console
from rich.table import Table

from .graph.neo4j_client import Neo4jClient
from .agents.parser_agent_impl import ParserAgent
from .agents.graph_linker_agent import GraphLinkerAgent
from .agents.query_agent_impl import QueryAgent
from .parsers.c_parser_impl import CParser
from .visualization.server import start_viz_server

console = Console()

app = typer.Typer()


@app.command()
def build(
    repo: str = typer.Option(..., '--repo', '-r', help='Path to repository'),
    language: str = typer.Option('c', '--language', '-l', help='Primary language (c, python, rust, java)'),
    patterns: Optional[List[str]] = typer.Option(None, '--patterns', '-p', help='File patterns to include (e.g., "*.c")'),
    max_files: Optional[int] = typer.Option(None, '--max-files', help='Maximum files to process'),
    clear_graph: bool = typer.Option(False, '--clear-graph', help='Clear existing graph before building'),
    incremental: bool = typer.Option(False, '--incremental/--no-incremental', help='Only parse changed files'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
):
    """Build knowledge graph from codebase"""
    console.print(f"[bold blue]Building knowledge graph from {repo}[/bold blue]")

    async def _build():
        # Initialize components
        db = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
        await db.connect()

        # Clear graph if requested
        if clear_graph:
            console.print("[bold yellow]Clearing existing graph...[/bold yellow]")
            await db.execute_write("MATCH (n) DETACH DELETE n")
            console.print("[bold green]✓ Graph cleared[/bold green]\n")

        # Initialize parsers
        parsers = {}
        if language == 'c':
            parsers['.c'] = CParser()
            parsers['.h'] = CParser()
        # Add more languages as needed

        # Create parser agent
        parser_agent = ParserAgent(parsers)

        # Process repository (parsing-only)
        parse_stats, parse_results = await parser_agent.process_repository(
            repo_path=repo,
            patterns=list(patterns) if patterns else None,
            max_files=max_files,
            incremental=incremental
        )

        # Display results
        table = Table(title="Parsing Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Files Processed", str(parse_stats.files_processed))
        table.add_row("Nodes Parsed", str(parse_stats.nodes_parsed))
        table.add_row("Edges Parsed", str(parse_stats.edges_parsed))
        table.add_row("Parse Errors", str(len(parse_stats.errors)))

        console.print(table)

        if parse_stats.errors:
            console.print("\n[bold red]Parse Errors (showing first 10):[/bold red]")
            for error in parse_stats.errors[:10]:  # Show first 10
                console.print(f"  • {error}")
            if len(parse_stats.errors) > 10:
                console.print(f"  ... and {len(parse_stats.errors) - 10} more errors")

        # Link graph: create nodes/edges in Neo4j via GraphLinkerAgent
        console.print("\n[bold cyan]Linking parsed results into Neo4j...[/bold cyan]")
        linker = GraphLinkerAgent(db)
        link_stats = await linker.apply_parse_results(parse_results)

        console.print(f"[bold green]✓ Linking complete:[/bold green] nodes_created={link_stats.nodes_created} edges_created={link_stats.edges_created}")

        # Analyze edge statistics
        console.print("\n[bold cyan]Analyzing graph structure...[/bold cyan]")

        edge_query = """
        MATCH ()-[r]->()
        RETURN type(r) as edge_type, count(r) as count
        ORDER BY count DESC
        """
        edge_stats = await db.execute_read(edge_query)

        # Display edge type counts
        if edge_stats:
            edge_table = Table(title="Edge Type Distribution")
            edge_table.add_column("Edge Type", style="cyan")
            edge_table.add_column("Count", style="green")

            for record in edge_stats[:15]:
                edge_table.add_row(record['edge_type'], str(record['count']))

            console.print(edge_table)

        await db.close()

    asyncio.run(_build())


@app.command()
def query(
    question: str = typer.Argument(..., help='Natural language question'),
    model: str = typer.Option('qwen2.5-coder:7b', '--model', '-m', help='Ollama model to use'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
    show_cypher: bool = typer.Option(False, '--show-cypher', help='Show generated Cypher query'),
):
    """Query the knowledge graph with natural language"""
    console.print(f"[bold blue]Query:[/bold blue] {question}\n")

    async def _query():
        # Initialize components
        db = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
        await db.connect()

        agent = QueryAgent(db, model=model)

        # Process query
        with console.status("[bold green]Thinking..."):
            result = await agent.answer_query(question)

        # Display results
        if show_cypher:
            console.print("[bold]Generated Cypher:[/bold]")
            console.print(f"[dim]{result.cypher_query}[/dim]\n")

        console.print("[bold]Answer:[/bold]")
        console.print(result.answer)

        if result.reasoning:
            console.print(f"\n[dim]Reasoning: {result.reasoning}[/dim]")

        console.print(f"\n[dim]Retrieved {len(result.graph_data)} records from graph[/dim]")

        await db.close()

    asyncio.run(_query())


@app.command()
def viz(
    port: int = typer.Option(8080, '--port', '-p', help='Port for web server'),
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
):
    """Start visualization web server"""
    console.print(f"[bold blue]Starting visualization server on port {port}[/bold blue]")
    console.print(f"Open http://localhost:{port} in your browser")

    start_viz_server(
        port=port,
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password
    )


@app.command()
def stats(
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
):
    """Show graph statistics"""

    async def _stats():
        db = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
        await db.connect()

        # Node counts
        node_query = """
        MATCH (n)
        RETURN labels(n)[0] as label, count(n) as count
        ORDER BY count DESC
        """
        nodes = await db.execute_read(node_query)

        # Edge counts
        edge_query = """
        MATCH ()-[r]->()
        RETURN type(r) as type, count(r) as count
        ORDER BY count DESC
        """
        edges = await db.execute_read(edge_query)

        # Display node stats
        node_table = Table(title="Node Statistics")
        node_table.add_column("Node Type", style="cyan")
        node_table.add_column("Count", style="green")

        for record in nodes:
            node_table.add_row(record['label'], str(record['count']))

        console.print(node_table)

        # Display edge stats
        edge_table = Table(title="Edge Statistics")
        edge_table.add_column("Edge Type", style="cyan")
        edge_table.add_column("Count", style="green")

        for record in edges:
            edge_table.add_row(record['type'], str(record['count']))

        console.print(edge_table)

        await db.close()

    asyncio.run(_stats())


@app.command()
def clear(
    neo4j_uri: str = typer.Option('bolt://localhost:7687', help='Neo4j URI'),
    neo4j_user: str = typer.Option('neo4j', help='Neo4j username'),
    neo4j_password: str = typer.Option('password123', help='Neo4j password'),
    confirm: bool = typer.Option(False, '--confirm', help='Confirm deletion'),
):
    """Clear all data from the graph"""
    if not confirm:
        console.print("[bold red]Warning:[/bold red] This will delete all data!")
        console.print("Use --confirm to proceed")
        return

    async def _clear():
        db = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
        await db.connect()

        with console.status("[bold red]Clearing database..."):
            await db.execute_write("MATCH (n) DETACH DELETE n")

        console.print("[bold green]Database cleared[/bold green]")
        await db.close()

    asyncio.run(_clear())


def main():
    """Compatibility entrypoint for previous console scripts that expect `main`.

    Keeps backwards compatibility with scripts that import `main` from
    `code_graph_kb.cli` (for example older installs that reference
    `code_graph_kb.cli:main`).
    """
    app()


if __name__ == '__main__':
    app()
