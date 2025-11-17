"""
Parser Agent - Extracts code structure and relationships into graph database

This refactor turns the ParserAgent into a parsing-only component: it walks
files, runs language-specific parsers, and returns ParseResult objects and
parsing statistics. Graph creation and name-resolution are moved to a
separate GraphLinkerAgent so parsing and graph-linking are decoupled.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from rich.progress import Progress

from code_graph_kb.parsers.base import BaseParser, ParseResult, Node


@dataclass
class ParsingStats:
    """Statistics from parsing operation"""
    files_processed: int = 0
    nodes_parsed: int = 0
    edges_parsed: int = 0
    errors: List[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class ParserAgent:
    """
    Agent responsible for parsing codebases and producing parse results.

    Responsibilities (parsing-only):
      - Walk directory trees and identify file types
      - Parse files using language-specific parsers
      - Extract nodes (functions, classes, etc.) and edges (calls, imports)

    This agent does NOT write to the graph database. A separate GraphLinkerAgent
    will consume ParseResult objects and persist/update the Neo4j graph.
    """

    def __init__(self, parsers: Dict[str, BaseParser], batch_size: int = 100):
        """Initialize ParserAgent.

        Args:
            parsers: Mapping of file extensions (ex: '.c') to parser instances
            batch_size: advisory batch size for clients consuming results
        """
        self.parsers = parsers
        self.batch_size = batch_size
        self.stats = ParsingStats()

    async def process_repository(
        self,
        repo_path: str,
        patterns: Optional[List[str]] = None,
        max_files: Optional[int] = None,
        incremental: bool = False,
    ) -> Tuple[ParsingStats, List[ParseResult]]:
        """
        Parse repository files and return parse results.

        Returns a tuple: (stats, list_of_parse_results)
        """
        repo = Path(repo_path)
        if not repo.exists():
            raise ValueError(f"Repository path does not exist: {repo_path}")

        files = self._find_files(repo, patterns, max_files)
        print(f"Found {len(files)} files to process")

        parse_results: List[ParseResult] = []

        with Progress() as progress:
            task = progress.add_task("[cyan]Parsing files...", total=len(files))

            for i, filepath in enumerate(files):
                # incremental behavior requires DB knowledge; parsing-only agent
                # cannot guarantee file-change detection without external state.
                if incremental:
                    # we keep the API but ignore incremental here; caller can handle it
                    pass

                try:
                    result = await self._parse_file(filepath, repo)
                    if result:
                        parse_results.append(result)
                        self.stats.files_processed += 1
                        self.stats.nodes_parsed += len(result.nodes)
                        self.stats.edges_parsed += len(result.edges)

                except Exception as e:
                    error_msg = f"Error parsing {filepath}: {str(e)}"
                    self.stats.errors.append(error_msg)

                progress.update(task, advance=1)

        print(f"\nParsing complete: {self.stats.files_processed} files, "
              f"{self.stats.nodes_parsed} nodes, {self.stats.edges_parsed} edges")

        return self.stats, parse_results

    def _find_files(
        self,
        root: Path,
        patterns: Optional[List[str]],
        max_files: Optional[int]
    ) -> List[Path]:
        """Find all files matching patterns"""
        files = []

        if patterns:
            for pattern in patterns:
                files.extend(root.rglob(pattern))
        else:
            # Default: find files with known extensions
            known_extensions = list(self.parsers.keys())
            for ext in known_extensions:
                files.extend(root.rglob(f"*{ext}"))

        files.sort()

        if max_files:
            files = files[:max_files]

        return files

    async def _parse_file(self, filepath: Path, repo_root: Path) -> Optional[ParseResult]:
        """Parse a single file using appropriate parser"""
        extension = filepath.suffix
        if extension not in self.parsers:
            return None

        parser = self.parsers[extension]

        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            # Parse file using language-specific parser
            result = parser.parse_file(str(filepath), content)

            # Add a File node to the parse result for bookkeeping
            file_node = Node(
                id=str(filepath),
                type='File',
                properties={
                    'path': str(filepath),
                    'name': filepath.name,
                    'extension': extension,
                    'lines': content.count('\n') + 1
                }
            )

            # Prepend file node so downstream agents can create File->DEFINES edges
            result.nodes.insert(0, file_node)

            return result

        except Exception as e:
            raise Exception(f"Failed to parse {filepath}: {str(e)}")

    # keep compatibility helpers if external callers relied on them
    def get_stats(self) -> ParsingStats:
        return self.stats


# End of ParserAgent (parsing-only)
