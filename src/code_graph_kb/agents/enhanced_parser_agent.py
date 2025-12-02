"""
Enhanced Parser Agent - Generates both graph and vector representations
"""
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from ..agents.vector_search_agent import VectorSearchAgent
from ..graph.neo4j_client import Neo4jClient
from ..parsers.base import BaseParser, Node, Edge


@dataclass
class ParsingStats:
    """Statistics from parsing operation"""
    files_processed: int = 0
    nodes_created: int = 0
    edges_created: int = 0
    embeddings_created: int = 0
    errors: List[str] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class EnhancedParserAgent:
    """
    Enhanced parser that creates both graph and vector representations.
    
    For each code element:
    1. Parse structure → Neo4j graph
    2. Generate embedding → PostgreSQL pgvector
    3. Link: Neo4j node ID = pgvector node_id
    """
    
    def __init__(
        self,
        neo4j_client: Neo4jClient,
        vector_agent: VectorSearchAgent,
        parsers: Dict[str, BaseParser],
        batch_size: int = 50,
        enable_embeddings: bool = True
    ):
        """
        Args:
            neo4j_client: Neo4j database client
            vector_agent: Vector search agent for embeddings
            parsers: Mapping of file extensions to parser instances
            batch_size: Batch size for operations
            enable_embeddings: Generate embeddings (disable for speed testing)
        """
        self.neo4j = neo4j_client
        self.vector = vector_agent
        self.parsers = parsers
        self.batch_size = batch_size
        self.enable_embeddings = enable_embeddings
        self.stats = ParsingStats()
    
    async def process_repository(
        self,
        repo_path: str,
        patterns: Optional[List[str]] = None,
        max_files: Optional[int] = None,
        parallel: bool = True
    ) -> ParsingStats:
        """
        Process repository with parallel file processing.
        
        Args:
            repo_path: Path to repository root
            patterns: Glob patterns to include
            max_files: Maximum number of files
            parallel: Process files in parallel
            
        Returns:
            ParsingStats with results
        """
        repo = Path(repo_path)
        if not repo.exists():
            raise ValueError(f"Repository path does not exist: {repo_path}")
        
        # Find all files
        files = self._find_files(repo, patterns, max_files)
        print(f"Found {len(files)} files to process")
        
        if parallel:
            # Process in parallel batches
            await self._process_parallel(files, repo)
        else:
            # Process sequentially
            await self._process_sequential(files, repo)
        
        print(f"\nParsing complete:")
        print(f"  Files: {self.stats.files_processed}")
        print(f"  Nodes: {self.stats.nodes_created}")
        print(f"  Edges: {self.stats.edges_created}")
        print(f"  Embeddings: {self.stats.embeddings_created}")
        
        return self.stats
    
    async def _process_parallel(self, files: List[Path], repo_root: Path):
        """Process files in parallel for speed"""
        # Create batches
        batches = [
            files[i:i + self.batch_size]
            for i in range(0, len(files), self.batch_size)
        ]
        
        for batch_idx, batch in enumerate(batches):
            print(f"Processing batch {batch_idx + 1}/{len(batches)}...")
            
            # Parse files in parallel
            tasks = [self._parse_file(f, repo_root) for f in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Separate successes and failures
            node_batch = []
            edge_batch = []
            embedding_batch = []
            
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    error_msg = f"Error parsing {batch[i]}: {str(result)}"
                    self.stats.errors.append(error_msg)
                    print(f"  ✗ {error_msg}")
                elif result:
                    node_batch.extend(result['nodes'])
                    edge_batch.extend(result['edges'])
                    embedding_batch.extend(result['embeddings'])
                    self.stats.files_processed += 1
            
            # Commit batch to databases
            await self._commit_batch(node_batch, edge_batch, embedding_batch)
            
            print(f"  ✓ Batch {batch_idx + 1} complete: "
                  f"{len(node_batch)} nodes, {len(edge_batch)} edges, "
                  f"{len(embedding_batch)} embeddings")
    
    async def _process_sequential(self, files: List[Path], repo_root: Path):
        """Process files sequentially (for debugging)"""
        node_batch = []
        edge_batch = []
        embedding_batch = []
        
        for i, filepath in enumerate(files):
            try:
                result = await self._parse_file(filepath, repo_root)
                
                if result:
                    node_batch.extend(result['nodes'])
                    edge_batch.extend(result['edges'])
                    embedding_batch.extend(result['embeddings'])
                    
                    # Commit when batch is full
                    if len(node_batch) >= self.batch_size:
                        await self._commit_batch(node_batch, edge_batch, embedding_batch)
                        node_batch = []
                        edge_batch = []
                        embedding_batch = []
                    
                    self.stats.files_processed += 1
                    
                    if (i + 1) % 10 == 0:
                        print(f"Processed {i + 1}/{len(files)} files...")
                        
            except Exception as e:
                error_msg = f"Error parsing {filepath}: {str(e)}"
                self.stats.errors.append(error_msg)
                print(error_msg)
        
        # Commit remaining
        if node_batch or edge_batch or embedding_batch:
            await self._commit_batch(node_batch, edge_batch, embedding_batch)
    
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
        
        # Filter out common non-code directories
        files = [
            f for f in files 
            if not any(part.startswith('.') for part in f.parts) and
               'test' not in f.parts and
               'vendor' not in f.parts
        ]
        
        # Sort for deterministic processing
        files.sort()
        
        if max_files:
            files = files[:max_files]
        
        return files
    
    async def _parse_file(self, filepath: Path, repo_root: Path) -> Optional[Dict]:
        """Parse a single file and prepare for both graph and vector storage"""
        extension = filepath.suffix
        
        if extension not in self.parsers:
            return None
        
        parser = self.parsers[extension]
        
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # Parse file structure
            result = parser.parse_file(str(filepath), content)
            
            relative_path = filepath.relative_to(repo_root)
            
            # Prepare embeddings
            embeddings = []
            if self.enable_embeddings:
                for node in result.nodes:
                    if node.type in {'Function', 'Class', 'Method'}:
                        # Extract code for this node
                        code_text = self._extract_code_for_node(
                            node, content, filepath
                        )
                        
                        if code_text:
                            embeddings.append({
                                'node_id': node.id,
                                'node_type': node.type,
                                'code_text': code_text,
                                'metadata': node.properties,
                                'file_path': str(relative_path),
                                'start_line': node.properties.get('start_line', 0),
                                'end_line': node.properties.get('end_line', 0)
                            })
            
            return {
                'nodes': result.nodes,
                'edges': result.edges,
                'embeddings': embeddings
            }
            
        except Exception as e:
            raise Exception(f"Failed to parse {filepath}: {str(e)}")
    
    def _extract_code_for_node(
        self,
        node: Node,
        file_content: str,
        filepath: Path
    ) -> str:
        """
        Extract the actual code text for a node.
        This will be embedded for semantic search.
        """
        start_line = node.properties.get('start_line', 0)
        end_line = node.properties.get('end_line', 0)
        
        if start_line > 0 and end_line >= start_line:
            lines = file_content.split('\n')
            code_lines = lines[start_line - 1:end_line]
            code_text = '\n'.join(code_lines)
            
            # Add context: node type and name
            node_name = node.properties.get('name', '')
            header = f"# {node.type}: {node_name}\n"
            
            return header + code_text
        
        return ""
    
    async def _commit_batch(
        self,
        nodes: List[Node],
        edges: List[Edge],
        embeddings: List[Dict]
    ):
        """Commit batch to both Neo4j and pgvector"""
        # Create nodes in Neo4j
        if nodes:
            await self._create_nodes(nodes)
            self.stats.nodes_created += len(nodes)
        
        # Create edges in Neo4j
        if edges:
            await self._create_edges(edges)
            self.stats.edges_created += len(edges)
        
        # Create embeddings in pgvector
        if embeddings and self.enable_embeddings:
            await self.vector.embed_batch(embeddings)
            self.stats.embeddings_created += len(embeddings)
    
    async def _create_nodes(self, nodes: List[Node]):
        """Batch create nodes in Neo4j"""
        nodes_by_type = {}
        for node in nodes:
            if node.type not in nodes_by_type:
                nodes_by_type[node.type] = []
            nodes_by_type[node.type].append({
                'id': node.id,
                **node.properties
            })
        
        for node_type, node_list in nodes_by_type.items():
            query = f"""
            UNWIND $nodes AS node
            MERGE (n:{node_type} {{id: node.id}})
            SET n += node
            """
            await self.neo4j.execute_write(query, nodes=node_list)
    
    async def _create_edges(self, edges: List[Edge]):
        """Batch create edges in Neo4j"""
        edges_by_type = {}
        for edge in edges:
            if edge.type not in edges_by_type:
                edges_by_type[edge.type] = []
            edges_by_type[edge.type].append({
                'source': edge.source,
                'target': edge.target,
                **edge.properties
            })
        
        for edge_type, edge_list in edges_by_type.items():
            query = f"""
            UNWIND $edges AS edge
            MATCH (s {{id: edge.source}})
            MATCH (t {{id: edge.target}})
            MERGE (s)-[r:{edge_type}]->(t)
            SET r += edge
            """
            await self.neo4j.execute_write(query, edges=edge_list)
