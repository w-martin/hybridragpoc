"""
Vector Search Agent - Semantic code search using embeddings
"""
import asyncio
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import asyncpg
import ollama


@dataclass
class SearchResult:
    """Result from vector similarity search"""
    node_id: str
    node_type: str
    code_text: str
    similarity: float
    metadata: Dict[str, Any]
    file: str
    start_line: int


class VectorSearchAgent:
    """
    Agent for semantic code search using vector embeddings.
    
    Uses pgvector for efficient similarity search and Ollama for embeddings.
    Complements graph queries with semantic understanding.
    """
    
    def __init__(
        self,
        db_config: Dict[str, str],
        embedding_model: str = "nomic-embed-text",
        batch_size: int = 32
    ):
        """
        Args:
            db_config: PostgreSQL connection config
            embedding_model: Ollama model for embeddings
            batch_size: Batch size for embedding generation
        """
        self.db_config = db_config
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.pool: Optional[asyncpg.Pool] = None
        
        # Embedding dimension (nomic-embed-text is 768)
        self.embedding_dim = 768
    
    async def connect(self):
        """Establish database connection pool"""
        self.pool = await asyncpg.create_pool(**self.db_config)
        await self._ensure_schema()
    
    async def close(self):
        """Close database connection pool"""
        if self.pool:
            await self.pool.close()
    
    async def _ensure_schema(self):
        """Create tables and indexes if they don't exist"""
        async with self.pool.acquire() as conn:
            # Enable pgvector extension
            await conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
            
            # Create embeddings table
            await conn.execute(f'''
                CREATE TABLE IF NOT EXISTS code_embeddings (
                    id SERIAL PRIMARY KEY,
                    node_id TEXT NOT NULL UNIQUE,
                    node_type TEXT NOT NULL,
                    code_text TEXT NOT NULL,
                    embedding vector({self.embedding_dim}),
                    metadata JSONB,
                    file_path TEXT,
                    start_line INTEGER,
                    end_line INTEGER,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            ''')
            
            # Create vector similarity index (IVFFlat)
            await conn.execute('''
                CREATE INDEX IF NOT EXISTS code_embeddings_vector_idx 
                ON code_embeddings 
                USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100)
            ''')
            
            # Create GIN index for full-text search
            await conn.execute('''
                CREATE INDEX IF NOT EXISTS code_embeddings_text_idx 
                ON code_embeddings 
                USING gin(to_tsvector('english', code_text))
            ''')
            
            # Create index on node_id for joins with Neo4j
            await conn.execute('''
                CREATE INDEX IF NOT EXISTS code_embeddings_node_id_idx 
                ON code_embeddings (node_id)
            ''')
    
    async def embed_code(
        self,
        node_id: str,
        node_type: str,
        code_text: str,
        metadata: Optional[Dict[str, Any]] = None,
        file_path: Optional[str] = None,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None
    ):
        """
        Generate and store embedding for a code snippet.
        
        Args:
            node_id: Unique identifier (matches Neo4j node ID)
            node_type: Type of code element (Function, Class, etc.)
            code_text: The actual code to embed
            metadata: Additional context
            file_path: Source file path
            start_line: Starting line number
            end_line: Ending line number
        """
        # Generate embedding
        embedding = await self._generate_embedding(code_text)
        
        # Store in database
        async with self.pool.acquire() as conn:
            await conn.execute('''
                INSERT INTO code_embeddings 
                (node_id, node_type, code_text, embedding, metadata, file_path, start_line, end_line)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                ON CONFLICT (node_id) DO UPDATE SET
                    code_text = EXCLUDED.code_text,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata,
                    file_path = EXCLUDED.file_path,
                    start_line = EXCLUDED.start_line,
                    end_line = EXCLUDED.end_line,
                    created_at = NOW()
            ''', node_id, node_type, code_text, embedding, metadata, 
                file_path, start_line, end_line)
    
    async def embed_batch(self, items: List[Dict[str, Any]]):
        """
        Batch embed multiple code snippets for efficiency.
        
        Args:
            items: List of dicts with keys: node_id, node_type, code_text, metadata, etc.
        """
        # Extract code texts
        code_texts = [item['code_text'] for item in items]
        
        # Generate embeddings in batch
        embeddings = await self._generate_embeddings_batch(code_texts)
        
        # Prepare data for bulk insert
        records = [
            (
                item['node_id'],
                item['node_type'],
                item['code_text'],
                embedding,
                item.get('metadata', {}),
                item.get('file_path'),
                item.get('start_line'),
                item.get('end_line')
            )
            for item, embedding in zip(items, embeddings)
        ]
        
        # Bulk insert
        async with self.pool.acquire() as conn:
            await conn.executemany('''
                INSERT INTO code_embeddings 
                (node_id, node_type, code_text, embedding, metadata, file_path, start_line, end_line)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                ON CONFLICT (node_id) DO UPDATE SET
                    code_text = EXCLUDED.code_text,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata,
                    file_path = EXCLUDED.file_path,
                    start_line = EXCLUDED.start_line,
                    end_line = EXCLUDED.end_line,
                    created_at = NOW()
            ''', records)
    
    async def search(
        self,
        query: str,
        limit: int = 20,
        node_types: Optional[List[str]] = None,
        min_similarity: float = 0.5
    ) -> List[SearchResult]:
        """
        Semantic search for code similar to query.
        
        Args:
            query: Natural language or code query
            limit: Maximum results to return
            node_types: Filter by node types (Function, Class, etc.)
            min_similarity: Minimum similarity threshold (0-1)
            
        Returns:
            List of SearchResult ordered by similarity
        """
        # Generate query embedding
        query_embedding = await self._generate_embedding(query)
        
        # Build SQL query
        type_filter = ""
        if node_types:
            type_list = ', '.join(f"'{t}'" for t in node_types)
            type_filter = f"AND node_type IN ({type_list})"
        
        sql = f'''
            SELECT 
                node_id,
                node_type,
                code_text,
                1 - (embedding <=> $1) as similarity,
                metadata,
                file_path,
                start_line
            FROM code_embeddings
            WHERE 1 - (embedding <=> $1) >= $2
            {type_filter}
            ORDER BY embedding <=> $1
            LIMIT $3
        '''
        
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(sql, query_embedding, min_similarity, limit)
        
        # Convert to SearchResult objects
        results = []
        for row in rows:
            results.append(SearchResult(
                node_id=row['node_id'],
                node_type=row['node_type'],
                code_text=row['code_text'],
                similarity=row['similarity'],
                metadata=row['metadata'] or {},
                file=row['file_path'] or '',
                start_line=row['start_line'] or 0
            ))
        
        return results
    
    async def search_by_code(
        self,
        code_snippet: str,
        limit: int = 20,
        exclude_self: bool = True
    ) -> List[SearchResult]:
        """
        Find code similar to a given code snippet.
        
        Args:
            code_snippet: Code to find similar examples of
            limit: Maximum results
            exclude_self: Exclude exact matches
            
        Returns:
            Similar code snippets
        """
        embedding = await self._generate_embedding(code_snippet)
        
        async with self.pool.acquire() as conn:
            rows = await conn.fetch('''
                SELECT 
                    node_id,
                    node_type,
                    code_text,
                    1 - (embedding <=> $1) as similarity,
                    metadata,
                    file_path,
                    start_line
                FROM code_embeddings
                WHERE ($2 = false OR code_text != $3)
                ORDER BY embedding <=> $1
                LIMIT $4
            ''', embedding, exclude_self, code_snippet, limit)
        
        results = []
        for row in rows:
            results.append(SearchResult(
                node_id=row['node_id'],
                node_type=row['node_type'],
                code_text=row['code_text'],
                similarity=row['similarity'],
                metadata=row['metadata'] or {},
                file=row['file_path'] or '',
                start_line=row['start_line'] or 0
            ))
        
        return results
    
    async def hybrid_search(
        self,
        query: str,
        limit: int = 20,
        vector_weight: float = 0.7
    ) -> List[SearchResult]:
        """
        Combine vector similarity with full-text search.
        
        Args:
            query: Search query
            limit: Maximum results
            vector_weight: Weight for vector similarity (0-1)
            
        Returns:
            Ranked results combining both methods
        """
        text_weight = 1.0 - vector_weight
        query_embedding = await self._generate_embedding(query)
        
        async with self.pool.acquire() as conn:
            rows = await conn.fetch('''
                SELECT 
                    node_id,
                    node_type,
                    code_text,
                    ($1 * (1 - (embedding <=> $2)) + 
                     $3 * ts_rank(to_tsvector('english', code_text), plainto_tsquery('english', $4))) 
                    as combined_score,
                    metadata,
                    file_path,
                    start_line
                FROM code_embeddings
                WHERE 
                    to_tsvector('english', code_text) @@ plainto_tsquery('english', $4)
                    OR (1 - (embedding <=> $2)) > 0.3
                ORDER BY combined_score DESC
                LIMIT $5
            ''', vector_weight, query_embedding, text_weight, query, limit)
        
        results = []
        for row in rows:
            results.append(SearchResult(
                node_id=row['node_id'],
                node_type=row['node_type'],
                code_text=row['code_text'],
                similarity=row['combined_score'],
                metadata=row['metadata'] or {},
                file=row['file_path'] or '',
                start_line=row['start_line'] or 0
            ))
        
        return results
    
    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        response = ollama.embeddings(
            model=self.embedding_model,
            prompt=text
        )
        return response['embedding']
    
    async def _generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        Processes in batches for efficiency.
        """
        all_embeddings = []
        
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            
            # Process batch concurrently
            tasks = [
                asyncio.to_thread(
                    ollama.embeddings,
                    model=self.embedding_model,
                    prompt=text
                )
                for text in batch
            ]
            
            responses = await asyncio.gather(*tasks)
            embeddings = [resp['embedding'] for resp in responses]
            all_embeddings.extend(embeddings)
        
        return all_embeddings
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        async with self.pool.acquire() as conn:
            stats = await conn.fetchrow('''
                SELECT 
                    COUNT(*) as total_embeddings,
                    COUNT(DISTINCT node_type) as unique_types,
                    AVG(array_length(embedding, 1)) as avg_dim
                FROM code_embeddings
            ''')
            
            type_counts = await conn.fetch('''
                SELECT node_type, COUNT(*) as count
                FROM code_embeddings
                GROUP BY node_type
                ORDER BY count DESC
            ''')
        
        return {
            'total_embeddings': stats['total_embeddings'],
            'unique_types': stats['unique_types'],
            'embedding_dimension': int(stats['avg_dim']) if stats['avg_dim'] else 0,
            'type_distribution': {
                row['node_type']: row['count'] 
                for row in type_counts
            }
        }
    
    async def delete_embeddings(self, node_ids: List[str]):
        """Delete embeddings for specific nodes"""
        async with self.pool.acquire() as conn:
            await conn.execute('''
                DELETE FROM code_embeddings
                WHERE node_id = ANY($1)
            ''', node_ids)
