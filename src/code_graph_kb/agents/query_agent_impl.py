"""
Query Agent - Processes natural language queries against the code graph
Uses Ollama LLM for query understanding and answer synthesis
"""
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import json
import ollama

from ..graph.neo4j_client import Neo4jClient


@dataclass
class QueryResult:
    """Result of a query operation"""
    question: str
    cypher_query: str
    graph_data: List[Dict[str, Any]]
    answer: str
    reasoning: str


class QueryAgent:
    """
    Agent responsible for answering questions about the codebase.
    
    Workflow:
    1. Parse natural language question
    2. Generate Cypher query to retrieve relevant graph data
    3. Execute query and gather context
    4. Synthesize answer using LLM with graph context
    """
    
    def __init__(
        self,
        neo4j_client: Neo4jClient,
        model: str = "qwen2.5-coder:7b"
    ):
        """
        Args:
            neo4j_client: Neo4j database client
            model: Ollama model name
        """
        self.db = neo4j_client
        self.model = model
        self.query_templates = self._load_query_templates()
    
    async def answer_query(
        self,
        question: str,
        max_context_nodes: int = 50
    ) -> QueryResult:
        """
        Answer a natural language question about the codebase.
        
        Args:
            question: Natural language question
            max_context_nodes: Maximum graph nodes to include in context
            
        Returns:
            QueryResult with answer and supporting data
        """
        # Step 1: Generate Cypher query from natural language
        cypher_query = await self._generate_cypher(question)
        
        print(f"Generated Cypher: {cypher_query}")
        
        # Step 2: Execute query and get graph data
        graph_data = await self.db.execute_read(cypher_query)
        
        if not graph_data:
            return QueryResult(
                question=question,
                cypher_query=cypher_query,
                graph_data=[],
                answer="No data found in the graph for this query.",
                reasoning="Query returned empty result set."
            )
        
        # Limit context size
        graph_data = graph_data[:max_context_nodes]
        
        print(f"Retrieved {len(graph_data)} results from graph")
        
        # Step 3: Synthesize answer using LLM
        answer, reasoning = await self._synthesize_answer(
            question, cypher_query, graph_data
        )
        
        return QueryResult(
            question=question,
            cypher_query=cypher_query,
            graph_data=graph_data,
            answer=answer,
            reasoning=reasoning
        )
    
    async def _generate_cypher(self, question: str) -> str:
        """
        Generate Cypher query from natural language question.
        Uses LLM with examples and schema information.
        """
        # Get graph schema
        schema = await self._get_graph_schema()
        
        prompt = f"""You are a Cypher query generator for a code knowledge graph.

Graph Schema:
{schema}

Common Query Patterns:
1. Find function calls: MATCH (f:Function)-[:CALLS]->(g:Function)
2. Find imports: MATCH (f:File)-[:IMPORTS]->(g:File)
3. Find definitions: MATCH (f:File)-[:DEFINES]->(func:Function)
4. Find call chains: MATCH path = (f:Function)-[:CALLS*1..3]->(g:Function)

Examples:
Q: "What functions does schedule() call?"
A: MATCH (f:Function {{name: 'schedule'}})-[:CALLS]->(g:Function) RETURN f.name, g.name, g.file LIMIT 20

Q: "Which files import kernel.h?"
A: MATCH (f:File)-[:IMPORTS]->(h:File) WHERE h.path CONTAINS 'kernel.h' RETURN f.path LIMIT 20

Q: "Show me the call chain from sys_write to disk operations"
A: MATCH path = (f:Function)-[:CALLS*1..5]->(g:Function) WHERE f.name = 'sys_write' AND g.name CONTAINS 'disk' RETURN path LIMIT 10

Now generate a Cypher query for this question:
Question: {question}

Respond with ONLY the Cypher query, no explanation or markdown."""

        # Get Cypher query from Ollama
        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={
                'temperature': 0.1,  # Low temperature for consistency
                'num_predict': 200
            }
        )

        cypher = self._extract_response_text(response)

        # Clean up the response (remove markdown code blocks if present)
        cypher = cypher.replace('```cypher', '').replace('```', '').strip()
        
        return cypher
    
    async def _synthesize_answer(
        self,
        question: str,
        cypher_query: str,
        graph_data: List[Dict[str, Any]]
    ) -> tuple[str, str]:
        """
        Synthesize natural language answer from graph data.
        
        Returns:
            (answer, reasoning) tuple
        """
        # Format graph data for LLM context
        context = self._format_graph_data(graph_data)
        
        prompt = f"""You are analyzing a code knowledge graph to answer questions about a codebase.

Question: {question}

Cypher Query Used:
{cypher_query}

Graph Data Retrieved:
{context}

Based on the graph data above, provide a clear and concise answer to the question.
Focus on the relationships and patterns in the data.

Format your response as JSON with these fields:
- "answer": A clear, concise answer to the question
- "reasoning": Brief explanation of how you derived the answer from the graph data

Respond with ONLY the JSON object, no additional text."""

        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={
                'temperature': 0.2,
                'num_predict': 500
            }
        )

        response_text = self._extract_response_text(response)

        # Try to parse JSON response
        try:
            # Remove markdown code blocks if present
            response_text = response_text.replace('```json', '').replace('```', '').strip()
            result = json.loads(response_text)
            return result.get('answer', response_text), result.get('reasoning', '')
        except json.JSONDecodeError:
            # Fallback: use raw response as answer
            return response_text, "Unable to parse structured response"
    
    async def _get_graph_schema(self) -> str:
        """Get current graph schema (node types and relationships)"""
        # Get node labels
        labels_query = "CALL db.labels()"
        labels = await self.db.execute_read(labels_query)
        node_types = [r['label'] for r in labels] if labels else []
        
        # Get relationship types
        rels_query = "CALL db.relationshipTypes()"
        rels = await self.db.execute_read(rels_query)
        rel_types = [r['relationshipType'] for r in rels] if rels else []
        
        schema = f"""Node Types: {', '.join(node_types)}
Relationship Types: {', '.join(rel_types)}"""
        
        return schema
    
    def _format_graph_data(self, data: List[Dict[str, Any]], max_chars: int = 2000) -> str:
        """Format graph data for LLM context"""
        formatted = []
        
        for i, record in enumerate(data):
            # Convert record to readable format
            parts = []
            for key, value in record.items():
                if isinstance(value, dict):
                    # Node or relationship object
                    value_str = json.dumps(value, indent=2)
                else:
                    value_str = str(value)
                parts.append(f"{key}: {value_str}")
            
            formatted.append(f"Record {i+1}:\n" + "\n".join(parts))
            
            # Truncate if too long
            current_text = "\n\n".join(formatted)
            if len(current_text) > max_chars:
                formatted.append("... (truncated)")
                break
        
        return "\n\n".join(formatted)

    def _extract_response_text(self, resp) -> str:
        """Safely extract the textual response from an Ollama response object.

        The Ollama client returns pydantic model instances (e.g. GenerateResponse).
        Prefer attribute access (resp.response), fall back to dict-like access, then
        to common attributes, then str(resp).
        """
        try:
            if hasattr(resp, 'response'):
                # pydantic models expose attributes
                return (resp.response or '').strip()
            if isinstance(resp, dict) and 'response' in resp:
                return (resp['response'] or '').strip()
            # Common alternative attributes
            for attr in ('text', 'content'):
                if hasattr(resp, attr):
                    val = getattr(resp, attr)
                    if isinstance(val, str):
                        return val.strip()
        except Exception:
            pass
        return str(resp).strip()

    def _load_query_templates(self) -> Dict[str, str]:
        """Load common query templates for faster processing"""
        return {
            'function_calls': """
                MATCH (f:Function {{name: $func_name}})-[:CALLS]->(g:Function)
                RETURN f.name as caller, g.name as callee, g.file as callee_file
                LIMIT 50
            """,
            'function_called_by': """
                MATCH (f:Function)-[:CALLS]->(g:Function {{name: $func_name}})
                RETURN f.name as caller, f.file as caller_file, g.name as callee
                LIMIT 50
            """,
            'file_imports': """
                MATCH (f:File {{path: $file_path}})-[:IMPORTS]->(g:File)
                RETURN f.path as importer, g.path as imported
                LIMIT 50
            """,
            'call_chain': """
                MATCH path = (f:Function {{name: $start_func}})-[:CALLS*1..5]->(g:Function)
                RETURN path, length(path) as depth
                ORDER BY depth
                LIMIT 20
            """,
            'function_dependencies': """
                MATCH (f:Function {{name: $func_name}})
                OPTIONAL MATCH (f)-[:CALLS]->(called:Function)
                OPTIONAL MATCH (caller:Function)-[:CALLS]->(f)
                RETURN f.name as function, 
                       collect(DISTINCT called.name) as calls,
                       collect(DISTINCT caller.name) as called_by
            """
        }
    
    async def execute_template_query(
        self,
        template_name: str,
        params: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Execute a pre-defined query template"""
        if template_name not in self.query_templates:
            raise ValueError(f"Unknown template: {template_name}")
        
        query = self.query_templates[template_name]
        return await self.db.execute_read(query, **params)


# Example usage patterns
class QueryPatterns:
    """Common query patterns for code analysis"""
    
    @staticmethod
    def find_hotspots(db: Neo4jClient) -> str:
        """Find most-called functions (hotspots)"""
        return """
        MATCH (f:Function)<-[r:CALLS]-()
        RETURN f.name as function, f.file as file, count(r) as call_count
        ORDER BY call_count DESC
        LIMIT 20
        """
    
    @staticmethod
    def find_entry_points(db: Neo4jClient) -> str:
        """Find functions that are called but don't call others"""
        return """
        MATCH (f:Function)
        WHERE NOT (f)-[:CALLS]->()
        AND EXISTS((f)<-[:CALLS]-())
        RETURN f.name as function, f.file as file
        LIMIT 20
        """
    
    @staticmethod
    def find_god_functions(db: Neo4jClient) -> str:
        """Find functions with high cyclomatic complexity (many calls)"""
        return """
        MATCH (f:Function)-[r:CALLS]->()
        WITH f, count(r) as call_count
        WHERE call_count > 10
        RETURN f.name as function, f.file as file, call_count, f.lines as lines
        ORDER BY call_count DESC
        LIMIT 20
        """
    
    @staticmethod
    def find_circular_dependencies(db: Neo4jClient) -> str:
        """Find circular call dependencies"""
        return """
        MATCH path = (f:Function)-[:CALLS*2..4]->(f)
        RETURN path
        LIMIT 10
        """
