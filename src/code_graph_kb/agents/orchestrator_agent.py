"""
Orchestrator Agent - Routes and combines queries across graph and vector stores
"""
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import ollama
import json

from ..graph.neo4j_client import Neo4jClient
from .query_agent import QueryAgent
from .vector_search_agent import VectorSearchAgent, SearchResult


class QueryType(Enum):
    """Types of queries the system can handle"""
    STRUCTURAL = "structural"      # Graph traversal (calls, imports, etc.)
    SEMANTIC = "semantic"           # Meaning-based (similar code, concepts)
    HYBRID = "hybrid"               # Requires both graph and vector
    ANALYTICAL = "analytical"       # Complex multi-step reasoning


@dataclass
class HybridResult:
    """Combined result from graph and vector search"""
    query: str
    query_type: QueryType
    graph_results: List[Dict[str, Any]]
    vector_results: List[SearchResult]
    answer: str
    reasoning: str
    confidence: float
    execution_time: float
    graph_nodes: List[str]  # Node IDs to highlight in UI


class OrchestratorAgent:
    """
    Orchestrator that intelligently routes queries to appropriate agents
    and combines results for optimal answers.
    
    Decision Logic:
    1. Analyze query to determine type
    2. Route to graph, vector, or both
    3. Combine and rank results
    4. Generate comprehensive answer
    5. Return node IDs for UI highlighting
    """
    
    def __init__(
        self,
        neo4j_client: Neo4jClient,
        vector_agent: VectorSearchAgent,
        model: str = "qwen2.5-coder:32b"
    ):
        """
        Args:
            neo4j_client: Neo4j database client
            vector_agent: Vector search agent
            model: LLM model for reasoning
        """
        self.neo4j = neo4j_client
        self.vector_agent = vector_agent
        self.graph_agent = QueryAgent(neo4j_client, model)
        self.model = model
    
    async def process_query(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None
    ) -> HybridResult:
        """
        Main entry point for query processing.
        
        Args:
            query: Natural language query
            context: Optional context (previous queries, current view, etc.)
            
        Returns:
            HybridResult with answer and supporting data
        """
        import time
        start_time = time.time()
        
        # Step 1: Classify query type
        query_type = await self._classify_query(query)
        
        # Step 2: Execute appropriate search strategy
        if query_type == QueryType.STRUCTURAL:
            result = await self._execute_structural_query(query)
        elif query_type == QueryType.SEMANTIC:
            result = await self._execute_semantic_query(query)
        elif query_type == QueryType.HYBRID:
            result = await self._execute_hybrid_query(query)
        else:  # ANALYTICAL
            result = await self._execute_analytical_query(query)
        
        result.execution_time = time.time() - start_time
        return result
    
    async def _classify_query(self, query: str) -> QueryType:
        """
        Classify query into structural, semantic, or hybrid.
        Uses LLM to analyze query intent.
        """
        prompt = f"""Classify this code query into ONE category:

Query: "{query}"

Categories:
- STRUCTURAL: Questions about code structure, relationships, calls, imports
  Examples: "What does X call?", "Show imports", "Find dependencies"
  
- SEMANTIC: Questions about meaning, similar code, concepts, patterns
  Examples: "Find error handling", "Similar to this code", "Authentication logic"
  
- HYBRID: Requires both structure and semantics
  Examples: "How does auth reach database?", "Show validation in API layer"
  
- ANALYTICAL: Complex multi-step reasoning
  Examples: "Explain the flow", "Why is this slow?", "Security analysis"

Respond with ONLY the category name: STRUCTURAL, SEMANTIC, HYBRID, or ANALYTICAL"""

        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={'temperature': 0.1, 'num_predict': 20}
        )
        
        classification = response['response'].strip().upper()
        
        try:
            return QueryType[classification]
        except KeyError:
            # Default to hybrid if unclear
            return QueryType.HYBRID
    
    async def _execute_structural_query(self, query: str) -> HybridResult:
        """Execute query using graph database only"""
        # Use existing graph query agent
        graph_result = await self.graph_agent.answer_query(query)
        
        # Extract node IDs for UI highlighting
        node_ids = self._extract_node_ids(graph_result.graph_data)
        
        return HybridResult(
            query=query,
            query_type=QueryType.STRUCTURAL,
            graph_results=graph_result.graph_data,
            vector_results=[],
            answer=graph_result.answer,
            reasoning=graph_result.reasoning,
            confidence=0.9,
            execution_time=0.0,
            graph_nodes=node_ids
        )
    
    async def _execute_semantic_query(self, query: str) -> HybridResult:
        """Execute query using vector search only"""
        # Search vector database
        vector_results = await self.vector_agent.search(query, limit=20)
        
        # Generate answer from vector results
        answer, reasoning = await self._synthesize_from_vectors(query, vector_results)
        
        # Get node IDs
        node_ids = [r.node_id for r in vector_results[:10]]
        
        return HybridResult(
            query=query,
            query_type=QueryType.SEMANTIC,
            graph_results=[],
            vector_results=vector_results,
            answer=answer,
            reasoning=reasoning,
            confidence=0.85,
            execution_time=0.0,
            graph_nodes=node_ids
        )
    
    async def _execute_hybrid_query(self, query: str) -> HybridResult:
        """
        Execute query using both graph and vector search.
        This is the most powerful mode.
        """
        # Execute both searches in parallel
        graph_task = self.graph_agent.answer_query(query)
        vector_task = self.vector_agent.search(query, limit=15)
        
        graph_result, vector_results = await asyncio.gather(graph_task, vector_task)
        
        # Cross-reference results
        # Get nodes from graph that are also in vector results
        vector_node_ids = {r.node_id for r in vector_results}
        graph_node_ids = self._extract_node_ids(graph_result.graph_data)
        
        # Nodes appearing in both searches are highly relevant
        common_nodes = set(graph_node_ids) & vector_node_ids
        
        # Enrich graph data with vector similarity scores
        enriched_graph_data = await self._enrich_with_semantics(
            graph_result.graph_data,
            vector_results
        )
        
        # Generate comprehensive answer combining both sources
        answer, reasoning = await self._synthesize_hybrid(
            query,
            graph_result,
            vector_results,
            common_nodes
        )
        
        # Prioritize common nodes for highlighting
        highlight_nodes = list(common_nodes) + [
            nid for nid in graph_node_ids if nid not in common_nodes
        ][:20]
        
        return HybridResult(
            query=query,
            query_type=QueryType.HYBRID,
            graph_results=enriched_graph_data,
            vector_results=vector_results,
            answer=answer,
            reasoning=reasoning,
            confidence=0.95,
            execution_time=0.0,
            graph_nodes=highlight_nodes
        )
    
    async def _execute_analytical_query(self, query: str) -> HybridResult:
        """
        Execute complex analytical query requiring multi-step reasoning.
        Uses chain-of-thought and multiple database queries.
        """
        # Step 1: Break down query into sub-questions
        sub_questions = await self._decompose_query(query)
        
        # Step 2: Execute each sub-question
        sub_results = []
        for sub_q in sub_questions:
            # Recursively process each sub-question
            sub_result = await self.process_query(sub_q)
            sub_results.append(sub_result)
        
        # Step 3: Synthesize final answer
        all_graph_data = []
        all_vector_results = []
        all_node_ids = []
        
        for sr in sub_results:
            all_graph_data.extend(sr.graph_results)
            all_vector_results.extend(sr.vector_results)
            all_node_ids.extend(sr.graph_nodes)
        
        # Generate comprehensive analytical answer
        answer, reasoning = await self._synthesize_analytical(
            query,
            sub_questions,
            sub_results
        )
        
        return HybridResult(
            query=query,
            query_type=QueryType.ANALYTICAL,
            graph_results=all_graph_data[:50],  # Limit size
            vector_results=all_vector_results[:20],
            answer=answer,
            reasoning=reasoning,
            confidence=0.80,
            execution_time=0.0,
            graph_nodes=list(set(all_node_ids))[:30]
        )
    
    async def _decompose_query(self, query: str) -> List[str]:
        """Break complex query into simpler sub-questions"""
        prompt = f"""Break this complex query into 2-4 simpler sub-questions:

Query: "{query}"

Respond with ONLY a JSON array of strings, no explanation:
["sub-question 1", "sub-question 2", ...]"""

        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={'temperature': 0.2}
        )
        
        try:
            text = response['response'].strip()
            # Remove markdown code blocks if present
            text = text.replace('```json', '').replace('```', '').strip()
            sub_questions = json.loads(text)
            return sub_questions if isinstance(sub_questions, list) else [query]
        except:
            # Fallback: just use original query
            return [query]
    
    async def _enrich_with_semantics(
        self,
        graph_data: List[Dict[str, Any]],
        vector_results: List[SearchResult]
    ) -> List[Dict[str, Any]]:
        """
        Enrich graph results with semantic similarity scores.
        Adds 'similarity' field to graph nodes found in vector results.
        """
        # Build lookup map
        similarity_map = {r.node_id: r.similarity for r in vector_results}
        
        enriched = []
        for item in graph_data:
            # Try to find node ID in the graph data
            node_id = None
            if isinstance(item, dict):
                node_id = item.get('id') or item.get('node_id')
            
            if node_id and node_id in similarity_map:
                item_copy = dict(item)
                item_copy['semantic_similarity'] = similarity_map[node_id]
                enriched.append(item_copy)
            else:
                enriched.append(item)
        
        return enriched
    
    async def _synthesize_hybrid(
        self,
        query: str,
        graph_result: Any,
        vector_results: List[SearchResult],
        common_nodes: set
    ) -> Tuple[str, str]:
        """Synthesize answer from both graph and vector results"""
        # Prepare context
        context = {
            'graph_answer': graph_result.answer,
            'graph_data_count': len(graph_result.graph_data),
            'vector_results_count': len(vector_results),
            'common_nodes_count': len(common_nodes),
            'top_similar_code': [
                {'node_id': r.node_id, 'similarity': r.similarity, 'file': r.file}
                for r in vector_results[:5]
            ]
        }
        
        prompt = f"""Synthesize a comprehensive answer combining graph and vector search results.

Query: "{query}"

Graph Analysis: {graph_result.answer}

Vector Search Found: {len(vector_results)} semantically similar code elements
Top matches: {json.dumps(context['top_similar_code'], indent=2)}

Common elements found in both searches: {len(common_nodes)} nodes

Provide a clear, comprehensive answer that:
1. Explains the structural relationships (from graph)
2. Highlights semantically similar code (from vectors)
3. Emphasizes items found in both searches (highest confidence)

Respond as JSON:
{{"answer": "...", "reasoning": "..."}}"""

        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={'temperature': 0.3}
        )
        
        try:
            text = response['response'].strip()
            text = text.replace('```json', '').replace('```', '').strip()
            result = json.loads(text)
            return result.get('answer', text), result.get('reasoning', '')
        except:
            return response['response'], "Hybrid analysis combining structure and semantics"
    
    async def _synthesize_from_vectors(
        self,
        query: str,
        vector_results: List[SearchResult]
    ) -> Tuple[str, str]:
        """Generate answer from vector search results only"""
        if not vector_results:
            return "No matching code found.", "Vector search returned no results"
        
        # Format top results
        top_results = []
        for i, r in enumerate(vector_results[:5], 1):
            top_results.append(f"{i}. {r.node_type} in {r.file} (similarity: {r.similarity:.2f})")
        
        results_text = "\n".join(top_results)
        
        prompt = f"""Answer this query based on semantic code search results.

Query: "{query}"

Top matching code elements:
{results_text}

Provide a clear answer explaining what was found.

Respond as JSON:
{{"answer": "...", "reasoning": "..."}}"""

        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={'temperature': 0.3, 'num_predict': 300}
        )
        
        try:
            text = response['response'].strip()
            text = text.replace('```json', '').replace('```', '').strip()
            result = json.loads(text)
            return result.get('answer', text), result.get('reasoning', '')
        except:
            return response['response'], "Semantic similarity search"
    
    async def _synthesize_analytical(
        self,
        query: str,
        sub_questions: List[str],
        sub_results: List[HybridResult]
    ) -> Tuple[str, str]:
        """Synthesize answer from multiple sub-query results"""
        # Combine sub-answers
        sub_answers = [
            f"Q: {sq}\nA: {sr.answer}"
            for sq, sr in zip(sub_questions, sub_results)
        ]
        
        combined = "\n\n".join(sub_answers)
        
        prompt = f"""Provide a comprehensive analytical answer to this complex query.

Main Query: "{query}"

This was broken down into sub-questions and analyzed:

{combined}

Now synthesize a complete answer that:
1. Directly answers the main query
2. Integrates insights from all sub-analyses
3. Provides clear reasoning

Respond as JSON:
{{"answer": "...", "reasoning": "..."}}"""

        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={'temperature': 0.3, 'num_predict': 500}
        )
        
        try:
            text = response['response'].strip()
            text = text.replace('```json', '').replace('```', '').strip()
            result = json.loads(text)
            return result.get('answer', text), result.get('reasoning', '')
        except:
            return response['response'], "Multi-step analytical reasoning"
    
    def _extract_node_ids(self, graph_data: List[Dict[str, Any]]) -> List[str]:
        """Extract node IDs from graph query results"""
        node_ids = []
        
        for item in graph_data:
            if isinstance(item, dict):
                # Try various possible ID fields
                node_id = item.get('id') or item.get('node_id') or item.get('n.id')
                if node_id:
                    node_ids.append(str(node_id))
                
                # Also check nested objects
                for value in item.values():
                    if isinstance(value, dict) and 'id' in value:
                        node_ids.append(str(value['id']))
        
        return list(set(node_ids))  # Deduplicate
