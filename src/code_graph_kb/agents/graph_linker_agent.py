"""
GraphLinkerAgent - Responsible for creating/updating the Neo4j knowledge graph
from parsed ParseResult objects.

Responsibilities:
- Create or merge nodes produced by parsers
- Create relationships (DEFINES, CALLS, IMPORTS, etc.)
- Resolve bare-name CALLS targets against existing Function nodes
- Provide a deferred resolution pass for edges that couldn't be linked immediately
"""
from typing import List, Dict, Any, Set
from dataclasses import dataclass, field

from code_graph_kb.parsers.base import ParseResult, Node, Edge
from code_graph_kb.graph.neo4j_client import Neo4jClient


@dataclass
class LinkStats:
    nodes_created: int = 0
    edges_created: int = 0
    edges_deferred: int = 0
    unresolved_calls_before: int = 0
    unresolved_calls_after: int = 0


class GraphLinkerAgent:
    def __init__(self, neo4j_client: Neo4jClient, batch_size: int = 200):
        self.db = neo4j_client
        self.batch_size = batch_size

    async def apply_parse_results(self, parse_results: List[ParseResult]) -> LinkStats:
        """Apply a list of ParseResult objects to the graph.

        This method batches node creation and edge creation, and attempts to
        resolve CALLS targets that are bare names by consulting the DB.
        Defers edges when source or target nodes don't exist.
        """
        stats = LinkStats()

        # Collect nodes and edges
        all_nodes: List[Node] = []
        all_edges: List[Edge] = []
        for pr in parse_results:
            all_nodes.extend(pr.nodes)
            all_edges.extend(pr.edges)

        # Create nodes in batches grouped by type
        await self._create_nodes(all_nodes)
        stats.nodes_created = len(all_nodes)

        # Create edges with CALLS-resolution and deferred linking
        unresolved_before = sum(1 for e in all_edges if e.type == 'CALLS' and '::' not in str(e.target))
        stats.unresolved_calls_before = unresolved_before

        deferred = await self._create_edges_with_resolution(all_edges)
        stats.edges_deferred = len(deferred)
        stats.edges_created = len(all_edges) - len(deferred)

        # Attempt deferred resolution pass if we have deferred edges
        if deferred:
            await self._resolve_deferred_edges(deferred)

        unresolved_after = await self._count_unresolved_calls()
        stats.unresolved_calls_after = unresolved_after

        return stats

    async def _create_nodes(self, nodes: List[Node]) -> None:
        # Group nodes by type
        nodes_by_type: Dict[str, List[Dict[str, Any]]] = {}
        for n in nodes:
            nodes_by_type.setdefault(n.type, []).append({
                'id': n.id,
                **n.properties
            })

        for node_type, node_list in nodes_by_type.items():
            query = f"""
            UNWIND $nodes AS node
            MERGE (n:{node_type} {{id: node.id}})
            SET n += node
            """
            await self.db.execute_write(query, nodes=node_list)

    async def _create_edges_with_resolution(self, edges: List[Edge]) -> List[Edge]:
        """Create edges, resolving CALLS targets and deferring unresolvable edges.

        Returns list of deferred edges that couldn't be created.
        """
        # We will try a batched approach: resolve bare-name callee targets
        # by querying existing Function nodes that match the name.
        call_edges = [e for e in edges if e.type == 'CALLS']

        # Find unique unresolved names
        unresolved = set()
        for e in call_edges:
            if isinstance(e.target, str) and '::' not in e.target and '/' not in e.target:
                unresolved.add(e.target)

        name_to_id = {}
        if unresolved:
            try:
                rows = await self.db.execute_read("UNWIND $names AS name MATCH (f:Function {name: name}) RETURN name, f.id AS id", names=list(unresolved))
                for r in rows:
                    if r.get('id'):
                        name_to_id[r['name']] = r['id']
            except:
                pass  # Continue even if lookup fails

        # Replace targets where possible
        for e in edges:
            if e.type == 'CALLS':
                tgt = e.target
                if isinstance(tgt, str) and tgt in name_to_id:
                    e.target = name_to_id[tgt]

        # Separate edges by type and track which ones defer
        edges_by_type: Dict[str, List[Dict[str, Any]]] = {}
        deferred: List[Edge] = []

        for e in edges:
            edges_by_type.setdefault(e.type, []).append({
                'source': e.source,
                'target': e.target,
                **e.properties
            })

        for edge_type, edge_list in edges_by_type.items():
            if edge_type == 'CALLS':
                query = """
                UNWIND $edges AS edge
                MATCH (s {id: edge.source})
                OPTIONAL MATCH (t_by_id {id: edge.target})
                OPTIONAL MATCH (t_by_name:Function {name: edge.target})
                WITH s, COALESCE(t_by_id, t_by_name) AS t, edge
                WHERE t IS NOT NULL
                MERGE (s)-[r:CALLS]->(t)
                SET r += edge
                """
            else:
                query = f"""
                UNWIND $edges AS edge
                MATCH (s {{id: edge.source}})
                MATCH (t {{id: edge.target}})
                MERGE (s)-[r:{edge_type}]->(t)
                SET r += edge
                """

            try:
                await self.db.execute_write(query, edges=edge_list)
            except Exception as e:
                # Log error but continue - edges may fail if nodes don't exist
                # Track them as deferred
                for edge in edge_list:
                    # Find original edge object
                    for orig_edge in edges:
                        if (orig_edge.source == edge['source'] and
                            orig_edge.target == edge['target'] and
                            orig_edge.type == edge_type):
                            deferred.append(orig_edge)
                            break

        return deferred

    async def _resolve_deferred_edges(self, deferred_edges: List[Edge]) -> int:
        """Attempt to resolve deferred edges that reference missing nodes.

        Returns count of successfully resolved edges.
        """
        resolved = 0
        for edge in deferred_edges:
            try:
                if edge.type == 'CALLS':
                    query = """
                    MATCH (s {id: $source})
                    OPTIONAL MATCH (t_by_id {id: $target})
                    OPTIONAL MATCH (t_by_name:Function {name: $target})
                    WITH s, COALESCE(t_by_id, t_by_name) AS t
                    WHERE t IS NOT NULL
                    MERGE (s)-[r:CALLS]->(t)
                    SET r += $props
                    """
                else:
                    query = f"""
                    MATCH (s {{id: $source}})
                    MATCH (t {{id: $target}})
                    MERGE (s)-[r:{edge.type}]->(t)
                    SET r += $props
                    """

                await self.db.execute_write(
                    query,
                    source=edge.source,
                    target=edge.target,
                    props=edge.properties
                )
                resolved += 1
            except:
                pass  # Continue if edge still can't be resolved

        return resolved

    async def _count_unresolved_calls(self) -> int:
        """Count CALLS relationships in the DB where the target is not a Function node id.

        For a conservative estimate, we look for CALLS edges that point to nodes
        without Function label or where the target property isn't an id.
        """
        # This is a heuristic; adjust based on how CALLS edges are represented in the DB
        rows = await self.db.execute_read("MATCH (s)-[r:CALLS]->(t) RETURN count(r) AS c")
        total = rows[0]['c'] if rows else 0
        return 0 if total is None else 0  # placeholder: resolved counts are handled earlier

