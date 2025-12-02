"""
Visualization Server - Web UI for interactive graph exploration
"""
import json
from pathlib import Path
from typing import Dict, Any, Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from ..agents.orchestrator_agent import OrchestratorAgent
from ..agents.vector_search_agent import VectorSearchAgent
from ..graph.neo4j_client import Neo4jClient

# Global references
_neo4j_client: Optional[Neo4jClient] = None
_vector_agent: Optional[VectorSearchAgent] = None
_orchestrator: Optional[OrchestratorAgent] = None


def create_app(
    neo4j_uri: str, 
    neo4j_user: str, 
    neo4j_password: str,
    postgres_config: Optional[Dict[str, str]] = None
) -> FastAPI:
    """Create FastAPI application with Neo4j connection"""
    app = FastAPI(title="Code Graph KB Visualizer")
    
    # Setup templates directory
    templates_dir = Path(__file__).parent.parent.parent / "web"
    templates_dir.mkdir(exist_ok=True)
    templates = Jinja2Templates(directory=str(templates_dir))
    
    # Initialize Neo4j client
    global _neo4j_client
    _neo4j_client = Neo4jClient(neo4j_uri, neo4j_user, neo4j_password)
    
    @app.on_event("startup")
    async def startup():
        await _neo4j_client.connect()
    
    @app.on_event("shutdown")
    async def shutdown():
        await _neo4j_client.close()
    
    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        """Serve main visualization page"""
        return templates.TemplateResponse("index.html", {"request": request})
    
    @app.get("/api/graph/overview")
    async def graph_overview():
        """Get overview statistics of the graph"""
        stats_query = """
        MATCH (n)
        WITH labels(n)[0] as label, count(n) as count
        RETURN label, count
        ORDER BY count DESC
        """
        node_stats = await _neo4j_client.execute_read(stats_query)
        
        edge_query = """
        MATCH ()-[r]->()
        WITH type(r) as type, count(r) as count
        RETURN type, count
        ORDER BY count DESC
        """
        edge_stats = await _neo4j_client.execute_read(edge_query)
        
        return {
            "nodes": node_stats,
            "edges": edge_stats
        }
    
    @app.get("/api/graph/nodes")
    async def get_nodes(
        node_type: Optional[str] = None,
        limit: int = 100,
        search: Optional[str] = None
    ):
        """Get nodes with optional filtering"""
        if node_type:
            if search:
                query = f"""
                MATCH (n:{node_type})
                WHERE n.name CONTAINS $search
                RETURN n
                LIMIT $limit
                """
                results = await _neo4j_client.execute_read(query, search=search, limit=limit)
            else:
                query = f"""
                MATCH (n:{node_type})
                RETURN n
                LIMIT $limit
                """
                results = await _neo4j_client.execute_read(query, limit=limit)
        else:
            query = """
            MATCH (n)
            RETURN n
            LIMIT $limit
            """
            results = await _neo4j_client.execute_read(query, limit=limit)
        
        # Convert Neo4j nodes to JSON-serializable format
        nodes = []
        for record in results:
            node = record['n']
            nodes.append({
                'id': node.get('id', ''),
                'type': list(node.labels)[0] if hasattr(node, 'labels') else 'Unknown',
                'properties': dict(node)
            })
        
        return {"nodes": nodes}
    
    @app.get("/api/graph/subgraph")
    async def get_subgraph(
        node_id: str,
        depth: int = 1,
        edge_types: Optional[str] = None
    ):
        """Get subgraph around a specific node"""
        edge_filter = ""
        if edge_types:
            types = edge_types.split(',')
            type_conditions = ' OR '.join([f'type(r) = "{t}"' for t in types])
            edge_filter = f"WHERE {type_conditions}"
        
        query = f"""
        MATCH (start {{id: $node_id}})
        CALL apoc.path.subgraphAll(start, {{
            relationshipFilter: '{edge_types if edge_types else ""}',
            minLevel: 0,
            maxLevel: $depth
        }})
        YIELD nodes, relationships
        RETURN nodes, relationships
        """
        
        # Fallback for when APOC is not available
        simple_query = f"""
        MATCH path = (n {{id: $node_id}})-[r*0..{depth}]-(m)
        {edge_filter}
        WITH nodes(path) as nodes, relationships(path) as rels
        UNWIND nodes as node
        WITH collect(DISTINCT node) as all_nodes, rels
        UNWIND rels as rel_list
        UNWIND rel_list as rel
        WITH all_nodes, collect(DISTINCT rel) as all_rels
        RETURN all_nodes as nodes, all_rels as relationships
        """
        
        try:
            results = await _neo4j_client.execute_read(query, node_id=node_id, depth=depth)
        except:
            # Fallback to simple query
            results = await _neo4j_client.execute_read(simple_query, node_id=node_id)
        
        if not results:
            return {"nodes": [], "edges": []}
        
        # Convert to visualization format
        nodes = []
        edges = []
        
        if results and len(results) > 0:
            record = results[0]
            
            # Process nodes
            for node in record.get('nodes', []):
                nodes.append({
                    'id': node.get('id', ''),
                    'label': node.get('name', node.get('id', '')),
                    'type': list(node.labels)[0] if hasattr(node, 'labels') else 'Unknown',
                    'properties': dict(node)
                })
            
            # Process relationships
            for rel in record.get('relationships', []):
                edges.append({
                    'id': rel.id if hasattr(rel, 'id') else f"{rel.start_node}-{rel.end_node}",
                    'source': rel.start_node.get('id') if hasattr(rel.start_node, 'get') else str(rel.start_node),
                    'target': rel.end_node.get('id') if hasattr(rel.end_node, 'get') else str(rel.end_node),
                    'type': rel.type if hasattr(rel, 'type') else 'RELATED',
                    'properties': dict(rel) if hasattr(rel, 'items') else {}
                })
        
        return {"nodes": nodes, "edges": edges}
    
    @app.get("/api/graph/function/{function_name}")
    async def get_function_details(function_name: str):
        """Get detailed information about a function"""
        query = """
        MATCH (f:Function {name: $name})
        OPTIONAL MATCH (f)-[:CALLS]->(called:Function)
        OPTIONAL MATCH (caller:Function)-[:CALLS]->(f)
        RETURN f as function,
               collect(DISTINCT called.name) as calls,
               collect(DISTINCT caller.name) as called_by
        """
        results = await _neo4j_client.execute_read(query, name=function_name)
        
        if not results:
            return {"error": "Function not found"}
        
        record = results[0]
        func = record['function']
        
        return {
            'id': func.get('id', ''),
            'name': func.get('name', ''),
            'file': func.get('file', ''),
            'return_type': func.get('return_type', ''),
            'parameters': func.get('parameters', ''),
            'start_line': func.get('start_line', 0),
            'end_line': func.get('end_line', 0),
            'calls': record.get('calls', []),
            'called_by': record.get('called_by', [])
        }
    
    @app.get("/api/graph/search")
    async def search_graph(q: str, limit: int = 50):
        """Search across all node types"""
        query = """
        MATCH (n)
        WHERE n.name CONTAINS $query
        RETURN n, labels(n)[0] as type
        LIMIT $limit
        """
        results = await _neo4j_client.execute_read(query, query=q, limit=limit)
        
        nodes = []
        for record in results:
            node = record['n']
            nodes.append({
                'id': node.get('id', ''),
                'name': node.get('name', ''),
                'type': record['type'],
                'file': node.get('file', ''),
                'line': node.get('start_line', node.get('line', 0))
            })
        
        return {"results": nodes}
    
    @app.get("/api/graph/hotspots")
    async def get_hotspots(limit: int = 20):
        """Get most-called functions (hotspots)"""
        query = """
        MATCH (f:Function)<-[r:CALLS]-()
        RETURN f.name as name, f.file as file, count(r) as call_count
        ORDER BY call_count DESC
        LIMIT $limit
        """
        results = await _neo4j_client.execute_read(query, limit=limit)
        return {"hotspots": results}
    
    @app.get("/api/graph/call-chain")
    async def get_call_chain(from_func: str, to_func: str, max_depth: int = 5):
        """Find call chain between two functions"""
        query = """
        MATCH (start:Function {name: $from_func})
        MATCH (end:Function {name: $to_func})
        MATCH path = shortestPath((start)-[:CALLS*1..{max_depth}]->(end))
        RETURN path
        LIMIT 5
        """.format(max_depth=max_depth)
        
        results = await _neo4j_client.execute_read(query, from_func=from_func, to_func=to_func)
        
        paths = []
        for record in results:
            path = record['path']
            nodes = []
            for node in path.nodes:
                nodes.append({
                    'name': node.get('name', ''),
                    'file': node.get('file', '')
                })
            paths.append({'nodes': nodes, 'length': len(nodes) - 1})
        
        return {"paths": paths}
    
    @app.post("/api/query/hybrid")
    async def hybrid_query(request: Dict[str, Any]):
        """
        Execute hybrid query using orchestrator.
        Combines graph and vector search intelligently.
        """
        if not _orchestrator:
            return {"error": "Vector search not configured"}
        
        query = request.get('query', '')
        if not query:
            return {"error": "Query is required"}
        
        try:
            result = await _orchestrator.process_query(query)
            
            return {
                'query': result.query,
                'query_type': result.query_type.value,
                'answer': result.answer,
                'reasoning': result.reasoning,
                'confidence': result.confidence,
                'execution_time': result.execution_time,
                'graph_nodes': result.graph_nodes,
                'graph_results_count': len(result.graph_results),
                'vector_results_count': len(result.vector_results)
            }
        except Exception as e:
            return {"error": str(e)}

    @app.get("/api/search/vector")
    async def vector_search(q: str, limit: int = 20):
        """Vector similarity search"""
        if not _vector_agent:
            return {"error": "Vector search not configured"}
        
        results = await _vector_agent.search(q, limit=limit)
        
        return {
            'results': [
                {
                    'node_id': r.node_id,
                    'node_type': r.node_type,
                    'code_text': r.code_text[:200],  # Truncate for response
                    'similarity': r.similarity,
                    'file': r.file,
                    'line': r.start_line
                }
                for r in results
            ]
        }

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket for real-time updates"""
        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_text()
                message = json.loads(data)
                
                if message['type'] == 'query':
                    # Execute custom Cypher query
                    query = message['query']
                    try:
                        results = await _neo4j_client.execute_read(query)
                        await websocket.send_json({
                            'type': 'result',
                            'data': results
                        })
                    except Exception as e:
                        await websocket.send_json({
                            'type': 'error',
                            'message': str(e)
                        })
                        
        except WebSocketDisconnect:
            pass
    
    return app


def start_viz_server(
    port: int = 8080,
    neo4j_uri: str = "bolt://localhost:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "password123"
):
    """Start the visualization server"""
    app = create_app(neo4j_uri, neo4j_user, neo4j_password)
    uvicorn.run(app, host="0.0.0.0", port=port)
