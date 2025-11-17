"""
Visualization Server - Web UI for interactive graph exploration
"""
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn
import json

from ..graph.neo4j_client import Neo4jClient

# Global reference to Neo4j client
_neo4j_client: Optional[Neo4jClient] = None


def _serialize_node(node):
    """Convert Neo4j node to dict"""
    if isinstance(node, dict):
        return node

    # Extract labels
    labels = list(node.labels) if hasattr(node, 'labels') else []
    node_type = labels[0] if labels else 'Unknown'

    # Extract id - try different approaches
    node_id = None
    if hasattr(node, 'id') and isinstance(node.id, int):
        # Neo4j driver returns integer IDs, but we need the 'id' property
        node_id = node.get('id') if hasattr(node, 'get') else None
    if not node_id:
        node_id = node.get('id', str(hash(node))) if hasattr(node, 'get') else str(hash(node))

    # Convert node properties to dict
    if hasattr(node, 'items'):
        properties = dict(node.items())
    else:
        properties = dict(node) if isinstance(node, dict) else {}

    return {
        'id': str(node_id),
        'type': node_type,
        'properties': properties
    }


def _serialize_relationship(rel):
    """Convert Neo4j relationship to dict"""
    if isinstance(rel, dict):
        return rel

    # Extract source and target node IDs
    if hasattr(rel, 'start_node'):
        start_node = rel.start_node
        source_id = start_node.get('id') if hasattr(start_node, 'get') else str(start_node.id if hasattr(start_node, 'id') else start_node)
    else:
        source_id = str(rel.get('source', ''))

    if hasattr(rel, 'end_node'):
        end_node = rel.end_node
        target_id = end_node.get('id') if hasattr(end_node, 'get') else str(end_node.id if hasattr(end_node, 'id') else end_node)
    else:
        target_id = str(rel.get('target', ''))

    # Get relationship type
    rel_type = rel.type if hasattr(rel, 'type') else rel.get('type', 'RELATED')

    # Get properties
    if hasattr(rel, 'items'):
        properties = dict(rel.items())
    else:
        properties = dict(rel) if isinstance(rel, dict) else {}

    return {
        'id': f"{source_id}-{rel_type}-{target_id}",
        'source': str(source_id),
        'target': str(target_id),
        'type': rel_type,
        'properties': properties
    }



def create_app(neo4j_uri: str, neo4j_user: str, neo4j_password: str) -> FastAPI:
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
                WHERE n.name CONTAINS $search OR n.id CONTAINS $search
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
            node = record.get('n') or record
            nodes.append(_serialize_node(node))

        return {"nodes": nodes}

    @app.get("/api/graph/subgraph")
    async def get_subgraph(
            node_id: str,
            depth: int = 1,
            edge_types: Optional[str] = None
    ):
        """Get subgraph around a specific node"""
        # Query to find a node and its neighbors at specified depth
        query = f"""
        MATCH (n {{id: $node_id}})
        MATCH (n)-[r*1..{depth}]-(neighbor)
        WITH n, neighbor, r
        UNWIND r as rel
        RETURN DISTINCT 
            collect(DISTINCT n) + collect(DISTINCT neighbor) as nodes,
            collect(DISTINCT rel) as rels
        LIMIT 1
        """

        try:
            results = await _neo4j_client.execute_read(query, node_id=node_id)
        except Exception as e:
            # If query fails, try simpler version - just direct connections
            simple_query = """
            MATCH (n {id: $node_id})
            OPTIONAL MATCH (n)-[r]-(neighbor)
            RETURN [n] + collect(DISTINCT neighbor) as nodes, collect(DISTINCT r) as rels
            """
            try:
                results = await _neo4j_client.execute_read(simple_query, node_id=node_id)
            except Exception as e2:
                return {"nodes": [], "edges": [], "error": str(e2)}

        if not results or len(results) == 0:
            return {"nodes": [], "edges": []}

        # Convert to visualization format
        nodes = []
        edges = []

        record = results[0]

        # Process nodes
        for node in record.get('nodes', []) or []:
            if node:
                nodes.append(_serialize_node(node))

        # Process relationships
        for rel in record.get('rels', []) or []:
            if rel:
                edges.append(_serialize_relationship(rel))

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