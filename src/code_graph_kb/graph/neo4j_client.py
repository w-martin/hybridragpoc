from neo4j import AsyncGraphDatabase
from typing import List, Dict, Any, Optional


class Neo4jClient:
    def __init__(self, uri: str, user: str, password: str):
        self.uri = uri
        self.auth = (user, password)
        self.driver = None

    async def connect(self):
        self.driver = AsyncGraphDatabase.driver(self.uri, auth=self.auth)

    async def close(self):
        if self.driver:
            await self.driver.close()

    async def execute_read(self, query: str, **params) -> List[Dict[str, Any]]:
        async with self.driver.session() as session:
            result = await session.run(query, params)
            return [dict(record) async for record in result]

    async def execute_write(self, query: str, **params) -> List[Dict[str, Any]]:
        async with self.driver.session() as session:
            result = await session.run(query, params)
            await result.consume()
            return []