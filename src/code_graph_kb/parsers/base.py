from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class Node:
    id: str
    type: str
    properties: Dict[str, Any]

@dataclass
class Edge:
    source: str
    target: str
    type: str
    properties: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ParseResult:
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)

class BaseParser(ABC):
    @abstractmethod
    def parse_file(self, filepath: str, content: str) -> ParseResult:
        pass