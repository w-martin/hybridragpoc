"""
C Parser implemented as an Ollama-backed extractor (local-only, no regex fallback).

This parser sends the file's text to a local Ollama model and expects a single
JSON object with `nodes` and `edges`. If the model doesn't return valid JSON,
this parser raises an exception so callers can handle it (no fallback).
"""
from typing import Dict, Optional
import os
import json
import re

import ollama

from .base import BaseParser, ParseResult, Node, Edge


DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
MAX_SOURCE_CHARS = int(os.getenv("PARSER_MAX_CHARS", "16000"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "2048"))


class CParser(BaseParser):
    """Parser that delegates extraction to a local Ollama model (no fallback).

    The model must return a JSON object with shape:
      { "nodes": [...], "edges": [...] }

    If the model doesn't return valid JSON, parse_file will raise an exception.
    """

    def __init__(self, model: Optional[str] = None):
        self.model = model or DEFAULT_OLLAMA_MODEL

    def parse_file(self, filepath: str, content: str) -> ParseResult:
        snippet = content[:MAX_SOURCE_CHARS]

        prompt = (
            "You are a code parser. Given a C source file, return exactly one JSON object"
            " with two keys: 'nodes' and 'edges'. 'nodes' is a list of objects with keys:"
            " 'id' (string), 'type' (string), 'properties' (object). 'edges' is a list of"
            " objects with keys: 'source' (string id), 'target' (string id), 'type'"
            " (string), 'properties' (object). Include functions, macros and types as"
            " nodes; include CALLS and IMPORTS edges when you can confidently infer them."
        )
        prompt += f"\n\nFilePath: {filepath}\n---BEGIN FILE---\n{snippet}\n---END FILE---\n\n"
        prompt += "Return ONLY the JSON object, with no extra text."

        resp = ollama.generate(model=self.model, prompt=prompt, options={"num_predict": OLLAMA_NUM_PREDICT, "temperature": 0.0})
        text = resp.response if hasattr(resp, 'response') else str(resp)

        json_text = self._extract_json(text)
        if not json_text:
            raise RuntimeError(f"Ollama did not return valid JSON for file {filepath}. Response:\n{text[:2000]}")

        parsed = json.loads(json_text)
        return self._from_parsed_json(parsed, filepath)

    def _extract_json(self, text: str) -> Optional[str]:
        """Extract a top-level JSON object from model output, or None.

        Handles truncated JSON by attempting to repair incomplete trailing structures.
        """
        if not text:
            return None
        text = text.strip()

        # Prefer direct JSON
        if text.startswith("{"):
            depth = 0
            start = None
            end = None
            for i, ch in enumerate(text):
                if ch == '{':
                    if start is None:
                        start = i
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0 and start is not None:
                        end = i + 1
                        return text[start:end]

            # If we got here with unclosed braces, try to repair truncated JSON
            if start is not None and depth > 0:
                # Find last complete structure before truncation
                bracket_depth = 0
                last_complete = start
                in_string = False
                escape = False

                for i in range(start, len(text)):
                    ch = text[i]

                    if escape:
                        escape = False
                        continue

                    if ch == '\\':
                        escape = True
                        continue

                    if ch == '"' and not escape:
                        in_string = not in_string
                        continue

                    if not in_string:
                        if ch in '{[':
                            bracket_depth += 1
                        elif ch in '}]':
                            bracket_depth -= 1
                            if bracket_depth == 0:
                                last_complete = i + 1

                # Try to close remaining structures
                if last_complete > start:
                    partial = text[start:last_complete]
                    # Count how many close braces we need
                    open_braces = partial.count('{') - partial.count('}')
                    repaired = partial + '}' * max(0, open_braces)
                    try:
                        json.loads(repaired)
                        return repaired
                    except:
                        pass

            return None

        # Search for first JSON-like substring
        m = re.search(r"\{[\s\S]*}", text)
        if m:
            return m.group(0)
        return None

    def _from_parsed_json(self, parsed: Dict, filepath: str) -> ParseResult:
        pr = ParseResult()
        nodes = parsed.get("nodes") or []
        edges = parsed.get("edges") or []

        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise RuntimeError("Parsed JSON does not contain 'nodes' and 'edges' lists")

        for n in nodes:
            if not isinstance(n, dict):
                continue
            nid = str(n.get("id", ""))
            ntype = str(n.get("type", ""))
            props = n.get("properties") or {}
            pr.nodes.append(Node(id=nid, type=ntype, properties=props))

        for e in edges:
            if not isinstance(e, dict):
                continue
            src = str(e.get("source", ""))
            tgt = str(e.get("target", ""))
            etype = str(e.get("type", ""))
            props = e.get("properties") or {}
            # In your parser (wherever edges are being created)
            edge_type = etype or "RELATED"  # Default if empty
            edge = Edge(
                source=src,
                target=tgt,
                type=edge_type,  # Now guaranteed to have a value
                properties=props
            )
            pr.edges.append(edge)

        # Ensure File node present
        if not any(n.type == 'File' for n in pr.nodes):
            pr.nodes.insert(0, Node(id=filepath, type='File', properties={'path': filepath}))

        return pr
