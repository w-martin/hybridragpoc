```shell
ollama serve
```

```shell
ollama pull qwen2.5-coder:7b
```

```shell
uv run code-graph-kb build --repo ~/Programming/reference/linux/ --max-files 20
```


```shell
podman compose up -d
```


```shell
uv run code-graph-kb build-hybrid \
  --repo ~/Programming/reference/linux/ \
  --max-files 100 \
  --parallel \
  --batch-size 50
```

```shell
uv run code-graph-kb viz --hybrid
```

# Clear everything
```shell
code-graph-kb clear all --confirm
```

# Clear only graph
```shell
code-graph-kb clear graph --confirm
```

# Clear only vectors
```shell
code-graph-kb clear vector --confirm
```

# Show stats (graph only)
```shell
code-graph-kb stats
```

# Show stats (both)
```shell
code-graph-kb stats --hybrid --postgres-host localhost
```