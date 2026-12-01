# Lumen

Agentic research system (knowledge-base RAG + web research) built twice, to compare agent frameworks.

- `draco_project/`: agents registered and routed with [Draco](https://github.com/AmartyaRanjan/Draco); RAG capability from
  [BOND](https://github.com/AmartyaRanjan/Bond) (installed from GitHub, see `requirements.txt`).
- `langchain_project/`: the same system built from scratch with LangChain / LangGraph features only.
- `infra/`: SearXNG (web search) shared by both.

Not in this repo: the source documents (`docs/`) and the built index (`app/data/`). Put your own files in `docs/` and run
`python -m app.common.build_index` from `draco_project/`.

Requires Ollama (`llama3.1`) and the SearXNG container (`infra/docker-compose.yml`, port 8888).
