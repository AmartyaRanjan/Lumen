# LangChain RAG agent (from scratch)

A research agent that answers from an internal knowledge base (`../docs`) and the web, built **only with LangChain /
LangGraph features**, with no BOND and no Draco. The point is to learn what LangChain gives you, and to see what you still
have to write yourself.

## Roadmap: each requirement mapped to the LangChain feature that does it

| Step | Requirement | LangChain feature | File |
|---|---|---|---|
| 1 | Ingestion, chunking, embeddings, vector store | `PyPDFLoader` / `Docx2txtLoader`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `Chroma` | `ingest.py` |
| 2 | Retrieval (vector, lexical, hybrid) | `vectorstore.as_retriever()`, `BM25Retriever`, `EnsembleRetriever` | `retrieval.py` |
| 3 | Evidence evaluation | `ChatOllama.with_structured_output(Pydantic model)` | `grading.py` |
| 4 | Query reformulation | a prompt `\|` chat model `\|` `StrOutputParser` chain | `rewrite.py` |
| 5 | Web research agent | `SearxSearchWrapper` as a `@tool`, `create_agent` | `web.py` |
| 6 | Synthesis with source citations | structured output with citation ids checked against the retrieved docs | `answer.py` |
| 7 | Orchestrator: routing, loops, fallback | LangGraph `StateGraph` + conditional edges | `graph.py` |
| 8 | Execution limits, failure handling | graph `recursion_limit`, agent call-limit middleware, `with_retry` / `with_fallbacks` | `graph.py` |

Setup (once): `python -m venv .venv && .venv/bin/pip install -r requirements.txt`, then Ollama running with `llama3.1`
and SearXNG up (`../infra`).

Status: step 1 in progress.
