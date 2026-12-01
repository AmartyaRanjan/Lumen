from draco import Harness, ExecutionContext, Handoff

from bond import Retriever, EvidenceEvaluator, QueryRewriter, Synthesizer, SQLiteStore, create_embedder
from bond.adapters.draco import DracoLLM
from draco.adapters.providers.openai_compat import OpenAICompatProvider

from dataclasses import asdict

#step 1: create a retriever that uses the SQLiteStore and the OpenAICompatProvider to retrieve relevant documents from the knowledge base
from functools import lru_cache
from app.common.config import Config

@lru_cache
def _shared():
    cfg = Config()
    #choose an embedding model that was in the config files.
    emb = create_embedder(cfg.embedder)
    #connect to the SQLiteStore that contains the knowledge base, and create a retriever that uses the store and the embedding model to retrieve relevant documents.
    store = SQLiteStore(str(cfg.kb_path),emb.dim)
    #k is the number of chunks to retrieve from the knowledge base, and mode is the retrieval modes are vector, lexical and hybrid
    retriever = Retriever(store, emb, k = cfg.k, mode = cfg.retrieval_mode)

    provider = OpenAICompatProvider("http://localhost:11434/v1", model=cfg.llm.split(":", 1)[1], timeout_s=300)
    return cfg, retriever, provider

#step 2: it is the loop, It retrieves, evaluates, and if the evidence is insufficient it rewrites the query and tries again, up tp max_iterations times.
async def rag_agent(ctx: ExecutionContext, question):
    # the router may pass a plain string, or a dict (e.g. after a handoff)
    question = question["question"] if isinstance(question, dict) else question
    cfg, retriever, provider = _shared()
    llm = DracoLLM(provider, ctx)
    evaluator, rewriter = EvidenceEvaluator(llm), QueryRewriter(llm)

    queries, tried, evidence = [question], [], []
    for _ in range(cfg.max_iterations):
        ctx.check()
        tried += queries
        evidence = await retriever.retrieve(queries)
        verdict = await evaluator.evaluate(question, evidence)
        if verdict.sufficient:
            break
        queries = await rewriter.rewrite(question, previous=tried, missing = verdict.missing)
        if not queries:
            break

#step 3: Exits:
    if not verdict.sufficient:
        return Handoff("web_agent", reason = verdict.missing or "kb insufficient", 
        input = {"question":question, "evidence": [asdict(e) for e in evidence]})
    ans = await Synthesizer(llm).synthesize(question, evidence, verdict)
    return {"answer": ans.text, "citations": [asdict(c) for c in ans.citations], "notes":ans.notes}

