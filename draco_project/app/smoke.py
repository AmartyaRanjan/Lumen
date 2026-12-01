"""Smoke test of the shared stack, with Draco running the LLM calls: KB retrieval + Ollama + SearXNG."""
import asyncio
import time

from bond import EvidenceEvaluator, Retriever, SQLiteStore, Synthesizer, create_embedder
from bond.adapters.draco import DracoLLM
from bond.web import SearxngSearch
from draco import Harness
from draco.adapters.providers.openai_compat import OpenAICompatProvider

from app.common.config import Config

c = Config()


async def workload(ctx, question):
    llm = DracoLLM(OpenAICompatProvider("http://localhost:11434/v1", model=c.llm.split(":", 1)[1], timeout_s=300), ctx)
    emb = create_embedder(c.embedder)
    store = SQLiteStore(str(c.kb_path), emb.dim)
    ev = await Retriever(store, emb, k=c.k, mode=c.retrieval_mode).retrieve(question)
    print("retrieved:", [(e.source[:22], round(e.score or 0, 3)) for e in ev[:3]])
    print("web:", [e.source for e in await SearxngSearch(c.searxng_url).search(question, 2)])
    a = await EvidenceEvaluator(llm).evaluate(question, ev)
    ans = await Synthesizer(llm).synthesize(question, ev, a)
    return {"answer": ans.text, "citations": [(x.marker, x.source[:30]) for x in ans.citations], "sufficient": a.sufficient,
            "budget": ctx.budget.snapshot()}


async def main():
    h = Harness()
    h.register("smoke", workload)
    t = time.time()
    r = await h.run("smoke", "What is the PPO clipped surrogate objective and what does epsilon do?")
    print(f"{time.time() - t:.1f}s status={r.status.value}")
    print(r.output if r.status.value == "completed" else r.error)

asyncio.run(main())
