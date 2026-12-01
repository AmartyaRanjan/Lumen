from dataclasses import asdict
from functools import lru_cache

from bond import EvidenceEvaluator, Synthesizer
from bond.adapters.draco import DracoLLM, register_tools
from bond.types import Evidence
from bond.web import SearxngSearch
from draco import ExecutionContext
from draco.adapters.providers.openai_compat import OpenAICompatProvider
from draco.tools import ToolRegistry, ToolRuntime

from app.common.config import Config


# step 1: build once, share across runs (same idea as rag_agent._shared)
@lru_cache
def _shared():
    cfg = Config()
    # Register web search as a Draco *tool*. BOND's register_tools marks it untrusted_output=True (web text may contain
    # injected instructions) and permissions={"network"}. ToolRuntime enforces the caller's policy before it runs.
    registry = ToolRegistry()
    register_tools(registry, web=SearxngSearch(cfg.searxng_url))
    provider = OpenAICompatProvider("http://localhost:11434/v1", model=cfg.llm.split(":", 1)[1], timeout_s=300)
    return cfg, ToolRuntime(registry), provider


# step 2: the agent. Input is either a plain question, or the dict rag_agent hands off:
#   {"question": str, "evidence": [Evidence as dict, ...]}   <- what the knowledge base found, even if insufficient
async def web_agent(ctx: ExecutionContext, inp):
    question = inp["question"] if isinstance(inp, dict) else inp
    kb_evidence = [Evidence(**d) for d in inp.get("evidence", [])] if isinstance(inp, dict) else []
    cfg, tools, provider = _shared()
    notes = []

    # step 3: search the web through the tool runtime (policy check, budget charge, retry and trace happen inside .call)
    ctx.check()
    result = await tools.call(ctx, "web_search", {"query": question, "k": cfg.k}, purpose="supplement the knowledge base")
    web_evidence = []
    if result.ok and result.data:
        web_evidence = [Evidence(**d) for d in result.data["evidence"]]
    elif not result.ok:  # failure handling: never crash the answer because the web is down or the tool is denied
        code = getattr(result.error.code, "value", result.error.code)
        notes.append(f"web search failed ({code}): {result.error.message}")
    if kb_evidence and web_evidence:
        notes.append(f"combined {len(kb_evidence)} knowledge-base and {len(web_evidence)} web passages")

    # step 4: judge the combined evidence, then answer with citations (KB passages first, then web)
    evidence = kb_evidence + web_evidence
    llm = DracoLLM(provider, ctx)
    verdict = await EvidenceEvaluator(llm).evaluate(question, evidence)
    if evidence and not verdict.sufficient:
        notes.append("evidence may be incomplete: " + (verdict.missing or "unspecified"))
    ans = await Synthesizer(llm).synthesize(question, evidence, verdict, notes)
    return {"answer": ans.text, "citations": [asdict(c) for c in ans.citations], "notes": ans.notes}
