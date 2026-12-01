"""web_agent with a fake web and a fake model: no network, no Ollama."""
import json
from dataclasses import asdict

import pytest
from bond.types import Evidence
from draco import Harness
from draco.adapters.model_provider import ModelResponse
from draco.agents import RouteRequest
from draco.tools import ToolRegistry, ToolRuntime

from app.agents import web_agent as wa
from app.agents.registry import POLICY, build
from app.common.config import Config
from bond.adapters.draco import register_tools


class FakeProvider:
    name = "fake"

    async def generate(self, req):
        system = req.messages[0]["content"]
        if "judge whether" in system:
            return ModelResponse(json.dumps({"score": 0.9, "missing": "", "reason": "ok"}))
        return ModelResponse("Found it [1][2].")


class FakeWeb:
    def __init__(self, fail=False):
        self.fail = fail

    async def search(self, q, k=5):
        if self.fail:
            raise RuntimeError("searx down")
        return [Evidence("http://w", "web passage", "http://w", None, "http://w")]


@pytest.fixture
def patch_shared(monkeypatch):
    def apply(web):
        reg = ToolRegistry()
        register_tools(reg, web=web)
        shared = (Config(), ToolRuntime(reg), FakeProvider())
        monkeypatch.setattr(wa, "_shared", lambda: shared)
    return apply


KB = {"question": "q", "evidence": [asdict(Evidence("kb", "kb passage", "c1", 0.5, "book.pdf"))]}


async def _run(inp, policy=POLICY):
    h = Harness()
    h.register("web_agent", wa.web_agent)
    return await h.run("web_agent", inp, policy=policy)


async def test_combines_kb_and_web_with_citations(patch_shared):
    patch_shared(FakeWeb())
    r = await _run(KB)
    assert r.status.value == "completed"
    assert [c["source"] for c in r.output["citations"]] == ["book.pdf", "http://w"]  # KB first, then web
    assert any("combined 1 knowledge-base and 1 web" in n for n in r.output["notes"])


async def test_works_from_a_plain_question(patch_shared):
    patch_shared(FakeWeb())
    r = await _run("plain question")
    assert r.status.value == "completed" and [c["source"] for c in r.output["citations"]] == ["http://w"]


async def test_tool_denied_by_policy_degrades_to_kb_evidence(patch_shared):
    patch_shared(FakeWeb())
    from draco import Policy
    r = await _run(KB, policy=Policy())  # default policy: no tools allowed
    assert r.status.value == "completed"
    assert any("web search failed" in n for n in r.output["notes"]) and r.output["citations"][0]["source"] == "book.pdf"


async def test_search_failure_with_no_evidence_says_so(patch_shared):
    patch_shared(FakeWeb(fail=True))
    r = await _run("q")
    assert r.status.value == "completed" and "could not find" in r.output["answer"]
    assert any("web search failed" in n for n in r.output["notes"])
