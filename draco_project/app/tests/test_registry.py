from draco import Handoff, Harness
from draco.agents import AgentRegistry, RouteRequest, Router, by_capability, explicit

from app.agents.registry import build


async def _rag_stub(ctx, inp):
    return {"answer": "rag stub", "question": inp}


async def _web_stub(ctx, inp):
    return {"answer": "web stub", "question": inp}


def _stub_router():
    return build(rag=_rag_stub, web=_web_stub)


async def test_both_agents_registered():
    _, agents, _ = _stub_router()
    assert [a.name for a in agents.all()] == ["rag_agent", "web_agent"]
    assert agents.get("rag_agent").capabilities == {"kb"} and agents.get("web_agent").capabilities == {"web"}


async def test_routing_default_capability_and_explicit():
    _, _, router = _stub_router()
    r = await router.run(RouteRequest("what is PPO?"))
    assert r.status.value == "completed" and r.output["path"] == ["rag_agent"]  # default: knowledge base first
    r = await router.run(RouteRequest("latest news", require=frozenset({"web"})))
    assert r.output["path"] == ["web_agent"] and r.output["decisions"][0]["strategy"] == "capability"
    r = await router.run(RouteRequest("q", agent="web_agent"))
    assert r.output["path"] == ["web_agent"] and r.output["decisions"][0]["strategy"] == "explicit"


async def test_unknown_agent_is_a_routing_error_and_never_runs():
    _, _, router = _stub_router()
    r = await router.run(RouteRequest("q", agent="nope"))
    assert r.status.value == "failed"


async def test_handoff_from_rag_to_web_is_followed():
    h = Harness()
    agents = AgentRegistry(h)

    async def kb(ctx, q):
        return Handoff("web_agent", "kb insufficient", {"question": q})

    async def web(ctx, inp):
        return f"web answered: {inp['question']}"

    agents.register("rag_agent", kb, capabilities={"kb"})
    agents.register("web_agent", web, capabilities={"web"})
    r = await Router(h, agents, [explicit(), by_capability()], default_agent="rag_agent").run(RouteRequest("q1"))
    assert r.output["path"] == ["rag_agent", "web_agent"] and r.output["output"] == "web answered: q1"
