"""The wiring file: the only place that knows both agents exist.

Draco concepts used here:
  Harness        runs any registered workload with budgets, deadline, tracing and typed results
  AgentRegistry  a workload plus routing metadata (name, description, capability labels)
  Router         chooses an agent for a request, follows Handoffs, and validates every destination
"""
from draco import Harness, Policy
from draco.agents import AgentRegistry, Router, by_capability, explicit  # later: rules, llm_proposal

from app.agents.rag_agent import rag_agent
from app.agents.web_agent import web_agent

# Draco tools are default-deny: a run may use a tool only if the CALLER's policy allows it (an agent cannot grant itself access).
# Pass this when you start a run:  router.run(RouteRequest(question), policy=POLICY)
POLICY = Policy(permissions=frozenset({"read", "network"}), allowed_tools=frozenset({"web_search"}))


def build(rag=rag_agent, web=web_agent):
    """Create the harness, register both agents and return (harness, agents, router).
    `rag` and `web` default to the real agents; tests pass stubs so they never call the LLM."""
    harness = Harness()
    agents = AgentRegistry(harness)

    # `capabilities` are labels the router can select on (by_capability / RouteRequest(require=...)).
    agents.register("rag_agent", rag, description="Answers from the internal knowledge base", capabilities={"kb"})
    agents.register("web_agent", web, description="Researches the public web", capabilities={"web"})

    # Strategies are tried in order and the first to decide wins:
    #   explicit()       -> RouteRequest(input, agent="web_agent") goes straight there
    #   by_capability()  -> RouteRequest(input, require={"web"}) picks the agent that has that label
    # Anything undecided falls back to default_agent: questions start at the knowledge base.
    #there are two strategies: explicit() and by_capability(). Explicit() is used when the user specifies a particular agent to use, while by_capability() is used when the user specifies a capability that an agent must have. The default agent is set to "rag_agent", which means that if no strategy can decide, the request will be routed to the RAG agent.
    router = Router(harness, agents, strategies=[explicit(), by_capability()], default_agent="rag_agent")
    return harness, agents, router
