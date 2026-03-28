# Multi-Agent Patterns

Multi-agent patterns for production LangChain agents:

- **Handoff**: Handoff/escalate certain tasks to other agents
- **Centralized Orchestrator**: A centralized agent calls other agents like tasks
- **Independent but aggregated in the end**: Calls multiple sub agents and aggregate in the end
- **Peer**: No central topology and each agent can call other agent. After debate, a consensus is reached.

**Requirements:** Checkpointer + thread_id config for all HITL workflows.

## Handoff

Use the handoff pattern when an agent should fully transfer control to a specialist — the original agent exits the loop and the specialist takes over. Common for triage/routing scenarios.

```python
from langchain.agents import create_agent, create_handoff_tool
from langchain_core.tools import tool, ToolRuntime
from langchain.messages import ToolMessage
from langgraph.types import Command
from langchain.agents import AgentState
from typing_extensions import NotRequired
from typing import Literal, Callable
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse

SupportStep = Literal["billing_agent", "tech_support_agent", "triage_agent"]

class SupportState(AgentState):
    """State for customer support workflow."""
    current_step: NotRequired[SupportStep]
   

STEP_CONFIG = {
    "billing_agent": {
        "prompt": BILLING_AGENT_PROMPT,
        "tools": billing_tools,
        "requires": [],
    },
    "tech_support_agent": {
        "prompt": TECH_SUPPORT_AGENT_PROMPT,
        "tools": support_tools,
    }
}



@tool
def transfer_to_specialist(runtime: ToolRuntime) -> Command:
    """Transfer to the specialist agent."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content="Transferred to specialist",
                    tool_call_id=runtime.tool_call_id  
                )
            ],
            "current_step": "specialist"  # Triggers behavior change
        }
    )

@wrap_model_call
def apply_step_config(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Configure agent behavior based on the current step."""
    current_step = request.state.get("current_step", "tech_support_agent")

    if current_step not in STEP_CONFIG:
        return handler(request)  # No special config, proceed as normal

    # Look up step configuration
    stage_config = STEP_CONFIG[current_step]

    # Format prompt with state values (supports {warranty_status}, {issue_type}, etc.)
    system_prompt = stage_config["prompt"]

    # Inject system prompt and step-specific tools
    request = request.override(
        system_prompt=system_prompt,
        tools=stage_config["tools"] + [transfer_to_specialist],
    )

    return handler(request)

# Triage agent decides who handles the request
triage_agent = create_agent(
    model="gpt-4.1",
    tools=[transfer_to_specialist],
    system_prompt=(
        "You are a customer service triage agent. "
        "Greet the customer, determine their issue, "
        "then transfer to the appropriate specialist. "
        "Do NOT try to resolve issues yourself."
    ),
)

# The triage agent hands off — the specialist finishes the conversation
result = triage_agent.invoke({
    "messages": [{"role": "user", "content": "I was charged twice for my subscription"}]
})
```

## Centralized Orchestrator

```python
from langchain.tools import tool
from langchain.agents import create_agent

# Sub-agents developed by different teams
research_agent = create_agent(
    model="gpt-4.1",
    prompt="You are a research specialist..."
)

writer_agent = create_agent(
    model="gpt-4.1",
    prompt="You are a writing specialist..."
)

# Registry of available sub-agents
SUBAGENTS = {
    "research": research_agent,
    "writer": writer_agent,
}

@tool
def task(
    agent_name: str,
    description: str
) -> str:
    """Launch an ephemeral subagent for a task.

    Available agents:
    - research: Research and fact-finding
    - writer: Content creation and editing
    """
    agent = SUBAGENTS[agent_name]
    result = agent.invoke({
        "messages": [
            {"role": "user", "content": description}
        ]
    })
    return result["messages"][-1].content

# Main coordinator agent
main_agent = create_agent(
    model="gpt-4.1",
    tools=[task],
    system_prompt=(
        "You coordinate specialized sub-agents. "
        "Available: research (fact-finding), "
        "writer (content creation). "
        "Use the task tool to delegate work."
    ),
)
```

## Independent / Aggregated

Use the independent/aggregated pattern when you need multiple perspectives on the same input. Agents run independently (potentially in parallel), and results are merged at the end.

```python
import asyncio
from langchain.agents import create_agent
from langchain_core.tools import tool

# Independent specialist agents
sentiment_agent = create_agent(
    model="gpt-4.1",
    prompt="Analyze the sentiment of the given text. Report positive, negative, and neutral aspects.",
)

facts_agent = create_agent(
    model="gpt-4.1",
    prompt="Extract key facts, figures, and claims from the given text. List each as a bullet point.",
)

recommendations_agent = create_agent(
    model="anthropic:claude-sonnet-4-5",
    prompt="Based on the given text, provide actionable recommendations. Be specific and concise.",
)

ANALYSTS = {
    "sentiment": sentiment_agent,
    "key_facts": facts_agent,
    "recommendations": recommendations_agent,
}


async def fan_out_analysis(document: str) -> dict[str, str]:
    """Run all analyst agents in parallel and collect results."""

    async def run_agent(name, agent):
        result = await agent.ainvoke({
            "messages": [{"role": "user", "content": document}]
        })
        return name, result["messages"][-1].content

    tasks = [run_agent(name, agent) for name, agent in ANALYSTS.items()]
    results = await asyncio.gather(*tasks)
    return dict(results)


# Aggregator agent merges the independent analyses
@tool
def analyze_document(document: str) -> str:
    """Run parallel analyses on a document and aggregate results.

    Args:
        document: The text to analyze
    """
    analyses = asyncio.run(fan_out_analysis(document))
    combined = "\n\n".join(
        f"## {name.replace('_', ' ').title()}\n{content}"
        for name, content in analyses.items()
    )
    return combined

aggregator_agent = create_agent(
    model="gpt-5",
    tools=[analyze_document],
    system_prompt=(
        "You synthesize multi-perspective document analyses. "
        "Use the analyze_document tool, then present a unified summary."
    ),
)

result = aggregator_agent.invoke({
    "messages": [{"role": "user", "content": "Analyze this quarterly report: ..."}]
})
print(result["messages"][-1].content)
```

## Peer

Use the peer pattern when agents should iterate on a solution through debate. There is no central coordinator — agents take turns critiquing and refining until consensus is reached.

```python
import uuid
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

# proposer — use the checkpointer as it needs to iterate over the solution based on feedback from critic
proposer = create_agent(
    model="gpt-5",
    prompt=(
        "You are a solution architect. Propose or revise solutions based on feedback. "
        "When you receive critique, address each point and present an improved version. "
        "When you believe the solution is complete, start your response with FINAL ANSWER."
    ),
    checkpointer=checkpointer,
)

#critics does not need checkpoint as it can criticize the solution from the original perspective in this case.
critic = create_agent(
    model="anthropic:claude-sonnet-4-5",
    prompt=(
        "You are a critical reviewer. Evaluate the proposed solution for correctness, "
        "edge cases, performance, and maintainability. Be specific about what needs "
        "improvement. If the solution is solid, respond with APPROVED."
    ),
)

MAX_ROUNDS = 5


def peer_debate(problem: str) -> str:
    """Run a proposer-critic debate loop until consensus or max rounds."""
    # Each debate gets unique thread IDs so agents retain full history
    proposer_thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # Round 1: proposer generates initial solution
    result = proposer.invoke(
        {"messages": [{"role": "user", "content": problem}]},
        config=proposer_thread,
    )
    proposal = result["messages"][-1].content

    for round_num in range(MAX_ROUNDS):
        result = critic.invoke(
            {"messages": [{"role": "user", "content": f"Review this solution:\n\n{proposal}"}]},
        )
        critique = result["messages"][-1].content

        if "APPROVED" in critique:
            return proposal  # Consensus reached

        # Proposer revises — sees its own prior proposals + all critiques
        result = proposer.invoke(
            {"messages": [{"role": "user", "content": f"Revise based on this feedback:\n\n{critique}"}]},
            config=proposer_thread,
        )
        proposal = result["messages"][-1].content

        if "FINAL ANSWER" in proposal:
            return proposal  # Proposer is confident. ideally critic also need to be confident for p2p. however it is simplified

    return proposal  # Max rounds reached, return best effort


answer = peer_debate("Design a rate limiting strategy for a REST API serving 10k requests/second.")
print(answer)
```
