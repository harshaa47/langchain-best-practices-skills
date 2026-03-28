---
name: langchain-best-practices
description: Best practices for building AI applications with LangChain — agents, tools, middleware, multi-agent patterns, and direct LLM calls.
metadata:
  tags: langchain, ai, python, llm, agent, middleware, rag
---

## Creating an Agent

```python
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_anthropic import ChatAnthropic

@tool
def get_weather(location: str) -> str:
    """Get current weather for a location.

    Args:
        location: City name
    """
    return f"Weather in {location}: Sunny, 72F"

agent = create_agent(
    model=ChatAnthropic(model="claude-sonnet-4-5", temperature=0),
    tools=[get_weather],
    system_prompt="You are a helpful assistant."
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "What's the weather in Paris?"}]
})
print(result["messages"][-1].content)
```

`model` also accepts strings like `"anthropic:claude-sonnet-4-5"` or `"openai:gpt-4.1"`.

## Defining Tools

Always include a clear docstring with `Args:`. Vague descriptions cause the agent to misuse tools.

```python
@tool
def search_database(query: str, limit: int = 10) -> str:
    """Search the customer database for records matching the query.

    Args:
        query: Search terms to look for
        limit: Maximum number of results to return
    """
    return db.search(query, limit=limit)
```

## Simple Middleware Example

Use `@wrap_model_call` to intercept and modify agent behavior (filter tools, alter messages, add logging).

```python
from langchain.agents.middleware import wrap_model_call

@wrap_model_call
def log_and_filter(request, handler):
    """Log calls and filter tools based on state."""
    print(f"Agent calling model with {len(request.tools)} tools")
    if not request.state.get("authenticated", False):
        request = request.override(
            tools=[t for t in request.tools if t.name.startswith("public_")]
        )
    return handler(request)

agent = create_agent(
    model="anthropic:claude-sonnet-4-5",
    tools=[public_search, private_search],
    middleware=[log_and_filter]
)
```

## Common Fixes

**Accessing result wrong** — use `result["messages"][-1].content`, not `result.content`.

**Infinite loop** — set `config={"recursion_limit": 10}` in `.invoke()`.

**Agent forgets between calls** — add `checkpointer=MemorySaver()` and pass `thread_id` in config.

## Additional Resources

- [create-agent.md](references/create-agent.md) — **Full agent creation reference**
  - Agent configuration options table (model, tools, system_prompt, checkpointer, middleware)
  - Agent with PostgresSaver persistence (setup, thread_id, cross-session memory)
  - Advanced tools with `ToolRuntime` (accessing state, returning `Command` to update state)
  - Structured output with `response_format` and Pydantic models
  - Model configuration (string vs instance, custom temperature)
  - Streaming: message-level (`stream_mode="updates"`), token-level (`stream_mode="messages"`), reasoning tokens
  - Common fixes with before/after code: missing tool descriptions, no checkpointer, infinite loops, wrong result access

- [middleware.md](references/middleware.md) — **Middleware & HITL reference**
  - `HumanInTheLoopMiddleware` setup (interrupt_on, allowed_decisions per tool)
  - Running with interrupts and resuming with `Command(resume=...)`
  - Editing tool arguments before approval, rejecting with feedback
  - Per-tool HITL policies (approve/edit/reject per tool, skip for safe tools)
  - `@wrap_model_call` — filter tools by state, modify messages dynamically
  - `@dynamic_prompt` — generate system prompts based on runtime context
  - `PIIMiddleware` — redact/mask/hash/block PII (email, credit_card, ip, url)
  - `SummarizationMiddleware` — auto-summarize long conversations
  - `@after_model` hook — delete old messages, manage conversation length
  - Boundaries: what you can and cannot configure

- [multi-agents.md](references/multi-agents.md) — **Multi-agent patterns**
  - Centralized orchestrator pattern (main agent delegates via `@tool` to sub-agents)
  - Handoff pattern (triage agent transfers control to specialist via `create_handoff_tool`)
  - Independent/aggregated pattern (parallel fan-out with `asyncio.gather`, results merged)
  - Peer-to-peer pattern (proposer-critic debate loop until consensus)

- [direct-llm-calls.md](references/direct-llm-calls.md) — **Direct LLM calls without agents**
  - Basic usage with `init_chat_model()` and `ChatAnthropic` (static messages)
  - LECL runner with `ChatPromptTemplate` (template variables, `MessagesPlaceholder`)
  - Advanced: tool binding without agent loop (`bind_tools`, `with_structured_output`, manual tool call dispatch)
  - Response attributes: `.content`, `.content_blocks`, `.usage_metadata`

- [rag.md](references/rag.md) — **RAG patterns** *(placeholder — not yet implemented)*

- [examples/agent-example.md](examples/agent-example.md) — Multi-agent SQL analysis: orchestrator + sub-agents, phase-based tool control, Anthropic prompt caching, preview-only responses, static report generation
- [template.md](template.md) — Project scaffolding template with fill-in sections
