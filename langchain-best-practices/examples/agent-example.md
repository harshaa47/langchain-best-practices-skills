# Example: SQL Data Analysis Agent (Multi-Agent)

A multi-agent system that decomposes data questions into independent sub-requirements, explores database schema iteratively, generates SQL queries, and produces a markdown report. Demonstrates centralized orchestrator pattern, phase-based tool control, Anthropic prompt caching, and preview-only LLM responses.

## What This Example Demonstrates

- **Centralized orchestrator** — main agent delegates parallel sub-requirements to sub-agents
- **Iterative schema exploration** — sub-agent progressively discovers relevant tables
- **Phase enforcement via tool removal** — `@wrap_model_call` removes tools to enforce iteration limits
- **Anthropic prompt caching** — `cache_control` on system message and last message via `@after_model` + `RemoveMessage`
- **State-based result accumulation** — tools return `Command` to store full results in `AgentState`, only previews sent to the LLM
- **Static report generation** — markdown tables built in pure Python, no LLM tokens spent

## Complete Code

```python
"""SQL Data Analysis Agent — multi-agent pipeline for data questions.

Main agent decomposes queries into sub-requirements, each handled by a
sub-agent that explores schema, writes SQL, and returns a data preview.
Full results are collected and formatted into a markdown report.
"""

import asyncio
import json
import operator
from typing import Annotated

from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import wrap_model_call, after_model
from langchain_core.messages import (
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool, ToolRuntime
from langgraph.types import Command


# ─── Agent State ──────────────────────────────────────────────────


class AnalysisState(AgentState):
    """Extended agent state that accumulates SQL query results."""
    results: Annotated[list[dict], operator.add]


# ─── Mock Database ──────────────────────────────────────────────
# Replace with real database connections in production.

TABLE_CATALOG = """\
Available tables:
- customers (id, name, email, segment, region, created_at)
- orders (id, customer_id, order_date, total_amount, status)
- order_items (id, order_id, product_id, quantity, unit_price)
- products (id, name, category_id, price, description)
- categories (id, name, parent_id)
- payments (id, order_id, method, amount, status, paid_at)
- reviews (id, product_id, customer_id, rating, comment, created_at)
- suppliers (id, name, country, lead_time_days)
- product_suppliers (product_id, supplier_id, cost_price)
- inventory (id, product_id, warehouse, quantity, last_restock)"""

SCHEMAS = {
    "customers": """\
CREATE TABLE customers (
  id SERIAL PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  email VARCHAR(255) UNIQUE,
  segment VARCHAR(20) DEFAULT 'standard',
  region VARCHAR(50),
  created_at TIMESTAMP DEFAULT NOW()
);""",
    "orders": """\
CREATE TABLE orders (
  id SERIAL PRIMARY KEY,
  customer_id INT REFERENCES customers(id),
  order_date DATE NOT NULL,
  total_amount DECIMAL(10,2) NOT NULL,
  status VARCHAR(20) DEFAULT 'pending'
);""",
    "order_items": """\
CREATE TABLE order_items (
  id SERIAL PRIMARY KEY,
  order_id INT REFERENCES orders(id),
  product_id INT REFERENCES products(id),
  quantity INT NOT NULL,
  unit_price DECIMAL(10,2) NOT NULL
);""",
    "products": """\
CREATE TABLE products (
  id SERIAL PRIMARY KEY,
  name VARCHAR(200) NOT NULL,
  category_id INT REFERENCES categories(id),
  price DECIMAL(10,2) NOT NULL,
  description TEXT
);""",
    "categories": """\
CREATE TABLE categories (
  id SERIAL PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  parent_id INT REFERENCES categories(id)
);""",
    "payments": """\
CREATE TABLE payments (
  id SERIAL PRIMARY KEY,
  order_id INT REFERENCES orders(id),
  method VARCHAR(30) NOT NULL,
  amount DECIMAL(10,2) NOT NULL,
  status VARCHAR(20) DEFAULT 'completed',
  paid_at TIMESTAMP
);""",
    "reviews": """\
CREATE TABLE reviews (
  id SERIAL PRIMARY KEY,
  product_id INT REFERENCES products(id),
  customer_id INT REFERENCES customers(id),
  rating INT CHECK (rating BETWEEN 1 AND 5),
  comment TEXT,
  created_at TIMESTAMP DEFAULT NOW()
);""",
    "suppliers": """\
CREATE TABLE suppliers (
  id SERIAL PRIMARY KEY,
  name VARCHAR(200) NOT NULL,
  country VARCHAR(100),
  lead_time_days INT
);""",
    "product_suppliers": """\
CREATE TABLE product_suppliers (
  product_id INT REFERENCES products(id),
  supplier_id INT REFERENCES suppliers(id),
  cost_price DECIMAL(10,2) NOT NULL,
  PRIMARY KEY (product_id, supplier_id)
);""",
    "inventory": """\
CREATE TABLE inventory (
  id SERIAL PRIMARY KEY,
  product_id INT REFERENCES products(id),
  warehouse VARCHAR(50),
  quantity INT NOT NULL,
  last_restock DATE
);""",
}


def run_query(sql: str) -> list[dict]:
    """Execute SQL against the database."""
    pass


def format_preview(rows: list[dict]) -> str:
    """Format rows as a preview: total count + first 3 rows."""
    sample = json.dumps(rows[:3], indent=2)
    return f"Total rows: {len(rows)}\nSample:\n{sample}"


# ─── Sub-Agent Tools ────────────────────────────────────────────

@tool
def fetch_schema(table_names: list[str]) -> str:
    """Fetch CREATE TABLE DDL for the specified tables.

    Args:
        table_names: Names of tables to retrieve schema definitions for.
    """
    parts = []
    for name in table_names:
        ddl = SCHEMAS.get(name)
        parts.append(f"-- {name}\n{ddl}" if ddl else f"-- Table '{name}' not found")
    return "\n\n".join(parts)


@tool
def execute_sql(query: str, runtime: ToolRuntime = None) -> Command:
    """Execute a read-only SQL query. Returns a preview (row count + 3 sample rows).
    Full results are stored in agent state for the final report.

    Args:
        query: A SELECT query to run against the database.
    """
    rows = run_query(query)
    return Command(update={
        "results": [{"query": query, "rows": rows}],
        "messages": [ToolMessage(
            content=format_preview(rows),
            tool_call_id=runtime.tool_call_id,
        )],
    })


# ─── Sub-Agent Middleware ────────────────────────────────────────

def count_tool_calls(messages: list, tool_name: str) -> int:
    """Count completed calls to a specific tool in message history."""
    return sum(
        1 for m in messages
        if getattr(m, "type", None) == "tool"
        and getattr(m, "name", None) == tool_name
    )


@wrap_model_call
def enforce_phase_limits(request, handler):
    """Remove tools when iteration limits are reached.

    Phase 1 — Schema exploration: max 2 fetch_schema calls before first SQL.
    Phase 2 — SQL + review: agent executes SQL, reviews the preview.
    Phase 3 — Refinement: if unsatisfied, 1 more fetch_schema + execute_sql.
    After 2nd SQL: all tools removed, agent must produce final output.
    """
    messages = request.state["messages"]
    schema_count = count_tool_calls(messages, "fetch_schema")
    sql_count = count_tool_calls(messages, "execute_sql")

    if sql_count >= 2:
        return handler(request.override(tools=[]))

    max_schemas = 2 if sql_count == 0 else 3
    if schema_count >= max_schemas:
        tools = [t for t in request.tools if t.name != "fetch_schema"]
        return handler(request.override(tools=tools))

    return handler(request)


def has_cache_control(msg) -> bool:
    """Check if a message already has cache_control markers."""
    if not isinstance(msg.content, list):
        return False
    return any(isinstance(b, dict) and "cache_control" in b for b in msg.content)


def extract_text(msg) -> str:
    """Extract plain text from a message (string or content blocks)."""
    if isinstance(msg.content, str):
        return msg.content
    return msg.content[0]["text"] if msg.content else ""


@after_model
def cache_tool_results(state, runtime):
    """Add an Anthropic cache breakpoint to the last message only.

    Uses the RemoveMessage flow: removes the original message and
    re-adds it with cache_control markers. The add_messages reducer
    processes removals first, then appends the new cached version.

    Only the last message needs a cache breakpoint — the Anthropic API
    caches the entire prefix up to that point, so earlier messages are
    covered automatically.
    """
    last_msg = state["messages"][-1] if state["messages"] else None
    if not last_msg or has_cache_control(last_msg):
        return None

    return {"messages": [
        RemoveMessage(id=last_msg.id),
        ToolMessage(
            content=[{
                "type": "text",
                "text": extract_text(last_msg),
                "cache_control": {"type": "ephemeral"},
            }],
            tool_call_id=last_msg.tool_call_id,
            name=last_msg.name,
        ) if last_msg.type == "tool" else type(last_msg)(
            content=[{
                "type": "text",
                "text": extract_text(last_msg),
                "cache_control": {"type": "ephemeral"},
            }],
            id=last_msg.id,
        ),
    ]}


# ─── Sub-Agent Creation ─────────────────────────────────────────

SUB_AGENT_PROMPT = f"""\
You are a SQL data extraction specialist. Given a data requirement,
explore the schema and write SQL to fetch the needed data.

{TABLE_CATALOG}

Process:
1. Call fetch_schema for tables relevant to the requirement.
2. Review schemas. If you need more tables, call fetch_schema again (max 2 calls before writing SQL).
3. Write and execute SQL via execute_sql. Review the preview.
4. If results are incorrect, you get one more attempt — you may fetch additional schema and rewrite SQL.

Return the SQL you used and a brief summary of the results."""


def create_sub_agent():
    """Build the sub-agent with schema tools and phase enforcement."""
    return create_agent(
        model=ChatAnthropic(model="claude-sonnet-4-6"),
        tools=[fetch_schema, execute_sql],
        middleware=[enforce_phase_limits, cache_tool_results],
        state_schema=AnalysisState,
    )


sub_agent = create_sub_agent()


# ─── Main Agent ─────────────────────────────────────────────────

@tool
async def process_subrequirement(requirement: str, runtime: ToolRuntime = None) -> Command:
    """Delegate a data sub-requirement to a specialist agent that explores
    the database schema and executes SQL to fetch the needed data.

    Args:
        requirement: A clear, independent data requirement to fulfill.
    """
    result = await sub_agent.ainvoke(
        {"messages": [
            SystemMessage(content=[{
                "type": "text",
                "text": SUB_AGENT_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }]),
            HumanMessage(content=requirement),
        ]},
        config={"recursion_limit": 25},
    )
    return Command(update={
        "results": result.get("results", []),
        "messages": [ToolMessage(
            content=result["messages"][-1].content,
            tool_call_id=runtime.tool_call_id,
        )],
    })


MAIN_AGENT_PROMPT = """\
You are a data analysis orchestrator. Given a data question,
break it into independent sub-requirements and delegate each one.

Rules:
1. Decompose the query into the smallest independent data needs.
2. Call process_subrequirement for ALL sub-requirements in one response
   so they run in parallel.
3. Review results. If data is missing, create additional sub-requirements
   (max 3 total rounds).
4. When satisfied, respond with a summary of the collected data."""

main_agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[process_subrequirement],
    system_prompt=MAIN_AGENT_PROMPT,
    state_schema=AnalysisState,
)


# ─── Report Generation (static, no LLM) ─────────────────────────

def format_table(rows: list[dict]) -> str:
    """Format a list of row dicts as a markdown table."""
    if not rows:
        return "_No data._\n"
    headers = list(rows[0].keys())
    header_row = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    data_rows = [
        "| " + " | ".join(str(row.get(h, "")) for h in headers) + " |"
        for row in rows
    ]
    return "\n".join([header_row, separator, *data_rows])


def build_report(query: str, results: list[dict]) -> str:
    """Build a markdown report from collected SQL results."""
    sections = [f"# Data Report\n\n**Query:** {query}\n"]
    for i, entry in enumerate(results, 1):
        sections.append(f"## Result {i}\n")
        sections.append(f"```sql\n{entry['query']}\n```\n")
        sections.append(format_table(entry["rows"]))
    return "\n".join(sections)


# ─── Entry Point ─────────────────────────────────────────────────

async def analyze(user_query: str) -> str:
    """Run the full pipeline: decompose, explore, SQL, report."""
    result = await main_agent.ainvoke(
        {"messages": [{"role": "user", "content": user_query}]},
        config={"recursion_limit": 15},
    )
    return build_report(user_query, result.get("results", []))


report = asyncio.run(analyze(
    "What are our top customers by revenue this quarter, "
    "and what products do they buy most?"
))
print(report)
```

## How It Works

```
User Query
    │
    ▼
┌─────────────────────────────────┐
│         Main Agent              │
│  Decomposes into sub-reqs       │
│  Calls process_subrequirement   │◄──── Max 3 rounds
│  for ALL sub-reqs at once       │
│  Reviews previews               │
└────────────┬────────────────────┘
             │  (parallel tool calls)
     ┌───────┼───────┐
     ▼       ▼       ▼
┌─────────┐┌─────────┐┌─────────┐
│Sub-Agent││Sub-Agent││Sub-Agent│
│         ││         ││         │
│ Phase 1: fetch_schema (×2 max) │
│ Phase 2: execute_sql → preview │
│ Phase 3: refine if needed (×1) │
└─────────┘└─────────┘└─────────┘
             │
             ▼
    AnalysisState.results (full data)
             │
             ▼
┌─────────────────────────────────┐
│      build_report (static)      │
│   Markdown tables from state    │
│   results — no LLM tokens       │
└─────────────────────────────────┘
```

### Sub-Agent Phase Control

The `enforce_phase_limits` middleware reads the message history and **removes tools** to enforce iteration limits:

| Phase | fetch_schema | execute_sql | Trigger |
|-------|-------------|-------------|---------|
| Schema exploration | ✅ (max 2) | ✅ | Before first SQL |
| After 2 schema fetches | ❌ | ✅ | Forces agent to write SQL |
| Refinement | ✅ (1 more) | ✅ (1 more) | After first SQL, if unsatisfied |
| Force output | ❌ | ❌ | After 2nd SQL attempt |

### Anthropic Prompt Caching

Two cache layers reduce input token costs:

1. **System message** — the table catalog is passed with `cache_control: {"type": "ephemeral"}` in the `SystemMessage` content blocks. Since it's identical across all sub-agent iterations, the API reads it from cache after the first call.

2. **Last message** — the `cache_tool_results` `@after_model` hook uses the `RemoveMessage` flow to replace only the last message with a cache-marked version. Since Anthropic caches the entire prefix up to the breakpoint, a single marker on the last message is sufficient — earlier messages are covered automatically.

For long-running conversations, use `RemoveMessage` in `@after_model` to trim old messages:
```python
return {"messages": [RemoveMessage(id=m.id) for m in old_messages]}
```

## Key Takeaways

1. **Table names in the system prompt** — avoid a tool call roundtrip for static metadata. The sub-agent always knows what tables exist.
2. **Phase enforcement via tool removal** — `@wrap_model_call` counts tool calls in message history and removes tools when limits are reached. No tools left = LLM must produce text output.
3. **Preview, not full results** — `execute_sql` returns 3 rows + total count to the LLM via `ToolMessage`. Full data is stored in `AnalysisState.results` via `Command` and flows up from sub-agent to main agent for the report. Keeps context lean and avoids wasting tokens.
4. **Cache control via RemoveMessage** — `@after_model` replaces only the last message with a cache-marked version. Anthropic caches the entire prefix up to that breakpoint, so a single marker is enough to cut input costs on subsequent iterations.
5. **Parallel sub-requirements** — main agent calls `process_subrequirement` multiple times in one response. LangGraph's tool node executes them concurrently.
6. **Static report generation** — final markdown is built from `AnalysisState.results` in pure Python. No LLM tokens spent on formatting.
7. **`recursion_limit` as safety net** — set in invoke config alongside the middleware's tool removal for defense in depth.
