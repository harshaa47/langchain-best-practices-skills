# LangChain Skills

Agent skills for building production applications with LangChain.

## Structure

```
config/skills/langchain/
└── langchain-best-practices/
    ├── SKILL.md                  # Main skill guide (<500 lines)
    ├── template.md               # Project scaffolding template
    ├── examples/
    │   └── agent-example.md      # Full worked example (agent + HITL + persistence)
    ├── scripts/
    │   └── validate.sh           # Project validation script
    └── references/
        ├── create-agent.md       # Agent creation, tools, structured output, streaming
        ├── middleware.md          # HITL, custom middleware, guardrails, PII
        ├── multi-agents.md       # Multi-agent orchestration patterns
        ├── direct-llm-calls.md   # Direct LLM calls without agents (LECL)
        └── rag.md                # RAG patterns (placeholder)
```

## Usage

Start with `SKILL.md` — it covers the most common patterns and links to detailed references for deeper topics.

## Adding Content

- Keep `SKILL.md` under 500 lines. Move detailed material to `references/`.
- Reference supporting files from `SKILL.md` with markdown links.
- Add examples to `examples/` — one file per scenario.
