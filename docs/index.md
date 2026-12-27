# IEEE BSU AI Chatbot

Official RAG and tool-calling AI assistant for the **IEEE Beni Suef University Student Branch** (Egypt Section, Region 8).

Built with Python 3.11, LangChain v1, Google Gemini (`gemini-2.5-flash` / `gemini-2.5-flash-lite`), Pinecone, Gradio 6, FastAPI, and optional LangSmith tracing.

---

## Key Features

- **Unified layered architecture** inside `src/ieee_ai_chatbot/` with clean design patterns and a single shared `AppContainer` Composition Root.
- **Two interchangeable agent modes** via `AGENT_MODE`:
  - `rag` (default) — deterministic **Pinecone → Local → Web** retrieval followed by a single LLM generation call.
  - `tool` — LangGraph ReAct tool-calling agent with `MemorySaver`, `SummarizationMiddleware`, and `ToolRetryMiddleware`.
- **Fast & accurate retrieval** — TTL retrieval cache, greeting fast-path, query expansion (`High Board` ↔ `Leadership Board`, Arabic synonyms), normalized chunk deduplication, and branch-source boosting.
- **Gradio UI + REST API on one port (`:7860`)** — chat, file/website/text ingestion, vector search inspector, analytics dashboard, and embedded `/api/v1` endpoints.
- **95 offline tests** covering unit, integration, validation, architecture, performance, and regression checks — no API keys required.

## System Overview

```mermaid
flowchart LR
    U[User / Client] --> UI["Gradio UI (:7860)"]
    U --> API["FastAPI REST (/api/v1)"]
    UI --> C["AppContainer"]
    API --> C
    C --> AF["AgentFactory"]
    AF -->|"AGENT_MODE=rag"| RA["RAGAgent"]
    AF -->|"AGENT_MODE=tool"| TA["ToolCallingRAGAgent"]
    RA --> FRC["FallbackRetrievalChain"]
    TA --> TF["AgentToolFactory"]
    TF --> FRC
    FRC --> P["Pinecone"]
    FRC --> L["Local Files"]
    FRC --> W["Web Search"]
    RA --> LLM["Gemini LLM"]
    TA --> LLM
    C --> DB[("SQLite History & Shares")]
```

## Quick Links

- [Getting Started](getting-started.md) — install dependencies, configure `.env`, and run locally
- [Architecture](architecture.md) — layered package structure and design patterns
- [Agents & Prompts](agents.md) — `RAGAgent`, `ToolCallingRAGAgent`, tools, and prompt rules
- [Retrieval & Ingestion](retrieval.md) — fallback chain, caching, extractors, and watcher
- [REST API](api.md) — `/api/v1` endpoints, schemas, and examples
- [Hugging Face Spaces](deployment_hf_spaces.md) — production Space setup and secrets
- [GitHub Pages & Forks](github-pages.md) — docs deployment for upstream and organization forks
- [Testing & Evaluation](testing.md) — offline pytest, E2E, Playwright, and A/B harness
- [Team Structure](ieee_sb_team.md) — IEEE Beni Suef Season 10 leadership and committees
