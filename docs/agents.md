# Agents & Prompts

Both agent implementations share the `BaseChatAgent` ABC (`src/ieee_ai_chatbot/core/interfaces.py`) and are constructed through `AgentFactory.create(settings, ...)`.

## Agent Modes (`AGENT_MODE`)

| Mode | Class | Retrieval | Memory | Best For |
|---|---|---|---|---|
| `rag` *(default)* | `RAGAgent` | Deterministic `FallbackRetrievalChain` before LLM | SQLite `ChatHistoryRepository` injected into prompt | Lowest latency & zero tool-call errors |
| `tool` | `ToolCallingRAGAgent` | ReAct LLM decides which tool to call | LangGraph `MemorySaver` (`thread_id`) + `SummarizationMiddleware` | Multi-step lookups (vTools events, URL scraping) |

## Dependency-Injected Tool Factory

`AgentToolFactory` (`src/ieee_ai_chatbot/agents/tools.py`) replaces module-level globals with closure-bound dependencies, so multiple agent instances never share mutable state:

- `retrieve_knowledge_base` — calls the injected `BaseRetriever`
- `web_search` — searches general IEEE info
- `scrape_ieee_page` — fetches trusted domains (`ieee.org`, `ieee.org.eg`, `bsu.edu.eg`)
- `get_ieee_events` — queries the IEEE vTools API using `vtools_ou_code`
- `suggest_followups` — generates short follow-up question ideas

## Latency & Safety Safeguards

- **Thinking budget (`THINKING_BUDGET=0`):** Passed to `ChatGoogleGenerativeAI` in both agents to eliminate multi-second hidden thinking delays before the first token.
- **No wasted follow-up call on streaming:** `RAGAgent.answer_stream()` skips `_generate_followup_suggestions()` unless `STREAM_GENERATE_SUGGESTIONS=true`.
- **Middleware stream leak prevention:** `ToolCallingRAGAgent._stream_item_text()` checks `metadata.get("langgraph_node")` and drops chunks emitted by internal middleware nodes such as `SummarizationMiddleware.before_model`, while keeping untagged `{}` test metadata intact. This is locked in by `tests/test_summarization_leak.py`.
- **Content-block flattening:** `core/text.py` (`extract_text`, `message_text`) flattens LangChain v1 content block lists so raw dictionaries never leak into answers.
- **Quota fallback:** `RAGAgent` retries with extracted retry delay and lazily switches to `CHAT_MODEL_FALLBACK`, raising `QuotaExceededError` (a `RuntimeError` subclass mapped to HTTP `503` by the API).

## Prompt Rules

Prompts live in `src/ieee_ai_chatbot/agents/prompts.py`:

- **Grounding:** Branch-specific facts (people, roles, committees, events, chatbot authors) must come strictly from retrieved context.
- **Terminology:**
  - **High Board** = ONLY the 6 Leadership Board positions (Chair, two Vice Chairs, Secretary, Treasurer, Web Master).
  - **Board** = Leadership Board **plus** all Technical and Operational Committee Heads and Vice Heads.
- **Style & Language:** Direct answer first (no filler), 1–3 sentences for simple questions, bullets only for 3+ items, no tables unless requested, and reply in the user's language (Arabic or English).
