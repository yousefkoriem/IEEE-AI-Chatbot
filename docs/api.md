# REST API

The FastAPI router (`src/ieee_ai_chatbot/interfaces/api/router.py`) runs in two modes:

- **Embedded in Gradio** (`app.py`, port `7860`): mounted under `/api/v1` — interactive docs at `/api/v1/docs`.
- **Standalone server** (`app_api.py`, port `8000`): mounted at `/` — interactive docs at `/docs`.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/api/v1/status` | Active agent mode, model, vector store, and LangSmith flags |
| `POST` | `/api/v1/chat` | Stateless Q&A — caller passes optional `history` |
| `POST` | `/api/v1/chat/session` | Stateful Q&A — server persists history in SQLite per `session_key` |
| `GET` | `/api/v1/chat/history/{session_key}` | Fetch conversation history |
| `DELETE` | `/api/v1/chat/history/{session_key}` | Clear all conversations for a session |

## Request & Response Schemas

Defined in `src/ieee_ai_chatbot/interfaces/api/schemas.py`:

- **`ChatRequest`:** `{ message: str (1..4000), history: list[dict] = [], generate_suggestions: bool = false }`
- **`SessionChatRequest`:** `{ message: str (1..4000), session_key: str = "default", generate_suggestions: bool = false }`
- **`ChatResponse`:** `{ answer: str, sources: list[str], confidence: str, suggestions: list[str], run_id: str }`
- **`HistoryResponse`:** `{ session_key: str, messages: list[dict] }`

## Examples

=== "cURL (Stateless)"

    ```bash
    curl -X POST http://127.0.0.1:7860/api/v1/chat \
      -H "Content-Type: application/json" \
      -d '{
        "message": "Who are the High Board members?",
        "history": [],
        "generate_suggestions": false
      }'
    ```

=== "JavaScript (Stateful)"

    ```js
    const res = await fetch("https://<your-space>.hf.space/api/v1/chat/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: "Who is the chairman of IEEE Beni Suef?",
        session_key: "user-abc-123",
        generate_suggestions: false
      })
    });
    const { answer, sources, confidence } = await res.json();
    ```

## Rate Limiting & Errors

- Every endpoint (except `/health` and `/status`) uses the sliding-window `RateLimiter` keyed by `X-Forwarded-For` or client IP.
- `429 Too Many Requests` — rate limit exceeded.
- `503 Service Unavailable` — LLM quota exceeded (`QuotaExceededError`).
- CORS origins are controlled by `API_CORS_ORIGINS` (default `*`) in standalone mode.
