# Getting Started

## Prerequisites

- **Python 3.11+** (`.python-version` pins `3.11`)
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- API keys for **Google Gemini** (`GOOGLE_API_KEY`) and **Pinecone** (`PINECONE_API_KEY`)

## Installation

=== "uv (recommended)"

    ```bash
    cp .env.example .env
    uv sync --group dev
    ```

    To also preview these docs locally:

    ```bash
    uv sync --group dev --group docs
    ```

=== "pip"

    ```bash
    cp .env.example .env
    pip install -r requirements.txt
    ```

## Environment Variables

`Settings.from_env()` loads `.env` using `find_dotenv(usecwd=True)` and resolves relative paths against the directory containing `.env`.

### Core & Vector Store

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | Google Gemini API key for chat & embeddings |
| `PINECONE_API_KEY` | *(required)* | Pinecone API key |
| `PINECONE_INDEX_NAME` | `ieee-ai-chatbot` | Set to your index name (e.g., `ieee-bsu-ai-chatbot`) |
| `PINECONE_NAMESPACE` | `default` | Pinecone namespace |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | Serverless index spec if auto-created |
| `PINECONE_METRIC` / `PINECONE_DIMENSION` | `cosine` / `1024` | Must match your Pinecone index |
| `VECTOR_STORE_TYPE` | `pinecone` | `pinecone`, `chroma`, or `faiss` |

### Models, Retrieval & Performance

| Variable | Default | Description |
|---|---|---|
| `AGENT_MODE` | `rag` | `rag` (`RAGAgent`) or `tool` (`ToolCallingRAGAgent`) |
| `CHAT_MODEL` | `gemini-2.5-flash-lite` | Primary chat model |
| `CHAT_MODEL_FALLBACK` | `gemini-2.5-flash-lite` | Fallback chat model on quota limits |
| `THINKING_BUDGET` | `0` | Gemini 2.5 thinking budget (`0` = fastest TTFT) |
| `MAX_OUTPUT_TOKENS` | `1200` | Max response tokens |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embedding model matching Pinecone vectors |
| `RETRIEVER_K` / `RETRIEVER_FETCH_K` | `5` / `10` | Final chunks / oversampling depth |
| `RETRIEVER_MIN_SCORE` | `0.15` | Minimum similarity score |
| `RETRIEVAL_CACHE_TTL_SECONDS` | `300` | In-memory TTL cache duration (`0` disables) |
| `STREAM_GENERATE_SUGGESTIONS` | `false` | Extra LLM call for follow-up chips after streaming |
| `QUERY_EXPANSION_ENABLED` | `true` | Expand branch synonyms (`High Board`, Arabic terms) |
| `BRANCH_SOURCE_BOOST` | `0.12` | Score boost for branch-specific sources |
| `GREETING_FAST_PATH_ENABLED` | `true` | Skip embedding/Pinecone for trivial greetings |
| `LOCAL_RETRIEVAL_ENABLED` | `true` | Local file fallback when Pinecone returns nothing |
| `INTERNET_FALLBACK_ENABLED` | `false` | Optional web search fallback |
| `WEB_SEARCH_PROVIDER` | `google` | `google`, `duckduckgo`, `tavily`, or `serpapi` |

### Tracing, Storage & API

| Variable | Default | Description |
|---|---|---|
| `LANGSMITH_TRACING` | `true` | Enable LangSmith run tracing |
| `LANGSMITH_API_KEY` | `""` | LangSmith API key |
| `LANGSMITH_PROJECT` | `IEEE-AI-Chatbot` | Project name in LangSmith |
| `CHAT_HISTORY_DB_PATH` | `chat_history.db` | SQLite DB path for conversations, feedback, and shares |
| `RATE_LIMIT_MAX_REQUESTS` | `30` | Max requests per window per client |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding rate-limit window |
| `API_CORS_ORIGINS` | `*` | Comma-separated origins for standalone API |

## Running the App

### Gradio UI + Embedded REST API (`:7860`)

```bash
python app.py
```

- Gradio UI: `http://127.0.0.1:7860`
- Embedded REST API docs: `http://127.0.0.1:7860/api/v1/docs`

### Standalone REST API (`:8000`)

```bash
python app_api.py
# or with hot reload:
uvicorn app_api:api_app --host 0.0.0.0 --port 8000 --reload
```
