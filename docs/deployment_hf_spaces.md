# Deploy to Hugging Face Spaces

The app runs on the **free CPU tier** of Hugging Face Spaces using the Gradio SDK.

## 1. Create a Gradio Space

Create a new **Gradio** Space targeting Python **3.11**.

## 2. Configure Space Secrets & Variables

In **Space Settings → Variables and secrets**, set:

| Name | Required | Default / Notes |
|---|---|---|
| `GOOGLE_API_KEY` | Yes | Gemini chat + embedding calls |
| `PINECONE_API_KEY` | Yes | Pinecone index access |
| `PINECONE_INDEX_NAME` | Yes | e.g., `ieee-bsu-ai-chatbot` |
| `PINECONE_NAMESPACE` | Recommended | `default` |
| `CHAT_MODEL` | Optional | `gemini-2.5-flash-lite` (or `gemini-2.5-flash`) |
| `CHAT_MODEL_FALLBACK` | Optional | `gemini-2.5-flash-lite` |
| `EMBEDDING_MODEL` | Optional | `models/gemini-embedding-001` |
| `THINKING_BUDGET` | Optional | `0` (lowest latency) |
| `AGENT_MODE` | Optional | `rag` *(on `main`)* |
| `LANGSMITH_TRACING` | Optional | `true` / `false` |
| `LANGSMITH_API_KEY` | Optional | Required if tracing is enabled |
| `LANGSMITH_PROJECT` | Optional | `IEEE-AI-Chatbot` |

## 3. Dependencies

Hugging Face Spaces installs `requirements.txt` (not `pyproject.toml` / `uv.lock`).

- Never add dev-only packages (`pytest`, `playwright`, `mkdocs-material`) to `requirements.txt`.
- Keep `pydantic` compatible with the Space's `gradio[mcp]` extra (for example, `gradio==6.26.0` requires `pydantic>=2.11.10,<=2.12.5`).

## 4. Push to the Space

Authenticate with `hf auth login` (do **not** embed raw tokens in git remote URLs), then push your chosen branch:

```bash
git remote add hf https://huggingface.co/spaces/<owner>/<space-name>
git push hf main:main
```

!!! note "Branch note"
    `main` is the single production branch running the unified layered `src/ieee_ai_chatbot/` app with the embedded `/api/v1` REST API and ingestion tabs. The legacy standalone `version3` branch is archived at tag `archive/version3`.

## 5. Runtime Notes & Verification

- Free Spaces sleep when idle; the first request after sleep incurs a cold start (tens of seconds) plus Pinecone reconnect.
- After deployment finishes (`RUNNING`), check `/health` and `/status` (or `/api/v1/health` and `/api/v1/status` on `main`), then test both English (`Who are the High Board members?`) and Arabic (`مين رئيس الفرع؟`) queries.
