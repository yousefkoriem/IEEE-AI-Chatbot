---
title: IEEE AI Chatbot
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.26.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# IEEE-AI-Chatbot

<p align="left">
  <a href="https://yousefkoriem.github.io/IEEE-AI-Chatbot/"><img src="https://img.shields.io/badge/Project_Pages-GitHub_Pages-222222?style=for-the-badge&logo=githubpages&logoColor=38bdf8" alt="GitHub Pages" /></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/LangChain-RAG-1c3c3c?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/Gemini_2.5_Flash-Google_GenAI-4285f4?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini 2.5 Flash" />
  <img src="https://img.shields.io/badge/Pinecone-Vector_DB-000000?style=for-the-badge" alt="Pinecone" />
  <img src="https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Gradio-6.26-f97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio" />
  <a href="https://github.com/yousefkoriem/IEEE-AI-Chatbot/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge" alt="MIT License" /></a>
</p>

Production RAG chatbot for answering questions about **IEEE Beni Suef Student Branch** using:

- LangChain for retrieval + response orchestration
- Google GenAI `gemini-2.5-flash` for chat generation
- Pinecone as vector database (dynamic upsert/update/delete)
- LangSmith for tracing/status
- Gradio UI + FastAPI REST API (same port, no extra infra needed)

## Project structure

```text
app.py               ← Gradio UI + REST API (HF Spaces entry point)
app_api.py           ← Standalone FastAPI server (separate port, dev/CI)
src/ieee_ai_chatbot/
    api.py           ← REST router (mountable on Gradio or standalone)
    chat.py
    config.py
    vectorstore.py
    ingest.py
    retrieval.py
    prompts.py
    ui_gradio.py
    chat_history.py
    rate_limiter.py
tests/
docs/
```

## REST API

The REST API is served on the **same port as the Gradio UI** (7860 on HF Spaces).  
Interactive docs (replace `<SPACE_URL>` with your deployed Space URL, e.g. `https://<username>-<space>.hf.space`): `<SPACE_URL>/api/v1/docs`

> **Deployment Note:** See [`docs/deployment_hf_spaces.md`](https://github.com/yousefkoriem/IEEE-AI-Chatbot/blob/main/docs/deployment_hf_spaces.md) for deploying this `main` branch (Gradio 6.26 + FastAPI) to Hugging Face Spaces with the required API secrets.

### Endpoints

| Method   | Path                              | Description                               |
|----------|-----------------------------------|-------------------------------------------|
| `GET`    | `/api/v1/health`                  | Liveness probe                            |
| `GET`    | `/api/v1/status`                  | Model + KB status                         |
| `POST`   | `/api/v1/chat`                    | Stateless Q&A — you manage history        |
| `POST`   | `/api/v1/chat/session`            | Stateful Q&A — server stores memory       |
| `GET`    | `/api/v1/chat/history/{key}`      | Fetch conversation history                |
| `DELETE` | `/api/v1/chat/history/{key}`      | Clear a session                           |

### Quick example (JavaScript)

```js
// Stateful — server remembers the conversation
const res = await fetch("<SPACE_URL>/api/v1/chat/session", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    message: "What is the IEEE CS chapter about?",
    session_key: "user-abc-123",        // any unique string
    generate_suggestions: true
  })
});
const { answer, sources, confidence, suggestions } = await res.json();
```

```js
// Stateless — pass your own history array
const res = await fetch("<SPACE_URL>/api/v1/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    message: "Who is the chair?",
    history: [
      { role: "user",      content: "Tell me about IEEE." },
      { role: "assistant", content: "IEEE is a global organization..." }
    ]
  })
});
const { answer } = await res.json();
```

## Local setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure environment variables:

```bash
cp .env.example .env
# Fill in GOOGLE_API_KEY, PINECONE_API_KEY at minimum
```

3. Run (Gradio UI + REST API on port 7860):

```bash
python app.py
```

Or run only the standalone REST API on port 8000:

```bash
uvicorn app_api:api_app --host 0.0.0.0 --port 8000 --reload
```

## Hugging Face Spaces

Set the following secrets in your Space settings:

| Secret | Required |
|--------|----------|
| `GOOGLE_API_KEY` | ✅ |
| `PINECONE_API_KEY` | ✅ |
| `PINECONE_INDEX_NAME` | ✅ |
| `LANGSMITH_API_KEY` | optional |

Deploy command (after `hf auth login`):

```bash
./scripts/deploy_hf_space.sh <your-username/your-space-name> main
```

## LangSmith tracing

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY=...` to enable run tracking.
Check the **Status** panel in the Gradio sidebar to verify.
