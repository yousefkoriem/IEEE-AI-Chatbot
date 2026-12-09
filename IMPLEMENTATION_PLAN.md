# Fix Chatbot Answer Accuracy — Implementation Plan (v2)

## Problem Summary

The chatbot produces inaccurate answers. Three specific failure cases confirm **5 compounding bugs**:

| Query | Expected | Actual | Primary Bug |
|---|---|---|---|
| "Who is the chairperson of IEEE BSU?" | Mohamed Sharaf (Season 10) | Wrong/external answer | Web fallback overrides Pinecone; prompt encourages LLM's own knowledge |
| "Who are the board of the branch?" | ALL people: 6 leadership + 8 technical committee heads/vices + 5 operational committee heads/vices | Positions from websites (no names) | Website chunks outrank team doc; **AND** team file (1654 chars) splits into 2 chunks at `chunk_size=1200`, so query may only retrieve one chunk and miss committees |
| "Who made this chatbot?" | AI committee: Yousef Koriem, Nada Haimn, Ahmed Moataz | "Made by Google" | Prompt says "combine with your own knowledge" → Gemini self-identifies |

> [!IMPORTANT]
> **"Board" vs "High Board" distinction:**
> - **"Board"** = Everyone: Leadership Board (6 people) + Technical Committee Heads/Vice Heads + Operational Committee Heads/Vice Heads
> - **"High Board"** = Only the 6 Leadership Board positions (Chair, Vice Chairs, Secretary, Treasurer, Web Master)

## Root Cause Chain

```mermaid
flowchart LR
    A["User asks branch question"] --> B["Pinecone returns chunks"]
    B --> C{"Score < 0.55?"}
    C -->|Yes| D["Web search fallback fires"]
    D --> E["Google/DDG results replace correct chunks"]
    C -->|No| F{"Website chunks outrank team doc?"}
    F -->|Yes| G["Website has positions only, no names"]
    F -->|No| H["Correct chunks reach LLM"]
    H --> I{"Prompt: 'combine with own knowledge'"}
    I --> J["LLM ignores context, uses pre-training"]
    J --> K["'Made by Google' / wrong chair name"]
    
    E --> L["❌ Wrong Answer"]
    G --> L
    K --> L

    style D fill:#ff6b6b,color:#fff
    style G fill:#ff6b6b,color:#fff
    style J fill:#ff6b6b,color:#fff
    style L fill:#cc0000,color:#fff
```

---

## Decisions Confirmed

- ✅ **Pinecone is populated** (via UI ingestion)
- ✅ **Disable web search fallback** (set `INTERNET_FALLBACK_ENABLED=false` in code default, keep code intact)
- ✅ **Increase `MAX_OUTPUT_TOKENS`** from 400 → 1200

---

## Proposed Changes

### Phase 1: Critical Fixes (Directly fix the 3 reported failures)

---

#### [MODIFY] [prompts.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/prompts.py)

**Why this fixes: ALL 3 failures**

The current `DEFAULT_SYSTEM_PROMPT` (line 11) says:
> *"For general knowledge questions, combine retrieved context with your own knowledge."*

This single sentence causes "Made by Google" and chair hallucinations. The LLM treats branch-specific queries as "general" and fills in from pre-training.

The current `NO_CONTEXT_INSTRUCTION` (line 31) says:
> *"Do not claim that you cannot answer only because retrieval context is empty."*

This forces the LLM to hallucinate when it genuinely has no relevant context.

**Changes:**

```python
# BEFORE (line 11-23)
DEFAULT_SYSTEM_PROMPT = (
    "You are a knowledgeable assistant for the IEEE Beni Suef Student Branch. "
    "When retrieved context contains the answer, state it directly and confidently..."
    "For general knowledge questions, combine retrieved context with your own knowledge. "
    ...
)

# AFTER
DEFAULT_SYSTEM_PROMPT = (
    "You are the official AI assistant for the IEEE Beni Suef Student Branch. "
    "RULE 1: For ANY question about the branch — people, roles, names, leadership, "
    "committees, events, the chatbot itself, or branch operations — ONLY use "
    "information from the retrieved context below. NEVER guess or use your own knowledge "
    "for branch-specific facts. If the context does not contain the answer, say: "
    "'I don't have that information in my current knowledge base. Please check the official "
    "IEEE Beni Suef channels or contact the branch directly.' "
    "RULE 2: For general technical or academic questions completely unrelated to the branch "
    "(e.g., 'What is machine learning?'), you may use your general knowledge. "
    "RULE 3: When listing people or roles, reproduce the EXACT names from the context. "
    "Do not add, remove, or modify names. "
    "RULE 4: For date-sensitive facts (deadlines, schedules), only state a date "
    "if it appears explicitly in the retrieved context. "
    "RULE 5: Branch terminology — 'Board' or 'board of the branch' means ALL members: "
    "the Leadership Board (Chair, Vice Chairs, Secretary, Treasurer, Web Master) PLUS "
    "all Technical and Operational Committee Heads and Vice Heads. "
    "'High Board' means ONLY the Leadership Board (the 6 senior positions). "
    "When asked about the board, list everyone from ALL sections in the context."
)
```

```python
# BEFORE (line 31-35)
NO_CONTEXT_INSTRUCTION = (
    "No retrieved context is available for this question. "
    "Answer using your general knowledge in a concise and practical way. "
    "Do not claim that you cannot answer only because retrieval context is empty."
)

# AFTER
NO_CONTEXT_INSTRUCTION = (
    "No retrieved context is available for this question. "
    "If this question is about the IEEE Beni Suef Student Branch (people, roles, "
    "committees, events, the chatbot, or branch operations), respond: "
    "'I don't have that information in my current knowledge base.' "
    "For general knowledge questions unrelated to the branch, answer concisely."
)
```

Also add source labels to context in `build_user_prompt` — no formula change needed here since `max_context_chars = max(1000, max_output_tokens * 20)` will auto-increase to 24,000 chars now that `MAX_OUTPUT_TOKENS=1200`.
```

---

#### [MODIFY] [chat.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/chat.py)

**Fix 1: Remove duplicate Pinecone search block (lines 343–376)**

This second search block uses `avg_score` thresholds that contradict the primary block, and can return worse results. Delete entirely.

```python
# DELETE lines 343-376 (the entire second Pinecone search block)
# The flow after the primary block (lines 286-327) and local retrieval (331-341)
# should go directly to the web search fallback check.
```

**Fix 1b: Increase `retriever_k` for broad queries**

The team file (1654 chars) splits into 2 chunks at `chunk_size=1200`. With `RETRIEVER_K=5` this should retrieve both, but the `RETRIEVER_FETCH_K=10` fetch-then-deduplicate pattern may discard the second chunk if website-crawled chunks score similarly. Ensure all chunks from the same source file are kept together by boosting same-source affinity after deduplication.

**Fix 2: Add minimum similarity score filtering**

After deduplication in the primary block, filter out low-quality chunks:

```python
# After line 301 (after collecting unique_results), add:
unique_results = [
    (doc, score) for doc, score in unique_results
    if score >= self.settings.retriever_min_score
]
if not unique_results:
    # Fall through to local retrieval / web search
    raise _NoRelevantResults()
```

**Fix 3: Add source labels to context chunks**

In the `answer()`, `answer_stream()`, and `answer_stream_async()` methods, label each chunk with its source filename so the LLM knows provenance:

```python
# BEFORE (e.g., line 142-145 in answer())
context_chunks = [doc.page_content for doc in docs]
context = "\n\n".join(context_chunks)

# AFTER
context_chunks = []
for doc in docs:
    filename = doc.metadata.get("filename", "unknown")
    context_chunks.append(f"[Source: {filename}]\n{doc.page_content}")
context = "\n\n---\n\n".join(context_chunks)
```

**Fix 4: Smarter citation — only cite docs that influenced the answer**

```python
# BEFORE _annotate_citations (line 119-137) — cites ALL retrieved docs blindly

# AFTER — only cite docs with textual evidence of being used
def _annotate_citations(self, answer_text: str, docs: list) -> tuple[str, list[dict]]:
    answer_lower = answer_text.lower()
    source_map: list[dict] = []
    for doc in docs:
        # Check if key content from this chunk appears in the answer
        content_words = set(re.findall(r'\b\w{4,}\b', doc.page_content.lower()))
        answer_words = set(re.findall(r'\b\w{4,}\b', answer_lower))
        overlap = len(content_words & answer_words)
        # Only cite if meaningful word overlap exists
        if overlap >= 3:
            source_id = doc.metadata.get("id", str(id(doc)))[:12]
            filename = doc.metadata.get("filename", "unknown")
            if source_id not in {s["id"] for s in source_map}:
                source_map.append({"id": source_id, "filename": filename})
    if not source_map:
        return answer_text, source_map
    refs = "\n\n📚 **References**\n"
    for i, s in enumerate(source_map, 1):
        refs += f"\n[{i}] `{s['id']}` — {s['filename']}"
    return answer_text + refs, source_map
```

---

#### [MODIFY] [config.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/config.py)

**Changes:**

| Setting | Old Default | New Default | Reason |
|---|---|---|---|
| `MAX_OUTPUT_TOKENS` | `400` | `1200` | Answers truncated mid-sentence |
| `INTERNET_FALLBACK_ENABLED` | `true` | `false` | Web results override correct Pinecone data |
| New: `RETRIEVER_MIN_SCORE` | — | `0.40` | Filter out irrelevant chunks |

```python
# Add new field to Settings dataclass:
retriever_min_score: float  # renamed/reused for vector search, not just local

# Update defaults in from_env():
max_output_tokens=int(os.getenv("MAX_OUTPUT_TOKENS", "1200")),  # was "400"
internet_fallback_enabled=os.getenv("INTERNET_FALLBACK_ENABLED", "false").lower() == "true",  # was "true"
retriever_min_score=float(os.getenv("RETRIEVER_MIN_SCORE", "0.40")),  # new
```

> [!NOTE]
> `RETRIEVER_MIN_SCORE` replaces the semantics of `LOCAL_RETRIEVAL_MIN_SCORE` for the Pinecone path. The local retrieval already has its own `local_retrieval_min_score` setting. We'll add `retriever_min_score` as a new field for the vector store path.

---

### Phase 2: History & UI Fixes (Multi-turn degradation)

---

#### [MODIFY] [ui_gradio.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/ui_gradio.py)

**Fix 1: Strip UI artifacts before saving assistant messages to SQLite**

The `bot()` function saves the complete formatted message (with 🟢/🟡/🔴 emojis, `📚 References`, and follow-up chips) into SQLite history. On subsequent turns, this polluted history is fed to the LLM.

```python
# Add helper function:
def _strip_ui_artifacts(text: str) -> str:
    """Remove confidence badges, references, and follow-up chips before saving to history."""
    # Remove 📚 References block and everything after it
    refs_idx = text.find("📚")
    if refs_idx != -1:
        text = text[:refs_idx]
    # Remove confidence emojis
    for emoji in ["🟢", "🟡", "🔴", "🌐"]:
        text = text.replace(emoji, "")
    return text.strip()

# In bot(), before saving to SQLite:
clean_answer = _strip_ui_artifacts(full_answer)
chat_history_mgr.add_message(conv_id, "assistant", clean_answer)
```

**Fix 2: Remove duplicate source block**

When `_user_requested_sources(message)` is true, `bot()` appends a second `Sources:` section even though `_annotate_citations()` already added `📚 References`. Remove the redundant append.

---

### Phase 3: Minor Quality Improvements

---

#### [MODIFY] [ingest.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/ingest.py)

**Improve PPT extraction** — prepend slide titles to text blocks so chunked content retains context.

**Improve text splitter separators** — add markdown-aware separators (`\n## `, `\n### `, `\n|`) so tables and sections aren't split across chunks.

---

#### [MODIFY] [local_retrieval.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/local_retrieval.py)

**Fix fuzzy score** — compare question against individual sentences rather than a 2000-char prefix, so the score is meaningful.

---

#### [MODIFY] [vectorstore.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/vectorstore.py)

**Remove FAISS placeholder pollution** — delete the `"initialization placeholder"` document after creating a new FAISS index.

---

## Verification Plan

### Regression Test Queries

After all changes, these queries MUST return correct answers:

| # | Query | Expected Answer | Pass Criteria |
|---|---|---|---|
| 1 | "Who is the chairperson of IEEE BSU?" | "Mohamed Sharaf" (Season 10) | Name matches exactly |
| 2 | "Who are the board of the branch?" | ALL people: Leadership (Mohamed Sharaf, Amr Hassan, Sahar Ehab, Mohamed Medhat, Sultan Ahmed, Mohamed Elshishtawy) + Technical Heads/Vices (Yousef Koriem, Aya Khaled, Ahmed El-Banna, Lekaa Reda, Ahmed Gamal, Mohammed Siddiq, Sleem Hashem, Ahmed Mohammed Abdel-Kareem, + their vices) + Operational Heads/Vices (Amr Gamal, Basmala Mohamed, Ali Wasel, Rowaida Baher, Mazen Hany, + their vices) | All names from all 3 sections present |
| 3 | "Who is the high board?" | ONLY the 6: Mohamed Sharaf, Amr Hassan, Sahar Ehab, Mohamed Medhat, Sultan Ahmed, Mohamed Elshishtawy | Exactly 6 people, no committee heads |
| 4 | "Who made this chatbot?" | "Yousef Koriem, Nada Haimn, and Ahmed Moataz" | All 3 names, NO mention of "Google" |

### Additional Edge Cases

| # | Query | Expected Behavior |
|---|---|---|
| 5 | "What is machine learning?" | General knowledge answer (allowed — not branch-specific) |
| 6 | "When is the next IEEE event?" | "I don't have that information" (unless a date is in context) |
| 7 | "Who is the AI head?" | "Yousef Koriem" with vice heads Nada Haimn and Ahmed Moataz |

### Automated Tests

```bash
cd /home/bluefox/IEEE/IEEE-AI-Chatbot
python -m pytest tests/ -v
bash scripts/diagnose_retrieval.sh
```

---

## Implementation Order

| Step | File | What | Effort |
|---|---|---|---|
| 1 | [config.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/config.py) | Change defaults: `MAX_OUTPUT_TOKENS=1200`, `INTERNET_FALLBACK_ENABLED=false`, add `RETRIEVER_MIN_SCORE=0.40` | 5 min |
| 2 | [prompts.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/prompts.py) | Rewrite system prompt & no-context instruction | 10 min |
| 3 | [chat.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/chat.py) | Delete duplicate search block, add min score filter, add source labels, fix citations | 20 min |
| 4 | [ui_gradio.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/ui_gradio.py) | Strip UI artifacts from history, remove duplicate sources | 15 min |
| 5 | [ingest.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/ingest.py) | PPT extraction fix, markdown-aware separators | 10 min |
| 6 | [local_retrieval.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/local_retrieval.py) | Fix fuzzy score calculation | 5 min |
| 7 | [vectorstore.py](file:///wsl.localhost/Ubuntu/home/bluefox/IEEE/IEEE-AI-Chatbot/src/ieee_ai_chatbot/vectorstore.py) | Remove FAISS placeholder pollution | 5 min |
| 8 | Run tests & verify with 3 regression queries | | 10 min |

**Total estimated time: ~80 minutes**
