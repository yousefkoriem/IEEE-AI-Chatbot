# Retrieval & Ingestion

## Retrieval Pipeline (`FallbackRetrievalChain`)

`RAGAgent` and `ToolCallingRAGAgent` both query a Chain of Responsibility pipeline in `src/ieee_ai_chatbot/rag/retrievers.py`:

```mermaid
flowchart LR
    Q[User Question] --> G{"Trivial Greeting?"}
    G -->|"Yes (0ms)"| EMPTY["Skip retrieval"]
    G -->|"No"| CACHE{"TTL Cache Hit?"}
    CACHE -->|"Yes (<1ms)"| OUT[RetrievalResult]
    CACHE -->|"No"| P["1. PineconeRetriever"]
    P -->|"Empty"| L["2. LocalFileRetriever"]
    L -->|"Empty"| W["3. WebSearchRetriever"]
    P -->|"Hits"| OUT
    L -->|"Hits"| OUT
    W -->|"Hits"| OUT
```

### Optimizations in `PineconeRetriever`

- **Greeting fast-path (`is_trivial_greeting`):** Skips embedding + Pinecone calls for short English/Arabic greetings and thanks (`hi`, `hello`, `thanks`, `مرحبا`, `السلام عليكم`, `شكرا`).
- **TTL LRU cache (`TTLCache`):** Thread-safe cache (256 entries, default `RETRIEVAL_CACHE_TTL_SECONDS=300`) keyed by normalized query string.
- **Query expansion (`expand_query`):** Expands branch terminology synonyms (`High Board` / `الهاي بورد` → `Leadership Board Chair Vice Chair Secretary Treasurer Web Master`, Arabic chair/committee terms) to maximize semantic recall.
- **Normalized deduplication:** Collapses duplicate chunk text before applying `RETRIEVER_K`.
- **Branch-source boost (`BRANCH_SOURCE_BOOST=0.12`):** Prioritizes branch-specific sources (`ieee_sb_team.md`, `ieee-mangment.vercel.app`, `Raw Text Input`, or text referencing Beni Suef) over generic external pages.
- **Feedback boosting:** Optionally adjusts chunk scores using thumbs-up/down aggregates from SQLite `chunk_feedback`.
- **Confidence thresholds:** Best score `>= 0.65` → `High`, `>= 0.55` → `Medium`, else `Low`.

## Document Extraction (`ExtractorRegistry`)

Registered extractors in `src/ieee_ai_chatbot/rag/extractors.py`:

| Extension(s) | Strategy Class | Backend |
|---|---|---|
| `.pdf` | `PdfExtractor` | `pypdf` |
| `.ppt`, `.pptx` | `PptxExtractor` | `python-pptx` |
| `.docx` | `DocxExtractor` | `python-docx` |
| `.doc` | `DocExtractor` | `unstructured` |
| `.md` | `MarkdownExtractor` | UTF-8 text |
| `.html` | `HtmlExtractor` | `BeautifulSoup` |

## Ingestion Service & Watcher

- **`IngestionService` (`src/ieee_ai_chatbot/rag/ingestion.py`):** Handles `ingest_files()`, `sync_local_docs()`, `ingest_website()` (same-domain BFS crawl), `ingest_url_list()`, and `ingest_text()`. Uses `RecursiveCharacterTextSplitter` with Markdown-aware separators (`\n## `, `\n### `, `\n\n`, `\n|`, `\n- `).
- **`ManifestStore` (`src/ieee_ai_chatbot/storage/manifest.py`):** Tracks SHA-256 content hashes and chunk IDs in `.rag_manifest.json` to skip unchanged files and delete stale chunks on update/removal.
- **`DocWatcher` (`src/ieee_ai_chatbot/rag/watcher.py`):** Watches `docs/pdf`, `docs/ppt`, and `docs/doc` with a 2-second debounce and triggers `sync_local_docs()`.
- **`KnowledgeBaseStatsService` (`src/ieee_ai_chatbot/rag/stats.py`):** Powers the Vectors/Admin tabs (source listing, chunk search, source deletion).

!!! tip "Updating the Team Structure Doc"
    When editing [Team Structure](ieee_sb_team.md), delete the old `ieee_sb_team.md` vector IDs from Pinecone before upserting the updated chunks to avoid duplicate entries.
