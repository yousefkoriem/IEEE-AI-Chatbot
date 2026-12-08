"""General helper functions."""


def format_context(documents: list[dict], max_chars: int = 2000) -> str:
    """Format retrieved documents for the model, truncating to stay concise.

    Only includes source attribution and truncated text snippets —
    the model should synthesize, not dump.
    """
    if not documents:
        return "No relevant documents found."

    parts = []
    total = 0
    for i, doc in enumerate(documents, 1):
        text = str(doc.get("text", "")).strip()
        source = doc.get("source", "unknown")
        score = doc.get("score", 0)

        # Truncate individual doc to keep total reasonable
        remaining = max_chars - total
        if remaining <= 0:
            break
        snippet = text[:min(len(text), remaining, 500)]
        if len(text) > len(snippet):
            snippet += "..."

        parts.append(f"[{i}] (source: {source}, score: {score})\n{snippet}")
        total += len(snippet)

    return "\n\n".join(parts)
