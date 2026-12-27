#!/usr/bin/env python3
"""RepoSketcher — generate a compact repo map plus one Markdown skeleton per file.

Usage:
    python scripts/repo_sketcher.py --write     # write docs/sketches/repo.md + files/**
    python scripts/repo_sketcher.py --check     # fail if skeletons are stale
    python scripts/repo_sketcher.py --stdout    # preview repo.md

Skeletons are committed so agents can read a few hundred lines instead of the
full source. Regenerate after adding, moving, renaming, or structurally editing
files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

try:  # runnable both as a script and via import
    from file_sketcher import render_json, render_markdown, sketch_file
except ImportError:  # pragma: no cover - direct file loading fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from file_sketcher import render_json, render_markdown, sketch_file

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = "docs/sketches"
MAX_FILE_BYTES = 300_000

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".idea",
    "node_modules",
    ".gradio",
    "site",
}
EXCLUDED_PREFIXES = ("docs/sketches/", "evaluation/results/")
EXCLUDED_FILES = {
    ".env",
    "uv.lock",
    "LICENSE",
    "chat_history.db",
    "?memory?",
}
EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".pdf",
    ".zip",
    ".gz",
    ".woff",
    ".woff2",
}

ENTRYPOINTS = {
    "app.py": "HF Spaces entrypoint: Gradio UI plus the REST router on port 7860 (shared AppContainer)",
    "app_api.py": "Optional standalone FastAPI server on port 8000 (dev/CI)",
    "src/ieee_ai_chatbot/container.py": "Composition Root wiring shared repos, services, and active agent",
    "src/ieee_ai_chatbot/interfaces/api/router.py": "REST router/application factory (/api/v1 endpoints)",
    "src/ieee_ai_chatbot/interfaces/ui/app.py": "Modular Gradio UI composition root (5 tabs + DocWatcher)",
    "src/ieee_ai_chatbot/core/config.py": "Environment-backed Settings and validation",
    "src/ieee_ai_chatbot/agents/factory.py": "AgentFactory selecting RAGAgent ('rag') or ToolCallingRAGAgent ('tool')",
    "src/ieee_ai_chatbot/rag/ingestion.py": "IngestionService for files, raw text, and website crawling",
}


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------

def _is_excluded(rel: str, name: str, size: int, max_file_bytes: int) -> bool:
    if name in EXCLUDED_FILES:
        return True
    if rel.startswith(EXCLUDED_PREFIXES):
        return True
    if any(part in EXCLUDED_DIRS for part in rel.split("/")[:-1]):
        return True
    if Path(name).suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if size > max_file_bytes:
        return True
    return False


def collect_files(root: Path, max_file_bytes: int = MAX_FILE_BYTES) -> list[tuple[str, dict[str, Any]]]:
    """Return (repo-relative path, file sketch) for every included text file."""
    compiled: list[tuple[str, dict[str, Any]]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name for name in dirnames
            if name not in EXCLUDED_DIRS and name != ".git"
        )
        current = Path(dirpath)
        for filename in sorted(filenames):
            path = current / filename
            rel = path.relative_to(root).as_posix()
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if _is_excluded(rel, filename, size, max_file_bytes):
                continue
            try:
                data = sketch_file(path)
            except (OSError, ValueError, UnicodeError):
                continue
            data["path"] = rel
            compiled.append((rel, data))
    return compiled


# ---------------------------------------------------------------------------
# Import graph
# ---------------------------------------------------------------------------

def _module_name(rel: str) -> str:
    if not rel.endswith(".py"):
        return ""
    name = rel[:-3]
    if name.endswith("/__init__"):
        name = name[: -len("/__init__")]
    module = name.replace("/", ".")
    if module.startswith("src."):
        module = module[4:]
    return module


def _resolve_imports(rel: str, data: dict[str, Any], module_map: dict[str, str]) -> set[str]:
    edges: set[str] = set()
    current = _module_name(rel)
    if not current:
        return edges
    is_package = rel.endswith("__init__.py")
    package_parts = current.split(".") if is_package else current.split(".")[:-1]

    for raw in data.get("imports", []):
        module_part, _, names_part = raw.partition(" -> ")
        imported_names = [n.strip() for n in names_part.split(",") if n.strip()]
        if module_part.startswith("."):
            level = len(module_part) - len(module_part.lstrip("."))
            module = module_part[level:]
            base = package_parts[: len(package_parts) - (level - 1)] if level > 1 else package_parts
            target = ".".join(base + ([module] if module else []))
        else:
            target = module_part
        candidates = [target]
        for imported in imported_names:
            candidates.append(f"{target}.{imported}" if target else imported)
        for candidate in candidates:
            if candidate in module_map and module_map[candidate] != rel:
                edges.add(module_map[candidate])
                break
    return edges


def build_import_graph(files: list[tuple[str, dict[str, Any]]]) -> dict[str, list[str]]:
    module_map = {_module_name(rel): rel for rel, _ in files if rel.endswith(".py")}
    graph: dict[str, list[str]] = {}
    for rel, data in files:
        if not rel.endswith(".py"):
            continue
        targets = sorted(_resolve_imports(rel, data, module_map))
        if targets:
            graph[rel] = targets
    return graph


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _purpose(data: dict[str, Any]) -> str:
    if data.get("docstring"):
        return data["docstring"]
    kind = data.get("kind")
    if kind == "markdown" and data.get("headings"):
        return data["headings"][0]["text"]
    if kind == "requirements":
        return "Python dependencies"
    if kind == "env":
        return "Environment variable template (values omitted)"
    if kind == "toml":
        return "TOML configuration"
    if kind == "shell":
        return "Shell script"
    if kind == "html":
        return "HTML document"
    if kind == "json":
        return "JSON document"
    return "—"


def _render_tree(files: list[tuple[str, dict[str, Any]]]) -> str:
    tree: dict[str, Any] = {}
    for rel, data in files:
        node = tree
        parts = rel.split("/")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = data["lines"]

    lines: list[str] = []

    def walk(node: dict[str, Any], prefix: str = "") -> None:
        dirs = sorted(key for key, value in node.items() if isinstance(value, dict))
        leaves = sorted(key for key, value in node.items() if not isinstance(value, dict))
        entries = [(d, True) for d in dirs] + [(f, False) for f in leaves]
        for index, (name, is_dir) in enumerate(entries):
            last = index == len(entries) - 1
            connector = "└── " if last else "├── "
            if is_dir:
                lines.append(f"{prefix}{connector}{name}/")
                walk(node[name], prefix + ("    " if last else "│   "))
            else:
                lines.append(f"{prefix}{connector}{name} ({node[name]} lines)")

    walk(tree)
    return "\n".join(lines)


def _render_entrypoints(files: list[tuple[str, dict[str, Any]]]) -> list[str]:
    present = {rel for rel, _ in files}
    rows = [(path, role) for path, role in ENTRYPOINTS.items() if path in present]
    if not rows:
        return []
    lines = ["## Entrypoints", "", "| Path | Role |", "|---|---|"]
    lines.extend(f"| `{path}` | {role} |" for path, role in rows)
    lines.append("")
    return lines


def _render_boundaries(files: list[tuple[str, dict[str, Any]]]) -> list[str]:
    present = {rel for rel, _ in files}
    lines: list[str] = ["## Package boundaries", ""]
    if any(path.startswith("src/ieee_ai_chatbot/") for path in present):
        lines.append(
            "- `src/ieee_ai_chatbot/` — unified layered app (`core/`, `storage/`, `rag/`, `agents/`, `services/`, `interfaces/`) imported by `app.py` / `app_api.py`, with thin top-level compatibility shims."
        )
    if "tests" in {rel.split("/")[0] for rel in present}:
        lines.append("- `tests/` — pytest unit/integration/validation/architecture suites; live and browser tests are opt-in.")
    if "scripts" in {rel.split("/")[0] for rel in present}:
        lines.append("- `scripts/` — maintenance CLIs (sketchers, A/B runner, live E2E launcher).")
    if "evaluation" in {rel.split("/")[0] for rel in present}:
        lines.append(
            "- `evaluation/` — eval datasets and runners (`ab_cases.json` / `ab_config.json` feed the live A/B runner)."
        )
    lines.append("")
    return lines


def render_repo_markdown(
    files: list[tuple[str, dict[str, Any]]],
    graph: dict[str, list[str]],
) -> str:
    lines: list[str] = [
        "# Repo skeleton",
        "",
        "> Generated by `scripts/repo_sketcher.py`. Do not edit by hand.",
        "> Regenerate: `python scripts/repo_sketcher.py --write` · Verify: `python scripts/repo_sketcher.py --check`",
        "",
        "## How to use this",
        "",
        "- Read this file for the map, entrypoints, package boundaries, and import graph.",
        "- Read `files/<repo-relative-path>.md` for one file's imports, signatures, and line numbers.",
        "- Open the real source only when implementing or debugging details.",
        "",
    ]
    lines.extend(_render_entrypoints(files))
    lines.extend(_render_boundaries(files))

    lines.extend(["## Layout", "", "```text", _render_tree(files), "```", ""])

    lines.extend([
        "## File index",
        "",
        "| Path | Kind | Lines | Purpose | Skeleton |",
        "|---|---|---:|---|---|",
    ])
    for rel, data in files:
        purpose = _purpose(data).replace("|", "\\|")
        if len(purpose) > 100:
            purpose = purpose[:99].rstrip() + "…"
        lines.append(
            f"| `{rel}` | {data['kind']} | {data['lines']} | {purpose} | [files/{rel}.md](files/{rel}.md) |"
        )
    lines.append("")

    lines.extend(["## Import graph", ""])
    if graph:
        for source in sorted(graph):
            targets = ", ".join(f"`{target}`" for target in graph[source])
            lines.append(f"- `{source}` → {targets}")
    else:
        lines.append("- No internal imports detected.")
    lines.append("")

    lines.extend([
        "## Excluded by policy",
        "",
        "`.env` and other secret files, `.git/`, `.venv/`, `__pycache__/`, lockfiles, databases, binaries, "
        "`docs/sketches/` itself, and `evaluation/results/` are never read or generated.",
        "",
        f"_Included files: {len(files)}. Generated skeletons: {len(files)}._",
    ])
    return "\n".join(lines) + "\n"


def render_repo_json(files: list[tuple[str, dict[str, Any]]], graph: dict[str, list[str]]) -> str:
    payload = {
        "files": [
            {
                "path": rel,
                "kind": data["kind"],
                "lines": data["lines"],
                "purpose": _purpose(data),
                "skeleton": f"files/{rel}.md",
            }
            for rel, data in files
        ],
        "import_graph": graph,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def build_outputs(
    root: Path = DEFAULT_ROOT,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> dict[str, str]:
    """Return relative path -> content for repo.md and every per-file skeleton."""
    files = collect_files(root, max_file_bytes=max_file_bytes)
    graph = build_import_graph(files)
    outputs = {"repo.md": render_repo_markdown(files, graph)}
    for rel, data in files:
        outputs[f"files/{rel}.md"] = render_markdown(data)
    return outputs


# ---------------------------------------------------------------------------
# Write / check
# ---------------------------------------------------------------------------

def _write_outputs(out_dir: Path, outputs: dict[str, str]) -> None:
    expected = set(outputs)
    for rel, content in outputs.items():
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")

    files_root = out_dir / "files"
    if files_root.exists():
        for existing in sorted(files_root.rglob("*.md")):
            rel = existing.relative_to(out_dir).as_posix()
            if rel not in expected:
                existing.unlink()
        for directory in sorted(files_root.rglob("*"), reverse=True):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()


def _check_outputs(out_dir: Path, outputs: dict[str, str]) -> list[str]:
    problems: list[str] = []
    for rel, expected in outputs.items():
        target = out_dir / rel
        if not target.exists():
            problems.append(f"missing: {rel}")
            continue
        actual = target.read_text(encoding="utf-8").replace("\r\n", "\n")
        if actual != expected:
            problems.append(f"stale: {rel}")

    files_root = out_dir / "files"
    if files_root.exists():
        for existing in sorted(files_root.rglob("*.md")):
            rel = existing.relative_to(out_dir).as_posix()
            if rel not in outputs:
                problems.append(f"orphaned: {rel}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or check repo/file skeletons.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-file-bytes", type=int, default=MAX_FILE_BYTES)
    parser.add_argument("--format", choices=("md", "json"), default="md")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Write repo.md and files/**")
    mode.add_argument("--check", action="store_true", help="Fail if skeletons are stale")
    mode.add_argument("--stdout", action="store_true", help="Print repo sketch to stdout")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if not root.exists():
        parser.error(f"root not found: {root}")
    out_dir = (args.out_dir or (root / DEFAULT_OUT_DIR)).resolve()

    outputs = build_outputs(root, max_file_bytes=args.max_file_bytes)
    if args.write:
        _write_outputs(out_dir, outputs)
        print(f"Wrote {len(outputs)} skeleton files to {out_dir}")
        return 0
    if args.check:
        problems = _check_outputs(out_dir, outputs)
        if problems:
            print("Skeletons are out of date:")
            for problem in problems:
                print(f"  {problem}")
            print("Run: python scripts/repo_sketcher.py --write")
            return 1
        print("Skeletons are up to date.")
        return 0

    if args.format == "json":
        files = collect_files(root, max_file_bytes=args.max_file_bytes)
        sys.stdout.write(render_repo_json(files, build_import_graph(files)))
    else:
        sys.stdout.write(outputs["repo.md"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
