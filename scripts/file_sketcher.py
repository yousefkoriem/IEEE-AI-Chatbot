#!/usr/bin/env python3
"""FileSketcher — emit a compact, model-readable outline of a single file.

Usage:
    python scripts/file_sketcher.py src/ieee_ai_chatbot/chat.py
    python scripts/file_sketcher.py pyproject.toml --format json
    python scripts/file_sketcher.py app.py --out docs/sketches/files/app.py.md

The output is intentionally structural: imports, constants, class/function
signatures, line numbers and truncated docstrings. It never dumps full source.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

MAX_DOCSTRING_CHARS = 200
MAX_CONSTANT_CHARS = 120
MAX_TEXT_PREVIEW_LINES = 12

PYTHON_SUFFIXES = {".py", ".pyi"}
MARKDOWN_SUFFIXES = {".md", ".markdown"}
JSON_SUFFIXES = {".json"}
YAML_SUFFIXES = {".yaml", ".yml"}
TOML_SUFFIXES = {".toml"}
SHELL_SUFFIXES = {".sh", ".bash", ".zsh"}
HTML_SUFFIXES = {".html", ".htm"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _one_line(text: str | None, limit: int = MAX_DOCSTRING_CHARS) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 1].rstrip() + "…"
    return cleaned


def _short_repr(value: Any, limit: int = MAX_CONSTANT_CHARS) -> str:
    try:
        text = repr(value)
    except Exception:
        text = "<unrepresentable>"
    text = re.sub(r"\s+", " ", text)
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def _format_arg_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(node.args)
    except Exception:
        args = "..."
    rendered = f"({args})"
    if node.returns is not None:
        try:
            rendered += f" -> {ast.unparse(node.returns)}"
        except Exception:
            rendered += " -> ..."
    return rendered


def _function_info(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    return {
        "kind": "method" if isinstance(node, ast.AsyncFunctionDef) else "function",
        "name": node.name,
        "signature": _format_arg_signature(node),
        "line": node.lineno,
        "async": isinstance(node, ast.AsyncFunctionDef),
        "decorators": [_decorator_name(d) for d in node.decorator_list],
        "docstring": _one_line(ast.get_docstring(node)),
    }


def _decorator_name(node: ast.expr) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "?"


def _class_info(node: ast.ClassDef) -> dict[str, Any]:
    bases: list[str] = []
    for base in node.bases:
        try:
            bases.append(ast.unparse(base))
        except Exception:
            bases.append("?")
    methods = [
        _function_info(child)
        for child in node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return {
        "kind": "class",
        "name": node.name,
        "bases": bases,
        "line": node.lineno,
        "decorators": [_decorator_name(d) for d in node.decorator_list],
        "docstring": _one_line(ast.get_docstring(node)),
        "methods": methods,
    }


def _constant_repr(node: ast.expr) -> str:
    if isinstance(node, ast.Constant):
        return _short_repr(node.value)
    try:
        return _short_repr(ast.unparse(node))
    except Exception:
        return "…"


def _import_name(node: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    module = "." * node.level + (node.module or "")
    imported = ", ".join(alias.name for alias in node.names)
    return [f"{module} -> {imported}"]


# ---------------------------------------------------------------------------
# Python outline
# ---------------------------------------------------------------------------

def sketch_python(source: str, max_docstring_chars: int = MAX_DOCSTRING_CHARS) -> dict[str, Any]:
    tree = ast.parse(source)
    docstring = _one_line(ast.get_docstring(tree), max_docstring_chars)

    imports: list[str] = []
    constants: list[dict[str, Any]] = []
    symbols: list[dict[str, Any]] = []

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.extend(_import_name(node))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants.append({
                        "name": target.id,
                        "line": node.lineno,
                        "value": _constant_repr(node.value),
                    })
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            constants.append({
                "name": node.target.id,
                "line": node.lineno,
                "value": _constant_repr(node.value),
            })
        elif isinstance(node, ast.ClassDef):
            symbols.append(_class_info(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info = _function_info(node)
            info["kind"] = "async function" if info["async"] else "function"
            symbols.append(info)

    return {
        "kind": "python",
        "docstring": docstring,
        "imports": imports,
        "constants": constants,
        "symbols": symbols,
    }


# ---------------------------------------------------------------------------
# Non-Python outlines
# ---------------------------------------------------------------------------

def _sketch_markdown(source: str) -> dict[str, Any]:
    headings: list[dict[str, Any]] = []
    in_fence = False
    for line_no, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            headings.append({
                "level": len(match.group(1)),
                "text": match.group(2),
                "line": line_no,
            })
    title = next((h["text"] for h in headings if h["level"] == 1), headings[0]["text"] if headings else "")
    return {"kind": "markdown", "docstring": title, "headings": headings}


def _sketch_json(source: str) -> dict[str, Any]:
    keys: list[dict[str, Any]] = []
    for line_no, line in enumerate(source.splitlines(), 1):
        match = re.match(r'^(\s*)"([^"]+)"\s*:', line)
        if match:
            keys.append({"path": match.group(2), "line": line_no, "depth": len(match.group(1)) // 2})
    return {"kind": "json", "docstring": "JSON document" if keys else "", "keys": keys}


def _sketch_yaml(source: str) -> dict[str, Any]:
    keys: list[dict[str, Any]] = []
    for line_no, line in enumerate(source.splitlines(), 1):
        match = re.match(r"^(\s*)([A-Za-z0-9_.-]+)\s*:", line)
        if match and not line.lstrip().startswith("#"):
            keys.append({"path": match.group(2), "line": line_no, "depth": len(match.group(1)) // 2})
    return {"kind": "yaml", "docstring": "YAML document" if keys else "", "keys": keys}


def _sketch_toml(source: str) -> dict[str, Any]:
    sections: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for line_no, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        section_match = re.match(r"^\[\[?([^\]]+)\]\]?$", stripped)
        if section_match:
            sections.append({"name": section_match.group(1), "line": line_no})
            continue
        key_match = re.match(r"^([A-Za-z0-9_.\"-]+)\s*=", stripped)
        if key_match:
            keys.append({"path": key_match.group(1).strip('"'), "line": line_no, "depth": 1})
    return {"kind": "toml", "docstring": "TOML configuration", "sections": sections, "keys": keys}


def _sketch_shell(source: str) -> dict[str, Any]:
    functions: list[dict[str, Any]] = []
    variables: list[dict[str, Any]] = []
    comments: list[dict[str, Any]] = []
    for line_no, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("#") and not stripped.startswith("#!"):
            comments.append({"text": stripped.lstrip("#").strip(), "line": line_no})
            continue
        function_match = re.match(r"^(?:function\s+)?([A-Za-z_][\w-]*)\s*\(\)\s*\{", stripped)
        if function_match:
            functions.append({"name": function_match.group(1), "line": line_no})
            continue
        variable_match = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=", stripped)
        if variable_match:
            variables.append({"name": variable_match.group(1), "line": line_no})
    return {
        "kind": "shell",
        "docstring": "Shell script",
        "functions": functions,
        "variables": variables,
        "comments": comments[:20],
    }


def _sketch_html(source: str) -> dict[str, Any]:
    title_match = re.search(r"<title[^>]*>(.*?)</title>", source, re.IGNORECASE | re.DOTALL)
    headings: list[dict[str, Any]] = []
    for match in re.finditer(r"<(h[1-6])[^>]*>(.*?)</\1>", source, re.IGNORECASE | re.DOTALL):
        line = source.count("\n", 0, match.start()) + 1
        headings.append({
            "level": int(match.group(1)[1]),
            "text": re.sub(r"<[^>]+>", "", match.group(2)).strip(),
            "line": line,
        })
    assets = [
        match.group(1)
        for match in re.finditer(r'<(?:script|link)[^>]+(?:src|href)="([^"]+)"', source, re.IGNORECASE)
    ]
    return {
        "kind": "html",
        "docstring": _one_line(title_match.group(1)) if title_match else "HTML document",
        "headings": headings,
        "assets": assets,
    }


def _sketch_requirements(source: str) -> dict[str, Any]:
    packages: list[dict[str, Any]] = []
    for line_no, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            continue
        packages.append({"name": stripped, "line": line_no})
    return {"kind": "requirements", "docstring": "Python dependencies", "packages": packages}


def _sketch_env(source: str) -> dict[str, Any]:
    keys: list[dict[str, Any]] = []
    for line_no, line in enumerate(source.splitlines(), 1):
        match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if match:
            keys.append({"name": match.group(1), "line": line_no})
    return {"kind": "env", "docstring": "Environment variable template (values omitted)", "keys": keys}


def _sketch_text(source: str) -> dict[str, Any]:
    non_empty = [(i, line.strip()) for i, line in enumerate(source.splitlines(), 1) if line.strip()]
    preview = [{"line": i, "text": _one_line(text, 120)} for i, text in non_empty[:MAX_TEXT_PREVIEW_LINES]]
    return {"kind": "text", "docstring": "", "preview": preview}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_kind(path: Path) -> str:
    name = path.name.lower()
    suffix = path.suffix.lower()
    if suffix in PYTHON_SUFFIXES:
        return "python"
    if suffix in MARKDOWN_SUFFIXES:
        return "markdown"
    if suffix in JSON_SUFFIXES:
        return "json"
    if suffix in YAML_SUFFIXES:
        return "yaml"
    if suffix in TOML_SUFFIXES:
        return "toml"
    if suffix in SHELL_SUFFIXES:
        return "shell"
    if suffix in HTML_SUFFIXES:
        return "html"
    if name.startswith("requirements") and name.endswith(".txt"):
        return "requirements"
    if name == ".env" or name.endswith(".env") and name != ".env.example":
        return "env"
    if name.startswith(".env.") or name == ".env.example":
        return "env"
    return "text"


def sketch_file(path: str | Path, max_docstring_chars: int = MAX_DOCSTRING_CHARS) -> dict[str, Any]:
    file_path = Path(path)
    source = file_path.read_text(encoding="utf-8", errors="replace")
    if "\x00" in source:
        raise ValueError(f"{file_path} looks binary")

    kind = detect_kind(file_path)
    if kind == "python":
        try:
            details = sketch_python(source, max_docstring_chars)
        except SyntaxError as exc:
            details = {
                "kind": "python",
                "docstring": "",
                "imports": [],
                "constants": [],
                "symbols": [],
                "parse_error": f"{exc.msg} (line {exc.lineno})",
            }
    elif kind == "markdown":
        details = _sketch_markdown(source)
    elif kind == "json":
        details = _sketch_json(source)
    elif kind == "yaml":
        details = _sketch_yaml(source)
    elif kind == "toml":
        details = _sketch_toml(source)
    elif kind == "shell":
        details = _sketch_shell(source)
    elif kind == "html":
        details = _sketch_html(source)
    elif kind == "requirements":
        details = _sketch_requirements(source)
    elif kind == "env":
        details = _sketch_env(source)
    else:
        details = _sketch_text(source)

    return {
        "path": file_path.as_posix(),
        "lines": len(source.splitlines()),
        "bytes": len(source.encode("utf-8")),
        **details,
    }


def _render_symbols(lines: list[str], symbols: list[dict[str, Any]], level: int = 2) -> None:
    for symbol in symbols:
        prefix = "#" * level
        if symbol["kind"] == "class":
            bases = f" ({', '.join(symbol['bases'])})" if symbol["bases"] else ""
            lines.append(f"{prefix} `class {symbol['name']}{bases}` — line {symbol['line']}")
            if symbol["docstring"]:
                lines.append(f"\n> {symbol['docstring']}\n")
            for method in symbol["methods"]:
                marker = "async def" if method["async"] else "def"
                depth = level + 1
                lines.append(
                    f"{'#' * depth} `{marker} {method['name']}{method['signature']}` — line {method['line']}"
                )
                if method["docstring"]:
                    lines.append(f"\n> {method['docstring']}\n")
        else:
            marker = "async def" if symbol["async"] else "def"
            lines.append(
                f"{prefix} `{marker} {symbol['name']}{symbol['signature']}` — line {symbol['line']}"
            )
            if symbol["docstring"]:
                lines.append(f"\n> {symbol['docstring']}\n")


def render_markdown(data: dict[str, Any]) -> str:
    rel = data["path"]
    lines: list[str] = [
        f"# Skeleton: `{rel}`",
        "",
        "> Generated by `scripts/file_sketcher.py`. Do not edit by hand.",
        "",
        f"- Kind: **{data['kind']}**",
        f"- Lines: {data['lines']}",
    ]
    if data.get("docstring"):
        lines.append(f"- Summary: {data['docstring']}")
    if data.get("parse_error"):
        lines.append(f"- Parse error: {data['parse_error']}")
    lines.append("")

    if data.get("imports"):
        lines.append("## Imports")
        lines.extend(f"- `{item}`" for item in data["imports"])
        lines.append("")

    if data.get("constants"):
        lines.append("## Constants")
        for item in data["constants"]:
            lines.append(f"- `{item['name']}` (line {item['line']}) = {item['value']}")
        lines.append("")

    if data.get("symbols"):
        lines.append("## Symbols")
        _render_symbols(lines, data["symbols"])
        lines.append("")

    if data.get("headings"):
        lines.append("## Headings")
        for item in data["headings"]:
            indent = "  " * max(item["level"] - 1, 0)
            lines.append(f"- {indent}{'#' * item['level']} {item['text']} (line {item['line']})")
        lines.append("")

    if data.get("keys"):
        lines.append("## Keys")
        for item in data["keys"]:
            depth = item.get("depth", 0)
            label = item.get("path") or item.get("name", "")
            lines.append(f"- `{'  ' * depth}{label}` (line {item['line']})")
        lines.append("")

    if data.get("sections"):
        lines.append("## Sections")
        for item in data["sections"]:
            lines.append(f"- `[{item['name']}]` (line {item['line']})")
        lines.append("")

    if data.get("packages"):
        lines.append("## Packages")
        lines.extend(f"- `{item['name']}` (line {item['line']})" for item in data["packages"])
        lines.append("")

    if data.get("functions") or data.get("variables") or data.get("comments"):
        lines.append("## Shell outline")
        for item in data.get("functions", []):
            lines.append(f"- function `{item['name']}()` (line {item['line']})")
        for item in data.get("variables", []):
            lines.append(f"- variable `{item['name']}` (line {item['line']})")
        for item in data.get("comments", []):
            lines.append(f"- line {item['line']}: {item['text']}")
        lines.append("")

    if data.get("assets"):
        lines.append("## Assets")
        lines.extend(f"- `{item}`" for item in data["assets"])
        lines.append("")

    if data.get("preview"):
        lines.append("## Preview")
        for item in data["preview"]:
            lines.append(f"- line {item['line']}: {item['text']}")
        lines.append("")

    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"


def render_json(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit a structural skeleton of a file.")
    parser.add_argument("path", help="File to sketch")
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--out", help="Write output to this file instead of stdout")
    parser.add_argument("--max-docstring-chars", type=int, default=MAX_DOCSTRING_CHARS)
    args = parser.parse_args(argv)

    target = Path(args.path)
    if not target.exists() or not target.is_file():
        parser.error(f"file not found: {target}")
    try:
        data = sketch_file(target, max_docstring_chars=args.max_docstring_chars)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    output = render_json(data) if args.format == "json" else render_markdown(data)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
