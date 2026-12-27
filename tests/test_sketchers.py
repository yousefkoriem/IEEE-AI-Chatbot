"""Tests for the FileSketcher and RepoSketcher scripts."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import repo_sketcher
from file_sketcher import render_markdown, sketch_file


PYTHON_FIXTURE = '''"""Module summary."""

import os
from .config import Settings

MAX_RETRIES = 3
ROOT = os.path.join("a", "b")


class Worker(BaseWorker):
    """Does work."""

    def run(self, value: int = 1) -> str:
        """Run once."""
        return str(value)


async def main(path, *, verbose=False):
    """Entrypoint."""
    return path
'''


def test_python_outline_captures_signatures_and_lines(tmp_path):
    target = tmp_path / "worker.py"
    target.write_text(PYTHON_FIXTURE, encoding="utf-8")

    data = sketch_file(target)

    assert data["kind"] == "python"
    assert data["docstring"] == "Module summary."
    assert "os" in data["imports"]
    assert ".config -> Settings" in data["imports"]
    assert any(item["name"] == "MAX_RETRIES" for item in data["constants"])
    root_constant = next(item for item in data["constants"] if item["name"] == "ROOT")
    assert "0x" not in root_constant["value"]

    worker = next(item for item in data["symbols"] if item["name"] == "Worker")
    assert worker["kind"] == "class"
    assert worker["bases"] == ["BaseWorker"]
    assert worker["line"] == 10
    method = worker["methods"][0]
    assert method["name"] == "run"
    assert method["line"] == 13
    assert "value: int=1" in method["signature"]
    assert "-> str" in method["signature"]

    main = next(item for item in data["symbols"] if item["name"] == "main")
    assert main["async"] is True
    assert "verbose" in main["signature"]


def test_markdown_render_does_not_dump_source(tmp_path):
    target = tmp_path / "worker.py"
    target.write_text(PYTHON_FIXTURE, encoding="utf-8")

    rendered = render_markdown(sketch_file(target))

    assert "# Skeleton:" in rendered
    assert "def run" in rendered
    assert "return str(value)" not in rendered


def test_markdown_outline_ignores_code_fences(tmp_path):
    target = tmp_path / "guide.md"
    target.write_text(
        "# Title\n\n## Real section\n\n```md\n# not a heading\n```\n\n### Deep\n",
        encoding="utf-8",
    )

    data = sketch_file(target)

    assert [heading["text"] for heading in data["headings"]] == ["Title", "Real section", "Deep"]
    assert [heading["level"] for heading in data["headings"]] == [1, 2, 3]


def test_structured_config_outlines(tmp_path):
    toml_file = tmp_path / "pyproject.toml"
    toml_file.write_text(
        '[project]\nname = "demo"\n\n[dependency-groups]\ndev = ["pytest"]\n',
        encoding="utf-8",
    )
    toml = sketch_file(toml_file)
    assert toml["kind"] == "toml"
    assert "project" in [section["name"] for section in toml["sections"]]
    assert any(key["path"] == "name" for key in toml["keys"])

    json_file = tmp_path / "data.json"
    json_file.write_text('{\n  "alpha": 1,\n  "nested": {"beta": 2}\n}\n', encoding="utf-8")
    json_data = sketch_file(json_file)
    assert json_data["kind"] == "json"
    assert any(key["path"] == "alpha" for key in json_data["keys"])

    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><title>Demo</title><script src=\"app.js\"></script></head>"
        "<body><h1>Hello</h1></body></html>",
        encoding="utf-8",
    )
    html = sketch_file(html_file)
    assert html["docstring"] == "Demo"
    assert html["headings"][0]["text"] == "Hello"
    assert "app.js" in html["assets"]


def test_requirements_and_env_omit_values(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("# runtime\ngradio==6.20.0\nfastapi>=0.115\n", encoding="utf-8")
    data = sketch_file(requirements)
    assert [item["name"] for item in data["packages"]] == ["gradio==6.20.0", "fastapi>=0.115"]

    env_file = tmp_path / ".env.example"
    env_file.write_text("GOOGLE_API_KEY=\nPINECONE_API_KEY=secret-value\n", encoding="utf-8")
    env = sketch_file(env_file)
    assert env["kind"] == "env"
    assert [item["name"] for item in env["keys"]] == ["GOOGLE_API_KEY", "PINECONE_API_KEY"]
    rendered = render_markdown(env)
    assert "secret-value" not in rendered


def test_parse_errors_are_reported(tmp_path):
    target = tmp_path / "broken.py"
    target.write_text("def broken(:\n", encoding="utf-8")
    data = sketch_file(target)
    assert "parse_error" in data


def test_repo_collection_excludes_secrets_and_generated_dirs(tmp_path):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "pkg" / "config.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "src" / "pkg" / "chat.py").write_text(
        "from .config import VALUE\n\n\ndef answer():\n    return VALUE\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("GOOGLE_API_KEY=super-secret\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "docs" / "sketches").mkdir(parents=True)
    (tmp_path / "docs" / "sketches" / "repo.md").write_text("generated\n", encoding="utf-8")
    (tmp_path / "evaluation" / "results").mkdir(parents=True)
    (tmp_path / "evaluation" / "results" / "run.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.md").write_text("# Notes\n", encoding="utf-8")

    files = dict(repo_sketcher.collect_files(tmp_path))
    paths = set(files)

    assert "src/pkg/chat.py" in paths
    assert "src/pkg/config.py" in paths
    assert "notes.md" in paths
    assert ".env" not in paths
    assert ".venv/ignored.py" not in paths
    assert "docs/sketches/repo.md" not in paths
    assert "evaluation/results/run.json" not in paths

    graph = repo_sketcher.build_import_graph(list(files.items()))
    assert graph["src/pkg/chat.py"] == ["src/pkg/config.py"]


def test_build_outputs_is_deterministic_and_checkable(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "mod.py").write_text('"""Mod."""\n\nVALUE = 1\n', encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n\nText.\n", encoding="utf-8")

    first = repo_sketcher.build_outputs(tmp_path)
    second = repo_sketcher.build_outputs(tmp_path)
    assert first == second
    assert "repo.md" in first
    assert "files/pkg/mod.py.md" in first
    assert "pkg/mod.py" in first["repo.md"]

    out_dir = tmp_path / "docs" / "sketches"
    repo_sketcher._write_outputs(out_dir, first)
    assert repo_sketcher._check_outputs(out_dir, first) == []

    stale = out_dir / "files" / "pkg" / "mod.py.md"
    stale.write_text("manual edit\n", encoding="utf-8")
    assert repo_sketcher._check_outputs(out_dir, first) == ["stale: files/pkg/mod.py.md"]

    repo_sketcher._write_outputs(out_dir, first)
    assert repo_sketcher._check_outputs(out_dir, first) == []


def test_repo_sketch_of_live_package_contains_entrypoints():
    root = repo_sketcher.DEFAULT_ROOT
    files = dict(repo_sketcher.collect_files(root))
    assert "app.py" in files
    assert "src/ieee_ai_chatbot/chat.py" in files
    assert files["src/ieee_ai_chatbot/config.py"]["docstring"] == ""

    rendered = repo_sketcher.build_outputs(root)["repo.md"]
    assert "`app.py`" in rendered
    assert "src/ieee_ai_chatbot/chat.py" in rendered
    assert "super-secret" not in rendered
    assert "<repo-root>" not in rendered
    assert repo_sketcher.build_outputs(root) == repo_sketcher.build_outputs(root)
