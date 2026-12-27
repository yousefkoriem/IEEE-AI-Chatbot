#!/usr/bin/env python3
"""Start a local server and run the opt-in live E2E tests against it.

Examples:
    python scripts/e2e_local.py --mode api --yes
    python scripts/e2e_local.py --mode both --yes

``api`` starts ``app_api.py`` on :8000, ``ui``/``both`` starts ``app.py`` on
:7860 (Gradio UI plus the embedded ``/api/v1`` router). Both need real
``GOOGLE_API_KEY`` / ``PINECONE_API_KEY`` and an indexed Pinecone namespace.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def _wait_for_health(base_url: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    candidates = (f"{base_url}/api/v1/health", f"{base_url}/health")
    while time.time() < deadline:
        for url in candidates:
            try:
                response = requests.get(url, timeout=10)
            except requests.RequestException:
                continue
            if response.status_code == 200:
                try:
                    if response.json().get("status") == "ok":
                        return True
                except ValueError:
                    continue
        time.sleep(3)
    return False


def _start(mode: str, port: int) -> tuple[subprocess.Popen, str]:
    env = os.environ.copy()
    if mode == "api":
        env["API_PORT"] = str(port)
        command = [sys.executable, str(ROOT / "app_api.py")]
        base_url = f"http://127.0.0.1:{port}"
    else:
        command = [sys.executable, str(ROOT / "app.py")]
        base_url = "http://127.0.0.1:7860"
    process = subprocess.Popen(command, cwd=ROOT, env=env)
    return process, base_url


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live E2E tests against a local server.")
    parser.add_argument("--mode", choices=("api", "ui", "both"), default="api")
    parser.add_argument("--port", type=int, default=8000, help="Port for --mode api (app.py uses 7860)")
    parser.add_argument("--timeout", type=float, default=180.0, help="Startup/health timeout in seconds")
    parser.add_argument("--yes", action="store_true", help="Actually start the server and run live tests")
    args = parser.parse_args(argv)

    if not args.yes:
        print("This starts a real server and makes live Gemini/Pinecone calls.")
        print(f"Re-run with --yes: python scripts/e2e_local.py --mode {args.mode} --yes")
        return 1

    process, base_url = _start(args.mode, args.port)
    try:
        print(f"Waiting for {base_url} (timeout {args.timeout:.0f}s)...")
        if not _wait_for_health(base_url, args.timeout):
            print("error: server did not become healthy", file=sys.stderr)
            return 1

        env = os.environ.copy()
        env["E2E_BASE_URL"] = base_url
        if args.mode in {"ui", "both"}:
            env["E2E_UI"] = "1"
        env["E2E_TIMEOUT"] = str(args.timeout)

        print(f"Running pytest tests/e2e -m live against {base_url}")
        targets = ["tests/e2e/test_ui_playwright.py"] if args.mode == "ui" else ["tests/e2e"]
        result = subprocess.run(
            [sys.executable, "-m", "pytest", *targets, "-m", "live", "-q"],
            cwd=ROOT,
            env=env,
        )
        return result.returncode
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
