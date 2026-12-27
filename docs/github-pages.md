# GitHub Pages & Organization Forks

These docs are built with **MkDocs Material** and deployed automatically by `.github/workflows/docs.yml`.

## Enable GitHub Pages (One-Time Setup)

1. Open the repository on GitHub.
2. Go to **Settings → Pages**.
3. Under **Build and deployment**, set **Source** to **GitHub Actions**.
4. Push any change to `docs/**`, `mkdocs.yml`, or `.github/workflows/docs.yml` (or run the workflow manually from the **Actions** tab via `workflow_dispatch`).

The site is automatically published at:

```text
https://<owner>.github.io/<repo-name>/
```

## Preview Locally

Install the `docs` dependency group and start the live-reloading server:

```bash
uv sync --group docs
python -m mkdocs serve
```

Verify there are no broken links or config errors before pushing:

```bash
python -m mkdocs build --strict
```

Build output goes to `site/` (gitignored). Generated code skeletons under `docs/sketches/` and local doc folders (`docs/pdf/`, `docs/ppt/`, `docs/doc/`) are excluded from the site via `exclude_docs` in `mkdocs.yml`.

## Hosting Docs on an Organization Fork

The documentation setup uses dynamic URLs so both the upstream repository and any fork build and deploy with **zero manual edits**:

1. **Dynamic URLs in CI:** `.github/workflows/docs.yml` sets `MKDOCS_SITE_URL`, `MKDOCS_REPO_URL`, and `MKDOCS_REPO_NAME` automatically from `${{ github.repository_owner }}` and `${{ github.repository }}`.
2. **Relative internal links:** All cross-page links inside `docs/*.md` are relative Markdown links, so navigation works regardless of owner or repo name.
   - Upstream: `https://yousefkoriem.github.io/IEEE-AI-Chatbot/`
   - Organization fork: `https://cics-benisuef-ieee.github.io/IEEE-AI-Chatbot/`
3. **Set up GitHub Pages on the `cics-benisuef-ieee` fork:**
   1. Fork `yousefkoriem/IEEE-AI-Chatbot` into `https://github.com/cics-benisuef-ieee`.
   2. Open the fork's **Actions** tab and enable workflows (GitHub disables Actions by default on newly created forks).
   3. Go to **Settings → Pages** in the fork and set **Source** to **GitHub Actions**.
   4. Run **Actions → Deploy Docs to GitHub Pages → Run workflow** once to publish immediately; afterward, syncing `main` from upstream automatically redeploys the fork's Pages site whenever docs change.

!!! tip "Optional secondary local remote"
    To keep `origin` pointing at `yousefkoriem/IEEE-AI-Chatbot` while also having quick access to the organization fork locally:
    ```bash
    git remote add org https://github.com/cics-benisuef-ieee/IEEE-AI-Chatbot.git
    ```
