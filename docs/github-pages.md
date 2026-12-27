# GitHub Pages & Repository Transfer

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

## Repository Owner Transfer Checklist

The documentation setup is designed to survive repository ownership transfer with **zero manual link edits**:

1. **Dynamic URLs in CI:** `.github/workflows/docs.yml` sets `MKDOCS_SITE_URL`, `MKDOCS_REPO_URL`, and `MKDOCS_REPO_NAME` automatically from `${{ github.repository_owner }}` and `${{ github.repository }}`.
2. **Relative internal links:** All cross-page links inside `docs/*.md` are relative Markdown links, so navigation works regardless of owner or repo name.
3. **After transferring the repository on GitHub:**
   - Update your local git remote:
     ```bash
     git remote set-url origin https://github.com/<new-owner>/<repo-name>.git
     ```
   - Confirm **Settings → Pages → Source** is still set to **GitHub Actions**.
   - Trigger **Actions → Deploy Docs to GitHub Pages → Run workflow** once to rebuild with the new owner URL.
   - Optionally update the fallback defaults at the top of `mkdocs.yml` (used only for local builds when `MKDOCS_*` env vars are unset).

!!! note "GitHub handle characters"
    GitHub organization and user handles only allow alphanumeric characters and hyphens (not dots `.`). Whatever exact handle the new owner uses on GitHub, `.github/workflows/docs.yml` will automatically pick it up.
