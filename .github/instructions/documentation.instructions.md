---
description: "Use when writing, editing, or reviewing documentation, docstrings, or API reference content. Covers Sphinx structure in docs/, NumPy-style docstrings, autosummary pages, and tutorial notebooks."
applyTo: "docs/**, src/fast_plscan/*.py, src/fast_plscan/**/*.py, src/fast_plscan/_api/**"
---

# Documentation Guidelines

Docs have three layers that must stay consistent: source docstrings (Python and nanobind bindings), `docs/*.rst` for static content without code examples, and `docs/*.ipynb` notebooks for tutorials.

- Docstrings are NumPy style. Update them in the same change as any behavior, default, or output-schema change, together with affected docs pages and notebooks. Do not defer doc updates to a follow-up.
- Notebooks are not executed during the docs build (`nbsphinx_execute = "never"`), so commit them with outputs rendered.
- Notebooks use only the public API (`from fast_plscan import PLSCAN` and the functional APIs) and data under `docs/data/`.
- API reference pages come from autosummary; only make sure new public symbols are reachable from it.
- When removing a public feature, run `make clean` in `docs/` to clear stale autosummary pages, then validate with a local `make html`.
