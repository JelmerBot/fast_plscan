---
description: "Use when writing, editing, or reviewing test code in tests/. Covers pytest conventions, fixture scoping, shared validation helpers in checks.py, metric parametrization sets, conftest structure, and plot regression testing."
applyTo: "tests/**"
---

# Testing Guidelines

## Threads

`conftest.py` sets `set_num_threads(1)` in `pytest_sessionstart` and restores `get_max_threads()` in `pytest_sessionfinish`. Never call `set_num_threads` inside individual tests.

## Fixtures

- Use the shared `conftest.py` fixtures as default inputs instead of generating ad-hoc data in tests. Each input family (features, precomputed distances, sparse graphs, kNN-style inputs, trees) has a canonical fixture set.
- Keep expensive datasets and derived artifacts session-scoped unless isolation requires otherwise.
- Keep generated data deterministic (fixed seeds) so results match across operating systems and CI.

## Metric sets

Parametrize metric tests with the classification sets in `conftest.py`. Keep boolean-only and numerical metrics separate, match the dataset type to the metric family, and exclude alias metrics unless the test checks alias handling.

## Shared checks

`checks.py` holds the `valid_*` helpers for all dtype, shape, and invariant assertions (`from .checks import *`). Never duplicate those assertions inline.

## Conventions

- Tests that pass mutable precomputed inputs (MST arrays, distance matrices, kNN arrays, CSR graphs) must assert the input is unchanged afterwards. Don't repeat this in tests focused on estimator properties or helpers.
- Error types: `InvalidParameterError` (from `sklearn.utils._param_validation`) for parameter constraints, `ValueError` for data shape or content, `NotFittedError` for post-fit methods before fitting.
- `check_estimator(PLSCAN(...))` runs once, unparametrized, in `test_sklearn.py`.

## Plot regression tests (`test_plots.py`)

Use `@image_comparison` with baselines in `tests/test_plots/baseline_images/`. If a baseline is missing, copy the generated image from `result_images/` into it. Failed tests leave the generated image in place. Plot tests call no `valid_*` helpers.

## `_api` access

Never import `fast_plscan._api` in `test_api.py` or `test_sklearn.py`. Direct access is limited to `test_internals.py` (low-level query and node-check functions), `checks.py` (`isinstance` checks), and `conftest.py` (thread control).
