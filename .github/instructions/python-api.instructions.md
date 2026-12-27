---
description: "Use when writing, editing, or reviewing Python code in src/fast_plscan/. Covers the public vs internal API boundary, sklearn estimator conventions, prediction helpers, parameter and input validation patterns, input preprocessing pipeline, and C++ assumptions about inputs."
applyTo: "src/fast_plscan/*.py"
---

# Python API Guidelines

Docstring updates also follow `documentation.instructions.md`.

## Public vs Internal API

Public API is the `__all__` of `__init__.py` plus public modules and packages under `src/fast_plscan/`. Underscore-prefixed modules (e.g. `_helpers.py`) are private. The C++ extension `_api` is entirely internal and reached only through the Python layers; it contains no Python logic.

`get_distance_callback` is public for testing only: it lets callers check the C++ metrics against `sklearn.metrics.pairwise_distances`. It is not wired into any compute path.

## Layering

- `sklearn.py` owns all user-facing parameter validation, input dispatch, and thread management.
- `api.py` functions accept already-validated inputs and delegate to `_api`.
- `persistence_trace_`, `leaf_tree_`, and `condensed_tree_` wrap C++ objects in `plots.*` classes rather than returning them raw. `single_linkage_tree_` and `minimum_spanning_tree_` return `np.column_stack` arrays in scipy linkage format.
- Cross-parameter checks (e.g. `min_cluster_size >= min_samples`, `metric_kws`) run manually after `_validate_params()` and raise `InvalidParameterError`.

## C++ Assumptions About Inputs

C++ receives only validated, converted data; the Python layer guarantees these preconditions.

**Path A: internal kNN** (feature input, `metric != "precomputed"`):

- Explicit self-loop in the first column
- Rows sorted by ascending distance
- Distances non-negative
- Indices in `[0, n)`

**Path B: precomputed graph** (`metric == "precomputed"`: kNN tuple, dense matrix, or CSR):

- No explicit self-loops or explicit zeros
- Distances positive
- Indices in `[0, n)`
- Rows sorted by ascending distance

A precomputed MST tuple `(edges, num_points)` bypasses kNN/CSR preprocessing. Only edge shape and value checks run before building `SpanningTree`.

### Preprocessing per path

1. Feature input: validate features, build and query the space tree, compute core distances from the internal kNN, compute the mutual-reachability spanning tree, sort edges by distance.
2. Precomputed graph: validate, normalize to canonical CSR dtypes, drop self-loops and explicit zeros, compute core distances with the no-self-loop rank convention, compute the mutual-reachability graph and spanning forest, sort edges by distance.
3. Precomputed MST tuple: validate invariants and use directly as the sorted tree.

## Type Annotations

Annotate array parameters and returns with numpy shape and dtype, e.g. `np.ndarray[tuple[int, int], np.dtype[np.float32]]`. Type sparse matrices as scipy `csr_array`, not `csr_matrix`.
