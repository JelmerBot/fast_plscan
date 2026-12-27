# fast-plscan — Project Guidelines

fast-plscan implements a density-based clustering algorithm based on HDBSCAN*. A Python layer (`src/fast_plscan/`) orchestrates the pipeline and a C++ nanobind/OpenMP extension (`src/fast_plscan/_api/`) performs the core conversions.

Pipeline: mutual-reachability MST/forest → linkage tree → condensed tree → leaf tree → persistence trace → selected clusters and labels/probabilities.

## Index invariants

These are not obvious from the code and are shared by all pipeline stages:

- Points are `0..num_points-1`. Linkage merge nodes are `num_points + row_index`, in MST distance order.
- Condensed cluster labels start at `num_points`, which doubles as the phantom root label (forest support). `child < num_points` is a point row; otherwise it is a cluster-segment row. `cluster_rows` holds the row indices of cluster-segment rows.
- Leaf segment index is `condensed_label - num_points`. Segment `0` is the phantom root.
- Selected clusters are leaf segment indices (`uint32`). Output labels are dense `0..k-1`.
- Unseen points never create tree nodes: they inherit topology via their nearest fitted mutual-reachability neighbor. Points whose neighbor is noise stay `-1` with probability `0`.
- `all_points_membership_vectors` with custom labels re-derives the selected segments from label-to-segment membership.

## Build and Test

Install for development (requires CMake ≥ 3.18, a C++23 compiler with OpenMP, and `uv`). Repeat the second command only when C++ files change; Python changes apply immediately:

```sh
uv sync --only-dev
uv pip install --no-build-isolation -ve . \
    --config-settings cmake.build-type=Debug
```

Coverage build (Windows needs the LLVM toolset via `-T ClangCL`). It installs a separate instrumented build and leaves the non-isolated build intact:

```sh
# Linux / macOS
uv pip install -ve . --config-settings cmake.args="-DPLSCAN_COVERAGE=ON;-DCMAKE_BUILD_TYPE=Debug"
# Windows (PowerShell)
uv pip install -ve . --config-settings cmake.args="-DPLSCAN_COVERAGE=ON;-DCMAKE_BUILD_TYPE=Debug;-T ClangCL"
```

Run tests with `uv run --no-sync pytest .` if the `.venv` is not active.

## Agent Instructions

Judge proposed changes against these conventions and the detailed rules below. Push back on changes that violate conventions or hurt maintainability.

- Preserve user-facing Python API behavior by default. Internal C++ interfaces may evolve with coordinated Python updates.
- Keep code, docs, and tests cohesive: behavior changes update docstrings/docs and tests in the same change.
- Instructions describe durable patterns and invariants, not transient implementation details.

Detailed rules (scoped by `applyTo` frontmatter):

- C++ extension: [.github/instructions/cpp-api.instructions.md](.github/instructions/cpp-api.instructions.md)
- Python API: [.github/instructions/python-api.instructions.md](.github/instructions/python-api.instructions.md)
- Documentation: [.github/instructions/documentation.instructions.md](.github/instructions/documentation.instructions.md)
- Tests: [.github/instructions/tests.instructions.md](.github/instructions/tests.instructions.md)
