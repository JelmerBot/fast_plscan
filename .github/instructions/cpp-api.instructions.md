---
description: "Use when writing, editing, or reviewing C++ code in src/fast_plscan/_api/. Covers nanobind binding patterns, numpy array-like input handling for sklearn pickling support, GIL release/acquire conventions, OpenMP parallelism, and array type aliases."
applyTo: "src/fast_plscan/_api/**"
---

# C++ Extension (`_api`) Guidelines

Docstring updates also follow `documentation.instructions.md`.

## Internal API and ABI Policy

The C++ bindings, ABI, and internal interfaces are implementation details. They may be refactored, renamed, split, or reordered freely, provided the calling Python code is updated in the same change.

## Arrays

Use the aliases and helpers in `array.h` consistently: `array_ref` / `ndarray_ref` for arguments, `to_view()` / `row_view()` to get `std::span`s (never raw `.data()` when a span works), and `new_array<T>` / `new_buffer<T>` for outputs (ownership via `nb::capsule`, no manual `new`/`delete`).

## GIL

Compute functions release the GIL with `nb::gil_scoped_release guard{};` as the **first statement**, after Python arguments are resolved. The GIL is **never re-acquired**: Python callbacks (e.g. distance functions from `get_dist`) exist only for testing metrics against sklearn and are never passed into GIL-released compute functions. Parallel kernels use pure C++ functors resolved at compile time.

## Memory Ownership: Owning Class / WriteView / View

Every module defines `FooWriteView` (mutable spans, passed into compute functions), `FooView` (const spans for reading other modules' data), `Foo` (owning `array_ref<T const>` fields backed by capsules, lives on the Python side), and `FooCapsule` (the capsules needed to build `Foo` from a `FooWriteView`). `SpaceTree` is the exception: sklearn/numpy builds it on the Python side, so it has only a `SpaceTreeView`.

Lifecycle: `Foo::allocate(size)` → fill the `FooWriteView` (GIL released) → construct `Foo` from `(view, capsule, actual_size)` → return by value.

Consumer functions take a `FooView` (call `.view()` at the call site), never the owning type. Ownership always stays on the Python side.

## Numpy Array-Like Inputs for Sklearn Pickling

Sklearn pickling can restore fitted attributes as `np.memmap`, which nanobind cannot cast to `array_ref<T>`. Call `numpy.asarray()` on every array argument in `__init__` before `nb::cast<...>(…, false)`. The `false` disables implicit copies, so the object must not outlive the source array.

Every class stored as a fitted sklearn attribute **must** implement `__iter__` (tuple unpacking) and `__reduce__` (pickling). Expose read-only array fields with `nb::rv_policy::reference`.

## OpenMP

- Use `#pragma omp parallel for default(none) shared(...)` and list every variable explicitly.
- Loops must build with MSVC's OpenMP, which is limited to older standards.
- Suppress clang-format on pragma lines: `// clang-format off` on the line above and `// clang-format on` as a trailing comment on the pragma line.

## Bindings

Each logical module has its own `add_*_bindings(nb::module_ &m)` in `bindings.cpp`, called in order from `NB_MODULE`. Docstrings are raw string literals in NumPy style.

## Metric Dispatch

Metric dispatch is one contract shared by bindings, tree query, and distance kernels.

- Keep one canonical mapping from Python metric names to internal identifiers.
- If dispatch depends on enum order or lookup-table position, document it at the declaration and update dependent tables together.
- Constrain template specializations with concepts so KDTree/BallTree compatibility is checked at compile time.
- When adding a metric, update Python exposure, identifier mapping, compatibility guards, and tests in one change.
