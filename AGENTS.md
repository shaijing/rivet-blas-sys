# AGENTS.md

Guide for coding agents working on `rivet-blas-sys`, a low-level CBLAS, LAPACKE and
Intel oneMKL Inspector-Executor Sparse BLAS FFI crate. It provides unsafe
`extern "C"` declarations, not safe matrix abstractions.

## Repository map

- `Cargo.toml`, `build.rs`: features and the build script entry point.
- `build_support/config.rs`, `build_support/system.rs`: configuration selection
  and platform-specific native linking.
- `build_support/openblas.rs`: GEADD header/version ABI detection.
- `src/lib.rs`, `src/cblas/mod.rs`: public modules and prelude exports.
- `src/blas_types.rs`, `src/cblas/cblas_types.rs`: scalar aliases and CBLAS enums.
- `src/cblas/cblas_level_{one,two,three}.rs`: common BLAS declarations.
- `src/cblas/*_mkl.rs`, `*_mkl_64.rs`, `*_openblas.rs`: backend extensions.
- `src/lapacke.rs`: LAPACKE types, selectors and shared FFI contracts.
  Regenerate `src/lapacke/generated.rs` from Reference LAPACK 3.12.1 using
  `scripts/generate-lapacke.py`. Includes high-level and `_work` routines.
- `src/mkl/{types,sparse,sparse_64}.rs`: MKL Sparse types and declarations.
- `tests/`: ABI and numerical tests; `tests/support/mkl_sparse_*` contains
  shared sparse cases and independent dense references for all precisions.
- `tests/test_mkl_sparse_header.rs`: opt-in C header/layout audit.
- `examples/`, `benches/cblas.rs`: runnable examples and Criterion benchmarks.
- `scripts/fedora-blas-pc.py`: user-local Fedora OpenBLAS, Netlib BLAS,
  LAPACK and LAPACKE pkg-config files. FlexiBLAS profiles require
  `FLEXIBLAS=NETLIB` at runtime for Netlib and support dynamic linking only.

## Configuration and linking

The default is `openblas-dynamic-lp64`. Select exactly one complete native
configuration; use `--no-default-features -F <configuration>` for alternatives.
Do not use `--all-features` except for the documentation command below.
See `Cargo.toml` and README for the full feature matrix and setup commands.

- `lapacke` is additive. Use system OpenBLAS, FlexiBLAS or MKL with ordinary
  LAPACKE symbols, or Netlib with lapacke and lapack pkg-config files.
  Linux system OpenBLAS uses nm to check for LAPACKE_dgesv before linking a
  separate lapacke (LP64) or lapacke64 (ILP64) front end. Keep its link mode
  and ABI matched to OpenBLAS and reject FlexiBLAS redirects.
  Accelerate and the BLAS-only OpenBLAS bundle are incompatible.
- FlexiBLAS: Linux, dynamic linking only. MKL: Linux and Windows.
  Accelerate: macOS LP64 only. Netlib: LP64 only.
- OpenBLAS must never fall back to FlexiBLAS. Linux system features ending
  in `-pthread` use `openblasp[64]`, and `-openmp` use `openblaso[64]` for
  both linking and GEADD detection. Unsuffixed features keep system defaults.
  Generate profiles with `--openblas-threading serial|pthread|openmp|all`.
  Keep `cblas::openblas` controls OpenBLAS-only and use C int for both ABIs.
  Run `test_openblas_threads` for both threading models, ABIs and link modes.
- `openblas-static-lp64-bundle` builds the pinned, SHA-256-verified OpenBLAS
  GitHub source release under `OUT_DIR` and detects GEADD from its installed
  header. Enable it with `--no-default-features -F openblas-static-lp64-bundle`.
  The feature bypasses pkg-config and vcpkg.
- Linux uses pkg-config; MKL uses the exact selected profile, without requiring
  `MKLROOT`. Dynamic MKL also needs its runtime libraries on the loader path.
- Windows MSVC uses vcpkg or pkg-config for OpenBLAS; Windows GNU uses
  pkg-config. macOS supports pkg-config OpenBLAS/Netlib and Accelerate.
- `mkl-sdl` ordinary symbols are LP64: keep `MKL_INTERFACE_LAYER` unset or
  `LP64`. Use an ILP64 configuration or explicit `*_64` symbols for 64-bit indices.
- Sparse `*_64` symbols were validated on oneMKL 2026.2; require a library
  version exporting them.
- OpenBLAS GEADD gained two transpose arguments in 0.3.34. Detect the ABI from
  all four header declarations, falling back to the pkg-config version only
  when headers are unavailable. Reject unknown/inconsistent signatures.
  Headers and libraries must match. FlexiBLAS keeps the old GEADD signature
  and uses AXPBY to avoid forwarding it to incompatible runtime backends.
  Test both the default backend and NETLIB with FLEXIBLAS (LP64) and
  FLEXIBLAS64 (ILP64). docs.rs shows the new OpenBLAS signature. `rivet_blas_geadd_transpose` is not propagated to dependents.

When changing features or backends, update Cargo features, build validation and
linking, module exports, tests/examples/benchmarks, README, and this guide together.

## FFI conventions

- Keep common operations in common modules, MKL extensions in MKL modules,
  and OpenBLAS/FlexiBLAS extensions in OpenBLAS-named modules. A shared symbol
  name alone does not make an operation backend-independent.
- LAPACKE uses `LapackInt` for sizes, one-based pivots and status,
  `LapackCInt` for layouts and NaN-check flags, `LapackChar` for options,
  `LapackFloat` and `LapackDouble` for real scalars and typed interleaved
  complex buffers.
- Use `blas_types` for shared scalar aliases. The build configuration selects
  `BlasInt` through `rivet_blas_ilp64` for `CBlasInt`, `LapackInt` and `MklInt`.
  Ordinary CBLAS declarations use `CBlasInt`. Actual MKL suffixed `*_64` declarations
  use `MklCBlasInt64`/`MklCBlasIndex64`, independent of the ordinary ABI.
- CBLAS complex arguments use `CBlasVoid` pointers. Sparse uses typed complex
  pointers and by-value `MklComplex8`/`MklComplex16` scalars; `MklInt`/`MklInt64`
  select ordinary/explicit-64 integers. Do not substitute CBLAS enums for sparse
  enums with different values.
- Keep `mkl_sparse_*` in `src/mkl/`. Creation borrows user arrays; export borrows
  storage without transferring ownership. Document lifetimes and mutations,
  and keep each handle within one ABI, including destruction.
- Sparse `update_values` currently supports full BSR updates only and may retain
  the replacement pointer. Keep its array alive. `copy` ignores its descriptor
  and makes an independent deep copy. Do not add deprecated legacy Sparse
  Level 2/3 routines or unsupported header-only APIs.
- Every new public FFI function needs Rustdoc covering the operation/output
  equation, dimensions/layout/strides/leading dimensions, backend/ABI limits,
  and a `# Safety` section with pointer and storage preconditions.
- Prefer small module-level `no_run` examples with asserted results.

## Validation

Before handing off code changes, run:

```bash
cargo fmt --all
git diff --check
cargo check
cargo test
cargo check --examples
```

For backend-specific changes, also run the relevant backend tests, examples,
and `cargo doc --no-deps` with that configuration. See the README and docs/openblas.md for setup and static smoke tests.
Linux validation covers Fedora 45 (OpenBLAS 0.3.34 with built-in LAPACKE,
LP64 and ILP64) and Ubuntu 26.04 LTS (OpenBLAS 0.3.32 with separate LAPACKE
3.12.1, LP64). Fedora 44 used OpenBLAS 0.3.29 in earlier tests. Other test
platforms are macOS 26 Tahoe and Windows 11.

For module/cfg changes, verify all backend modules appear in:

```bash
DOCS_RS=1 RUSTDOCFLAGS="--cfg docsrs" cargo doc --no-deps --all-features
```

For LAPACKE changes, run `cargo test -F lapacke --test test_lapacke` and
`cargo run -F lapacke --example lapacke_solve` with LP64 and ILP64 backends.
On Linux, set `LAPACKE_INCLUDE_DIR` and run `--test test_lapacke_header -- --ignored`
as shown in docs/lapacke.md. Use /usr/include/openblas on Fedora 45 for both
ABIs and /usr/include on Ubuntu 26.04 for LP64. Check native symbol availability separately.

For sparse changes, run `test_mkl_sparse` under both LP64 and ILP64, plus SDL
and static configurations when installed. On Linux with GCC/Clang, also run
`test_mkl_sparse_header` under both ABIs with `MKL_INCLUDE_DIR` set and
`-- --ignored`. The audit is ignored by default so consumers need no C compiler
or headers for ordinary numerical tests.

Check `git status` for unintended changes; never add generated `target/` files.
