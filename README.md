# rivet-blas-sys

This crate provides low-level Rust FFI bindings to CBLAS (C interface to BLAS),
optional LAPACKE (C interface to LAPACK) and Intel oneMKL Inspector-Executor Sparse BLAS.

## Features

Backend features describe complete native link configurations. Enable exactly one
configuration feature; do not combine backend, ABI, static, or threading
features. The default is `openblas-dynamic-lp64`.

- OpenBLAS: `openblas-{dynamic,static}-{ilp64,lp64}`.
- Threaded OpenBLAS on Linux: `openblas-{dynamic,static}-{ilp64,lp64}-{pthread,openmp}`.
- Bundled OpenBLAS: `openblas-static-lp64-bundle` (static LP64).
- FlexiBLAS: `flexiblas-dynamic-{ilp64,lp64}` (dynamic linking only).
- Intel oneMKL: `mkl-{dynamic,static}-{ilp64,lp64}-{gomp,iomp,seq,tbb}`.
- Intel oneMKL SDL: `mkl-sdl` (the oneAPI SDL runtime configuration, using the
  default LP64 ordinary ABI).
- Netlib: `netlib-{dynamic,static}-lp64`.
- Apple Accelerate: `accelerate` (macOS LP64).

FlexiBLAS is supported only on Linux. Intel oneMKL is supported only on
Windows and Linux.

Ordinary `CBlasInt`, `LapackInt` and `MklInt` share `blas_types::BlasInt`.
The selected configuration determines its width (32 bits for LP64, 64 bits
for ILP64). `CBlasIndex` remains pointer-sized and `LapackCInt` remains a C `int`.
Intel MKL's explicit 64-bit symbols are exposed separately under
`cblas_level_one_mkl_64`, `cblas_level_two_mkl_64`, and
`cblas_level_three_mkl_64`, and always use `MKL_INT64`/`MKL_UINT64`.

Backend-specific extensions are kept out of the common modules:

- `cblas_level_one_mkl` and `cblas_level_three_mkl` contain Intel MKL-only APIs.
- `cblas_level_one_openblas` and `cblas_level_three_openblas` contain
  OpenBLAS/FlexiBLAS extensions.
- `cblas::openblas` contains OpenBLAS-only thread controls, also in `cblas::prelude`.
- `mkl::sparse` contains ordinary Inspector-Executor Sparse BLAS APIs.
- `mkl::sparse_64` contains actual `mkl_sparse_*_64` symbols, using 64-bit indices
  independently of the ordinary ABI. These bindings were validated against
  oneMKL 2026.2; using them requires a version exporting the selected symbols.

The non-standard `cblas_*geadd` extension has backend- and version-specific
ABIs. See [OpenBLAS GEADD ABI compatibility](#openblas-geadd-abi-compatibility).

An `openblas-*` configuration links OpenBLAS, while a `flexiblas-*`
configuration links FlexiBLAS. Do not use `--all-features` for a normal build,
because configuration features are intentionally mutually exclusive.

When selecting another backend, disable the defaults explicitly, for example:

```bash
cargo test --no-default-features -F mkl-dynamic-ilp64-seq
cargo test --no-default-features -F mkl-dynamic-lp64-iomp
cargo test --no-default-features -F flexiblas-dynamic-ilp64
cargo test --no-default-features -F openblas-dynamic-lp64
```

## LAPACKE

Enable the optional `lapacke` feature alongside one backend configuration.
Import `rivet_blas_sys::lapacke::*` for the ordinary C interfaces from
[Reference LAPACK 3.12.1](https://github.com/Reference-LAPACK/lapack/tree/v3.12.1/LAPACKE).
The module covers 1,260 high-level routines, their 1,260 `_work` counterparts,
`ilaver` and the two NaN-check controls. Examples include

| Operation | Representative LAPACKE families |
| --- | --- |
| General, positive definite and indefinite solves | `gesv`, `posv`, `sysv`, `hesv`, `trtrs`, `trtri` |
| Banded, packed and tridiagonal solves | `gbsv`, `pbsv`, `ppsv`, `gtsv`, `ptsv` |
| Least squares and rank estimation | `gels`, `gelsd`, `gelss`, `gelsy` |
| QR, LQ, QL, RQ and application of Q | `geqrf`, `geqp3`, `gelqf`, `geqlf`, `gerqf`, `ormqr`, `unmqr` |
| Eigenvalues and Schur forms | `geev`, `ggev`, `syevr`, `heevr`, `sygv`, `hegv`, `gees`, `gges` |
| Singular value decomposition | `gesvd`, `gesdd`, `gesvdx`, `ggsvd3` |
| Refinement, conditioning and utilities | `gerfs`, `porfs`, `gecon`, `pocon`, `lange`, `lacpy`, `laset` |

Use a system OpenBLAS, FlexiBLAS or oneMKL build exporting the ordinary
`LAPACKE_*` symbols for the selected ABI. Netlib also requires matching
`lapacke.pc` and `lapack.pc`. Accelerate and the bundled BLAS-only OpenBLAS
configuration cannot be combined with this feature.

Availability depends on the linked library. For example, local OpenBLAS 0.3.29
and FlexiBLAS builds omit the extended `*svxx` and `*rfsx` interfaces. FlexiBLAS
also omits `lagge`, `laghe`, `lagsy`, `latms` and the nine high-level symbols
missing from the reference header. The tested oneMKL 2026.2 LP64 library
omits `lassq`. Its SDL also omits the `gedmd` and `gedmdq` families.
The high-level `ctrsyl3`
and eight `gedmd`/`gedmdq` routines come from the 3.12.1 C implementations
because their declarations are missing from the reference header. Check
exports before using optional symbols. Unused declarations require no linkage.

`LapackInt` follows the backend integer width. Layouts and NaN-check flags
use `LapackCInt` (C `int`) even on ILP64. Pass options as `LapackChar`, for
example `b'N' as LapackChar`. Real scalars use `LapackFloat` and `LapackDouble`.
Use `LAPACK_ROW_MAJOR` or `LAPACK_COL_MAJOR` and specify strides in elements.
Complex arrays use `LapackComplexFloat` or `LapackComplexDouble`. Pivots are
one-based. Check the returned status before reading outputs. Some functions
return real values directly. Schur callbacks return `LapackLogical` and must
never unwind. High-level routines allocate workspace internally. With `_work`,
supply the documented scratch buffers. For routines supporting queries, pass
`lwork = -1`, read the requested length and allocate before the second call.
Row-major conversion can still allocate. See the
[workspace and callback tests](tests/test_lapacke.rs). The
[solve example](examples/lapacke_solve.rs) demonstrates in-place updates.

```bash
cargo run -F lapacke --example lapacke_solve
cargo test -F lapacke --test test_lapacke
cargo test --no-default-features -F mkl-dynamic-ilp64-seq,lapacke --test test_lapacke
cargo bench -F lapacke --bench cblas -- lapacke
```

### Regeneration and ABI audit

The [generated declarations](src/lapacke/generated.rs) and their reference
documentation are checked in with [upstream notices](src/lapacke/LICENSE).
Normal builds need neither Python nor LAPACK sources. To reproduce them, use
an unpacked LAPACK v3.12.1 source tree. Omit `--check` to regenerate.
The optional Linux audit compiles C function pointer assignments against the
installed header with GCC or Clang. It checks signatures and layouts independently
of runtime symbol availability.

```bash
python3 scripts/generate-lapacke.py /path/to/lapack-3.12.1 --check
LAPACKE_INCLUDE_DIR=/usr/include/openblas cargo test -F lapacke --test test_lapacke_header -- --ignored
LAPACKE_INCLUDE_DIR=/usr/include/openblas cargo test --no-default-features -F openblas-dynamic-ilp64,lapacke --test test_lapacke_header -- --ignored
```

For MKL, use the directory containing `mkl_lapacke.h` and an MKL configuration.
The audit accounts for oneMKL 2026.2's mutable TSQR T argument and missing
`lassq` declarations. SDL tests can use `MKL_THREADING_LAYER=SEQUENTIAL` when
the Intel OpenMP runtime is unavailable.

## Intel oneMKL Sparse BLAS

Use `rivet_blas_sys::mkl::prelude::*` for ordinary Sparse BLAS declarations and
types, or import `mkl::sparse_64` explicitly for suffixed entry points. No
additional feature is needed beyond a complete MKL configuration.

The bindings cover all four scalar precisions (`s`, `d`, `c`, `z`) for CSR,
CSC, COO, and BSR creation/export; copy, format conversion, ordering, value
updates, workload hints and optimization; matrix-vector/matrix multiplication,
triangular solves, addition, and sparse matrix products, including staged
`sp2m`. Supported format/operation combinations depend on MKL. In particular,
`update_values` currently supports only full BSR updates with null index arrays;
use `set_value` to change a single existing entry. Legacy deprecated sparse
Level 2/3 interfaces and sparse solvers are not included.

All calls are unsafe. Creation borrows the input arrays: keep them alive at
stable addresses while the handle references them. Ordering and value updates
can mutate those arrays. Export returns borrowed pointers, never ownership;
do not free them or use them after their backing storage changes or is destroyed.
Destroy each successfully created result handle exactly once. Use a single ABI
for a handle's entire lifetime, including analysis, export, and destruction.
Full BSR `update_values` can retain the replacement array pointer; keep that
array alive at a stable address while the handle references it. `copy` currently
creates an independent deep copy of the entire matrix and ignores its descriptor.

`MklInt` follows the selected LP64/ILP64 interface; `MklInt64` always uses 64 bits.
Sparse descriptors and enums are distinct from CBLAS enums. Complex scalars
use `#[repr(C)]` `MklComplex8`/`MklComplex16` structures passed by value.

**SDL ABI correction:** `mkl-sdl` now uses 32-bit ordinary integers to match
MKL's default LP64 interface, replacing this crate's earlier ILP64 mapping.
Keep `MKL_INTERFACE_LAYER` unset or set to `LP64` when using ordinary SDL calls;
do not switch the process runtime to ILP64. Migrate callers needing 64-bit
ordinary indices to an explicit `mkl-*-ilp64-*` configuration, or use the
separate `*_64` APIs with 64-bit arrays and handles.

For Linux, expose the matching pkg-config profile and runtime libraries:

```bash
export PKG_CONFIG_PATH=/opt/intel/oneapi/mkl/latest/lib/pkgconfig
export LD_LIBRARY_PATH="/opt/intel/oneapi/mkl/latest/lib:/opt/intel/oneapi/compiler/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cargo test --no-default-features -F mkl-dynamic-lp64-seq --test test_mkl_sparse
cargo test --no-default-features -F mkl-dynamic-ilp64-seq --test test_mkl_sparse
# Optional Linux audit of all 158 C signatures, layouts, and enum values (GCC/Clang).
MKL_INCLUDE_DIR=/opt/intel/oneapi/mkl/latest/include \
  cargo test --no-default-features -F mkl-dynamic-lp64-seq --test test_mkl_sparse_header -- --ignored
MKL_INCLUDE_DIR=/opt/intel/oneapi/mkl/latest/include \
  cargo test --no-default-features -F mkl-dynamic-ilp64-seq --test test_mkl_sparse_header -- --ignored
cargo run --release --no-default-features -F mkl-dynamic-lp64-seq --example mkl_sparse
cargo bench --no-default-features -F mkl-dynamic-lp64-seq --bench cblas -- mkl/sparse
```

The sparse tests use independent Rust dense reference calculations for all four
precisions in both interfaces, covering all bound symbols, transposes, layouts,
padding, descriptors, format round trips, staged products, and handle lifetimes.
The opt-in header audit compiles C static assertions without adding a C compiler
requirement to normal builds. Set `CC` to a GCC-compatible compiler if needed.
The sparse benchmark measures repeated execution after inspector optimization.
See the [Intel Sparse BLAS reference](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/inspector-executor-sparse-blas-routines.html)
for supported operations and format restrictions.

## Supported Platforms

The test matrix uses Fedora 44 on Linux, macOS 26 Tahoe, and Windows 11.

The Fedora 44 local test environment uses these backend versions:

| Backend | Version |
| :------ | :------ |
| FlexiBLAS | 3.5.0 |
| OpenBLAS | 0.3.29 |
| Intel oneMKL | 2026.2.0 |

The local macOS test environment uses these backend versions:

| Backend | Version |
| :------ | :------ |
| Accelerate | 1.11 |
| OpenBLAS | 0.3.34 |

| BLAS        | Windows | Linux | macOS |
| :-----------| :------: | :----: | :----: |
| `intel-mkl` |   ✅    |  ✅   |       |
| `openblas`  |   ✅    |  ✅   |  ✅   |
| `flexiblas` |         |  ✅   |       |
| `netlib`    |         |  ✅   |       |
| `accelerate`|         |       |  ✅   |

On Fedora 44, Netlib LP64 passed the BLAS and LAPACKE tests through dynamic
FlexiBLAS with `FLEXIBLAS=NETLIB`. Static linking remains unverified.

## Usage

```bash
# Default: OpenBLAS dynamic LP64
cargo build

# macOS with OpenBLAS (requires pkg-config)
cargo build --no-default-features -F openblas-dynamic-lp64

# Linux with explicit FlexiBLAS (requires pkg-config)
cargo build --no-default-features -F flexiblas-dynamic-ilp64

# Linux with Intel MKL
cargo build --no-default-features -F mkl-dynamic-ilp64-seq

# Linux OpenBLAS static-link smoke test (requires an ABI-matching .pc and .a)
cargo run --release --no-default-features \
  --features openblas-static-ilp64 --example static_openblas

# Linux Intel MKL static-link smoke test (requires the MKL pkg-config profile)
cargo run --release --no-default-features \
  --features mkl-static-ilp64-iomp --example static_mkl

# Windows with Intel MKL (requires the matching pkg-config profile)
cargo build --no-default-features -F mkl-dynamic-lp64-iomp

# Windows with OpenBLAS (requires vcpkg)
cargo build --no-default-features -F openblas-dynamic-lp64

# Run example
cargo run --release --example mat_blas

# Run common Level 1/2/3 examples
cargo run --release --example blas_levels

# Run OpenBLAS/FlexiBLAS extensions
cargo run --release --example openblas_extensions

# Run Intel MKL explicit 64-bit APIs
cargo run --release --no-default-features -F mkl-dynamic-ilp64-seq --example mkl_64

# Run Intel MKL ordinary and explicit 64-bit Sparse BLAS
cargo run --release --no-default-features -F mkl-dynamic-lp64-seq --example mkl_sparse

# Run Criterion benchmarks
cargo bench --bench cblas

# The static smoke tests above are also available through just.
just static-openblas
just static-mkl

# Locally render all backend API pages like docs.rs
DOCS_RS=1 RUSTDOCFLAGS="--cfg docsrs" cargo doc --no-deps --all-features
```

docs.rs uses a documentation-only all-feature configuration so feature-gated
MKL, MKL `_64`, and OpenBLAS/FlexiBLAS modules are visible together. This mode
does not represent a valid link configuration; normal builds still require
exactly one ABI and one backend.

## Requirements

| Platform | BLAS | Requirements |
| :--------| :----| :------------ |
| macOS | Accelerate | None (built-in) |
| macOS | OpenBLAS | Install via Homebrew: `brew install openblas` |
| Linux | Intel MKL | Expose the selected `mkl-*.pc` profile through `pkg-config` |
| Linux | OpenBLAS | Install an ABI-matching OpenBLAS static archive and `.pc` file |
| Linux | FlexiBLAS | Install ABI-matching FlexiBLAS shared libraries and a `.pc` file |
| Windows | Intel MKL | Expose the selected `mkl-*.pc` profile through `pkg-config` |
| Windows | OpenBLAS | Install via vcpkg: `vcpkg install openblas:x64-windows` |




## OpenBLAS GEADD ABI compatibility

OpenBLAS GEADD changed its C ABI in 0.3.34: `cblas_{s,d,c,z}geadd` gained
`trans_a` and `trans_c` arguments after `layout`. The build script inspects all
four declarations in the discovered `cblas.h`; if no header is readable, it
uses the pkg-config version (0.3.34 is the boundary). Unknown or inconsistent
header signatures fail the build. FlexiBLAS keeps the non-transposing ABI.
Headers and libraries must come from the same installation. docs.rs shows the
new OpenBLAS signature; builds with older OpenBLAS expose the old signature.
The internal `rivet_blas_geadd_transpose` cfg is local to this crate and its
tests/examples, not automatically propagated to dependent crates. Applications
must use the signature matching their selected installation. Detection does
not execute target binaries and can be used when cross-compiling.

## Bundled OpenBLAS

```toml
[dependencies]
rivet-blas-sys = { version = "0.1.4", default-features = false, features = ["openblas-static-lp64-bundle"] }
```

```bash
cargo test --no-default-features -F openblas-static-lp64-bundle
cargo run --no-default-features -F openblas-static-lp64-bundle --example static_openblas
```

`openblas-static-lp64-bundle` selects the static LP64 configuration.
The build script downloads the
[official OpenBLAS 0.3.34 source release](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.34),
verifies its SHA-256 digest, and builds a static CBLAS library under Cargo's
build output directory. It reuses the completed build on subsequent builds
with the same output directory. It uses the bundled header to select the
two-transpose GEADD ABI and bypasses pkg-config and vcpkg.

Native x86-64 and AArch64 builds on Linux, macOS, and Windows MSVC require
`curl`, CMake, and the platform C/C++ toolchain with a CMake build generator.
A fresh build requires network access to GitHub. The build excludes LAPACK
and uses no Fortran compiler. The official release provides Windows binary
packages. This feature uses the source archive across its supported platforms.

## Fedora pkg-config profiles

Generate user-local profiles for serial OpenBLAS (`openblas.pc` and
`openblas64.pc`), LP64 Netlib BLAS (`blas.pc` and its alias `netlib.pc`),
LAPACK (`lapack.pc`) and LAPACKE (`lapacke.pc`).

```bash
sudo dnf install openblas-devel openblas-serial openblas-serial64
sudo dnf install flexiblas-devel flexiblas-netlib
# Optional static OpenBLAS dependencies
sudo dnf install openblas-static gcc-gfortran
python3 scripts/fedora-blas-pc.py
export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --libs --static openblas64
pkg-config --libs --cflags blas lapack lapacke
FLEXIBLAS=NETLIB cargo test --no-default-features -F netlib-dynamic-lp64,lapacke
cargo run --release --no-default-features -F openblas-static-ilp64 --example static_openblas
```

The default `--netlib-provider auto` prefers standalone `libblas.so`,
`liblapack.so` and `liblapacke.so`. If the set is incomplete, the script
checks whether FlexiBLAS can load NETLIB. If neither provider is installed,
it skips the Netlib and LAPACK profiles. Select `standalone` or `flexiblas`
explicitly to require that provider.

FlexiBLAS profiles depend on `flexiblas.pc` and support dynamic linking only.
Set `FLEXIBLAS=NETLIB` when running programs to select Netlib. Otherwise the
dispatcher chooses its configured backend. The script leaves system and
user backend settings unchanged. Use `--skip-openblas` to add these four
profiles to an existing OpenBLAS setup. Use `--netlib-provider none` for
OpenBLAS alone.

By default the script checks the OpenBLAS runtime ABI and selects the single-threaded libraries
`libopenblas` and `libopenblas64`. It adds `OPENBLAS_USE64BITINT` to the ILP64
C compiler flags and records the Fortran, math, and pthread dependencies for
static linking. It does not make the entire executable static. Use
`--output-dir PATH` for another destination, or `--force` to regenerate existing
profiles. It does not modify system files or install packages.

### Threaded system OpenBLAS on Linux

Features without a threading suffix keep the system library's threading model.
The explicit profiles use these pkg-config names for both linking and GEADD
detection. They require unsuffixed CBLAS symbols and matching headers.

| Feature suffix | LP64 | ILP64 | Thread count |
| --- | --- | --- | --- |
| `-pthread` | `openblasp` | `openblasp64` | `OPENBLAS_NUM_THREADS` |
| `-openmp` | `openblaso` | `openblaso64` | `OMP_NUM_THREADS` |

On Fedora, add either pair of profiles independently to an existing setup.
The generator checks the integer ABI and threading model of each shared library.
Use `--openblas-threading all` for all six profiles in a fresh directory.

```bash
sudo dnf install openblas-devel openblas-threads openblas-threads64 openblas-openmp openblas-openmp64
python3 scripts/fedora-blas-pc.py --netlib-provider none --openblas-threading pthread
python3 scripts/fedora-blas-pc.py --netlib-provider none --openblas-threading openmp
export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
OPENBLAS_NUM_THREADS=4 cargo run --no-default-features -F openblas-dynamic-lp64-pthread --example openblas_extensions
OMP_NUM_THREADS=4 cargo run --no-default-features -F openblas-static-ilp64-openmp --example static_openblas
OMP_NUM_THREADS=4 cargo bench --no-default-features -F openblas-dynamic-lp64-openmp --bench cblas -- level3/dgemm/512
```

Static profiles require the archives and Fortran dependencies listed above.
Fedora's static OpenMP profile also links the GNU OpenMP runtime dynamically.
`openblas_get_parallel()` reports serial (0), pthread (1) or OpenMP (2).
Use `openblas_get_num_threads()` to query the count and
`openblas_set_num_threads(n)` before concurrent work to request a positive
count. Both ABIs use C `int` for these controls. Small operations may use fewer threads.

### Compare OpenBLAS thread counts

With all three Linux dynamic LP64 profiles installed, run the comparison
from the repository root on an otherwise idle machine.

```bash
just bench-openblas                    # serial, pthread and OpenMP at 1 and 4 threads
just bench-openblas 8                  # change the multithreaded count
python3 scripts/bench-openblas.py --threads 2 4 8
```

The script runs each configuration in a fresh process. It checks the runtime
model and configured thread count before timing, so the `openblas` profile
must provide a serial build. Both threaded builds also run with one thread.
Criterion measures row-major square DGEMM at N = 128, 512 and 1024, with
allocation and a result check outside the timed loop. Each case uses a 0.5 s
warm-up and 20 samples with a 1 s measurement target.

The summary reports median milliseconds per call, GFLOP/s using 2N³ operations,
and serial median divided by each median. Values above 1× indicate a speedup.
The script uses temporary Criterion directories to preserve existing baselines.

## License
This Rust bindings library is licensed under the MIT or Apache-2.0 license, at your option.

Note: This project only provides bindings to the following libraries:
- Intel MKL (Intel® oneAPI Math Kernel Library) — proprietary license: https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html
- OpenBLAS — BSD 3-Clause license: https://github.com/xianyi/OpenBLAS/blob/develop/LICENSE
- Netlib BLAS — public domain
- Apple Accelerate — proprietary license: https://developer.apple.com/documentation/accelerate

You must comply with the licenses of these libraries when using this crate.

[intel mkl]: https://software.intel.com/en-us/mkl
[openblas]: https://github.com/OpenMathLib/OpenBLAS
[netlib]: http://www.netlib.org/blas/
