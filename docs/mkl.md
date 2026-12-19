# Intel oneMKL

[Back to the configuration table](../README.md#features)

On Linux and Windows, expose the exact `mkl-*.pc` profile through pkg-config.
Dynamic builds also need the runtime libraries on the loader path.
For a standard Linux oneAPI installation, run the following from the crate root.

```bash
export PKG_CONFIG_PATH="/opt/intel/oneapi/mkl/latest/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="/opt/intel/oneapi/mkl/latest/lib:/opt/intel/oneapi/compiler/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cargo build --no-default-features -F mkl-dynamic-lp64-iomp
cargo run --release --no-default-features -F mkl-static-ilp64-iomp --example static_mkl
```

The static smoke test is also available as `just static-mkl`.

## Integer interfaces

Ordinary CBLAS and Sparse BLAS calls follow the selected LP64 or ILP64 ABI.
The `cblas_level_{one,two,three}_mkl_64` modules expose explicit 64-bit
symbols using `MKL_INT64` and `MKL_UINT64` under either ABI.
See the [64-bit CBLAS example](../examples/mkl_64.rs).

**SDL uses LP64 for ordinary calls.** Earlier crate versions mapped `mkl-sdl`
to ILP64. Keep `MKL_INTERFACE_LAYER` unset or set to `LP64`. For 64-bit
indices, select `mkl-*-ilp64-*` or use explicit `*_64` calls throughout.

## Sparse BLAS

The `mkl_sparse_*_64` bindings were validated with oneMKL 2026.2.
Check that your library exports the symbols you need.

Use `rivet_blas_sys::mkl::prelude::*` for ordinary Sparse BLAS declarations and
types, or import `mkl::sparse_64` explicitly for suffixed entry points. No
additional feature is needed beyond a complete MKL configuration.

The four precisions (`s`, `d`, `c`, `z`) support CSR, CSC, COO and BSR
creation and export. Operations include conversion, ordering, updates,
optimization, products (including staged `sp2m`), addition and triangular
solves. MKL restricts some combinations of formats and operations.
Legacy Level 2/3 interfaces and sparse solvers are excluded.

### Handle and storage safety

- Creation borrows input arrays. Keep them alive at stable addresses.
  Ordering and updates may mutate them.
- Exported pointers are borrowed. Never free them or use them after the
  backing storage changes or is destroyed.
- Use one ABI per handle from creation through destruction. Destroy each
  successfully created handle exactly once.
- `update_values` supports only full BSR updates with null index arrays.
  Keep replacement storage alive and stable because MKL may retain it.
  Use `set_value` to change one existing entry.
- `copy` ignores its descriptor and makes an independent deep copy.

`MklInt` follows the selected ABI. `MklInt64` always uses 64 bits.
Sparse descriptors and enums are distinct from CBLAS enums. Complex scalars
use `#[repr(C)]` `MklComplex8`/`MklComplex16` structures passed by value.

### Tests and benchmarks

```bash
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
