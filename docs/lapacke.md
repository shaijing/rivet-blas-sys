# LAPACKE

[Back to the configuration table](../README.md#features)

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

## Symbol availability

Availability depends on the linked library. For example, local OpenBLAS 0.3.29
and FlexiBLAS builds omit the extended `*svxx` and `*rfsx` interfaces. FlexiBLAS
also omits `lagge`, `laghe`, `lagsy`, `latms` and the nine high-level symbols
missing from the reference header. The tested oneMKL 2026.2 LP64 library
omits `lassq`. Its SDL also omits the `gedmd` and `gedmdq` families.
The high-level `ctrsyl3` and eight `gedmd`/`gedmdq` routines come from the 3.12.1 C implementations
because their declarations are missing from the reference header. Check
exports before using optional symbols. Unused declarations require no linkage.

## Calling conventions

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
[workspace and callback tests](../tests/test_lapacke.rs). The
[solve example](../examples/lapacke_solve.rs) demonstrates in-place updates.

```bash
cargo run -F lapacke --example lapacke_solve
cargo test -F lapacke --test test_lapacke
cargo test --no-default-features -F mkl-dynamic-ilp64-seq,lapacke --test test_lapacke
cargo bench -F lapacke --bench cblas -- lapacke
```

## Regeneration and ABI audit

The [generated declarations](../src/lapacke/generated.rs) and their reference
documentation are checked in with [upstream notices](../src/lapacke/LICENSE).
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
