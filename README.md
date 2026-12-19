# rivet-blas-sys

Low-level Rust FFI bindings for CBLAS, optional [LAPACKE](docs/lapacke.md)
and [Intel oneMKL Sparse BLAS](docs/mkl.md#sparse-blas).

## Quick start

Install [OpenBLAS](docs/openblas.md#system-libraries) with the LP64 ABI.
The default feature, `openblas-dynamic-lp64`, links it dynamically.

```toml
[dependencies]
rivet-blas-sys = "0.1.5"
```

```rust
use rivet_blas_sys::cblas::prelude::*;

let x = [1.0, 2.0, 3.0];
let y = [4.0, 5.0, 6.0];
// Both arrays contain three contiguous doubles with unit stride.
let dot = unsafe { cblas_ddot(3, x.as_ptr(), 1, y.as_ptr(), 1) };
assert_eq!(dot, 32.0);
```

All FFI calls are unsafe. Check buffer lengths, strides, layouts and pointer
lifetimes against the [API documentation](https://docs.rs/rivet-blas-sys/).

## Linux setup

Choose the installation guide for your distribution. Versions below describe
tested environments. Package updates can change the installed versions.

| Linux release | OpenBLAS | LAPACKE with system OpenBLAS | Tested configurations |
| --- | --- | --- | --- |
| [Fedora 45](docs/openblas.md#fedora-pkg-config-profiles) | 0.3.34 | Included in OpenBLAS | LP64 and ILP64, dynamic and static, serial, pthread and OpenMP |
| [Ubuntu 26.04 LTS](docs/openblas.md#ubuntu-2604-lts) | 0.3.32 | Separate `liblapacke-dev` 3.12.1 | LP64, dynamic and static, pthread |

Earlier tests on Fedora 44 used OpenBLAS 0.3.29. The [GEADD signature](docs/openblas.md#openblas-geadd-abi-compatibility)
changed in 0.3.34, so keep headers and libraries in sync after upgrades.
For a ready-to-run environment, see the [Ubuntu container](#ubuntu-container).

## Features

Choose **one** native configuration. Pick one value from each set of braces.
For a non-default configuration, set `default-features = false` in Cargo.toml
or pass `--no-default-features` on the command line.

| Library and setup | Cargo feature | Platform |
| --- | --- | --- |
| [OpenBLAS](docs/openblas.md) | `openblas-{dynamic,static}-{lp64,ilp64}` | Linux, macOS, Windows |
| [Threaded OpenBLAS](docs/openblas.md#threaded-system-openblas-on-linux) | `openblas-{dynamic,static}-{lp64,ilp64}-{pthread,openmp}` | Linux |
| [Bundled OpenBLAS](docs/openblas.md#bundled-openblas) | `openblas-static-lp64-bundle` | Linux, macOS, Windows MSVC |
| [FlexiBLAS](docs/flexiblas.md) | `flexiblas-dynamic-{lp64,ilp64}` | Linux |
| [Intel oneMKL](docs/mkl.md) | `mkl-{dynamic,static}-{lp64,ilp64}-{gomp,iomp,seq,tbb}` | Linux, Windows |
| [Intel oneMKL SDL](docs/mkl.md#integer-interfaces) | `mkl-sdl` | Linux, Windows |
| [Netlib](docs/netlib.md) | `netlib-{dynamic,static}-lp64` | Linux, macOS, Windows via pkg-config |
| Apple Accelerate | `accelerate` | macOS, built in |

Add `lapacke` with a [compatible LAPACKE provider](docs/lapacke.md).
Accelerate and bundled OpenBLAS exclude LAPACKE.

```bash
cargo run --example blas_levels
cargo run -F lapacke --example lapacke_solve
cargo test --no-default-features -F mkl-dynamic-ilp64-seq
```

## ABI and safety

- Match the native library and headers. LP64 uses 32-bit `CBlasInt`, `LapackInt`
  and `MklInt`. ILP64 uses 64 bits. `CBlasIndex` stays pointer-sized and
  `LapackCInt` stays a C `int`.
- [OpenBLAS GEADD](docs/openblas.md#openblas-geadd-abi-compatibility) gained
  two transpose arguments in 0.3.34. [FlexiBLAS](docs/flexiblas.md#geadd-compatibility)
  keeps the older signature and uses AXPBY on the active backend.
- With `mkl-sdl`, leave `MKL_INTERFACE_LAYER` unset or set it to `LP64`.
  Explicit `*_64` calls always use 64-bit indices. Keep each
  [sparse handle](docs/mkl.md#handle-and-storage-safety) within one ABI.

## Tests and benchmarks

Run from the repository root. The [OpenBLAS comparison](docs/openblas.md#compare-openblas-thread-counts)
requires serial, pthread and OpenMP dynamic LP64 libraries on Linux.

```bash
cargo test
cargo bench --bench cblas
just bench-openblas
```

See [examples](examples/), [LAPACKE header checks](docs/lapacke.md#regeneration-and-abi-audit)
and [oneMKL sparse tests](docs/mkl.md#tests-and-benchmarks).
Use `--all-features` only for the documentation build.

```bash
DOCS_RS=1 RUSTDOCFLAGS="--cfg docsrs" cargo doc --no-deps --all-features
```

### Ubuntu container

The [Dockerfile](Dockerfile) uses `ubuntu:26.04` and the default dynamic
LP64 configuration with `lapacke`. The build compiles the examples, runs
the tests and the LAPACKE header audit, and runs `lapacke_solve`, which
prints `x = 2, y = 3`. Rebuild after changing the source.

```bash
docker build -t rivet-blas-test .
docker run --rm --network none rivet-blas-test
docker run --rm rivet-blas-test cargo test --frozen -F lapacke --test test_lapacke
```

## License

Choose [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) for the Rust
bindings. Linked libraries retain their own licenses. See also the
[LAPACKE notices](src/lapacke/LICENSE).
