# OpenBLAS

[Back to the configuration table](../README.md#features)

## System libraries

Use matching headers and libraries with unsuffixed CBLAS symbols. The
default `openblas-dynamic-lp64` inherits the system library's threading model.

| Platform | Discovery |
| --- | --- |
| Fedora 45 | [Generate local profiles](#fedora-pkg-config-profiles) for the installed libraries. |
| Ubuntu 26.04 LTS | [Install the system profile](#ubuntu-2604-lts) from `libopenblas-dev`. |
| Other Linux distributions | Expose `openblas.pc` (LP64) or `openblas64.pc` (ILP64) through pkg-config. |
| macOS | pkg-config with `openblas`. Install with `brew install openblas pkg-config`. |
| Windows MSVC | vcpkg, for example `vcpkg install openblas:x64-windows`. Dynamic builds can also use pkg-config. |
| Windows GNU | pkg-config with `openblas`. |

On macOS and Windows, ensure the installed library matches the selected ABI.
OpenBLAS profiles never fall back to FlexiBLAS.

## Fedora pkg-config profiles

### Fedora 45

The tested Fedora 45 packages provide OpenBLAS 0.3.34 with LAPACKE built in.
From the crate root, generate serial LP64 and ILP64 profiles. Keep the
`PKG_CONFIG_PATH` export in effect for subsequent Cargo commands.

```bash
sudo dnf install gcc binutils python3 pkgconf-pkg-config openblas-devel openblas-serial openblas-serial64
python3 scripts/fedora-blas-pc.py --netlib-provider none
export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --modversion openblas openblas64
cargo run --release --example openblas_extensions
cargo test -F lapacke --test test_lapacke

# Optional static smoke test (also available as just static-openblas)
sudo dnf install openblas-static gcc-gfortran
pkg-config --libs --static openblas64
cargo run --release --no-default-features -F openblas-static-ilp64 --example static_openblas
```

By default the script checks the OpenBLAS runtime ABI and selects the single-threaded libraries
`libopenblas` and `libopenblas64`. It adds `OPENBLAS_USE64BITINT` to the ILP64
C compiler flags and records the Fortran, math, and pthread dependencies for
static linking. It does not make the entire executable static. Use
`--output-dir PATH` for another destination, or `--force` to regenerate existing
profiles. It does not modify system files or install packages.

### Upgrading from Fedora 44

The earlier Fedora 44 test environment used OpenBLAS 0.3.29. User-local
profiles retain the version recorded when the generator ran. After an RPM
upgrade, compare the installed package and active profile.

```bash
rpm -q openblas-serial
pkg-config --variable=pcfiledir openblas
pkg-config --modversion openblas
```

If the generated serial profiles are stale, refresh them with
`python3 scripts/fedora-blas-pc.py --netlib-provider none --force`.
This overwrites the generated serial profiles in the output directory.
For [threaded profiles](#threaded-system-openblas-on-linux), include the
same `--openblas-threading` selection used during setup.

## Ubuntu 26.04 LTS

The Ubuntu 26.04.1 LTS container used OpenBLAS 0.3.32 and LAPACKE 3.12.1.
With Rust and Cargo installed, use the distribution's pkg-config files.

```bash
sudo apt update
sudo apt install build-essential pkg-config libopenblas-dev
pkg-config --modversion openblas
pkg-config --libs openblas
cargo run --example openblas_extensions

# Optional LAPACKE support
sudo apt install liblapacke-dev
pkg-config --modversion lapacke
cargo test -F lapacke --test test_lapacke
cargo run -F lapacke --example lapacke_solve

# Optional static LP64 test with LAPACKE
sudo apt install gfortran
cargo test --no-default-features -F openblas-static-lp64,lapacke --test test_lapacke
```

In this environment `openblas.pc` selects the pthread library. Use the
default feature even though the library is threaded. The explicit `-pthread`
feature looks for a separate `openblasp.pc`. Ubuntu ILP64 was not tested.

## Threaded system OpenBLAS on Linux

Features without a threading suffix keep the system library's threading model.
The explicit profiles use these pkg-config names for both linking and GEADD
detection. They require unsuffixed CBLAS symbols and matching headers.

| Feature suffix | LP64 | ILP64 | Thread count |
| --- | --- | --- | --- |
| `-pthread` | `openblasp` | `openblasp64` | `OPENBLAS_NUM_THREADS` |
| `-openmp` | `openblaso` | `openblaso64` | `OMP_NUM_THREADS` |

On Fedora 45, add either pair of profiles independently to an existing setup.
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

## Compare OpenBLAS thread counts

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

## OpenBLAS GEADD ABI compatibility

In OpenBLAS 0.3.34, `cblas_{s,d,c,z}geadd` gained
`trans_a` and `trans_c` arguments after `layout`. The build script inspects all
four declarations in the discovered `cblas.h`. If no header is readable, it
uses the pkg-config version (0.3.34 is the boundary). Unknown or inconsistent
header signatures fail the build. [FlexiBLAS](flexiblas.md#geadd-compatibility) keeps
the non-transposing signature and dispatches the operation through AXPBY.
Headers and libraries must come from the same installation. docs.rs shows the
new OpenBLAS signature. Builds with older OpenBLAS expose the old signature.
The internal `rivet_blas_geadd_transpose` cfg is local to this crate and its
tests/examples, not automatically propagated to dependent crates. Applications
must use the signature matching their selected installation. Detection does
not execute target binaries and can be used when cross-compiling.

## Bundled OpenBLAS

```toml
[dependencies]
rivet-blas-sys = { version = "0.1.6", default-features = false, features = ["openblas-static-lp64-bundle"] }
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
and uses no Fortran compiler.
