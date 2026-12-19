# FlexiBLAS

[Back to the configuration table](../README.md#features)

FlexiBLAS supports dynamic linking on Linux. Install a matching shared
library and expose `flexiblas.pc` (LP64) or `flexiblas64.pc` (ILP64).

```bash
cargo run --no-default-features -F flexiblas-dynamic-lp64 --example openblas_extensions
cargo test --no-default-features -F flexiblas-dynamic-ilp64
```

FlexiBLAS shares the OpenBLAS Level 1 and 3 extension modules and uses
the [GEADD signature without transpose arguments](openblas.md#openblas-geadd-abi-compatibility).
The dispatcher selects the runtime backend. OpenBLAS thread controls are
available only when linking OpenBLAS directly.

## GEADD compatibility

The four `cblas_{s,d,c,z}geadd` functions keep their nine-argument
`unsafe extern "C"` signatures for both integer widths. FlexiBLAS 3.5.0
can forward those arguments to an OpenBLAS 0.3.34 implementation expecting
two more transpose arguments. This combination failed on Fedora 45.

For FlexiBLAS builds the crate computes `C := alpha * A + beta * C` by calling
the active backend's `cblas_*axpby` once per row or column. This keeps the
dispatcher in control when switching backends. GEADD hooks will see no
calls, and AXPBY hooks will see one call per vector. No temporary matrix
is allocated. Empty matrices leave storage untouched.

To compare the default backend with NETLIB on Fedora 45, run the extension
tests with the appropriate runtime variable for each integer width.

```bash
cargo test --no-default-features -F flexiblas-dynamic-lp64 --test test_openblas_extensions
FLEXIBLAS=NETLIB cargo test --no-default-features -F flexiblas-dynamic-lp64 --test test_openblas_extensions
cargo test --no-default-features -F flexiblas-dynamic-ilp64 --test test_openblas_extensions
FLEXIBLAS64=NETLIB cargo test --no-default-features -F flexiblas-dynamic-ilp64 --test test_openblas_extensions
```

See [Netlib on Fedora](netlib.md#fedora) to select the NETLIB backend
and [LAPACKE](lapacke.md) for optional symbol requirements.
