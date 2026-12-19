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

See [Netlib on Fedora](netlib.md#fedora) to select the NETLIB backend
and [LAPACKE](lapacke.md) for optional symbol requirements.
