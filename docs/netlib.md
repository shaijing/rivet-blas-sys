# Netlib BLAS

[Back to the configuration table](../README.md#features)

Use `netlib-dynamic-lp64` or `netlib-static-lp64` with an LP64 `blas.pc`.
The optional [LAPACKE](lapacke.md) feature also requires matching
`lapacke.pc` and `lapack.pc`. Static linking requires standalone archives
and remains unverified on Fedora.

## Fedora

On Fedora 44, the dynamic LP64 BLAS and LAPACKE tests passed with
FlexiBLAS 3.5.0 and `FLEXIBLAS=NETLIB`.

The [profile generator](../scripts/fedora-blas-pc.py) writes user-local
`blas.pc`, `netlib.pc`, `lapack.pc` and `lapacke.pc`. Run it from the crate
root. This example uses [FlexiBLAS](flexiblas.md) and supports dynamic
linking only. Set `FLEXIBLAS=NETLIB` at runtime to select Netlib.

```bash
sudo dnf install flexiblas-devel flexiblas-netlib
python3 scripts/fedora-blas-pc.py --skip-openblas --netlib-provider flexiblas
export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --libs --cflags blas lapack lapacke
FLEXIBLAS=NETLIB cargo test --no-default-features -F netlib-dynamic-lp64,lapacke
```

The default `--netlib-provider auto` prefers standalone `libblas.so`,
`liblapack.so` and `liblapacke.so`. If the set is incomplete, the script
checks whether FlexiBLAS can load NETLIB. If neither provider is installed,
it skips the Netlib and LAPACK profiles. Select `standalone` or `flexiblas`
explicitly to require that provider.
