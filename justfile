default: check

fmt:
    cargo fmt --all -- --check

check:
    cargo check

test:
    cargo test

examples:
    cargo check --examples

# Requires an OpenBLAS static archive and its ABI-matching pkg-config file.
static-openblas:
    cargo run --release --no-default-features --features openblas-static-ilp64 --example static_openblas

# Requires the Intel MKL static pkg-config profile.
static-mkl:
    cargo run --release --no-default-features --features mkl-static-ilp64-iomp --example static_mkl

static: static-openblas static-mkl

# Compare serial OpenBLAS with pthread and OpenMP at one and N threads.
[positional-arguments]
bench-openblas threads="4":
    python3 scripts/bench-openblas.py --threads "$1"
