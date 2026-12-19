FROM ubuntu:26.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates cargo liblapacke-dev libopenblas-dev pkg-config rustc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY . .
RUN cargo build --examples -F lapacke && cargo test --locked -F lapacke \
    && LAPACKE_INCLUDE_DIR=/usr/include cargo test --locked -F lapacke --test test_lapacke_header -- --ignored \
    && cargo run --locked -F lapacke --example lapacke_solve

CMD ["cargo", "test", "--frozen", "-F", "lapacke"]
