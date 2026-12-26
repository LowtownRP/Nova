FROM rust:1.100.1-slim-bookworm AS builder
WORKDIR /app
COPY Cargo.toml ./
COPY src ./src
COPY static ./static
RUN cargo build --release

FROM debian:bookworm-20261218-slim
ARG RUNNER_UID=1000
ARG RUNNER_GID=1000
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g ${RUNNER_GID} runner \
    && useradd -m -u ${RUNNER_UID} -g ${RUNNER_GID} runner
COPY --from=builder /app/target/release/rust-ui /usr/local/bin/rust-ui
USER runner
EXPOSE 3000
ENTRYPOINT ["/usr/local/bin/rust-ui"]
