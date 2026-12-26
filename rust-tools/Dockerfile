FROM rust:1.100.1-slim-bookworm AS builder
WORKDIR /app
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release --bin rust-tools

FROM debian:bookworm-20261218-slim
ARG RUNNER_UID=1000
ARG RUNNER_GID=1000
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates ripgrep patch openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g ${RUNNER_GID} runner \
    && useradd -m -u ${RUNNER_UID} -g ${RUNNER_GID} runner
COPY --from=builder /app/target/release/rust-tools /usr/local/bin/rust-tools
USER runner
EXPOSE 8200
ENTRYPOINT ["/usr/local/bin/rust-tools"]
