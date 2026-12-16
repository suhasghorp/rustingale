# syntax=docker/dockerfile:1
FROM rust:1.100-slim-bookworm AS builder
WORKDIR /workspace

# Copy workspace manifests and library crates first for layer caching
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY tools/rustingale-mcp/Cargo.toml tools/rustingale-mcp/Cargo.lock ./tools/rustingale-mcp/

# Build release binary for the MCP server (data/ embedded via include_str!)
COPY tools/rustingale-mcp/data ./tools/rustingale-mcp/data
COPY tools/rustingale-mcp/src ./tools/rustingale-mcp/src
RUN cargo build --manifest-path tools/rustingale-mcp/Cargo.toml --bin rustingale-mcp --release --locked

# Minimal non-root runtime image (~25 MB)
FROM gcr.io/distroless/cc-debian12:nonroot
WORKDIR /app
COPY --from=builder /workspace/tools/rustingale-mcp/target/release/rustingale-mcp /app/rustingale-mcp

ENV HOST=0.0.0.0
ENV PORT=8080
EXPOSE 8080
USER nonroot:nonroot
ENTRYPOINT ["/app/rustingale-mcp"]
