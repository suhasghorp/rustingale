#!/usr/bin/env bash
# The checks that every change must pass (see ROADMAP.md).
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo doc --workspace --no-deps
cargo test --workspace --all-features

# the examples are a package of their own
(
    cd examples
    cargo fmt -- --check
    cargo clippy --all-targets -- -D warnings
    cargo test
)

# every QuantLib header is accounted for (needs reference/QuantLib)
tools/library-parity/parity.py --check
echo "gate passed"
