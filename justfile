set shell := ["bash", "-euo", "pipefail", "-c"]

# Lists the available commands.
default:
    @just --list

# Fetches locked crate sources and advisory databases.
setup:
    cargo fetch --locked
    cargo deny --locked fetch all

# Runs build-free source, workflow, and dependency checks offline.
check:
    just --fmt --check
    cargo fmt --all -- --check
    actionlint
    zizmor --offline --no-progress .github/workflows
    cargo deny --frozen check
    cargo shear --locked --offline --deny-warnings
    git diff --check

# Applies formatting fixes across recipes and Rust sources.
fix:
    just --fmt
    cargo fmt --all

# Lints with clippy and runs unit, integration, and doc tests across feature combinations.
test:
    cargo clippy --locked --workspace --all-targets -- -D warnings
    cargo clippy --locked -p oxiseal --no-default-features --all-targets -- -D warnings
    cargo clippy --locked -p oxiseal --no-default-features --features container --all-targets -- -D warnings
    cargo clippy --locked -p oxiseal --no-default-features --features lease --all-targets -- -D warnings
    cargo clippy --locked -p oxiseal --no-default-features --features fingerprint --all-targets -- -D warnings
    cargo clippy --locked -p oxiseal --no-default-features --features watermark --all-targets -- -D warnings
    cargo clippy --locked -p oxiseal --no-default-features --features investigate --all-targets -- -D warnings
    cargo clippy --locked -p oxiseal --no-default-features --features cli --all-targets -- -D warnings
    cargo clippy --locked --workspace --all-features --all-targets -- -D warnings
    cargo nextest run --locked --workspace
    cargo nextest run --locked -p oxiseal --no-default-features
    cargo nextest run --locked -p oxiseal --no-default-features --features container
    cargo nextest run --locked -p oxiseal --no-default-features --features lease
    cargo nextest run --locked -p oxiseal --no-default-features --features fingerprint
    cargo nextest run --locked -p oxiseal --no-default-features --features watermark
    cargo nextest run --locked -p oxiseal --no-default-features --features investigate
    cargo nextest run --locked -p oxiseal --no-default-features --features cli
    cargo nextest run --locked --workspace --all-features
    cargo test --locked --workspace --doc --all-features
    cargo test --locked -p oxiseal --doc --no-default-features
    cargo test --locked -p oxiseal --doc --no-default-features --features container
    cargo test --locked -p oxiseal --doc --no-default-features --features lease
    cargo test --locked -p oxiseal --doc --no-default-features --features fingerprint
    cargo test --locked -p oxiseal --doc --no-default-features --features watermark
    cargo test --locked -p oxiseal --doc --no-default-features --features investigate
    cargo test --locked -p oxiseal --doc --no-default-features --features cli

# Builds release artifacts across the full workspace.
build:
    cargo build --locked --release --workspace --all-features

# Runs full checks, tests, release build, offline docs.rs docs, and crate package verification.
verify: check test build
    RUSTDOCFLAGS="--cfg docsrs" cargo doc --locked --workspace --all-features --no-deps
    cargo package --locked --workspace --list
    cargo package --locked -p oxibch -p oximatch --registry crates-io --offline
    # Transitional pre-publish packaging until oxibch 0.1.0 and oximatch 0.1.0 are published on crates.io;
    # switch to full verified workspace packaging once leaf crates are published.
    cargo package --locked -p oxiseal --registry crates-io --no-verify --exclude-lockfile
    test -z "$(find target/package -maxdepth 1 -name '*.crate' -size +1048575c)"
