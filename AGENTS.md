# oxiseal working guide

This workspace ships two Apache-2.0 crates with `#![forbid(unsafe_code)]`:

- `crates/oxibch`: pure-Rust `GF(2^7)` binary BCH error-correcting codec and 100-bit BCH-5 watermark envelope.
- `crates/oxiseal`: stride-explicit pixel views (`pixel`), random-access AES-256-GCM containers (`container`), Ed25519-signed offline leases (`lease`), and versioned multi-resolution grayscale perceptual fingerprints (`fingerprint`).

## Commands

Run all commands via `just`:

- `just setup` fetches locked crate sources and advisory databases.
- `just check` runs offline formatting, workflow, license, unused-dependency, and whitespace checks.
- `just test` runs Clippy (`-D warnings`), Nextest, and doctests across default, minimal, individual, and all-features sets.
- `just build` compiles release targets with all features enabled.
- `just verify` runs `check`, `test`, `build`, offline `docs.rs` documentation generation, and crate packaging checks (`< 1 MiB` per `.crate` archive).

## Contract invariants

- Keep `#![forbid(unsafe_code)]` and `clippy::all = "deny"` enabled across all workspace crates.
- Verify Ed25519 signatures over exact raw header bytes before parsing lease manifest JSON.
- Build page and object AAD from caller-supplied expected context, never from untrusted container headers.
- Refuse repeated nonces inside a container or lease writer, and release no plaintext on authentication failure.
- Keep `oxibch` decoding fail-closed: require at most `t` errors, intact zero-padding bits, and zero residual syndrome on re-encoding.
- Keep container, lease, and fingerprint profiles generic and caller-configurable with no product-specific defaults.
- Preserve Apache-2.0 `LICENSE` and `NOTICE` (including MIT attribution for Adobe TrustMark BCH parameters) in every publishable crate directory.
