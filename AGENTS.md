# oxiseal working guide

This workspace ships three Apache-2.0 crates with `#![forbid(unsafe_code)]`:

- `crates/oxibch`: pure-Rust `GF(2^7)` binary BCH error-correcting codec and 100-bit BCH-5 watermark envelope.
- `crates/oximatch`: pure-Rust multi-scale keypoint matching (`FAST-9` + Harris + grid bucketing + rotated 256-bit `rBRIEF`), deterministic seeded RANSAC homography estimation, and bilinear perspective warping.
- `crates/oxiseal`: stride-explicit pixel views (`pixel`), random-access AES-256-GCM containers (`container`), Ed25519-signed offline leases (`lease`), versioned multi-resolution grayscale perceptual fingerprints (`fingerprint`), optional invisible forensic watermarking with visible margin stamping (`watermark`), non-blind display-transform normalization and forensic investigation (`investigate`), and the optional `oxiseal` CLI binary (`cli`).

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
- Serialize lease manifests with recursive `BTreeMap`-sorted canonical JSON independent of `serde_json/preserve_order`.
- Enforce `MAX_LEASE_TIMESTAMP` (`253_402_300_799`), consecutive 1-based page numbers (`1..=N`), and strict contiguous lease body layouts with no holes, overlaps, or trailing bytes.
- Build page and object AAD from caller-supplied expected context, never from untrusted container headers.
- Refuse repeated nonces inside a container or lease writer, and release no plaintext on authentication failure.
- Keep `oxibch` bounded-distance decoding (`t = 5`, `d_min = 11`) fail-closed: guarantee exact recovery for all `0..=5` bit flips and reject any word outside every radius-5 Hamming ball, with non-zero canonical padding bits, residual syndrome errors, or mismatched schema in strict mode. Forensic callers pair sparse random 61-bit IDs with content fingerprinting to prevent false attribution from distance-11 miscorrections.
- Keep `watermark` free of bundled ONNX weights, runtime downloads, and system font lookups: verify external ONNX files in constant time via SHA-256 before session initialization, load `libonnxruntime` dynamically via `ort` `load-dynamic` with telemetry disabled, and default to bounded-memory `OrtRuntimeConfig` (`intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `enable_cpu_mem_arena = false`, `enable_mem_pattern = false`, `max_concurrent_inferences = 2`).
- Keep `MarginStamper` strictly outside non-zero `crop_box` outer margins whenever any outer margin exists, fail closed with `WatermarkError::MarginTooSmall` without partial drawing if text does not fit at `MIN_STAMP_FONT_SIZE_PX`, and preserve RGBA alpha verbatim.
- Keep `oximatch` deterministic for a fixed seed, reject degenerate or reflection homographies, and fail closed (`MatchError::InsufficientInliers`) on unrelated or blank images.
- Keep `oxiseal::investigate` fail-closed: never invoke `PayloadExtractor::extract` unless aligned fingerprint NCC meets `min_content_ncc`.
- Keep container, lease, fingerprint, watermark, and investigation profiles generic and caller-configurable with no product-specific defaults.
- Preserve Apache-2.0 `LICENSE` and `NOTICE` (including the full MIT notice for Adobe TrustMark BCH parameters and TrustMark-P image processing) in every publishable crate directory.
