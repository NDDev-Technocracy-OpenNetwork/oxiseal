# oxiseal

Pure-Rust copyright protection primitives: zero-copy stride-explicit pixel views, random-access AES-256-GCM storage containers, Ed25519-signed device-bound offline leases, versioned multi-resolution grayscale perceptual fingerprints, optional invisible watermarking with low-opacity visible margin stamping, non-blind forensic investigation, and an optional CLI binary. Built by [NDDev](https://nddev.ai).

Compiles with `#![forbid(unsafe_code)]` across all features.

## Feature flags

- Default: `container`, `lease`
- `pixel` (always enabled, zero codec dependencies): `PixelFormat`, `ImageView`, `Rgb8View`, `Rgba8View`, `Gray8View`, `PixelBuffer`, `Rgb8Image`, `Rgba8Image`, `Gray8Image`.
- `container`: Random-access AES-256-GCM page containers with configurable 4-byte magic, `u16` version, canonical no-whitespace JSON AAD domain, KEK/DEK key wrapping, and HTTP Range page index.
- `lease` (implies `container`): Ed25519-signed offline lease containers with strict pre-parse signature verification, canonical per-page AAD binding, caller-extensible metadata, and sleep-inclusive monotonic expiry evaluation.
- `fingerprint`: Deterministic Rec.709 grayscale `128x128` + `512x512` (and optional `32x32` fast prefilter) perceptual pixel fingerprints with zero-copy NCC and cosine similarity scoring.
- `watermark`: Swappable `WatermarkEngine` trait, Adobe TrustMark-P inference via dynamically loaded `ort` (`load-dynamic`, zero downloads, fail-closed SHA-256 weight verification, bounded-memory reusable sessions) wired to `oxibch::Bch5Codec`, and pure-Rust `fontdue` UTF-8 low-opacity visible margin stamping with normalized `crop_box` content protection.
- `investigate` (implies `fingerprint`, `oximatch`): Versioned display-transform inverse suite (`Original`, involutive OKLab sRGB-luminance `HuePreservingNightInverse`, `RgbInvert`, `SepiaPaperNormalize`, `ContrastStretch`), fail-closed non-blind `InvestigationPipeline`, `PayloadExtractor` trait seam, and `WatermarkPayloadExtractor` bridge when `watermark` is also enabled.
- `cli` (implies `container`, `lease`, `fingerprint`, `investigate`, `oxibch`, `clap`, `tracing`, `image`): Optional `oxiseal` CLI exposing `bch`, `container`, `lease`, `fingerprint`, `align`, and `vectors` subcommands.

## License and attribution

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

When using or redistributing this software, credit NDDev and link to
[https://github.com/NDDev-Technocracy-OpenNetwork/oxiseal](https://github.com/NDDev-Technocracy-OpenNetwork/oxiseal)
and [https://nddev.ai](https://nddev.ai).
