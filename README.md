# oxiseal

Pure-Rust copyright protection primitives: random-access encrypted media containers, device-bound offline leases, multi-resolution perceptual pixel fingerprints, optional invisible forensic watermarking with visible margin stamping, binary BCH error-correcting codes, multi-scale homography image alignment, and non-blind forensic investigation. Built by [NDDev](https://nddev.ai).

Every first-party crate in this workspace compiles with `#![forbid(unsafe_code)]` and strict zero-warning Clippy checks.

## Workspace crates

| Crate | Purpose | Key capabilities |
| ----- | ------- | ---------------- |
| `oxiseal` | Media encryption, leases, fingerprinting, watermarking, investigation, and CLI | Zero-copy pixel views, AES-256-GCM random-access containers, Ed25519 offline leases, perceptual grayscale fingerprints, optional TrustMark-P watermarking and UTF-8 margin stamping, involutive OKLab sRGB-luminance night-mode inverse and non-blind investigation pipeline, optional `oxiseal` CLI |
| `oxibch` | Binary BCH error-correcting codes | `GF(2^7)` (`POLYNOMIAL = 137`) bounded-distance BCH codec (`d_min = 11`, `t = 5`) and 100-bit BCH-5 watermark envelope (61-bit payload + 35-bit parity + 4-bit schema) |
| `oximatch` | Pure-Rust geometric image alignment | Multi-scale Gaussian pyramid, grid-bucketed FAST + Harris corners, 256-bit rotated rBRIEF descriptors, mutual Lowe matching, normalized DLT + adaptive MSAC/RANSAC + Levenberg-Marquardt homography, bilinear perspective warp |

## Feature flags (`oxiseal`)

| Feature | Default | Dependencies | Provides |
| ------- | ------- | ------------ | -------- |
| (always on) | yes | `thiserror` | `pixel`: `PixelFormat`, `ImageView`, `Rgb8View`, `Rgba8View`, `Gray8View`, `PixelBuffer`, owned images, stride validation |
| `container` | yes | `aes-gcm`, `sha2`, `getrandom`, `zeroize`, `subtle`, `serde`, `serde_json`, `hex` | Random-access AES-256-GCM page containers, KEK/DEK wrapping, HTTP Range index |
| `lease` | yes | `container`, `ed25519-dalek` | Ed25519-signed offline lease containers, per-page AAD binding, monotonic expiry check |
| `fingerprint` | no | `fast_image_resize` | Versioned `128x128` + `512x512` (and optional `32x32` prefilter) grayscale fingerprints, zero-copy NCC and cosine scoring |
| `watermark` | no | `oxibch`, `ort` (`load-dynamic`), `fontdue`, `fast_image_resize`, `sha2`, `subtle`, `hex` | `WatermarkEngine` trait, `TrustMarkEngine` (external SHA-256-verified Adobe TrustMark-P weights, bounded-memory reusable sessions, zero downloads), and `MarginStamper` (`2-3%` opacity UTF-8 margin stamp with `crop_box` protection) |
| `investigate` | no | `fingerprint`, `oximatch` | Display-transform inverse suite (`Original`, involutive OKLab sRGB-luminance `HuePreservingNightInverse`, `RgbInvert`, `SepiaPaperNormalize`, `ContrastStretch`), non-blind `InvestigationPipeline`, `PayloadExtractor` trait seam, and `WatermarkPayloadExtractor` bridge when `watermark` is also enabled |
| `cli` | no | `container`, `lease`, `fingerprint`, `investigate`, `oxibch`, `clap`, `tracing`, `image` | `oxiseal` CLI binary (`bch`, `container`, `lease`, `fingerprint`, `align`, `vectors`) |

## Quickstart

### Encode and recover a 61-bit BCH-5 payload (`oxibch`)

`Bch5Codec` guarantees exact recovery for every `0..=5` bit-flip pattern (`d_min = 11`, `t = 5`) and fails closed (`BchError::Uncorrectable`) for any received word outside every radius-5 Hamming ball, with non-zero canonical padding bits, residual syndrome errors, or mismatched schema in strict mode. Because a weight-6 error pattern can land at Hamming distance 5 from another valid distance-11 codeword, forensic applications pair sparse random 61-bit IDs with content fingerprinting to prevent false attribution.

```rust
use oxibch::Bch5Codec;

let codec = Bch5Codec::new();
let payload: u64 = 0x1234_5678_9abc_def0 & oxibch::MAX_PAYLOAD_61;
let mut codeword = codec.encode(payload)?;

// Corrupt 5 bits across payload, parity, and schema positions.
for pos in [0, 31, 60, 75, 99] {
    codeword[pos] ^= 1;
}

let decoded = codec.decode(&codeword)?;
assert_eq!(decoded.payload, payload);
assert_eq!(decoded.corrected_bits, 5);
# Ok::<(), oxibch::BchError>(())
```

### Seal and open a random-access container (`oxiseal::container`)

```rust
use oxiseal::container::{
    ContainerHeader, ContainerProfile, ContainerWriter, ExpectedContainer, Key256, Sha256Digest,
};

let profile = ContainerProfile::default();
let dek = Key256::generate()?;
let doc_sha = Sha256Digest::digest(b"example document");
let expected = ExpectedContainer {
    document_sha256: &doc_sha,
    object_name: "pages.oxis",
    rendition: "avif-1600",
};

let pages: [&[u8]; 2] = [b"page zero bytes", b"page one bytes with more content"];
let lengths: Vec<u32> = pages.iter().map(|p| p.len() as u32).collect();

let mut writer = ContainerWriter::new(Vec::new(), profile.clone(), &dek, &expected, &lengths)?;
for page in pages {
    writer.write_page(page)?;
}
let (bytes, _) = writer.finish()?;

let header = ContainerHeader::parse(&profile, &bytes)?;
let entry = header.page(1)?;
let record = &bytes[entry.range().start as usize..entry.range().end as usize];
let plaintext = header.open_page(&profile, &dek, &expected, 1, record)?;
assert_eq!(plaintext, pages[1]);
# Ok::<(), oxiseal::container::ContainerError>(())
```

### Sign and verify an offline lease (`oxiseal::lease`)

```rust
use ed25519_dalek::SigningKey;
use oxiseal::container::Key256;
use oxiseal::lease::{
    EmptyMetadata, ExpectedLeaseContext, LeaseBuilder, LeaseContainer, LeaseProfile,
    MonotonicLeaseCheck,
};

let profile = LeaseProfile::default();
let signing_key = SigningKey::from_bytes(&[0x24; 32]);
let dek = Key256::generate()?;

let user_id_hash = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
let device_id = "00000000-0000-4000-8000-000000000001";
let asset_id = "00000000-0000-4000-8000-000000000002";
let issuance_id = "00000000-0000-4000-8000-000000000003";

let mut builder = LeaseBuilder::<EmptyMetadata>::new(
    profile,
    &signing_key,
    &dek,
    user_id_hash,
    device_id,
    asset_id,
    issuance_id,
    1_800_000_000,
    1_800_604_800,
)?;
builder.add_page(1, b"leased page 1", EmptyMetadata {})?;
let bytes = builder.build()?;

let lease = LeaseContainer::<EmptyMetadata>::parse_and_verify(
    profile,
    &signing_key.verifying_key(),
    &bytes,
)?;
assert!(!MonotonicLeaseCheck::is_expired(604_799_999, 604_800));
assert!(MonotonicLeaseCheck::is_expired(604_800_000, 604_800));

let ctx = ExpectedLeaseContext {
    user_id_hash,
    device_id,
};
let page = lease.open_page(1, &dek, &ctx)?;
assert_eq!(page, b"leased page 1");
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Invisible watermarking and margin stamping (`oxiseal::watermark`)

`TrustMarkEngine` verifies external Adobe TrustMark-P ONNX weights (`encoder_P.onnx` and `decoder_P.onnx`, MIT License) with constant-time SHA-256 checks before loading an external `libonnxruntime` shared library (`ORT_DYLIB_PATH` or `TrustMarkConfig::ort_dylib_path`). No model weights or runtime binaries are bundled or downloaded.

```rust,no_run
use oxiseal::pixel::Rgb8Image;
use oxiseal::watermark::{
    MarginStampConfig, MarginStamper, NormalizedCropBox, TrustMarkConfig, TrustMarkEngine,
    WatermarkEngine,
};

let mut config = TrustMarkConfig::new("/path/to/encoder_P.onnx", "/path/to/decoder_P.onnx");
config.ort_dylib_path = Some("/path/to/libonnxruntime.so".into());
let engine = TrustMarkEngine::new(config)?;

let page = Rgb8Image::new_filled(1600, 2200, [242, 237, 224])?;
let payload = 0x1234_5678_9abc_def0 & oxibch::MAX_PAYLOAD_61;
let mut watermarked = engine.embed(&page.as_image_view(), payload)?;

// Optional low-opacity (2.5%) visible margin stamp strictly outside the content crop_box.
let font_bytes = std::fs::read("/path/to/font.ttf")?;
let stamper = MarginStamper::from_font_bytes(&font_bytes)?;
let mut stamp_cfg = MarginStampConfig::new("ID-42");
stamp_cfg.crop_box = Some(NormalizedCropBox::new(0.08, 0.06, 0.92, 0.94)?);
stamper.stamp_in_place(&mut watermarked, &stamp_cfg)?;

let decoded = engine.extract(&watermarked.as_view())?;
assert_eq!(decoded.payload, payload);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Run the ignored live ONNX round-trip integration test with real external artifacts:

```bash
OXISEAL_TEST_ORT_DYLIB=/path/to/libonnxruntime.so \
OXISEAL_TEST_ENCODER_ONNX=/path/to/encoder_P.onnx \
OXISEAL_TEST_DECODER_ONNX=/path/to/decoder_P.onnx \
cargo test --locked -p oxiseal --features watermark --test watermark -- --ignored --nocapture
```

### Run the optional CLI (`oxiseal --features cli`)

```bash
cargo run -p oxiseal --features cli -- vectors verify
cargo run -p oxiseal --features cli -- bch encode --payload 0x123456789abcdef0
cargo run -p oxiseal --features cli -- align --reference ref.png --suspect photo.png --output aligned.png
```

## Checking and building

```bash
just setup
just check
just test
just verify
```

## License and attribution

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

When using or redistributing this software, credit NDDev and link to
[https://github.com/NDDev-Technocracy-OpenNetwork/oxiseal](https://github.com/NDDev-Technocracy-OpenNetwork/oxiseal)
and [https://nddev.ai](https://nddev.ai).
