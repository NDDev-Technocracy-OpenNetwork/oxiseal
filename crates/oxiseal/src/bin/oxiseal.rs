#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use clap::error::ErrorKind;
use clap::{Args, Parser, Subcommand, ValueEnum};
use ed25519_dalek::{SigningKey, VerifyingKey};
use oxibch::{Bch5Codec, DEFAULT_SCHEMA, MAX_PAYLOAD_61, bits_to_string, parse_bitstring};
use oxiseal::container::{
    ContainerHeader, ContainerProfile, ContainerWriter, ExpectedContainer, Key256, MAX_PREFIX_LEN,
    NONCE_LEN, PageEntry, Sha256Digest, open_record, seal_record_with_nonce, unwrap_key,
    wrap_key_with_nonce,
};
use oxiseal::fingerprint::{FingerprintProfile, PageFingerprint, ResizeFilter};
use oxiseal::investigate::{DisplayTransform, apply_display_transform};
use oxiseal::lease::{
    EmptyMetadata, ExpectedLeaseContext, LeaseBuilder, LeaseContainer, LeaseError, LeaseProfile,
    MonotonicLeaseCheck,
};
use oxiseal::pixel::{Gray8Image, Rgb8View};
use serde_json::Value;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

const EXIT_OK: u8 = 0;
const EXIT_ERROR: u8 = 1;
const EXIT_EXPIRED: u8 = 2;

/// Maximum container header size read by `container inspect` (16 MiB).
const MAX_CONTAINER_HEADER_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum offline lease file size read by `lease verify` (256 MiB).
const MAX_LEASE_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum JSON vector fixture file size read by `vectors verify` (16 MiB).
const MAX_JSON_FIXTURE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum encoded image file size read by `fingerprint` and `align` (64 MiB).
const MAX_IMAGE_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum image width or height in pixels accepted by `fingerprint` and `align`.
const MAX_IMAGE_DIMENSION: u32 = 16_384;
/// Maximum pixel count (`width * height`) accepted by `fingerprint` and `align` (64 MP).
const MAX_IMAGE_PIXELS: u64 = 64_000_000;
/// Maximum decoder allocation budget passed to `image::Limits` (256 MiB).
const MAX_IMAGE_DECODE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

/// Pure-Rust copyright protection, encrypted container, offline lease, perceptual
/// fingerprint, and geometric alignment CLI.
///
/// Exit codes:
/// - `0`: success, help/version output, or valid lease
/// - `1`: invalid arguments, input limit exceeded, I/O error, or verification failure
/// - `2`: expired lease (`lease check-expiry` only)
///
/// Input limits:
/// - `container inspect` reads only the bounded header (up to 16 MiB)
/// - `lease verify` caps input files at 256 MiB
/// - `vectors verify` caps JSON fixtures at 16 MiB
/// - `fingerprint` and `align` cap encoded images at 64 MiB, `16384x16384`, and 64 MP
#[derive(Debug, Parser)]
#[command(name = "oxiseal", version, about)]
struct Cli {
    /// Emit diagnostic tracing logs to stderr.
    #[arg(short, long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Encode or decode 100-bit BCH-5 watermark codewords.
    Bch {
        #[command(subcommand)]
        action: BchAction,
    },
    /// Inspect random-access AES-256-GCM containers.
    Container {
        #[command(subcommand)]
        action: ContainerAction,
    },
    /// Verify Ed25519-signed offline leases and check monotonic expiry.
    Lease {
        #[command(subcommand)]
        action: LeaseAction,
    },
    /// Compute or compare multi-resolution grayscale perceptual fingerprints.
    Fingerprint {
        #[command(subcommand)]
        action: FingerprintAction,
    },
    /// Align a suspect image onto a reference image using oximatch homography estimation.
    Align(AlignArgs),
    /// Verify deterministic BCH, container, lease, and fingerprint test vectors.
    Vectors {
        #[command(subcommand)]
        action: VectorsAction,
    },
}

#[derive(Debug, Subcommand)]
enum BchAction {
    /// Encode a 61-bit payload (decimal or 0x-prefixed hex) into a 100-bit BCH-5 codeword.
    Encode {
        /// 61-bit unsigned payload (decimal or `0x`-prefixed hexadecimal).
        #[arg(long)]
        payload: String,
        /// 4-bit schema identifier in `0..=15` (default `1`).
        #[arg(long, default_value_t = DEFAULT_SCHEMA)]
        schema: u8,
    },
    /// Decode a 100-bit BCH-5 bitstring with fail-closed bounded-distance error correction.
    Decode {
        /// 100-character bitstring consisting solely of `0` and `1`.
        #[arg(long)]
        bits: String,
        /// Required 4-bit schema identifier in strict mode (default `1`).
        #[arg(long, default_value_t = DEFAULT_SCHEMA)]
        schema: u8,
        /// Accept any 4-bit schema header instead of enforcing `--schema`.
        #[arg(long)]
        allow_any_schema: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ContainerAction {
    /// Parse and print header metadata and HTTP Range page table from a container file.
    Inspect {
        /// Path to the container file (only the bounded header is read).
        path: PathBuf,
        /// Expected 4-byte ASCII magic (default `OXIS`).
        #[arg(long, default_value = "OXIS")]
        magic: String,
        /// Expected container format version (default `1`).
        #[arg(long, default_value_t = oxiseal::container::DEFAULT_VERSION)]
        version: u16,
    },
}

#[derive(Debug, Subcommand)]
enum LeaseAction {
    /// Verify the Ed25519 header signature and validate the signed manifest of a lease file.
    Verify {
        /// Path to the offline lease container file.
        path: PathBuf,
        /// 64-character lowercase/uppercase hex Ed25519 verifying key (32 bytes).
        #[arg(long)]
        public_key: String,
        /// Expected 4-byte ASCII magic (default `OXIS`).
        #[arg(long, default_value = "OXIS")]
        magic: String,
        /// Expected lease container version (default `2`).
        #[arg(long, default_value_t = oxiseal::lease::DEFAULT_VERSION)]
        version: u16,
        /// Optional expected 64-hex SHA-256 `user_id_hash` (requires `--device-id`).
        #[arg(long)]
        user_id_hash: Option<String>,
        /// Optional expected canonical lowercase UUID `device_id` (requires `--user-id-hash`).
        #[arg(long)]
        device_id: Option<String>,
    },
    /// Evaluate sleep-inclusive monotonic lease expiration.
    CheckExpiry {
        /// Monotonic milliseconds elapsed since lease activation.
        #[arg(long)]
        elapsed_ms: u64,
        /// Lease duration in seconds (mutually exclusive with `--issued-at`/`--expires-at`).
        #[arg(long)]
        lease_seconds: Option<u64>,
        /// Lease issuance Unix timestamp in seconds (requires `--expires-at`).
        #[arg(long)]
        issued_at: Option<u64>,
        /// Lease expiration Unix timestamp in seconds (requires `--issued-at`).
        #[arg(long)]
        expires_at: Option<u64>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFilter {
    Lanczos3,
    Bilinear,
}

impl From<CliFilter> for ResizeFilter {
    fn from(value: CliFilter) -> Self {
        match value {
            CliFilter::Lanczos3 => Self::Lanczos3,
            CliFilter::Bilinear => Self::Bilinear,
        }
    }
}

#[derive(Debug, Subcommand)]
enum FingerprintAction {
    /// Compute a binary multi-resolution grayscale fingerprint from an image file.
    Compute {
        /// Input image file (PNG, JPEG, or WebP).
        image: PathBuf,
        /// Output path for the raw serialized fingerprint bytes.
        #[arg(short, long)]
        output: PathBuf,
        /// Include the `32x32` fast prefilter plane (`OXFP02`).
        #[arg(long)]
        prefilter: bool,
        /// Resampling filter (`lanczos3` or `bilinear`).
        #[arg(long, value_enum, default_value_t = CliFilter::Lanczos3)]
        filter: CliFilter,
    },
    /// Compare two serialized fingerprint files (or two images with `--from-images`).
    Compare {
        /// First fingerprint (or image with `--from-images`).
        left: PathBuf,
        /// Second fingerprint (or image with `--from-images`).
        right: PathBuf,
        /// Expect/compute the `32x32` fast prefilter plane (`OXFP02`).
        #[arg(long)]
        prefilter: bool,
        /// Treat `left` and `right` as PNG/JPEG/WebP image files instead of `.oxfp` binaries.
        #[arg(long)]
        from_images: bool,
        /// Resampling filter used when `--from-images` is active.
        #[arg(long, value_enum, default_value_t = CliFilter::Lanczos3)]
        filter: CliFilter,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTransform {
    Original,
    NightInverse,
    RgbInvert,
    Sepia,
    Contrast,
}

impl From<CliTransform> for DisplayTransform {
    fn from(value: CliTransform) -> Self {
        match value {
            CliTransform::Original => Self::Original,
            CliTransform::NightInverse => Self::HuePreservingNightInverse,
            CliTransform::RgbInvert => Self::RgbInvert,
            CliTransform::Sepia => Self::SepiaPaperNormalize,
            CliTransform::Contrast => Self::ContrastStretch,
        }
    }
}

#[derive(Debug, Args)]
struct AlignArgs {
    /// Reference image path (PNG, JPEG, or WebP).
    #[arg(long)]
    reference: PathBuf,
    /// Suspect image path (PNG, JPEG, or WebP).
    #[arg(long)]
    suspect: PathBuf,
    /// Destination path for the aligned output image (PNG, JPEG, or WebP).
    #[arg(long)]
    output: PathBuf,
    /// Optional display-transform inverse applied to `--suspect` before alignment.
    #[arg(long, value_enum, default_value_t = CliTransform::Original)]
    transform: CliTransform,
    /// Minimum verified geometric inliers required (default `12`).
    #[arg(long, default_value_t = 12)]
    min_inliers: usize,
    /// Deterministic RANSAC seed.
    #[arg(long, default_value_t = oximatch::DEFAULT_SEED)]
    seed: u64,
}

#[derive(Debug, Subcommand)]
enum VectorsAction {
    /// Verify built-in cryptographic and BCH vectors plus optional JSON fixture files.
    Verify {
        /// Optional path to a `container-golden-vectors.json` fixture to verify.
        #[arg(long)]
        container: Option<PathBuf>,
        /// Optional path to a `lease-golden-vectors.json` fixture to verify.
        #[arg(long)]
        lease: Option<PathBuf>,
    },
}

/// Minimal safe stderr subscriber so `--verbose` emits structured `tracing` events without
/// requiring external subscriber dependencies.
struct StderrSubscriber {
    verbose: bool,
    next_id: AtomicU64,
}

impl StderrSubscriber {
    const fn new(verbose: bool) -> Self {
        Self {
            verbose,
            next_id: AtomicU64::new(1),
        }
    }
}

struct LineVisitor {
    buf: String,
}

impl Visit for LineVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.buf, "{value:?}");
        } else {
            let _ = write!(self.buf, " {}={value:?}", field.name());
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.buf.push_str(value);
        } else {
            let _ = write!(self.buf, " {}={value}", field.name());
        }
    }
}

impl Subscriber for StderrSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        if self.verbose {
            true
        } else {
            *metadata.level() <= Level::WARN
        }
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let meta = event.metadata();
        let mut visitor = LineVisitor { buf: String::new() };
        event.record(&mut visitor);
        eprintln!("[{} {}] {}", meta.level(), meta.target(), visitor.buf);
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            let is_info = matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            );
            let _ = err.print();
            return ExitCode::from(if is_info { EXIT_OK } else { EXIT_ERROR });
        }
    };
    let _ = tracing::subscriber::set_global_default(StderrSubscriber::new(cli.verbose));

    match dispatch(cli.command) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            tracing::error!("{err}");
            ExitCode::from(EXIT_ERROR)
        }
    }
}

fn dispatch(command: Commands) -> Result<u8, String> {
    match command {
        Commands::Bch { action } => run_bch(action),
        Commands::Container { action } => run_container(action),
        Commands::Lease { action } => run_lease(action),
        Commands::Fingerprint { action } => run_fingerprint(action),
        Commands::Align(args) => run_align(args),
        Commands::Vectors { action } => run_vectors(action),
    }
}

fn parse_u64_payload(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    let parsed = if let Some(hex_str) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex_str, 16).map_err(|e| format!("invalid hex payload: {e}"))?
    } else {
        trimmed
            .parse::<u64>()
            .map_err(|e| format!("invalid decimal payload: {e}"))?
    };
    if parsed > MAX_PAYLOAD_61 {
        return Err(format!(
            "payload 0x{parsed:x} exceeds 61-bit maximum 0x{MAX_PAYLOAD_61:x}"
        ));
    }
    Ok(parsed)
}

fn parse_magic(raw: &str) -> Result<[u8; 4], String> {
    let bytes = raw.as_bytes();
    if !raw.is_ascii() || bytes.len() != 4 {
        return Err(format!(
            "magic must be exactly 4 ASCII characters, got {raw:?}"
        ));
    }
    Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_file_bounded(path: &Path, max_bytes: u64, label: &str) -> Result<Vec<u8>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open {label} '{}': {e}", path.display()))?;
    if let Ok(meta) = file.metadata()
        && meta.len() > max_bytes
    {
        return Err(format!(
            "{label} '{}' exceeds maximum allowed size ({} > {max_bytes} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {label} '{}': {e}", path.display()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!(
            "{label} '{}' exceeds maximum allowed size ({max_bytes} bytes)",
            path.display()
        ));
    }
    Ok(buf)
}

fn read_container_header_bounded(
    path: &Path,
    profile: &ContainerProfile,
) -> Result<Vec<u8>, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open container '{}': {e}", path.display()))?;
    let mut prefix = Vec::with_capacity(MAX_PREFIX_LEN);
    (&mut file)
        .take(MAX_PREFIX_LEN as u64)
        .read_to_end(&mut prefix)
        .map_err(|e| format!("failed to read container prefix '{}': {e}", path.display()))?;

    let header_len_u64 =
        ContainerHeader::len_from_prefix(profile, &prefix).map_err(|e| e.to_string())?;
    if header_len_u64 > MAX_CONTAINER_HEADER_BYTES {
        return Err(format!(
            "container header in '{}' exceeds maximum allowed size ({header_len_u64} > {MAX_CONTAINER_HEADER_BYTES} bytes)",
            path.display()
        ));
    }
    let header_len =
        usize::try_from(header_len_u64).map_err(|_| "container header length overflows usize")?;

    if header_len <= prefix.len() {
        prefix.truncate(header_len);
        return Ok(prefix);
    }

    let remaining = header_len - prefix.len();
    let old_len = prefix.len();
    prefix.resize(header_len, 0);
    file.read_exact(&mut prefix[old_len..])
        .map_err(|e| format!("failed to read container header '{}': {e}", path.display()))?;
    if remaining != header_len - old_len {
        return Err("truncated container header".to_string());
    }
    Ok(prefix)
}

fn checked_container_record(
    container: &[u8],
    entry: PageEntry,
    page_index: u32,
) -> Result<&[u8], String> {
    let range = entry.range();
    let start = usize::try_from(range.start)
        .map_err(|_| format!("container page {page_index} start offset overflows usize"))?;
    let end = usize::try_from(range.end)
        .map_err(|_| format!("container page {page_index} end offset overflows usize"))?;
    let expected_len = usize::try_from(entry.length())
        .map_err(|_| format!("container page {page_index} length overflows usize"))?;
    if start > end || end > container.len() || end - start != expected_len {
        return Err(format!(
            "container page {page_index} range {start}..{end} out of bounds for {}-byte container (expected length {expected_len})",
            container.len()
        ));
    }
    Ok(&container[start..end])
}

fn run_bch(action: BchAction) -> Result<u8, String> {
    let codec = Bch5Codec::new();
    match action {
        BchAction::Encode { payload, schema } => {
            let val = parse_u64_payload(&payload)?;
            let bits = codec
                .encode_with_schema(val, schema)
                .map_err(|e| e.to_string())?;
            let bitstring = bits_to_string(&bits);
            tracing::info!(payload = val, schema, "encoded BCH-5 codeword");
            println!("{bitstring}");
            Ok(EXIT_OK)
        }
        BchAction::Decode {
            bits,
            schema,
            allow_any_schema,
        } => {
            let parsed = parse_bitstring(bits.trim()).map_err(|e| e.to_string())?;
            let decoded = if allow_any_schema {
                codec.decode(&parsed)
            } else {
                codec.decode_strict_with_schema(&parsed, schema)
            }
            .map_err(|e| e.to_string())?;
            tracing::info!(
                payload = decoded.payload,
                schema = decoded.schema,
                corrected_bits = decoded.corrected_bits,
                "decoded BCH-5 codeword"
            );
            println!("payload_hex=0x{:016x}", decoded.payload);
            println!("payload_dec={}", decoded.payload);
            println!("schema={}", decoded.schema);
            println!("corrected_bits={}", decoded.corrected_bits);
            Ok(EXIT_OK)
        }
    }
}

fn run_container(action: ContainerAction) -> Result<u8, String> {
    match action {
        ContainerAction::Inspect {
            path,
            magic,
            version,
        } => {
            let magic_bytes = parse_magic(&magic)?;
            let profile = ContainerProfile {
                magic: magic_bytes,
                version,
                ..ContainerProfile::default()
            };

            let header_bytes = read_container_header_bounded(&path, &profile)?;
            let header =
                ContainerHeader::parse(&profile, &header_bytes).map_err(|e| e.to_string())?;

            tracing::info!(
                pages = header.pages.len(),
                total_len = header.total_len(),
                "parsed container header"
            );
            println!("magic={magic}");
            println!("version={version}");
            println!("document_sha256={}", header.document_sha256.to_hex());
            println!("rendition={}", header.rendition);
            println!("page_count={}", header.pages.len());
            println!("total_len={}", header.total_len());
            for (idx, page) in header.pages.iter().enumerate() {
                println!(
                    "page[{idx}] offset={} length={} range={}",
                    page.offset(),
                    page.length(),
                    page.http_range_header()
                );
            }
            Ok(EXIT_OK)
        }
    }
}

fn run_lease(action: LeaseAction) -> Result<u8, String> {
    match action {
        LeaseAction::Verify {
            path,
            public_key,
            magic,
            version,
            user_id_hash,
            device_id,
        } => {
            let magic_bytes = parse_magic(&magic)?;
            let key_bytes = hex::decode(public_key.trim())
                .map_err(|e| format!("invalid hex public key: {e}"))?;
            let key_arr: [u8; 32] = key_bytes
                .try_into()
                .map_err(|_| "public key must be exactly 32 bytes (64 hex chars)".to_string())?;
            let verifying_key = VerifyingKey::from_bytes(&key_arr)
                .map_err(|e| format!("invalid Ed25519 verifying key: {e}"))?;

            let profile = LeaseProfile {
                magic: magic_bytes,
                version,
            };
            let bytes = read_file_bounded(&path, MAX_LEASE_FILE_BYTES, "lease")?;
            let lease = LeaseContainer::<Value>::parse_and_verify(profile, &verifying_key, &bytes)
                .map_err(|e| e.to_string())?;

            match (user_id_hash.as_deref(), device_id.as_deref()) {
                (Some(user), Some(dev)) => {
                    let ctx = ExpectedLeaseContext {
                        user_id_hash: user,
                        device_id: dev,
                    };
                    lease.verify_context(&ctx).map_err(|e| e.to_string())?;
                }
                (None, None) => {}
                _ => {
                    return Err(
                        "both --user-id-hash and --device-id must be supplied together".to_string(),
                    );
                }
            }

            let manifest = lease.manifest();
            tracing::info!(
                asset_id = manifest.asset_id.as_str(),
                pages = manifest.pages.len(),
                "verified offline lease signature and manifest"
            );
            println!("verified=true");
            println!("asset_id={}", manifest.asset_id);
            println!("device_id={}", manifest.device_id);
            println!("issuance_id={}", manifest.issuance_id);
            println!("issued_at={}", manifest.issued_at);
            println!("lease_expires_at={}", manifest.lease_expires_at);
            println!("page_count={}", manifest.pages.len());
            Ok(EXIT_OK)
        }
        LeaseAction::CheckExpiry {
            elapsed_ms,
            lease_seconds,
            issued_at,
            expires_at,
        } => {
            let duration_secs = match (lease_seconds, issued_at, expires_at) {
                (Some(secs), None, None) => secs,
                (None, Some(issued), Some(expires)) => {
                    if expires <= issued {
                        return Err("--expires-at must be strictly greater than --issued-at".into());
                    }
                    expires - issued
                }
                _ => {
                    return Err(
                        "provide either --lease-seconds OR both --issued-at and --expires-at"
                            .to_string(),
                    );
                }
            };
            let expired = MonotonicLeaseCheck::is_expired(elapsed_ms, duration_secs);
            tracing::info!(
                elapsed_ms,
                lease_seconds = duration_secs,
                expired,
                "evaluated lease expiry"
            );
            println!("expired={expired}");
            println!("status={}", if expired { "expired" } else { "valid" });
            Ok(if expired { EXIT_EXPIRED } else { EXIT_OK })
        }
    }
}

fn make_fingerprint_profile(prefilter: bool, filter: CliFilter) -> FingerprintProfile {
    let mut profile = if prefilter {
        FingerprintProfile::with_prefilter()
    } else {
        FingerprintProfile::standard()
    };
    profile.filter = filter.into();
    profile
}

fn load_rgb8_image(path: &Path) -> Result<(Vec<u8>, u32, u32), String> {
    let encoded = read_file_bounded(path, MAX_IMAGE_FILE_BYTES, "image")?;

    let mut dim_reader = image::ImageReader::new(Cursor::new(&encoded))
        .with_guessed_format()
        .map_err(|e| format!("failed to probe image '{}': {e}", path.display()))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_IMAGE_DECODE_ALLOC_BYTES);
    dim_reader.limits(limits.clone());

    let (w, h) = dim_reader
        .into_dimensions()
        .map_err(|e| format!("failed to read image dimensions '{}': {e}", path.display()))?;
    if w == 0 || h == 0 || w > MAX_IMAGE_DIMENSION || h > MAX_IMAGE_DIMENSION {
        return Err(format!(
            "image '{}' dimensions {w}x{h} exceed limit {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}",
            path.display()
        ));
    }
    let pixels = u64::from(w) * u64::from(h);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(format!(
            "image '{}' pixel count {pixels} exceeds limit {MAX_IMAGE_PIXELS}",
            path.display()
        ));
    }

    let mut decode_reader = image::ImageReader::new(Cursor::new(&encoded))
        .with_guessed_format()
        .map_err(|e| format!("failed to probe image '{}': {e}", path.display()))?;
    decode_reader.limits(limits);
    let dyn_img = decode_reader
        .decode()
        .map_err(|e| format!("failed to decode image '{}': {e}", path.display()))?;
    let rgb = dyn_img.to_rgb8();
    let (dw, dh) = rgb.dimensions();
    Ok((rgb.into_raw(), dw, dh))
}

fn run_fingerprint(action: FingerprintAction) -> Result<u8, String> {
    match action {
        FingerprintAction::Compute {
            image: img_path,
            output,
            prefilter,
            filter,
        } => {
            let profile = make_fingerprint_profile(prefilter, filter);
            let (raw, w, h) = load_rgb8_image(&img_path)?;
            let view = Rgb8View::new_packed(&raw, w, h).map_err(|e| e.to_string())?;
            let fp = PageFingerprint::compute(view, profile).map_err(|e| e.to_string())?;
            fs::write(&output, fp.as_bytes())
                .map_err(|e| format!("failed to write fingerprint '{}': {e}", output.display()))?;
            tracing::info!(
                width = w,
                height = h,
                bytes = fp.as_bytes().len(),
                "computed page fingerprint"
            );
            println!("output={}", output.display());
            println!("bytes={}", fp.as_bytes().len());
            println!("prefilter={prefilter}");
            Ok(EXIT_OK)
        }
        FingerprintAction::Compare {
            left,
            right,
            prefilter,
            from_images,
            filter,
        } => {
            let profile = make_fingerprint_profile(prefilter, filter);
            let (left_fp, right_fp) = if from_images {
                let (lraw, lw, lh) = load_rgb8_image(&left)?;
                let (rraw, rw, rh) = load_rgb8_image(&right)?;
                let lv = Rgb8View::new_packed(&lraw, lw, lh).map_err(|e| e.to_string())?;
                let rv = Rgb8View::new_packed(&rraw, rw, rh).map_err(|e| e.to_string())?;
                (
                    PageFingerprint::compute(lv, profile).map_err(|e| e.to_string())?,
                    PageFingerprint::compute(rv, profile).map_err(|e| e.to_string())?,
                )
            } else {
                let max_fp_bytes = profile.encoded_len() as u64;
                let lb = read_file_bounded(&left, max_fp_bytes, "fingerprint")?;
                let rb = read_file_bounded(&right, max_fp_bytes, "fingerprint")?;
                (
                    PageFingerprint::from_bytes(&lb, profile).map_err(|e| e.to_string())?,
                    PageFingerprint::from_bytes(&rb, profile).map_err(|e| e.to_string())?,
                )
            };

            let lref = left_fp.as_ref();
            let rref = right_fp.as_ref();
            let ncc_coarse = lref.ncc_coarse(&rref);
            let ncc_fine = lref.ncc_fine(&rref);
            let cos_coarse = lref.cosine_coarse(&rref);
            let cos_fine = lref.cosine_fine(&rref);

            tracing::info!(ncc_coarse, ncc_fine, "compared fingerprints");
            if let Some(ncc_pre) = lref.ncc_prefilter(&rref) {
                println!("ncc_prefilter={ncc_pre:.6}");
            }
            if let Some(cos_pre) = lref.cosine_prefilter(&rref) {
                println!("cosine_prefilter={cos_pre:.6}");
            }
            println!("ncc_coarse={ncc_coarse:.6}");
            println!("ncc_fine={ncc_fine:.6}");
            println!("cosine_coarse={cos_coarse:.6}");
            println!("cosine_fine={cos_fine:.6}");
            Ok(EXIT_OK)
        }
    }
}

fn run_align(args: AlignArgs) -> Result<u8, String> {
    let (ref_rgb, ref_w, ref_h) = load_rgb8_image(&args.reference)?;
    let (sus_rgb, sus_w, sus_h) = load_rgb8_image(&args.suspect)?;

    let transform: DisplayTransform = args.transform.into();
    let prepared_suspect = if transform == DisplayTransform::Original {
        sus_rgb
    } else {
        let view = Rgb8View::new_packed(&sus_rgb, sus_w, sus_h).map_err(|e| e.to_string())?;
        apply_display_transform(&view.into(), transform).into_bytes()
    };

    let cfg = oximatch::AlignConfig {
        min_inliers: args.min_inliers,
        seed: args.seed,
        ..oximatch::AlignConfig::default()
    };

    let result = oximatch::align_rgb8(
        &ref_rgb,
        ref_w,
        ref_h,
        &prepared_suspect,
        sus_w,
        sus_h,
        [255, 255, 255],
        &cfg,
    )
    .map_err(|e| e.to_string())?;

    let out_img = image::RgbImage::from_raw(result.width, result.height, result.aligned)
        .ok_or_else(|| {
            "internal buffer dimension mismatch while saving aligned image".to_string()
        })?;
    out_img.save(&args.output).map_err(|e| {
        format!(
            "failed to write aligned image '{}': {e}",
            args.output.display()
        )
    })?;

    let m = result.homography.as_array();
    tracing::info!(
        inliers = result.inliers,
        total_matches = result.total_matches,
        mean_reprojection_error_px = result.mean_reprojection_error_px,
        "aligned suspect image onto reference"
    );
    println!("output={}", args.output.display());
    println!("width={}", result.width);
    println!("height={}", result.height);
    println!("inliers={}", result.inliers);
    println!("total_matches={}", result.total_matches);
    println!(
        "mean_reprojection_error_px={:.6}",
        result.mean_reprojection_error_px
    );
    println!(
        "homography=[{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8}]",
        m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]
    );
    Ok(EXIT_OK)
}

fn run_vectors(action: VectorsAction) -> Result<u8, String> {
    match action {
        VectorsAction::Verify { container, lease } => {
            verify_builtin_vectors()?;
            println!("builtin_bch=ok");
            println!("builtin_container=ok");
            println!("builtin_lease=ok");
            println!("builtin_fingerprint=ok");

            if let Some(path) = container {
                verify_container_fixture(&path)?;
                println!("fixture_container=ok");
            }
            if let Some(path) = lease {
                verify_lease_fixture(&path)?;
                println!("fixture_lease=ok");
            }
            tracing::info!("all golden vectors verified");
            Ok(EXIT_OK)
        }
    }
}

fn verify_builtin_vectors() -> Result<(), String> {
    let codec = Bch5Codec::new();
    let payload = 0x1234_5678_9abc_def0 & MAX_PAYLOAD_61;
    let mut cw = codec.encode(payload).map_err(|e| e.to_string())?;
    for idx in [0usize, 19, 60, 61, 95] {
        cw[idx] ^= 1;
    }
    let dec = codec.decode_strict(&cw).map_err(|e| e.to_string())?;
    if dec.payload != payload || dec.corrected_bits != 5 || dec.schema != DEFAULT_SCHEMA {
        return Err("built-in BCH-5 5-bit recovery vector failed".into());
    }
    let bad = [1u8; 100];
    if codec.decode_strict(&bad).is_ok() {
        return Err("built-in BCH-5 fail-closed rejection vector failed".into());
    }

    let profile = ContainerProfile::default();
    let dek = Key256::from_bytes([0x5a; 32]);
    let kek = Key256::from_bytes([0x7c; 32]);
    let doc = Sha256Digest::digest(b"oxiseal cli builtin vector");
    let expected = ExpectedContainer {
        document_sha256: &doc,
        object_name: "pages.oxis",
        rendition: "avif-1600",
    };
    let page0 = b"vector page 0";
    let mut writer = ContainerWriter::new(
        Vec::new(),
        profile.clone(),
        &dek,
        &expected,
        &[page0.len() as u32],
    )
    .map_err(|e| e.to_string())?;
    writer
        .write_page_with_nonce([0x31; NONCE_LEN], page0)
        .map_err(|e| e.to_string())?;
    let (bytes, _) = writer.finish().map_err(|e| e.to_string())?;
    let header = ContainerHeader::parse(&profile, &bytes).map_err(|e| e.to_string())?;
    let entry = header.page(0).map_err(|e| e.to_string())?;
    let rec = checked_container_record(&bytes, entry, 0)?;
    let plain = header
        .open_page(&profile, &dek, &expected, 0, rec)
        .map_err(|e| e.to_string())?;
    if plain != page0 {
        return Err("built-in container round-trip mismatch".into());
    }
    let wrapped = wrap_key_with_nonce(&profile, &kek, &dek, [0x35; NONCE_LEN], "ctx-1")
        .map_err(|e| e.to_string())?;
    let unwrapped = unwrap_key(&profile, &kek, "ctx-1", &wrapped).map_err(|e| e.to_string())?;
    if unwrapped.as_bytes() != dek.as_bytes() {
        return Err("built-in key wrap round-trip mismatch".into());
    }

    let lease_profile = LeaseProfile::default();
    let signing_key = SigningKey::from_bytes(&[0x24; 32]);
    let user = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    let device = "00000000-0000-4000-8000-000000000001";
    let asset = "00000000-0000-4000-8000-000000000002";
    let issuance = "00000000-0000-4000-8000-000000000003";
    let mut builder = LeaseBuilder::<EmptyMetadata>::new(
        lease_profile,
        &signing_key,
        &dek,
        user,
        device,
        asset,
        issuance,
        1_800_000_000,
        1_800_001_000,
    )
    .map_err(|e| e.to_string())?;
    builder
        .add_page_with_nonce(1, [0x11; NONCE_LEN], b"leased page", EmptyMetadata {})
        .map_err(|e| e.to_string())?;
    let mut lease_bytes = builder.build().map_err(|e| e.to_string())?;
    let lease = LeaseContainer::<EmptyMetadata>::parse_and_verify(
        lease_profile,
        &signing_key.verifying_key(),
        &lease_bytes,
    )
    .map_err(|e| e.to_string())?;
    let ctx = ExpectedLeaseContext {
        user_id_hash: user,
        device_id: device,
    };
    let lp = lease.open_page(1, &dek, &ctx).map_err(|e| e.to_string())?;
    if lp != b"leased page"
        || MonotonicLeaseCheck::is_expired_for_manifest(999_999, lease.manifest())
        || !MonotonicLeaseCheck::is_expired_for_manifest(1_000_000, lease.manifest())
    {
        return Err("built-in lease verification failed".into());
    }
    lease_bytes[10] ^= 1;
    if LeaseContainer::<EmptyMetadata>::parse_and_verify(
        lease_profile,
        &signing_key.verifying_key(),
        &lease_bytes,
    )
    .unwrap_err()
        != LeaseError::InvalidSignature
    {
        return Err("built-in lease tamper check failed".into());
    }

    let mut grad = Gray8Image::new_filled(64, 64, [0]).map_err(|e| e.to_string())?;
    for (i, px) in grad.bytes_mut().iter_mut().enumerate() {
        *px = (i & 0xff) as u8;
    }
    let fp = PageFingerprint::compute(grad.as_view(), FingerprintProfile::standard())
        .map_err(|e| e.to_string())?;
    if (fp.as_ref().ncc_coarse(&fp.as_ref()) - 1.0).abs() > 1e-12 {
        return Err("built-in fingerprint self-NCC failed".into());
    }
    let blank = Gray8Image::new_filled(32, 32, [255]).map_err(|e| e.to_string())?;
    let blank_fp = PageFingerprint::compute(blank.as_view(), FingerprintProfile::standard())
        .map_err(|e| e.to_string())?;
    if blank_fp.as_ref().ncc_coarse(&blank_fp.as_ref()) != 0.0 {
        return Err("built-in fingerprint blank fail-closed check failed".into());
    }

    Ok(())
}

fn decode_hex_field(v: &Value, field: &str) -> Result<Vec<u8>, String> {
    let s = v
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string field '{field}'"))?;
    hex::decode(s).map_err(|e| format!("invalid hex in '{field}': {e}"))
}

fn read_json_fixture(path: &Path) -> Result<Value, String> {
    let raw_bytes = read_file_bounded(path, MAX_JSON_FIXTURE_BYTES, "vector fixture")?;
    let raw = String::from_utf8(raw_bytes)
        .map_err(|e| format!("fixture '{}' is not valid UTF-8: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("invalid JSON: {e}"))
}

fn verify_container_fixture(path: &Path) -> Result<(), String> {
    let json = read_json_fixture(path)?;

    let container = decode_hex_field(&json, "container_hex")?;
    let dek_bytes: [u8; 32] = decode_hex_field(&json, "test_dek_hex")?
        .try_into()
        .map_err(|_| "test_dek_hex must be 32 bytes".to_string())?;
    let dek = Key256::from_bytes(dek_bytes);
    let doc_hex = json["document_sha256"]
        .as_str()
        .ok_or("missing document_sha256")?;
    let doc = Sha256Digest::parse(doc_hex).map_err(|e| e.to_string())?;
    let object_name = json["object_name"].as_str().ok_or("missing object_name")?;
    let rendition = json["rendition"].as_str().ok_or("missing rendition")?;

    let profile = ContainerProfile::default();
    let header = ContainerHeader::parse(&profile, &container).map_err(|e| e.to_string())?;
    let expected = ExpectedContainer {
        document_sha256: &doc,
        object_name,
        rendition,
    };

    let pages = json["pages"].as_array().ok_or("missing pages array")?;
    for page in pages {
        let idx_u64 = page["page_index"].as_u64().ok_or("missing page_index")?;
        let idx = u32::try_from(idx_u64)
            .map_err(|_| format!("container fixture page_index {idx_u64} exceeds u32::MAX"))?;
        let entry = header.page(idx).map_err(|e| e.to_string())?;
        let record = checked_container_record(&container, entry, idx)?;
        let pt = header
            .open_page(&profile, &dek, &expected, idx, record)
            .map_err(|e| e.to_string())?;
        let expected_pt = decode_hex_field(page, "plaintext_hex")?;
        if pt != expected_pt {
            return Err(format!("container fixture page {idx} plaintext mismatch"));
        }
        let aad = decode_hex_field(page, "aad_hex")?;
        let direct = open_record(&dek, &aad, record).map_err(|e| e.to_string())?;
        if direct != expected_pt {
            return Err(format!("container fixture page {idx} open_record mismatch"));
        }
    }

    if let Some(obj) = json.get("sealed_object") {
        let aad = decode_hex_field(obj, "aad_hex")?;
        let rec = decode_hex_field(obj, "record_hex")?;
        let pt = decode_hex_field(obj, "plaintext_hex")?;
        let opened = open_record(&dek, &aad, &rec).map_err(|e| e.to_string())?;
        if opened != pt {
            return Err("container fixture sealed_object mismatch".into());
        }
    }

    if let Some(wrap) = json.get("key_wrap") {
        let kek_bytes: [u8; 32] = decode_hex_field(&json, "test_kek_hex")?
            .try_into()
            .map_err(|_| "test_kek_hex must be 32 bytes".to_string())?;
        let kek = Key256::from_bytes(kek_bytes);
        let ctx = wrap["context"].as_str().ok_or("missing key_wrap.context")?;
        let wrapped = decode_hex_field(wrap, "wrapped_hex")?;
        let unwrapped = unwrap_key(&profile, &kek, ctx, &wrapped).map_err(|e| e.to_string())?;
        if unwrapped.as_bytes() != dek.as_bytes() {
            return Err("container fixture key_wrap mismatch".into());
        }
    }

    if let Some(first) = pages.first() {
        let nonce: [u8; NONCE_LEN] = decode_hex_field(first, "nonce_hex")?
            .try_into()
            .map_err(|_| "page nonce_hex must be 12 bytes".to_string())?;
        let aad = decode_hex_field(first, "aad_hex")?;
        let pt = decode_hex_field(first, "plaintext_hex")?;
        let sealed = seal_record_with_nonce(&dek, nonce, &aad, &pt).map_err(|e| e.to_string())?;
        let entry = header.page(0).map_err(|e| e.to_string())?;
        let record = checked_container_record(&container, entry, 0)?;
        if sealed != record {
            return Err("container fixture page 0 deterministic reseal mismatch".into());
        }
    }

    Ok(())
}

fn verify_lease_fixture(path: &Path) -> Result<(), String> {
    let json = read_json_fixture(path)?;

    let container = decode_hex_field(&json, "container_hex")?;
    let pub_bytes: [u8; 32] = decode_hex_field(&json, "ed25519_public_hex")?
        .try_into()
        .map_err(|_| "ed25519_public_hex must be 32 bytes".to_string())?;
    let verifying_key = VerifyingKey::from_bytes(&pub_bytes)
        .map_err(|e| format!("invalid fixture public key: {e}"))?;
    let dek_bytes: [u8; 32] = decode_hex_field(&json, "test_dek_hex")?
        .try_into()
        .map_err(|_| "test_dek_hex must be 32 bytes".to_string())?;
    let dek = Key256::from_bytes(dek_bytes);

    let profile = LeaseProfile::default();
    let lease = LeaseContainer::<Value>::parse_and_verify(profile, &verifying_key, &container)
        .map_err(|e| e.to_string())?;
    let manifest = lease.manifest();
    let ctx = ExpectedLeaseContext {
        user_id_hash: &manifest.user_id_hash,
        device_id: &manifest.device_id,
    };

    let pages = json["pages"]
        .as_array()
        .ok_or("missing lease pages array")?;
    for page in pages {
        let num_u64 = page["page_number"].as_u64().ok_or("missing page_number")?;
        let num = u32::try_from(num_u64)
            .map_err(|_| format!("lease fixture page_number {num_u64} exceeds u32::MAX"))?;
        let expected_pt = decode_hex_field(page, "plaintext_hex")?;
        let actual_pt = lease
            .open_page(num, &dek, &ctx)
            .map_err(|e| e.to_string())?;
        if actual_pt != expected_pt {
            return Err(format!("lease fixture page {num} plaintext mismatch"));
        }
    }

    if let Some(cases) = json["lease_cases"].as_array() {
        for case in cases {
            let elapsed = case["elapsed_milliseconds"]
                .as_u64()
                .ok_or("missing elapsed_milliseconds")?;
            let expected_expired = case["expired"].as_bool().ok_or("missing expired bool")?;
            if MonotonicLeaseCheck::is_expired_for_manifest(elapsed, manifest) != expected_expired {
                return Err(format!("lease fixture expiry mismatch at {elapsed}ms"));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_magic_enforces_exact_four_ascii_characters() {
        assert_eq!(parse_magic("OXIS").unwrap(), *b"OXIS");
        assert!(parse_magic("OXI").is_err());
        assert!(parse_magic("OXISE").is_err());
        // Four UTF-8 bytes, but non-ASCII characters must be rejected.
        let non_ascii = "\u{00e9}\u{00e9}";
        assert_eq!(non_ascii.len(), 4);
        assert!(parse_magic(non_ascii).is_err());
    }
}
