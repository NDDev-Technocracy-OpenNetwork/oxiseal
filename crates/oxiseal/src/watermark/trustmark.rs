//! Adobe TrustMark-P invisible forensic watermarking over dynamically loaded ONNX Runtime.
//!
//! External ONNX weight files (`encoder_P.onnx` and `decoder_P.onnx`, opset 17) are verified
//! with constant-time SHA-256 before loading into reusable, bounded-memory `ort` sessions.
//! No model weights or ONNX Runtime binaries are bundled or downloaded at build or run time.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use ort::environment::Environment;
use ort::ep;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use oxibch::{Bch5Codec, CODEWORD_BITS, DEFAULT_SCHEMA, MAX_SCHEMA, threshold_soft_bits};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::pixel::{ImageView, PixelBuffer, PixelFormat};

use super::{DecodedWatermark, WatermarkEngine, WatermarkError};

/// Stable scheme identifier reported by [`TrustMarkEngine`].
pub const TRUSTMARK_P_SCHEME_ID: &str = "trustmark-p-bch5";

/// Expected SHA-256 digest of Adobe TrustMark-P `encoder_P.onnx` (MIT, opset 17).
pub const TRUSTMARK_P_ENCODER_SHA256: &str =
    "053441c9c9f05fc158ccba71c610d9d58fcd2c82d1912bf0ffcee988cf2f74c8";

/// Expected SHA-256 digest of Adobe TrustMark-P `decoder_P.onnx` (MIT, opset 17).
pub const TRUSTMARK_P_DECODER_SHA256: &str =
    "be6d7c33f8a7b376f179e75f3f7c58ff816a9ac7bb6d37fd0a729a635f624c35";

/// Square spatial resolution expected by the TrustMark-P encoder (`256x256`).
pub(crate) const ENCODER_SIDE: u32 = 256;

/// Square spatial resolution expected by the TrustMark-P decoder (`224x224`).
pub(crate) const DECODER_SIDE: u32 = 224;

/// Variant-P strength multiplier from Adobe TrustMark (`1.25 * strength`).
pub(crate) const TRUSTMARK_P_STRENGTH_MULTIPLIER: f32 = 1.25;

/// Symmetric perturbation clamp applied to TrustMark-P residuals (`[-0.2, 0.2]`).
pub(crate) const RESIDUAL_CLAMP_LIMIT: f32 = 0.2;

/// Border width softened to per-channel mean during TrustMark-P boundary artifact mitigation.
const BOUNDARY_BORDER_PX: usize = 2;

/// Minimum allowed watermark strength multiplier.
pub const MIN_STRENGTH: f32 = 0.1;

/// Maximum allowed watermark strength multiplier.
pub const MAX_STRENGTH: f32 = 2.0;

/// Default TrustMark-P watermark strength multiplier (`1.0`).
pub const DEFAULT_STRENGTH: f32 = 1.0;

const ENCODER_IMAGE_INPUT: &str = "onnx::Concat_0";
const ENCODER_BITS_INPUT: &str = "onnx::Gemm_1";
const ENCODER_IMAGE_OUTPUT: &str = "image";
const DECODER_IMAGE_INPUT: &str = "image";
const DECODER_LOGITS_OUTPUT: &str = "output";
const HASH_READ_BUFFER_LEN: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
enum ResolvedOrtDylib {
    File(PathBuf),
    SystemDefault(PathBuf),
}

impl ResolvedOrtDylib {
    fn as_path(&self) -> &Path {
        match self {
            Self::File(path) | Self::SystemDefault(path) => path.as_path(),
        }
    }

    fn display_label(&self) -> String {
        match self {
            Self::File(path) => path.display().to_string(),
            Self::SystemDefault(name) => format!("system default ({})", name.display()),
        }
    }
}

struct SharedOrtRuntime {
    env: Environment,
    dylib: ResolvedOrtDylib,
}

static SHARED_ORT_ENV: Mutex<Option<SharedOrtRuntime>> = Mutex::new(None);

/// Bounded-memory ONNX Runtime session configuration for [`TrustMarkEngine`].
///
/// Defaults minimize steady-state and burst RAM usage on memory-constrained servers:
/// `intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `enable_cpu_mem_arena = false`,
/// `enable_mem_pattern = false`, and `max_concurrent_inferences = 2`.
///
/// Each [`TrustMarkEngine`] owns one encoder `Mutex<Session>` and one decoder `Mutex<Session>`:
/// setting `max_concurrent_inferences` to `1` serializes all inference across both sessions,
/// `2` allows at most one `embed` and one `extract` call concurrently, and values above `2` do
/// not create additional ONNX Runtime sessions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrtRuntimeConfig {
    /// Threads used within individual ONNX operators (default `1`, must be `>= 1`).
    pub intra_op_num_threads: usize,
    /// Threads used across independent graph branches (default `1`, must be `>= 1`).
    pub inter_op_num_threads: usize,
    /// Whether ONNX Runtime enables its CPU memory arena (default `false`).
    pub enable_cpu_mem_arena: bool,
    /// Whether ONNX Runtime enables static memory pattern reuse (default `false`).
    pub enable_mem_pattern: bool,
    /// Maximum simultaneous inference calls allowed through one engine (default `2`, must be `>= 1`).
    ///
    /// One engine holds one encoder session mutex and one decoder session mutex: `1` serializes
    /// all calls, `2` allows at most one `embed` and one `extract` in parallel, and values above
    /// `2` do not add parallel sessions.
    pub max_concurrent_inferences: usize,
}

impl Default for OrtRuntimeConfig {
    fn default() -> Self {
        Self {
            intra_op_num_threads: 1,
            inter_op_num_threads: 1,
            enable_cpu_mem_arena: false,
            enable_mem_pattern: false,
            max_concurrent_inferences: 2,
        }
    }
}

impl OrtRuntimeConfig {
    /// Validates all runtime bounds.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError::InvalidConfig`] if any thread count or concurrency limit is `0`.
    pub fn validate(&self) -> Result<(), WatermarkError> {
        if self.intra_op_num_threads == 0 {
            return Err(WatermarkError::InvalidConfig(
                "intra_op_num_threads must be >= 1".to_owned(),
            ));
        }
        if self.inter_op_num_threads == 0 {
            return Err(WatermarkError::InvalidConfig(
                "inter_op_num_threads must be >= 1".to_owned(),
            ));
        }
        if self.max_concurrent_inferences == 0 {
            return Err(WatermarkError::InvalidConfig(
                "max_concurrent_inferences must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Configuration for [`TrustMarkEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrustMarkConfig {
    /// Path to the external `encoder_P.onnx` file on disk.
    pub encoder_path: PathBuf,
    /// Path to the external `decoder_P.onnx` file on disk.
    pub decoder_path: PathBuf,
    /// Expected 64-character hexadecimal SHA-256 digest for `encoder_path`.
    pub expected_encoder_sha256: String,
    /// Expected 64-character hexadecimal SHA-256 digest for `decoder_path`.
    pub expected_decoder_sha256: String,
    /// Optional explicit path to the ONNX Runtime shared library.
    ///
    /// When `None`, [`TrustMarkEngine::new`] checks the `ORT_DYLIB_PATH` environment variable
    /// and otherwise falls back to the platform default shared-library name.
    ///
    /// ONNX Runtime supports only one loaded dynamic library and one process-global environment
    /// per process. Every [`TrustMarkEngine::new`] call validates this path fail-closed and
    /// rejects nonexistent paths with [`WatermarkError::MissingArtifact`] or paths that conflict
    /// with the runtime already loaded in the process with [`WatermarkError::RuntimeLoad`].
    pub ort_dylib_path: Option<PathBuf>,
    /// Residual strength multiplier (default `1.0`, valid range `0.1..=2.0`).
    pub strength: f32,
    /// When `true`, BCH-5 extraction rejects any bit flip inside the 4-bit schema suffix.
    pub strict_schema: bool,
    /// 4-bit BCH-5 schema identifier (default [`oxibch::DEFAULT_SCHEMA`], `0b0001`).
    pub schema: u8,
    /// Bounded-memory ONNX Runtime session and concurrency settings.
    pub runtime: OrtRuntimeConfig,
}

impl TrustMarkConfig {
    /// Creates a TrustMark-P configuration pinned to the official Adobe TrustMark-P SHA-256 digests.
    #[must_use]
    pub fn new(encoder_path: impl Into<PathBuf>, decoder_path: impl Into<PathBuf>) -> Self {
        Self {
            encoder_path: encoder_path.into(),
            decoder_path: decoder_path.into(),
            expected_encoder_sha256: TRUSTMARK_P_ENCODER_SHA256.to_owned(),
            expected_decoder_sha256: TRUSTMARK_P_DECODER_SHA256.to_owned(),
            ort_dylib_path: None,
            strength: DEFAULT_STRENGTH,
            strict_schema: false,
            schema: DEFAULT_SCHEMA,
            runtime: OrtRuntimeConfig::default(),
        }
    }

    /// Validates all configuration parameters without touching the filesystem or ONNX Runtime.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError::InvalidConfig`] if `strength`, `schema`, SHA-256 digests, or
    /// `runtime` settings are invalid.
    pub fn validate(&self) -> Result<(), WatermarkError> {
        if !self.strength.is_finite() || !(MIN_STRENGTH..=MAX_STRENGTH).contains(&self.strength) {
            return Err(WatermarkError::InvalidConfig(format!(
                "strength must be finite and within {MIN_STRENGTH}..={MAX_STRENGTH}, got {}",
                self.strength
            )));
        }
        if self.schema > MAX_SCHEMA {
            return Err(WatermarkError::InvalidConfig(format!(
                "schema must be within 0..={MAX_SCHEMA}, got {}",
                self.schema
            )));
        }
        let _ = parse_sha256_hex("encoder", &self.expected_encoder_sha256)?;
        let _ = parse_sha256_hex("decoder", &self.expected_decoder_sha256)?;
        self.runtime.validate()?;
        Ok(())
    }
}

/// Streams a model file from disk in fixed-size chunks and verifies its SHA-256 digest in
/// constant time (`subtle::ConstantTimeEq`).
///
/// # Errors
///
/// Returns [`WatermarkError::InvalidConfig`] if `expected_sha256_hex` is not a 64-character hex
/// SHA-256 digest, [`WatermarkError::MissingArtifact`] if `path` does not exist,
/// [`WatermarkError::Io`] on read failure, or [`WatermarkError::WeightDigestMismatch`] on hash
/// mismatch.
pub fn verify_model_file(
    label: &'static str,
    path: &Path,
    expected_sha256_hex: &str,
) -> Result<[u8; 32], WatermarkError> {
    let expected = parse_sha256_hex(label, expected_sha256_hex)?;
    let file = File::open(path).map_err(|source| map_io_error(label, path, source))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; HASH_READ_BUFFER_LEN];
    loop {
        let read = reader.read(&mut buf).map_err(|source| WatermarkError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let actual: [u8; 32] = hasher.finalize().into();
    compare_digest_ct(label, path, expected, actual)?;
    Ok(actual)
}

fn read_verified_model_bytes(
    label: &'static str,
    path: &Path,
    expected_sha256_hex: &str,
) -> Result<Vec<u8>, WatermarkError> {
    let expected = parse_sha256_hex(label, expected_sha256_hex)?;
    let bytes = std::fs::read(path).map_err(|source| map_io_error(label, path, source))?;
    let actual: [u8; 32] = Sha256::digest(&bytes).into();
    compare_digest_ct(label, path, expected, actual)?;
    Ok(bytes)
}

fn parse_sha256_hex(label: &'static str, hex_str: &str) -> Result<[u8; 32], WatermarkError> {
    let mut out = [0u8; 32];
    hex::decode_to_slice(hex_str, &mut out).map_err(|err| {
        WatermarkError::InvalidConfig(format!(
            "invalid expected SHA-256 hex digest for {label}: {err}"
        ))
    })?;
    Ok(out)
}

fn compare_digest_ct(
    label: &'static str,
    path: &Path,
    expected: [u8; 32],
    actual: [u8; 32],
) -> Result<(), WatermarkError> {
    if bool::from(actual.ct_eq(&expected)) {
        Ok(())
    } else {
        Err(WatermarkError::WeightDigestMismatch {
            label,
            path: path.to_path_buf(),
            expected: hex::encode(expected),
            actual: hex::encode(actual),
        })
    }
}

fn map_io_error(label: &'static str, path: &Path, source: std::io::Error) -> WatermarkError {
    if source.kind() == std::io::ErrorKind::NotFound {
        WatermarkError::MissingArtifact {
            label,
            path: path.to_path_buf(),
        }
    } else {
        WatermarkError::Io {
            path: path.to_path_buf(),
            source,
        }
    }
}

/// Lightweight pure-Rust concurrency limiter backed by `Mutex` + `Condvar`.
#[derive(Debug)]
struct ConcurrencyLimiter {
    max_permits: usize,
    in_flight: Mutex<usize>,
    available: Condvar,
}

impl ConcurrencyLimiter {
    fn new(max_permits: usize) -> Self {
        Self {
            max_permits,
            in_flight: Mutex::new(0),
            available: Condvar::new(),
        }
    }

    fn acquire(&self) -> Result<InferencePermit<'_>, WatermarkError> {
        let mut count = self
            .in_flight
            .lock()
            .map_err(|_| WatermarkError::SessionLockPoisoned)?;
        while *count >= self.max_permits {
            count = self
                .available
                .wait(count)
                .map_err(|_| WatermarkError::SessionLockPoisoned)?;
        }
        *count += 1;
        Ok(InferencePermit { limiter: self })
    }
}

struct InferencePermit<'a> {
    limiter: &'a ConcurrencyLimiter,
}

impl Drop for InferencePermit<'_> {
    fn drop(&mut self) {
        if let Ok(mut count) = self.limiter.in_flight.lock() {
            *count = count.saturating_sub(1);
            self.limiter.available.notify_one();
        }
    }
}

/// Thread-safe reusable Adobe TrustMark-P watermarking engine.
///
/// One engine owns one reusable encoder `Mutex<Session>` and one reusable decoder
/// `Mutex<Session>`, built once with telemetry disabled and shared across all
/// [`WatermarkEngine::embed`] and [`WatermarkEngine::extract`] calls. With
/// `OrtRuntimeConfig::max_concurrent_inferences == 1`, all calls serialize across both sessions;
/// with `2` (the default), at most one `embed` and one `extract` execute concurrently; values
/// above `2` do not allocate additional sessions. If a panic occurs while holding an internal
/// session or concurrency lock, subsequent calls fail closed with
/// [`WatermarkError::SessionLockPoisoned`].
pub struct TrustMarkEngine {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    codec: Bch5Codec,
    strength: f32,
    strict_schema: bool,
    schema: u8,
    limiter: ConcurrencyLimiter,
    runtime: OrtRuntimeConfig,
}

impl std::fmt::Debug for TrustMarkEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrustMarkEngine")
            .field("scheme_id", &TRUSTMARK_P_SCHEME_ID)
            .field("strength", &self.strength)
            .field("strict_schema", &self.strict_schema)
            .field("schema", &self.schema)
            .field("runtime", &self.runtime)
            .finish_non_exhaustive()
    }
}

impl TrustMarkEngine {
    /// Reads and verifies external TrustMark-P ONNX weights once in constant time, initializes
    /// or validates the shared dynamically loaded ONNX Runtime environment (with telemetry
    /// disabled), and builds reusable encoder and decoder sessions.
    ///
    /// ONNX Runtime allows only one dynamically loaded library and one process-global environment
    /// per process. Subsequent calls validate `config.ort_dylib_path` (or `ORT_DYLIB_PATH`) and
    /// fail closed if the requested library is missing or differs from the one already loaded.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError`] if configuration validation fails, either weight file is
    /// missing or fails SHA-256 verification, the ONNX Runtime shared library is missing,
    /// conflicts with the loaded runtime, or cannot be loaded, or session initialization fails.
    pub fn new(config: TrustMarkConfig) -> Result<Self, WatermarkError> {
        config.validate()?;

        // Read and verify both model files once before touching ONNX Runtime.
        let encoder_bytes = read_verified_model_bytes(
            "encoder",
            &config.encoder_path,
            &config.expected_encoder_sha256,
        )?;
        let decoder_bytes = read_verified_model_bytes(
            "decoder",
            &config.decoder_path,
            &config.expected_decoder_sha256,
        )?;

        let env = shared_ort_environment(config.ort_dylib_path.as_deref())?;
        Self::build_from_verified_bytes(&env, encoder_bytes, decoder_bytes, config)
    }

    /// Constructs a [`TrustMarkEngine`] using a caller-owned `ort` [`Environment`].
    ///
    /// Use this when the host application already initialized its own process-global ONNX
    /// Runtime environment. Both ONNX weight files are read and verified once in constant time
    /// with SHA-256 before building sessions.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError`] on invalid configuration, missing or tampered weights, or
    /// session build failure.
    pub fn with_environment(
        env: &Environment,
        config: TrustMarkConfig,
    ) -> Result<Self, WatermarkError> {
        config.validate()?;

        let encoder_bytes = read_verified_model_bytes(
            "encoder",
            &config.encoder_path,
            &config.expected_encoder_sha256,
        )?;
        let decoder_bytes = read_verified_model_bytes(
            "decoder",
            &config.decoder_path,
            &config.expected_decoder_sha256,
        )?;

        Self::build_from_verified_bytes(env, encoder_bytes, decoder_bytes, config)
    }

    fn build_from_verified_bytes(
        env: &Environment,
        encoder_bytes: Vec<u8>,
        decoder_bytes: Vec<u8>,
        config: TrustMarkConfig,
    ) -> Result<Self, WatermarkError> {
        let encoder = build_session(env, &encoder_bytes, &config.runtime)?;
        drop(encoder_bytes);

        let decoder = build_session(env, &decoder_bytes, &config.runtime)?;
        drop(decoder_bytes);

        Ok(Self::from_sessions(encoder, decoder, config))
    }

    fn from_sessions(encoder: Session, decoder: Session, config: TrustMarkConfig) -> Self {
        let limiter = ConcurrencyLimiter::new(config.runtime.max_concurrent_inferences);
        Self {
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
            codec: Bch5Codec::new(),
            strength: config.strength,
            strict_schema: config.strict_schema,
            schema: config.schema,
            limiter,
            runtime: config.runtime,
        }
    }

    /// Runtime resource settings active on this engine.
    #[must_use]
    pub const fn runtime_config(&self) -> &OrtRuntimeConfig {
        &self.runtime
    }

    /// Configured watermark strength multiplier.
    #[must_use]
    pub const fn strength(&self) -> f32 {
        self.strength
    }

    /// Whether strict zero-flip BCH-5 schema verification is enabled.
    #[must_use]
    pub const fn strict_schema(&self) -> bool {
        self.strict_schema
    }

    /// Configured 4-bit BCH-5 schema identifier.
    #[must_use]
    pub const fn schema(&self) -> u8 {
        self.schema
    }
}

impl WatermarkEngine for TrustMarkEngine {
    fn scheme_id(&self) -> &str {
        TRUSTMARK_P_SCHEME_ID
    }

    fn embed(&self, image: &ImageView<'_>, payload: u64) -> Result<PixelBuffer, WatermarkError> {
        let codeword = self.codec.encode_with_schema(payload, self.schema)?;
        let bit_floats: Vec<f32> = codeword.iter().map(|&bit| f32::from(bit)).collect();

        let model_input = preprocess_image_nchw(image, ENCODER_SIDE)?;
        let input_tensor = Tensor::from_array((
            [1usize, 3, ENCODER_SIDE as usize, ENCODER_SIDE as usize],
            model_input.clone(),
        ))
        .map_err(|err| WatermarkError::Inference(err.to_string()))?;
        let bits_tensor = Tensor::from_array(([1usize, CODEWORD_BITS], bit_floats))
            .map_err(|err| WatermarkError::Inference(err.to_string()))?;

        let encoded_output = {
            let _permit = self.limiter.acquire()?;
            let mut encoder = self
                .encoder
                .lock()
                .map_err(|_| WatermarkError::SessionLockPoisoned)?;
            let outputs = encoder
                .run(ort::inputs![
                    ENCODER_IMAGE_INPUT => input_tensor,
                    ENCODER_BITS_INPUT => bits_tensor,
                ])
                .map_err(|err| WatermarkError::Inference(err.to_string()))?;
            let output_val = outputs.get(ENCODER_IMAGE_OUTPUT).ok_or_else(|| {
                WatermarkError::Inference(format!(
                    "encoder model missing expected output tensor `{ENCODER_IMAGE_OUTPUT}`"
                ))
            })?;
            let (shape, data) = output_val
                .try_extract_tensor::<f32>()
                .map_err(|err| WatermarkError::Inference(err.to_string()))?;
            let dims: &[i64] = shape;
            let expected_dims = [1i64, 3, i64::from(ENCODER_SIDE), i64::from(ENCODER_SIDE)];
            if dims != expected_dims {
                return Err(WatermarkError::Inference(format!(
                    "unexpected encoder output shape {dims:?}, expected {expected_dims:?}"
                )));
            }
            data.to_vec()
        };

        let mut residual = compute_clamped_residual(&encoded_output, &model_input, self.strength)?;
        let channel_means = prepare_boundary_mitigated_residual(&mut residual);
        apply_residual_to_image(image, &residual, channel_means)
    }

    fn extract(&self, image: &ImageView<'_>) -> Result<DecodedWatermark, WatermarkError> {
        let model_input = preprocess_image_nchw(image, DECODER_SIDE)?;
        let input_tensor = Tensor::from_array((
            [1usize, 3, DECODER_SIDE as usize, DECODER_SIDE as usize],
            model_input,
        ))
        .map_err(|err| WatermarkError::Inference(err.to_string()))?;

        let logits = {
            let _permit = self.limiter.acquire()?;
            let mut decoder = self
                .decoder
                .lock()
                .map_err(|_| WatermarkError::SessionLockPoisoned)?;
            let outputs = decoder
                .run(ort::inputs![
                    DECODER_IMAGE_INPUT => input_tensor,
                ])
                .map_err(|err| WatermarkError::Inference(err.to_string()))?;
            let output_val = outputs.get(DECODER_LOGITS_OUTPUT).ok_or_else(|| {
                WatermarkError::Inference(format!(
                    "decoder model missing expected output tensor `{DECODER_LOGITS_OUTPUT}`"
                ))
            })?;
            let (shape, data) = output_val
                .try_extract_tensor::<f32>()
                .map_err(|err| WatermarkError::Inference(err.to_string()))?;
            let dims: &[i64] = shape;
            let expected_dims = [1i64, CODEWORD_BITS as i64];
            if dims != expected_dims || data.len() != CODEWORD_BITS {
                return Err(WatermarkError::Inference(format!(
                    "unexpected decoder output shape {dims:?}, expected {expected_dims:?}"
                )));
            }
            let mut arr = [0.0f32; CODEWORD_BITS];
            arr.copy_from_slice(data);
            arr
        };

        decode_logits(&self.codec, &logits, self.schema, self.strict_schema)
    }
}

fn shared_ort_environment(explicit_path: Option<&Path>) -> Result<Environment, WatermarkError> {
    // Always validate and canonicalize the caller-requested dylib path first, even when a
    // process-global ONNX Runtime environment is already active.
    let env_var = std::env::var_os("ORT_DYLIB_PATH");
    let requested = resolve_ort_dylib_descriptor(explicit_path, env_var.as_deref())?;

    let mut guard = SHARED_ORT_ENV
        .lock()
        .map_err(|_| WatermarkError::SessionLockPoisoned)?;
    if let Some(existing) = guard.as_ref() {
        ensure_matching_ort_dylib(&existing.dylib, &requested)?;
        return Ok(existing.env.clone());
    }

    let env = ort::init_from(requested.as_path())
        .map_err(|err| WatermarkError::RuntimeLoad(err.to_string()))?
        .with_name("oxiseal-trustmark")
        .with_telemetry(false)
        .build()
        .map_err(|err| WatermarkError::RuntimeLoad(err.to_string()))?;
    *guard = Some(SharedOrtRuntime {
        env: env.clone(),
        dylib: requested,
    });
    Ok(env)
}

fn resolve_ort_dylib_descriptor(
    explicit_path: Option<&Path>,
    env_path: Option<&OsStr>,
) -> Result<ResolvedOrtDylib, WatermarkError> {
    if let Some(path) = explicit_path {
        return canonicalize_existing_dylib(path);
    }
    if let Some(env_val) = env_path
        && !env_val.is_empty()
    {
        return canonicalize_existing_dylib(Path::new(env_val));
    }
    Ok(ResolvedOrtDylib::SystemDefault(PathBuf::from(format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    ))))
}

fn canonicalize_existing_dylib(path: &Path) -> Result<ResolvedOrtDylib, WatermarkError> {
    if !path.is_file() {
        return Err(WatermarkError::MissingArtifact {
            label: "onnxruntime",
            path: path.to_path_buf(),
        });
    }
    let canonical = std::fs::canonicalize(path).map_err(|source| WatermarkError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ResolvedOrtDylib::File(canonical))
}

fn ensure_matching_ort_dylib(
    loaded: &ResolvedOrtDylib,
    requested: &ResolvedOrtDylib,
) -> Result<(), WatermarkError> {
    if loaded == requested {
        Ok(())
    } else {
        Err(WatermarkError::RuntimeLoad(format!(
            "ONNX Runtime is already loaded in this process from {}; cannot switch to {}",
            loaded.display_label(),
            requested.display_label()
        )))
    }
}

fn build_session(
    env: &Environment,
    model_bytes: &[u8],
    runtime: &OrtRuntimeConfig,
) -> Result<Session, WatermarkError> {
    let cpu_ep = ep::CPU::default()
        .with_arena_allocator(runtime.enable_cpu_mem_arena)
        .build();
    Session::builder(env)
        .map_err(|err| WatermarkError::Inference(err.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|err| WatermarkError::Inference(err.to_string()))?
        .with_intra_threads(runtime.intra_op_num_threads)
        .map_err(|err| WatermarkError::Inference(err.to_string()))?
        .with_inter_threads(runtime.inter_op_num_threads)
        .map_err(|err| WatermarkError::Inference(err.to_string()))?
        .with_parallel_execution(runtime.inter_op_num_threads > 1)
        .map_err(|err| WatermarkError::Inference(err.to_string()))?
        .with_memory_pattern(runtime.enable_mem_pattern)
        .map_err(|err| WatermarkError::Inference(err.to_string()))?
        .with_execution_providers([cpu_ep])
        .map_err(|err| WatermarkError::Inference(err.to_string()))?
        .commit_from_memory(model_bytes)
        .map_err(|err| WatermarkError::Inference(err.to_string()))
}

/// Computes the TrustMark-P center-square crop `(crop_w, crop_h, xpos, ypos)`.
#[must_use]
pub(crate) fn center_crop_square(width: u32, height: u32) -> (u32, u32, u32, u32) {
    let side = width.min(height);
    let offset = (width.max(height) - side) / 2;
    if height > width {
        (side, side, 0, offset)
    } else {
        (side, side, offset, 0)
    }
}

/// Center-crops an [`ImageView`] to its largest centered square, resizes bilinearly to
/// `target_side x target_side`, and converts RGB channels to `[-1.0, 1.0]` NCHW `f32`.
///
/// For [`PixelFormat::Rgba8`], alpha is preserved through `fast_image_resize` (`PixelType::U8x4`
/// with default premultiplied `mul_div_alpha` semantics matching Adobe TrustMark-P) and dropped
/// only after resampling when populating the 3-channel NCHW tensor.
pub(crate) fn preprocess_image_nchw(
    view: &ImageView<'_>,
    target_side: u32,
) -> Result<Vec<f32>, WatermarkError> {
    let (crop_w, crop_h, xpos, ypos) = center_crop_square(view.width(), view.height());
    let mut resizer = Resizer::new();
    // Default ResizeOptions keeps mul_div_alpha = true for U8x4, matching Adobe TrustMark-P.
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Interpolation(FilterType::Bilinear));

    let side = target_side as usize;
    let plane = side * side;
    let mut nchw = vec![0.0f32; 3 * plane];
    let can_slice_zero_copy = view.is_contiguous() && xpos == 0 && crop_w == view.width();

    match view.format() {
        PixelFormat::Rgb8 => {
            let mut dst = Image::new(target_side, target_side, PixelType::U8x3);
            if can_slice_zero_copy {
                let row_bytes = view.row_bytes();
                let start = (ypos as usize) * row_bytes;
                let end = start + (crop_h as usize) * row_bytes;
                let src = ImageRef::new(crop_w, crop_h, &view.bytes()[start..end], PixelType::U8x3)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
                resizer
                    .resize(&src, &mut dst, &options)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
            } else {
                let crop = extract_packed_crop_bytes(view, xpos, ypos, crop_w, crop_h);
                let src = ImageRef::new(crop_w, crop_h, &crop, PixelType::U8x3)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
                resizer
                    .resize(&src, &mut dst, &options)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
            }
            for (idx, px) in dst.buffer().as_chunks::<3>().0.iter().enumerate() {
                nchw[idx] = (f32::from(px[0]) / 255.0) * 2.0 - 1.0;
                nchw[plane + idx] = (f32::from(px[1]) / 255.0) * 2.0 - 1.0;
                nchw[2 * plane + idx] = (f32::from(px[2]) / 255.0) * 2.0 - 1.0;
            }
        }
        PixelFormat::Rgba8 => {
            let mut dst = Image::new(target_side, target_side, PixelType::U8x4);
            if can_slice_zero_copy {
                let row_bytes = view.row_bytes();
                let start = (ypos as usize) * row_bytes;
                let end = start + (crop_h as usize) * row_bytes;
                let src = ImageRef::new(crop_w, crop_h, &view.bytes()[start..end], PixelType::U8x4)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
                resizer
                    .resize(&src, &mut dst, &options)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
            } else {
                let crop = extract_packed_crop_bytes(view, xpos, ypos, crop_w, crop_h);
                let src = ImageRef::new(crop_w, crop_h, &crop, PixelType::U8x4)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
                resizer
                    .resize(&src, &mut dst, &options)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
            }
            for (idx, px) in dst.buffer().as_chunks::<4>().0.iter().enumerate() {
                nchw[idx] = (f32::from(px[0]) / 255.0) * 2.0 - 1.0;
                nchw[plane + idx] = (f32::from(px[1]) / 255.0) * 2.0 - 1.0;
                nchw[2 * plane + idx] = (f32::from(px[2]) / 255.0) * 2.0 - 1.0;
            }
        }
        PixelFormat::Gray8 => {
            let mut dst = Image::new(target_side, target_side, PixelType::U8);
            if can_slice_zero_copy {
                let row_bytes = view.row_bytes();
                let start = (ypos as usize) * row_bytes;
                let end = start + (crop_h as usize) * row_bytes;
                let src = ImageRef::new(crop_w, crop_h, &view.bytes()[start..end], PixelType::U8)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
                resizer
                    .resize(&src, &mut dst, &options)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
            } else {
                let crop = extract_packed_crop_bytes(view, xpos, ypos, crop_w, crop_h);
                let src = ImageRef::new(crop_w, crop_h, &crop, PixelType::U8)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
                resizer
                    .resize(&src, &mut dst, &options)
                    .map_err(|err| WatermarkError::Resize(err.to_string()))?;
            }
            for (idx, &y) in dst.buffer().iter().enumerate() {
                let norm = (f32::from(y) / 255.0) * 2.0 - 1.0;
                nchw[idx] = norm;
                nchw[plane + idx] = norm;
                nchw[2 * plane + idx] = norm;
            }
        }
    }

    Ok(nchw)
}

fn extract_packed_crop_bytes(
    view: &ImageView<'_>,
    xpos: u32,
    ypos: u32,
    crop_w: u32,
    crop_h: u32,
) -> Vec<u8> {
    let channels = view.format().channels();
    let w = crop_w as usize;
    let h = crop_h as usize;
    let x_bytes = (xpos as usize) * channels;
    let row_len = w * channels;
    let mut out = Vec::with_capacity(row_len * h);

    for dy in 0..crop_h {
        let row = view
            .row(ypos + dy)
            .unwrap_or_else(|| unreachable!("crop_y is strictly within view height"));
        out.extend_from_slice(&row[x_bytes..x_bytes + row_len]);
    }
    out
}

/// Computes the TrustMark-P scaled and clamped residual `((encoded - input) * 1.25 * strength)`
/// clamped to `[-0.2, 0.2]`.
pub(crate) fn compute_clamped_residual(
    encoded: &[f32],
    model_input: &[f32],
    strength: f32,
) -> Result<Vec<f32>, WatermarkError> {
    let expected_len = 3 * (ENCODER_SIDE as usize) * (ENCODER_SIDE as usize);
    if encoded.len() != expected_len || model_input.len() != expected_len {
        return Err(WatermarkError::Inference(format!(
            "residual length mismatch: expected {expected_len}, got encoded={} input={}",
            encoded.len(),
            model_input.len()
        )));
    }

    let scale = TRUSTMARK_P_STRENGTH_MULTIPLIER * strength;
    let mut residual = Vec::with_capacity(expected_len);
    for (&enc, &inp) in encoded.iter().zip(model_input) {
        if !enc.is_finite() || !inp.is_finite() {
            return Err(WatermarkError::Inference(
                "non-finite value encountered in TrustMark encoder output".to_owned(),
            ));
        }
        let delta = ((enc - inp) * scale).clamp(-RESIDUAL_CLAMP_LIMIT, RESIDUAL_CLAMP_LIMIT);
        residual.push(delta);
    }
    Ok(residual)
}

/// Replaces the 2-pixel outer border of each channel in a `[3, 256, 256]` NCHW residual with
/// that channel's mean (matching Adobe TrustMark-P boundary artifact mitigation) and returns
/// `[mean_r, mean_g, mean_b]`.
pub(crate) fn prepare_boundary_mitigated_residual(residual_nchw: &mut [f32]) -> [f32; 3] {
    let side = ENCODER_SIDE as usize;
    let plane = side * side;
    debug_assert_eq!(residual_nchw.len(), 3 * plane);

    let mut means = [0.0f32; 3];
    for (c, mean_slot) in means.iter_mut().enumerate() {
        let ch = &mut residual_nchw[c * plane..(c + 1) * plane];
        let sum: f64 = ch.iter().map(|&v| f64::from(v)).sum();
        let mean = (sum / plane as f64) as f32;
        *mean_slot = mean;

        for y in 0..side {
            let row_start = y * side;
            if y < BOUNDARY_BORDER_PX || y >= side - BOUNDARY_BORDER_PX {
                ch[row_start..row_start + side].fill(mean);
            } else {
                ch[row_start..row_start + BOUNDARY_BORDER_PX].fill(mean);
                ch[row_start + side - BOUNDARY_BORDER_PX..row_start + side].fill(mean);
            }
        }
    }
    means
}

/// Resamples a virtual aspect-matched mean-padded TrustMark-P residual to `(image.width(),
/// image.height())` using low-memory separable triangle/bilinear interpolation and blends it
/// onto RGB channels only.
///
/// Alpha channels on [`PixelFormat::Rgba8`] inputs are preserved verbatim.
/// [`PixelFormat::Gray8`] inputs are promoted to [`PixelFormat::Rgb8`].
pub(crate) fn apply_residual_to_image(
    image: &ImageView<'_>,
    residual_256_nchw: &[f32],
    channel_means: [f32; 3],
) -> Result<PixelBuffer, WatermarkError> {
    let side = ENCODER_SIDE as usize;
    let plane = side * side;
    if residual_256_nchw.len() != 3 * plane {
        return Err(WatermarkError::Inference(format!(
            "invalid residual size: expected {}, got {}",
            3 * plane,
            residual_256_nchw.len()
        )));
    }

    let width = image.width() as usize;
    let height = image.height() as usize;

    let (res_w, res_h) = if width > height {
        let other = (((width as f64 / height as f64) * side as f64).floor() as usize).max(side);
        (other, side)
    } else {
        let other = (((height as f64 / width as f64) * side as f64).floor() as usize).max(side);
        (side, other)
    };
    let leftover_x = (res_w - side) / 2;
    let leftover_y = (res_h - side) / 2;

    let x_taps = precompute_triangle_taps(width, res_w);

    let out_format = match image.format() {
        PixelFormat::Rgba8 => PixelFormat::Rgba8,
        PixelFormat::Rgb8 | PixelFormat::Gray8 => PixelFormat::Rgb8,
    };
    let out_channels = out_format.channels();
    let mut out = vec![0u8; width * height * out_channels];

    let mut y_weights = Vec::new();
    let mut row_residual = [[0.0f32; 3]; ENCODER_SIDE as usize];

    for y in 0..height {
        compute_triangle_taps_into(y, height, res_h, &mut y_weights);
        let src_row = image
            .row(y as u32)
            .unwrap_or_else(|| unreachable!("y is strictly within image height"));
        let dst_row = &mut out[y * width * out_channels..(y + 1) * width * out_channels];

        // Fast path: every vertical tap lands in the constant mean-padded border region.
        let all_outside_y = y_weights
            .iter()
            .all(|&(iy, _)| iy < leftover_y || iy >= leftover_y + side);
        if all_outside_y {
            blend_row_constant(src_row, image.format(), dst_row, channel_means);
            continue;
        }

        // Collapse vertical filter taps for the 256 interior columns; exterior columns equal channel_means.
        for (rx, slot) in row_residual.iter_mut().enumerate() {
            let mut acc = [0.0f32; 3];
            for &(iy, wy) in &y_weights {
                if iy >= leftover_y && iy < leftover_y + side {
                    let ry = iy - leftover_y;
                    let offset = ry * side + rx;
                    acc[0] += wy * residual_256_nchw[offset];
                    acc[1] += wy * residual_256_nchw[plane + offset];
                    acc[2] += wy * residual_256_nchw[2 * plane + offset];
                } else {
                    acc[0] += wy * channel_means[0];
                    acc[1] += wy * channel_means[1];
                    acc[2] += wy * channel_means[2];
                }
            }
            *slot = acc;
        }

        // Apply precomputed horizontal taps and blend directly into the u8 output row.
        for (x, taps) in x_taps.iter().enumerate() {
            let mut delta = [0.0f32; 3];
            for &(ix, wx) in taps {
                let s = if ix >= leftover_x && ix < leftover_x + side {
                    row_residual[ix - leftover_x]
                } else {
                    channel_means
                };
                delta[0] += wx * s[0];
                delta[1] += wx * s[1];
                delta[2] += wx * s[2];
            }
            blend_pixel(src_row, image.format(), dst_row, x, delta);
        }
    }

    Ok(PixelBuffer::new_packed(
        out,
        image.width(),
        image.height(),
        out_format,
    )?)
}

fn blend_row_constant(src_row: &[u8], format: PixelFormat, dst_row: &mut [u8], delta: [f32; 3]) {
    let width = src_row.len() / format.channels();
    for x in 0..width {
        blend_pixel(src_row, format, dst_row, x, delta);
    }
}

#[inline]
fn blend_pixel(src_row: &[u8], format: PixelFormat, dst_row: &mut [u8], x: usize, delta: [f32; 3]) {
    match format {
        PixelFormat::Rgb8 => {
            let i = x * 3;
            dst_row[i] = blend_channel(src_row[i], delta[0]);
            dst_row[i + 1] = blend_channel(src_row[i + 1], delta[1]);
            dst_row[i + 2] = blend_channel(src_row[i + 2], delta[2]);
        }
        PixelFormat::Rgba8 => {
            let i = x * 4;
            dst_row[i] = blend_channel(src_row[i], delta[0]);
            dst_row[i + 1] = blend_channel(src_row[i + 1], delta[1]);
            dst_row[i + 2] = blend_channel(src_row[i + 2], delta[2]);
            dst_row[i + 3] = src_row[i + 3];
        }
        PixelFormat::Gray8 => {
            let g = src_row[x];
            let i = x * 3;
            dst_row[i] = blend_channel(g, delta[0]);
            dst_row[i + 1] = blend_channel(g, delta[1]);
            dst_row[i + 2] = blend_channel(g, delta[2]);
        }
    }
}

#[inline]
fn blend_channel(src: u8, residual_norm: f32) -> u8 {
    // Equivalent to: convert [0,255] -> [-1,1], add residual, clamp [-1,1], convert back to [0,255].
    (f32::from(src) + residual_norm * 127.5)
        .round()
        .clamp(0.0, 255.0) as u8
}

fn precompute_triangle_taps(dst_len: usize, src_len: usize) -> Vec<Vec<(usize, f32)>> {
    let mut table = Vec::with_capacity(dst_len);
    for dst_idx in 0..dst_len {
        let mut taps = Vec::new();
        compute_triangle_taps_into(dst_idx, dst_len, src_len, &mut taps);
        table.push(taps);
    }
    table
}

fn compute_triangle_taps_into(
    dst_idx: usize,
    dst_len: usize,
    src_len: usize,
    out: &mut Vec<(usize, f32)>,
) {
    out.clear();
    if src_len <= 1 {
        out.push((0, 1.0));
        return;
    }

    let scale = src_len as f64 / dst_len as f64;
    let center = ((dst_idx as f64 + 0.5) * scale - 0.5).clamp(0.0, (src_len - 1) as f64);

    if dst_len >= src_len {
        // Upscaling or 1:1: exact 2-tap bilinear interpolation.
        let i0 = center.floor() as usize;
        let i1 = (i0 + 1).min(src_len - 1);
        let frac = (center - i0 as f64) as f32;
        if i0 == i1 || frac == 0.0 {
            out.push((i0, 1.0));
        } else {
            out.push((i0, 1.0 - frac));
            out.push((i1, frac));
        }
    } else {
        // Downscaling: normalized separable triangle filter matching FilterType::Triangle.
        let support = scale;
        let left = (center - support).floor().max(0.0) as usize;
        let right = (center + support).ceil().min((src_len - 1) as f64) as usize;
        let mut weight_sum = 0.0f64;
        for src_idx in left..=right {
            let dist = (src_idx as f64 - center).abs() / support;
            let w = (1.0 - dist).max(0.0);
            if w > 0.0 {
                out.push((src_idx, w as f32));
                weight_sum += w;
            }
        }
        if weight_sum > 0.0 {
            let inv = (1.0 / weight_sum) as f32;
            for (_, w) in out.iter_mut() {
                *w *= inv;
            }
        } else {
            out.push((center.round() as usize, 1.0));
        }
    }
}

/// Validates and decodes 100 TrustMark decoder logits through [`oxibch::Bch5Codec`].
pub(crate) fn decode_logits(
    codec: &Bch5Codec,
    logits: &[f32; CODEWORD_BITS],
    schema: u8,
    strict_schema: bool,
) -> Result<DecodedWatermark, WatermarkError> {
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(WatermarkError::Inference(
            "decoder emitted non-finite logits".to_owned(),
        ));
    }
    let hard_bits = threshold_soft_bits(logits);
    let decoded = if strict_schema {
        codec.decode_strict_with_schema(&hard_bits, schema)?
    } else {
        codec.decode_with_schema(&hard_bits, schema)?
    };
    Ok(DecodedWatermark {
        payload: decoded.payload,
        schema: decoded.schema,
        corrected_bits: decoded.corrected_bits,
        scheme: TRUSTMARK_P_SCHEME_ID.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::{Gray8Image, Rgb8Image, Rgb8View, Rgba8Image};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn engine_is_send_and_sync() {
        assert_send_sync::<TrustMarkEngine>();
    }

    #[test]
    fn center_crop_square_matches_adobe_trustmark_p() {
        assert_eq!(center_crop_square(100, 110), (100, 100, 0, 5));
        assert_eq!(center_crop_square(1600, 2200), (1600, 1600, 0, 300));
        assert_eq!(center_crop_square(101, 10), (10, 10, 45, 0));
        assert_eq!(center_crop_square(512, 512), (512, 512, 0, 0));
    }

    #[test]
    fn preprocess_handles_strided_rgb_rgba_and_gray_identically() {
        let width = 12u32;
        let height = 16u32;
        let mut rgb = Rgb8Image::new_filled(width, height, [0, 0, 0]).unwrap();
        let mut rgba = Rgba8Image::new_filled(width, height, [0, 0, 0, 255]).unwrap();
        let mut gray = Gray8Image::new_filled(width, height, [0]).unwrap();
        for y in 0..height {
            for x in 0..width {
                let v = ((x * 13 + y * 29) & 0xff) as u8;
                let idx = (y * width + x) as usize;
                rgb.bytes_mut()[idx * 3..idx * 3 + 3].copy_from_slice(&[v, v, v]);
                rgba.bytes_mut()[idx * 4..idx * 4 + 4].copy_from_slice(&[v, v, v, 255]);
                gray.bytes_mut()[idx] = v;
            }
        }

        let stride = (width as usize) * 3 + 5;
        let mut strided_buf = vec![0xeeu8; stride * height as usize];
        for y in 0..height as usize {
            let src_start = y * (width as usize) * 3;
            let dst_start = y * stride;
            strided_buf[dst_start..dst_start + (width as usize) * 3]
                .copy_from_slice(&rgb.bytes()[src_start..src_start + (width as usize) * 3]);
        }
        let strided_view: ImageView<'_> = Rgb8View::new(&strided_buf, width, height, stride)
            .unwrap()
            .into();

        let t_rgb = preprocess_image_nchw(&rgb.as_image_view(), DECODER_SIDE).unwrap();
        let t_strided = preprocess_image_nchw(&strided_view, DECODER_SIDE).unwrap();
        let t_rgba = preprocess_image_nchw(&rgba.as_image_view(), DECODER_SIDE).unwrap();
        let t_gray = preprocess_image_nchw(&gray.as_image_view(), DECODER_SIDE).unwrap();

        assert_eq!(
            t_rgb.len(),
            3 * (DECODER_SIDE as usize) * (DECODER_SIDE as usize)
        );
        assert_eq!(t_rgb, t_strided);
        assert_eq!(t_rgb, t_rgba);
        assert_eq!(t_rgb, t_gray);
        assert!(t_rgb.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    }

    #[test]
    fn residual_scaling_clamping_and_boundary_mitigation_match_spec() {
        let plane = (ENCODER_SIDE as usize) * (ENCODER_SIDE as usize);
        let input = vec![0.0f32; 3 * plane];
        let mut encoded = vec![0.0f32; 3 * plane];
        // Delta = +0.5 -> * 1.25 * 1.0 = +0.625 -> clamped to +0.2
        encoded[0] = 0.5;
        // Delta = -0.5 -> clamped to -0.2
        encoded[plane] = -0.5;
        // Delta = +0.08 -> * 1.25 * 1.0 = +0.1 (unclamped)
        encoded[2 * plane + 10 * 256 + 10] = 0.08;

        let mut res = compute_clamped_residual(&encoded, &input, 1.0).unwrap();
        assert!((res[0] - 0.2).abs() < 1e-6);
        assert!((res[plane] + 0.2).abs() < 1e-6);
        assert!((res[2 * plane + 10 * 256 + 10] - 0.1).abs() < 1e-6);

        let means = prepare_boundary_mitigated_residual(&mut res);
        // Border pixel (0, 0) of channel 0 must be replaced with channel 0 mean.
        assert!((res[0] - means[0]).abs() < 1e-6);
        // Interior pixel (10, 10) of channel 2 remains untouched.
        assert!((res[2 * plane + 10 * 256 + 10] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn apply_residual_preserves_rgba_alpha_and_promotes_gray() {
        let plane = (ENCODER_SIDE as usize) * (ENCODER_SIDE as usize);
        let residual = vec![0.1f32; 3 * plane];
        let means = [0.1f32; 3];

        let rgba = Rgba8Image::new_filled(16, 24, [100, 120, 140, 211]).unwrap();
        let out_rgba = apply_residual_to_image(&rgba.as_image_view(), &residual, means).unwrap();
        assert_eq!(out_rgba.format(), PixelFormat::Rgba8);
        assert_eq!(out_rgba.width(), 16);
        assert_eq!(out_rgba.height(), 24);
        for px in out_rgba.bytes().as_chunks::<4>().0 {
            assert_eq!(px[0], 113); // 100 + 0.1 * 127.5 = 112.75 -> 113
            assert_eq!(px[1], 133);
            assert_eq!(px[2], 153);
            assert_eq!(px[3], 211); // alpha verbatim
        }

        let gray = Gray8Image::new_filled(16, 24, [100]).unwrap();
        let out_gray = apply_residual_to_image(&gray.as_image_view(), &residual, means).unwrap();
        assert_eq!(out_gray.format(), PixelFormat::Rgb8);
        for px in out_gray.bytes().as_chunks::<3>().0 {
            assert_eq!(px, &[113, 113, 113]);
        }
    }

    #[test]
    fn concurrency_limiter_caps_in_flight_permits() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let limiter = Arc::new(ConcurrencyLimiter::new(2));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for _ in 0..8 {
                let limiter = Arc::clone(&limiter);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                scope.spawn(move || {
                    let _permit = limiter.acquire().unwrap();
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(cur, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(10));
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });

        assert!(peak.load(Ordering::SeqCst) <= 2);
        assert_eq!(active.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn decode_logits_enforces_strict_vs_standard_bch5_and_rejects_nan() {
        let codec = Bch5Codec::new();
        let payload = 0x1234_5678_9abc_def0 & oxibch::MAX_PAYLOAD_61;
        let bits = codec.encode(payload).unwrap();
        let mut logits = [0.0f32; CODEWORD_BITS];
        for (slot, &b) in logits.iter_mut().zip(&bits) {
            *slot = if b == 0 { -2.5 } else { 2.5 };
        }

        let clean = decode_logits(&codec, &logits, DEFAULT_SCHEMA, true).unwrap();
        assert_eq!(clean.payload, payload);
        assert_eq!(clean.schema, DEFAULT_SCHEMA);
        assert_eq!(clean.corrected_bits, 0);
        assert_eq!(clean.scheme, TRUSTMARK_P_SCHEME_ID);

        // Flip 1 schema bit: standard mode recovers, strict mode rejects.
        let mut schema_flipped = logits;
        schema_flipped[99] = -schema_flipped[99];
        let recovered = decode_logits(&codec, &schema_flipped, DEFAULT_SCHEMA, false).unwrap();
        assert_eq!(recovered.payload, payload);
        assert_eq!(recovered.corrected_bits, 1);
        assert!(matches!(
            decode_logits(&codec, &schema_flipped, DEFAULT_SCHEMA, true),
            Err(WatermarkError::Bch(oxibch::BchError::SchemaMismatch { .. }))
        ));

        // NaN logit fails closed.
        let mut nan_logits = logits;
        nan_logits[10] = f32::NAN;
        assert!(matches!(
            decode_logits(&codec, &nan_logits, DEFAULT_SCHEMA, false),
            Err(WatermarkError::Inference(_))
        ));
    }

    #[test]
    fn rgba_preprocess_is_alpha_aware_without_transparent_color_bleed() {
        // Adjacent transparent red (200, 0, 0, 0) and opaque black (0, 0, 0, 255):
        // alpha-premultiplied bilinear resizing (matching Adobe TrustMark-P) gives transparent
        // pixels zero color weight, so the red channel stays strictly at 0 (-1.0 in [-1, 1]).
        let rgba = Rgba8Image::from_vec(
            2,
            2,
            vec![
                200, 0, 0, 0, 0, 0, 0, 255, // row 0
                200, 0, 0, 0, 0, 0, 0, 255, // row 1
            ],
        )
        .unwrap();

        let tensor = preprocess_image_nchw(&rgba.as_image_view(), DECODER_SIDE).unwrap();
        let plane = (DECODER_SIDE as usize) * (DECODER_SIDE as usize);
        let red_plane = &tensor[..plane];
        assert!(
            red_plane.iter().all(|&v| (v + 1.0).abs() < 1e-6),
            "transparent red bled into resized NCHW red plane (max={})",
            red_plane.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        );
    }

    #[test]
    fn ort_dylib_descriptor_and_mismatch_fail_closed() {
        let dir = std::env::temp_dir().join(format!("oxiseal-dylib-unit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lib_a = dir.join("libort_a.so");
        let lib_b = dir.join("libort_b.so");
        let missing = dir.join("does_not_exist.so");
        std::fs::write(&lib_a, b"a").unwrap();
        std::fs::write(&lib_b, b"b").unwrap();

        // Nonexistent explicit and env paths fail closed with MissingArtifact.
        assert!(matches!(
            resolve_ort_dylib_descriptor(Some(&missing), None),
            Err(WatermarkError::MissingArtifact {
                label: "onnxruntime",
                ..
            })
        ));
        assert!(matches!(
            resolve_ort_dylib_descriptor(None, Some(missing.as_os_str())),
            Err(WatermarkError::MissingArtifact {
                label: "onnxruntime",
                ..
            })
        ));

        // Canonical path matches equivalent non-canonical path to the same file.
        let non_canonical_a = dir.join(".").join("libort_a.so");
        let resolved_a = resolve_ort_dylib_descriptor(Some(&lib_a), None).unwrap();
        let resolved_a_alias = resolve_ort_dylib_descriptor(Some(&non_canonical_a), None).unwrap();
        assert_eq!(resolved_a, resolved_a_alias);
        ensure_matching_ort_dylib(&resolved_a, &resolved_a_alias).unwrap();

        // Distinct file or system-default mismatch fails closed with RuntimeLoad.
        let resolved_b = resolve_ort_dylib_descriptor(Some(&lib_b), None).unwrap();
        let resolved_default = resolve_ort_dylib_descriptor(None, None).unwrap();
        assert!(matches!(
            ensure_matching_ort_dylib(&resolved_a, &resolved_b),
            Err(WatermarkError::RuntimeLoad(_))
        ));
        assert!(matches!(
            ensure_matching_ort_dylib(&resolved_a, &resolved_default),
            Err(WatermarkError::RuntimeLoad(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tiny_strided_and_extreme_aspect_inputs_preprocess_and_blend_without_panics() {
        let plane = (ENCODER_SIDE as usize) * (ENCODER_SIDE as usize);
        let mut residual = vec![0.05f32; 3 * plane];
        let means = prepare_boundary_mitigated_residual(&mut residual);

        // Tiny dimensions: 1x1, 3x3, 16x16 across contiguous RGB, padded-stride RGB, RGBA, Gray.
        for (w, h) in [(1u32, 1u32), (3, 3), (16, 16), (3, 16), (16, 3)] {
            let stride = (w as usize) * 3 + 7;
            let mut strided = vec![0xaa; stride * (h as usize)];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let i = y * stride + x * 3;
                    strided[i] = 90;
                    strided[i + 1] = 120;
                    strided[i + 2] = 150;
                }
            }
            let view: ImageView<'_> = Rgb8View::new(&strided, w, h, stride).unwrap().into();
            let enc_in = preprocess_image_nchw(&view, ENCODER_SIDE).unwrap();
            let dec_in = preprocess_image_nchw(&view, DECODER_SIDE).unwrap();
            assert_eq!(enc_in.len(), 3 * plane);
            assert_eq!(
                dec_in.len(),
                3 * (DECODER_SIDE as usize) * (DECODER_SIDE as usize)
            );
            assert!(
                enc_in
                    .iter()
                    .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
            );
            assert!(
                dec_in
                    .iter()
                    .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
            );

            let blended = apply_residual_to_image(&view, &residual, means).unwrap();
            assert_eq!((blended.width(), blended.height()), (w, h));
            assert_eq!(blended.format(), PixelFormat::Rgb8);

            let rgba = Rgba8Image::new_filled(w, h, [90, 120, 150, 188]).unwrap();
            let blended_rgba =
                apply_residual_to_image(&rgba.as_image_view(), &residual, means).unwrap();
            assert_eq!(blended_rgba.format(), PixelFormat::Rgba8);
            assert!(
                blended_rgba
                    .bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|px| px[3] == 188)
            );

            let gray = Gray8Image::new_filled(w, h, [110]).unwrap();
            let blended_gray =
                apply_residual_to_image(&gray.as_image_view(), &residual, means).unwrap();
            assert_eq!(blended_gray.format(), PixelFormat::Rgb8);
        }

        // Extreme aspect ratios (4096x2 and 2x4096): bounded scratch memory, zero panics.
        for (w, h) in [(4096u32, 2u32), (2u32, 4096u32)] {
            let img = Rgb8Image::new_filled(w, h, [120, 130, 140]).unwrap();
            let enc_in = preprocess_image_nchw(&img.as_image_view(), ENCODER_SIDE).unwrap();
            assert_eq!(enc_in.len(), 3 * plane);
            let out = apply_residual_to_image(&img.as_image_view(), &residual, means).unwrap();
            assert_eq!((out.width(), out.height()), (w, h));
            assert_eq!(out.format(), PixelFormat::Rgb8);
        }
    }
}
