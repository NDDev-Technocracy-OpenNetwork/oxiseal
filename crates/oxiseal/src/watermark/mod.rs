//! Invisible forensic watermarking and low-opacity visible margin stamping.
//!
//! This module provides:
//! - [`WatermarkEngine`]: a `Send + Sync` trait over zero-copy [`ImageView`] inputs and
//!   61-bit opaque payloads protected by [`oxibch::Bch5Codec`].
//! - [`TrustMarkEngine`]: Adobe TrustMark-P inference over a dynamically loaded external
//!   ONNX Runtime shared library (`load-dynamic`, zero downloads), with fail-closed SHA-256
//!   weight verification and bounded-memory reusable sessions.
//! - [`MarginStamper`]: pure-Rust UTF-8 low-opacity visible margin stamping with normalized
//!   `crop_box` protection so stamps stay strictly outside page content.
//!
//! # Example
//!
//! ```
//! use oxiseal::watermark::{
//!     MarginStampConfig, NormalizedCropBox, OrtRuntimeConfig, TrustMarkConfig,
//! };
//!
//! let config = TrustMarkConfig::new("encoder_P.onnx", "decoder_P.onnx");
//! config.validate()?;
//! assert_eq!(config.runtime, OrtRuntimeConfig::default());
//!
//! let mut stamp = MarginStampConfig::new("ID-42");
//! stamp.crop_box = Some(NormalizedCropBox::new(0.08, 0.06, 0.92, 0.94)?);
//! stamp.validate()?;
//! # Ok::<(), oxiseal::watermark::WatermarkError>(())
//! ```

pub mod stamp;
pub mod trustmark;

use std::path::PathBuf;

use thiserror::Error;

use crate::pixel::{ImageView, PixelBuffer, PixelError};

pub use self::stamp::{
    MarginPlacement, MarginStampConfig, MarginStamper, NormalizedCropBox, StampBounds,
};
pub use self::trustmark::{
    OrtRuntimeConfig, TRUSTMARK_P_DECODER_SHA256, TRUSTMARK_P_ENCODER_SHA256,
    TRUSTMARK_P_SCHEME_ID, TrustMarkConfig, TrustMarkEngine, verify_model_file,
};

/// Verified watermark payload recovered by a [`WatermarkEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedWatermark {
    /// Recovered 61-bit opaque payload (`0..=oxibch::MAX_PAYLOAD_61`).
    pub payload: u64,
    /// Verified 4-bit BCH-5 schema header (`0..=oxibch::MAX_SCHEMA`).
    pub schema: u8,
    /// Total bit flips corrected across the 100-bit BCH-5 codeword (`0..=5`).
    pub corrected_bits: usize,
    /// Stable scheme identifier reported by the extracting engine.
    pub scheme: String,
}

/// Errors returned by watermark configuration, weight verification, inference, and stamping.
#[derive(Debug, Error)]
pub enum WatermarkError {
    /// BCH-5 payload encoding or bounded-distance decoding failed.
    #[error("BCH-5 watermark error: {0}")]
    Bch(#[from] oxibch::BchError),
    /// Pixel view or buffer layout validation failed.
    #[error("pixel layout error: {0}")]
    Pixel(#[from] PixelError),
    /// Caller supplied an invalid configuration parameter.
    #[error("invalid watermark configuration: {0}")]
    InvalidConfig(String),
    /// Required external ONNX weight file or runtime library was not found on disk.
    #[error("missing external {label} artifact at {path}")]
    MissingArtifact {
        /// Human-readable role of the missing file (for example `"encoder"` or `"decoder"`).
        label: &'static str,
        /// Missing file path.
        path: PathBuf,
    },
    /// Filesystem I/O failed while reading an external artifact.
    #[error("failed to read {path}: {source}")]
    Io {
        /// Path that could not be read.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// External ONNX model file failed constant-time SHA-256 verification.
    #[error("SHA-256 mismatch for {label} weights at {path}: expected {expected}, got {actual}")]
    WeightDigestMismatch {
        /// Human-readable role of the verified model file.
        label: &'static str,
        /// Path to the rejected model file.
        path: PathBuf,
        /// Expected lowercase hexadecimal SHA-256 digest.
        expected: String,
        /// Computed lowercase hexadecimal SHA-256 digest.
        actual: String,
    },
    /// Dynamically loading the external ONNX Runtime shared library failed.
    #[error("failed to load ONNX Runtime library: {0}")]
    RuntimeLoad(String),
    /// ONNX Runtime session creation, inference, or tensor validation failed.
    #[error("ONNX inference error: {0}")]
    Inference(String),
    /// Image resampling failed during preprocessing.
    #[error("image resize failed: {0}")]
    Resize(String),
    /// Caller-supplied font bytes could not be parsed as TrueType or OpenType.
    #[error("invalid font data: {0}")]
    InvalidFont(String),
    /// Selected margin strip cannot fit the configured stamp text without clipping, even at the
    /// minimum supported font size.
    #[error(
        "margin strip ({available_width}x{available_height}px) is too small for stamp ({required_width}x{required_height}px)"
    )]
    MarginTooSmall {
        /// Width in pixels required by the rasterized stamp text.
        required_width: u32,
        /// Height in pixels required by the rasterized stamp text.
        required_height: u32,
        /// Available width in pixels of the selected target strip.
        available_width: u32,
        /// Available height in pixels of the selected target strip.
        available_height: u32,
    },
    /// Internal synchronization lock was poisoned by a panic on another thread.
    #[error("watermark session lock poisoned")]
    SessionLockPoisoned,
}

/// Swappable thread-safe invisible watermark embedding and extraction contract.
///
/// Implementations embed and recover 61-bit opaque payloads (`0..=oxibch::MAX_PAYLOAD_61`)
/// over zero-copy [`ImageView`] buffers. Alpha channels on [`crate::pixel::PixelFormat::Rgba8`]
/// inputs are preserved verbatim; [`crate::pixel::PixelFormat::Gray8`] inputs are promoted to
/// [`crate::pixel::PixelFormat::Rgb8`].
pub trait WatermarkEngine: Send + Sync {
    /// Stable identifier of the watermarking scheme (for example `"trustmark-p-bch5"`).
    fn scheme_id(&self) -> &str;

    /// Embeds a 61-bit opaque payload into `image`, returning a watermarked [`PixelBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError`] if `payload` exceeds 61 bits, image preprocessing fails, or
    /// the underlying inference engine fails.
    fn embed(&self, image: &ImageView<'_>, payload: u64) -> Result<PixelBuffer, WatermarkError>;

    /// Extracts and verifies a watermark payload from `image`.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError`] if preprocessing, inference, or fail-closed BCH-5 decoding
    /// rejects the image.
    fn extract(&self, image: &ImageView<'_>) -> Result<DecodedWatermark, WatermarkError>;
}
