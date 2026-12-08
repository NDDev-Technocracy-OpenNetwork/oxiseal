//! Versioned multi-resolution grayscale perceptual pixel fingerprints.
//!
//! Computes deterministic Rec.709 grayscale planes at `128x128` (coarse) and `512x512` (fine),
//! plus an optional `32x32` fast prefilter plane, using `fast_image_resize` with configurable
//! Lanczos3 or Bilinear resampling.
//!
//! Binary layout:
//! - Standard profile (`include_prefilter_32 == false`, default header `OXFP01\0\0`):
//!   `header(8) || coarse_128(16,384) || fine_512(262,144)` = `278,536` bytes.
//! - Prefilter profile (`include_prefilter_32 == true`, default header `OXFP02\0\0`):
//!   `header(8) || prefilter_32(1,024) || coarse_128(16,384) || fine_512(262,144)` = `279,560` bytes.

//! # Example
//!
//! ```
//! use oxiseal::fingerprint::{FingerprintProfile, PageFingerprint, PageFingerprintRef};
//! use oxiseal::pixel::Gray8Image;
//!
//! let mut img = Gray8Image::new_filled(64, 64, [0]).unwrap();
//! for (i, px) in img.bytes_mut().iter_mut().enumerate() {
//!     *px = (i & 0xff) as u8;
//! }
//! let profile = FingerprintProfile::standard();
//! let fp = PageFingerprint::compute(img.as_view(), profile)?;
//! let borrowed = PageFingerprintRef::parse(fp.as_bytes(), profile)?;
//! assert!((borrowed.ncc_coarse(&fp.as_ref()) - 1.0).abs() < 1e-12);
//! # Ok::<(), oxiseal::fingerprint::FingerprintError>(())
//! ```

use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image, ImageRef},
};
use thiserror::Error;

use crate::pixel::{ImageView, PixelFormat};

/// Length of the binary fingerprint header in bytes.
pub const HEADER_LEN: usize = 8;
/// Default 8-byte header for standard `128x128` + `512x512` fingerprints.
pub const DEFAULT_HEADER: [u8; HEADER_LEN] = *b"OXFP01\0\0";
/// Default 8-byte header for fingerprints including the `32x32` fast prefilter plane.
pub const DEFAULT_PREFILTER_HEADER: [u8; HEADER_LEN] = *b"OXFP02\0\0";
/// Side length of the optional fast prefilter plane (`32x32`).
pub const PREFILTER_SIDE: u32 = 32;
/// Byte length of the optional `32x32` prefilter plane (`1,024` bytes).
pub const PREFILTER_LEN: usize = (PREFILTER_SIDE as usize) * (PREFILTER_SIDE as usize);
/// Side length of the coarse fingerprint plane (`128x128`).
pub const COARSE_SIDE: u32 = 128;
/// Byte length of the `128x128` coarse plane (`16,384` bytes).
pub const COARSE_LEN: usize = (COARSE_SIDE as usize) * (COARSE_SIDE as usize);
/// Side length of the fine fingerprint plane (`512x512`).
pub const FINE_SIDE: u32 = 512;
/// Byte length of the `512x512` fine plane (`262,144` bytes).
pub const FINE_LEN: usize = (FINE_SIDE as usize) * (FINE_SIDE as usize);

/// Deterministic resampling filter for multi-resolution fingerprint generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResizeFilter {
    /// Lanczos3 convolution filter (default).
    #[default]
    Lanczos3,
    /// Bilinear convolution filter.
    Bilinear,
}

impl ResizeFilter {
    const fn to_fir_filter(self) -> FilterType {
        match self {
            Self::Lanczos3 => FilterType::Lanczos3,
            Self::Bilinear => FilterType::Bilinear,
        }
    }
}

/// Configurable wire profile for versioned multi-resolution grayscale fingerprints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FingerprintProfile {
    /// Exact 8-byte binary header magic and version tag.
    pub header: [u8; HEADER_LEN],
    /// Whether to include the `32x32` fast prefilter plane before `128x128` and `512x512`.
    pub include_prefilter_32: bool,
    /// Convolution filter used when resizing grayscale planes.
    pub filter: ResizeFilter,
}

impl Default for FingerprintProfile {
    fn default() -> Self {
        Self::standard()
    }
}

impl FingerprintProfile {
    /// Standard profile: `OXFP01\0\0`, `128x128` + `512x512`, `Lanczos3`.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            header: DEFAULT_HEADER,
            include_prefilter_32: false,
            filter: ResizeFilter::Lanczos3,
        }
    }

    /// Prefilter profile: `OXFP02\0\0`, `32x32` + `128x128` + `512x512`, `Lanczos3`.
    #[must_use]
    pub const fn with_prefilter() -> Self {
        Self {
            header: DEFAULT_PREFILTER_HEADER,
            include_prefilter_32: true,
            filter: ResizeFilter::Lanczos3,
        }
    }

    /// Custom profile with caller-supplied 8-byte header, prefilter toggle, and filter choice.
    #[must_use]
    pub const fn custom(
        header: [u8; HEADER_LEN],
        include_prefilter_32: bool,
        filter: ResizeFilter,
    ) -> Self {
        Self {
            header,
            include_prefilter_32,
            filter,
        }
    }

    /// Exact serialized byte length for this profile.
    #[must_use]
    pub const fn encoded_len(&self) -> usize {
        HEADER_LEN
            + if self.include_prefilter_32 {
                PREFILTER_LEN
            } else {
                0
            }
            + COARSE_LEN
            + FINE_LEN
    }
}

/// Errors returned by fingerprint generation, parsing, and comparison.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FingerprintError {
    /// Binary header bytes did not match the expected profile.
    #[error("fingerprint header does not match expected profile")]
    HeaderMismatch,
    /// Serialized fingerprint byte length did not match the expected profile layout.
    #[error("invalid fingerprint byte length: expected {expected}, got {actual}")]
    InvalidLength {
        /// Exact required byte length.
        expected: usize,
        /// Actual byte length provided.
        actual: usize,
    },
    /// Similarity operands had different slice lengths.
    #[error("fingerprint plane length mismatch: left={left}, right={right}")]
    SliceLengthMismatch {
        /// Left plane length.
        left: usize,
        /// Right plane length.
        right: usize,
    },
    /// Similarity comparison received an empty slice.
    #[error("cannot score empty fingerprint slices")]
    EmptySlice,
    /// Underlying resize engine returned an error.
    #[error("image resize failed: {0}")]
    ResizeFailed(String),
}

/// Owned multi-resolution grayscale perceptual fingerprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageFingerprint {
    profile: FingerprintProfile,
    bytes: Vec<u8>,
}

/// Zero-copy borrowed view over a validated serialized fingerprint byte buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageFingerprintRef<'a> {
    profile: FingerprintProfile,
    bytes: &'a [u8],
}

impl PageFingerprint {
    /// Computes a deterministic multi-resolution grayscale fingerprint from any [`ImageView`],
    /// [`crate::pixel::Rgb8View`], [`crate::pixel::Rgba8View`], or [`crate::pixel::Gray8View`].
    ///
    /// RGB and RGBA inputs are converted to 8-bit luminance using Rec.709 coefficients
    /// (`0.2126 * R + 0.7152 * G + 0.0722 * B`, rounded to nearest integer).
    ///
    /// # Errors
    ///
    /// Returns [`FingerprintError::ResizeFailed`] if resampling fails.
    pub fn compute<'a>(
        view: impl Into<ImageView<'a>>,
        profile: FingerprintProfile,
    ) -> Result<Self, FingerprintError> {
        let view = view.into();
        let gray = to_packed_rec709_gray8(&view);
        let src = ImageRef::new(view.width(), view.height(), &gray, PixelType::U8)
            .map_err(|err| FingerprintError::ResizeFailed(err.to_string()))?;

        let mut resizer = Resizer::new();
        let options =
            ResizeOptions::new().resize_alg(ResizeAlg::Convolution(profile.filter.to_fir_filter()));

        let mut bytes = Vec::with_capacity(profile.encoded_len());
        bytes.extend_from_slice(&profile.header);
        if profile.include_prefilter_32 {
            let plane32 = resize_gray_plane(&mut resizer, &src, PREFILTER_SIDE, &options)?;
            bytes.extend_from_slice(&plane32);
        }
        let plane128 = resize_gray_plane(&mut resizer, &src, COARSE_SIDE, &options)?;
        bytes.extend_from_slice(&plane128);
        let plane512 = resize_gray_plane(&mut resizer, &src, FINE_SIDE, &options)?;
        bytes.extend_from_slice(&plane512);

        debug_assert_eq!(bytes.len(), profile.encoded_len());
        Ok(Self { profile, bytes })
    }

    /// Parses and validates an owned fingerprint from serialized bytes against `profile`.
    ///
    /// # Errors
    ///
    /// Returns [`FingerprintError::InvalidLength`] or [`FingerprintError::HeaderMismatch`].
    pub fn from_bytes(bytes: &[u8], profile: FingerprintProfile) -> Result<Self, FingerprintError> {
        let _ = PageFingerprintRef::parse(bytes, profile)?;
        Ok(Self {
            profile,
            bytes: bytes.to_vec(),
        })
    }

    /// Returns the exact serialized fingerprint bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consumes the fingerprint and returns its backing byte vector.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Borrows this fingerprint as a zero-copy [`PageFingerprintRef`].
    #[must_use]
    pub fn as_ref(&self) -> PageFingerprintRef<'_> {
        PageFingerprintRef {
            profile: self.profile,
            bytes: &self.bytes,
        }
    }

    /// Profile associated with this fingerprint.
    #[must_use]
    pub const fn profile(&self) -> FingerprintProfile {
        self.profile
    }

    /// 8-byte binary header.
    #[must_use]
    pub fn header(&self) -> &[u8; HEADER_LEN] {
        self.as_ref().header()
    }

    /// Optional `32x32` fast prefilter plane (`1,024` bytes) when enabled by the profile.
    #[must_use]
    pub fn prefilter_32(&self) -> Option<&[u8]> {
        self.as_ref().prefilter_32()
    }

    /// `128x128` row-major grayscale coarse plane (`16,384` bytes).
    #[must_use]
    pub fn coarse_128(&self) -> &[u8] {
        self.as_ref().coarse_128()
    }

    /// `512x512` row-major grayscale fine plane (`262,144` bytes).
    #[must_use]
    pub fn fine_512(&self) -> &[u8] {
        self.as_ref().fine_512()
    }
}

impl<'a> PageFingerprintRef<'a> {
    /// Validates and borrows a serialized fingerprint without allocating or copying plane bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FingerprintError::InvalidLength`] if `bytes.len() != profile.encoded_len()` or
    /// [`FingerprintError::HeaderMismatch`] if the leading 8 bytes differ from `profile.header`.
    pub fn parse(bytes: &'a [u8], profile: FingerprintProfile) -> Result<Self, FingerprintError> {
        let expected = profile.encoded_len();
        if bytes.len() != expected {
            return Err(FingerprintError::InvalidLength {
                expected,
                actual: bytes.len(),
            });
        }
        if bytes[..HEADER_LEN] != profile.header {
            return Err(FingerprintError::HeaderMismatch);
        }
        Ok(Self { profile, bytes })
    }

    /// Raw serialized fingerprint bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Profile validated for this view.
    #[must_use]
    pub const fn profile(&self) -> FingerprintProfile {
        self.profile
    }

    /// 8-byte binary header.
    #[must_use]
    pub fn header(&self) -> &'a [u8; HEADER_LEN] {
        self.bytes[..HEADER_LEN]
            .try_into()
            .unwrap_or_else(|_| unreachable!("validated length >= HEADER_LEN"))
    }

    /// Optional `32x32` fast prefilter plane (`1,024` bytes).
    #[must_use]
    pub fn prefilter_32(&self) -> Option<&'a [u8]> {
        if self.profile.include_prefilter_32 {
            Some(&self.bytes[HEADER_LEN..HEADER_LEN + PREFILTER_LEN])
        } else {
            None
        }
    }

    /// `128x128` row-major grayscale coarse plane (`16,384` bytes).
    #[must_use]
    pub fn coarse_128(&self) -> &'a [u8] {
        let start = HEADER_LEN
            + if self.profile.include_prefilter_32 {
                PREFILTER_LEN
            } else {
                0
            };
        &self.bytes[start..start + COARSE_LEN]
    }

    /// `512x512` row-major grayscale fine plane (`262,144` bytes).
    #[must_use]
    pub fn fine_512(&self) -> &'a [u8] {
        let start = HEADER_LEN
            + if self.profile.include_prefilter_32 {
                PREFILTER_LEN
            } else {
                0
            }
            + COARSE_LEN;
        &self.bytes[start..start + FINE_LEN]
    }

    /// Zero-copy normalized cross-correlation over the `128x128` coarse planes.
    #[must_use]
    pub fn ncc_coarse(&self, other: &PageFingerprintRef<'_>) -> f64 {
        ncc_score(self.coarse_128(), other.coarse_128())
            .unwrap_or_else(|_| unreachable!("coarse planes are always COARSE_LEN"))
    }

    /// Zero-copy normalized cross-correlation over the `512x512` fine planes.
    #[must_use]
    pub fn ncc_fine(&self, other: &PageFingerprintRef<'_>) -> f64 {
        ncc_score(self.fine_512(), other.fine_512())
            .unwrap_or_else(|_| unreachable!("fine planes are always FINE_LEN"))
    }

    /// Zero-copy normalized cross-correlation over the `32x32` prefilter planes when both carry one.
    #[must_use]
    pub fn ncc_prefilter(&self, other: &PageFingerprintRef<'_>) -> Option<f64> {
        let (a, b) = (self.prefilter_32()?, other.prefilter_32()?);
        Some(
            ncc_score(a, b)
                .unwrap_or_else(|_| unreachable!("prefilter planes are always PREFILTER_LEN")),
        )
    }

    /// Zero-copy cosine similarity over the `128x128` coarse planes.
    #[must_use]
    pub fn cosine_coarse(&self, other: &PageFingerprintRef<'_>) -> f64 {
        cosine_similarity(self.coarse_128(), other.coarse_128())
            .unwrap_or_else(|_| unreachable!("coarse planes are always COARSE_LEN"))
    }

    /// Zero-copy cosine similarity over the `512x512` fine planes.
    #[must_use]
    pub fn cosine_fine(&self, other: &PageFingerprintRef<'_>) -> f64 {
        cosine_similarity(self.fine_512(), other.fine_512())
            .unwrap_or_else(|_| unreachable!("fine planes are always FINE_LEN"))
    }

    /// Zero-copy cosine similarity over the `32x32` prefilter planes when both carry one.
    #[must_use]
    pub fn cosine_prefilter(&self, other: &PageFingerprintRef<'_>) -> Option<f64> {
        let (a, b) = (self.prefilter_32()?, other.prefilter_32()?);
        Some(
            cosine_similarity(a, b)
                .unwrap_or_else(|_| unreachable!("prefilter planes are always PREFILTER_LEN")),
        )
    }
}

/// Computes zero-mean normalized cross-correlation (NCC) in `[-1.0, 1.0]` over two equal-length
/// grayscale slices.
///
/// Returns `0.0` (fail-closed against constant/blank-page false positives) if either slice has
/// zero variance.
///
/// # Errors
///
/// Returns [`FingerprintError::SliceLengthMismatch`] if lengths differ or
/// [`FingerprintError::EmptySlice`] if empty.
pub fn ncc_score(left: &[u8], right: &[u8]) -> Result<f64, FingerprintError> {
    if left.len() != right.len() {
        return Err(FingerprintError::SliceLengthMismatch {
            left: left.len(),
            right: right.len(),
        });
    }
    if left.is_empty() {
        return Err(FingerprintError::EmptySlice);
    }
    let n = left.len() as f64;
    let sum_a: u64 = left.iter().map(|&v| u64::from(v)).sum();
    let sum_b: u64 = right.iter().map(|&v| u64::from(v)).sum();
    let mean_a = (sum_a as f64) / n;
    let mean_b = (sum_b as f64) / n;

    let mut num = 0.0f64;
    let mut var_a = 0.0f64;
    let mut var_b = 0.0f64;
    for (&a, &b) in left.iter().zip(right) {
        let da = f64::from(a) - mean_a;
        let db = f64::from(b) - mean_b;
        num += da * db;
        var_a += da * da;
        var_b += db * db;
    }
    let denom = (var_a * var_b).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return Ok(0.0);
    }
    Ok((num / denom).clamp(-1.0, 1.0))
}

/// Computes cosine similarity in `[0.0, 1.0]` over two equal-length grayscale slices.
///
/// Returns `0.0` (fail-closed) if either slice is all zeros.
///
/// # Errors
///
/// Returns [`FingerprintError::SliceLengthMismatch`] if lengths differ or
/// [`FingerprintError::EmptySlice`] if empty.
pub fn cosine_similarity(left: &[u8], right: &[u8]) -> Result<f64, FingerprintError> {
    if left.len() != right.len() {
        return Err(FingerprintError::SliceLengthMismatch {
            left: left.len(),
            right: right.len(),
        });
    }
    if left.is_empty() {
        return Err(FingerprintError::EmptySlice);
    }
    let mut dot = 0u64;
    let mut norm_a = 0u64;
    let mut norm_b = 0u64;
    for (&a, &b) in left.iter().zip(right) {
        let a64 = u64::from(a);
        let b64 = u64::from(b);
        dot += a64 * b64;
        norm_a += a64 * a64;
        norm_b += b64 * b64;
    }
    if norm_a == 0 || norm_b == 0 {
        return Ok(0.0);
    }
    let denom = ((norm_a as f64) * (norm_b as f64)).sqrt();
    Ok(((dot as f64) / denom).clamp(0.0, 1.0))
}

#[inline]
fn rec709_luma(r: u8, g: u8, b: u8) -> u8 {
    let y = 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
    y.round().clamp(0.0, 255.0) as u8
}

fn to_packed_rec709_gray8(view: &ImageView<'_>) -> Vec<u8> {
    let pixel_count = (view.width() as usize) * (view.height() as usize);
    let mut out = Vec::with_capacity(pixel_count);
    match view.format() {
        PixelFormat::Gray8 => {
            for row in view.rows() {
                out.extend_from_slice(row);
            }
        }
        PixelFormat::Rgb8 => {
            for row in view.rows() {
                for px in row.as_chunks::<3>().0 {
                    out.push(rec709_luma(px[0], px[1], px[2]));
                }
            }
        }
        PixelFormat::Rgba8 => {
            for row in view.rows() {
                for px in row.as_chunks::<4>().0 {
                    out.push(rec709_luma(px[0], px[1], px[2]));
                }
            }
        }
    }
    out
}

fn resize_gray_plane(
    resizer: &mut Resizer,
    src: &ImageRef<'_>,
    side: u32,
    options: &ResizeOptions,
) -> Result<Vec<u8>, FingerprintError> {
    if src.width() == side && src.height() == side {
        return Ok(src.buffer().to_vec());
    }
    let mut dst = Image::new(side, side, PixelType::U8);
    resizer
        .resize(src, &mut dst, Some(options))
        .map_err(|err| FingerprintError::ResizeFailed(err.to_string()))?;
    Ok(dst.into_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::{Gray8Image, Rgb8View, Rgba8Image};

    fn synthetic_gradient_rgb(width: u32, height: u32, stride_pad: usize) -> Vec<u8> {
        let row_bytes = (width as usize) * 3;
        let stride = row_bytes + stride_pad;
        let mut buf = vec![0xaa; stride * (height as usize)];
        for y in 0..height as usize {
            for x in 0..width as usize {
                let offset = y * stride + x * 3;
                buf[offset] = ((x * 255) / (width.max(1) as usize)) as u8;
                buf[offset + 1] = ((y * 255) / (height.max(1) as usize)) as u8;
                buf[offset + 2] = (((x ^ y) * 13) & 0xff) as u8;
            }
        }
        buf
    }

    #[test]
    fn computes_round_trips_and_scores_standard_and_prefilter_profiles() {
        let width = 160u32;
        let height = 200u32;
        let stride_pad = 12usize;
        let raw_strided = synthetic_gradient_rgb(width, height, stride_pad);
        let raw_packed = synthetic_gradient_rgb(width, height, 0);

        let strided_view = Rgb8View::new(
            &raw_strided,
            width,
            height,
            (width as usize) * 3 + stride_pad,
        )
        .unwrap();
        let packed_view = Rgb8View::new_packed(&raw_packed, width, height).unwrap();

        let std_profile = FingerprintProfile::standard();
        let fp_strided = PageFingerprint::compute(strided_view, std_profile).unwrap();
        let fp_packed = PageFingerprint::compute(packed_view, std_profile).unwrap();

        // Strided and tightly packed views of identical pixels produce bit-exact fingerprints.
        assert_eq!(fp_strided, fp_packed);
        assert_eq!(fp_strided.as_bytes().len(), 8 + 16_384 + 262_144);
        assert_eq!(fp_strided.header(), &DEFAULT_HEADER);
        assert!(fp_strided.prefilter_32().is_none());
        assert_eq!(fp_strided.coarse_128().len(), COARSE_LEN);
        assert_eq!(fp_strided.fine_512().len(), FINE_LEN);

        // Zero-copy borrowed parse round-trips identically.
        let parsed = PageFingerprintRef::parse(fp_strided.as_bytes(), std_profile).unwrap();
        assert!((parsed.ncc_coarse(&fp_packed.as_ref()) - 1.0).abs() < 1e-12);
        assert!((parsed.ncc_fine(&fp_packed.as_ref()) - 1.0).abs() < 1e-12);
        assert!((parsed.cosine_coarse(&fp_packed.as_ref()) - 1.0).abs() < 1e-12);
        assert!((parsed.cosine_fine(&fp_packed.as_ref()) - 1.0).abs() < 1e-12);
        assert!(parsed.ncc_prefilter(&fp_packed.as_ref()).is_none());

        // Prefilter profile adds the 32x32 plane cleanly.
        let pre_profile = FingerprintProfile::with_prefilter();
        let fp_pre = PageFingerprint::compute(packed_view, pre_profile).unwrap();
        assert_eq!(fp_pre.as_bytes().len(), 8 + 1_024 + 16_384 + 262_144);
        assert_eq!(fp_pre.prefilter_32().unwrap().len(), PREFILTER_LEN);
        assert_eq!(fp_pre.coarse_128(), fp_packed.coarse_128());
        assert_eq!(fp_pre.fine_512(), fp_packed.fine_512());
        let pre_ref = PageFingerprintRef::parse(fp_pre.as_bytes(), pre_profile).unwrap();
        assert!((pre_ref.ncc_prefilter(&fp_pre.as_ref()).unwrap() - 1.0).abs() < 1e-12);
        assert!((pre_ref.cosine_prefilter(&fp_pre.as_ref()).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn custom_header_and_fail_closed_validation() {
        let custom_header = *b"CUSTFP01";
        let profile = FingerprintProfile::custom(custom_header, false, ResizeFilter::Bilinear);
        let rgba = Rgba8Image::new_filled(64, 64, [100, 150, 200, 255]).unwrap();
        let fp = PageFingerprint::compute(rgba.as_view(), profile).unwrap();
        assert_eq!(fp.header(), &custom_header);

        let parsed = PageFingerprint::from_bytes(fp.as_bytes(), profile).unwrap();
        assert_eq!(parsed, fp);

        // Wrong header rejected.
        let mut wrong_hdr = fp.as_bytes().to_vec();
        wrong_hdr[0] ^= 1;
        assert_eq!(
            PageFingerprintRef::parse(&wrong_hdr, profile),
            Err(FingerprintError::HeaderMismatch)
        );

        // Truncated or oversized payload rejected.
        assert_eq!(
            PageFingerprintRef::parse(&fp.as_bytes()[..fp.as_bytes().len() - 1], profile),
            Err(FingerprintError::InvalidLength {
                expected: profile.encoded_len(),
                actual: profile.encoded_len() - 1,
            })
        );
        let mut extra = fp.as_bytes().to_vec();
        extra.push(0);
        assert_eq!(
            PageFingerprintRef::parse(&extra, profile),
            Err(FingerprintError::InvalidLength {
                expected: profile.encoded_len(),
                actual: profile.encoded_len() + 1,
            })
        );
    }

    #[test]
    fn ncc_and_cosine_handle_inverted_constant_empty_and_mismatched_slices() {
        let a: Vec<u8> = (0u8..=255).collect();
        let inv: Vec<u8> = a.iter().map(|&v| 255 - v).collect();
        assert!((ncc_score(&a, &a).unwrap() - 1.0).abs() < 1e-12);
        assert!((ncc_score(&a, &inv).unwrap() + 1.0).abs() < 1e-12);
        assert!((cosine_similarity(&a, &a).unwrap() - 1.0).abs() < 1e-12);
        assert!(cosine_similarity(&a, &inv).unwrap() < 0.55);

        // Constant white image has zero variance -> NCC fails closed to 0.0.
        let blank = Gray8Image::new_filled(16, 16, [255]).unwrap();
        assert_eq!(ncc_score(blank.bytes(), blank.bytes()).unwrap(), 0.0);
        let zeros = vec![0u8; 256];
        assert_eq!(cosine_similarity(&zeros, &zeros).unwrap(), 0.0);

        // Error cases.
        assert_eq!(ncc_score(&[], &[]), Err(FingerprintError::EmptySlice));
        assert_eq!(
            cosine_similarity(&[], &[]),
            Err(FingerprintError::EmptySlice)
        );
        assert_eq!(
            ncc_score(&[1, 2], &[1]),
            Err(FingerprintError::SliceLengthMismatch { left: 2, right: 1 })
        );
        assert_eq!(
            cosine_similarity(&[1, 2], &[1]),
            Err(FingerprintError::SliceLengthMismatch { left: 2, right: 1 })
        );
    }
}
