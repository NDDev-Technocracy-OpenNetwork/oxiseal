//! Non-blind forensic normalization, geometric alignment, and content-verified payload
//! investigation pipeline.
//!
//! Combines versioned [`DisplayTransform`] hypotheses (including OKLab hue-preserving night-mode
//! reversal), [`oximatch`] multi-scale homography alignment, [`crate::fingerprint`] NCC/cosine
//! content verification, and a watermark-agnostic [`PayloadExtractor`] trait seam.
//!
//! Content verification is fail-closed: [`PayloadExtractor::extract`] is never invoked unless
//! the aligned suspect image satisfies `content_ncc >= min_content_ncc` against the reference.
//!
//! # Example
//!
//! ```
//! use oxiseal::investigate::{DisplayTransform, apply_display_transform};
//! use oxiseal::pixel::Rgb8Image;
//!
//! let page = Rgb8Image::new_filled(16, 16, [244, 240, 232])?;
//! let dark = apply_display_transform(&page.as_image_view(), DisplayTransform::HuePreservingNightInverse);
//! let restored = apply_display_transform(&dark.as_view(), DisplayTransform::HuePreservingNightInverse);
//! for (&orig, &back) in page.bytes().iter().zip(restored.bytes()) {
//!     assert!(orig.abs_diff(back) <= 2);
//! }
//! # Ok::<(), oxiseal::pixel::PixelError>(())
//! ```

mod transforms;

use thiserror::Error;

use crate::fingerprint::{
    FingerprintError, FingerprintProfile, PageFingerprint, PageFingerprintRef,
};
use crate::pixel::{ImageView, PixelBuffer, PixelError, PixelFormat};

pub use transforms::{DisplayTransform, apply_display_transform, oklab_night_invert_rgb};

/// Payload returned by a [`PayloadExtractor`] after decoding an aligned, content-verified page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractedPayload {
    /// Decoded opaque watermark payload (for example a 61-bit BCH-5 identifier).
    pub payload: u64,
    /// Schema version bits decoded alongside the payload.
    pub schema: u8,
    /// Number of error-correction bit flips repaired during decoding.
    pub corrected_bits: usize,
}

/// Watermark-agnostic payload extractor callback seam consumed by [`InvestigationPipeline`].
///
/// Keeping extraction behind a trait decouples geometric normalization and content verification
/// from any specific watermark decoder implementation.
pub trait PayloadExtractor {
    /// Attempts to extract and decode a forensic payload from an aligned candidate image.
    ///
    /// [`InvestigationPipeline`] only invokes this method after geometric alignment succeeds and
    /// fingerprint content verification meets `min_content_ncc`.
    fn extract(&self, image: &ImageView<'_>) -> Option<ExtractedPayload>;
}

impl<T: PayloadExtractor + ?Sized> PayloadExtractor for &T {
    fn extract(&self, image: &ImageView<'_>) -> Option<ExtractedPayload> {
        (**self).extract(image)
    }
}

/// Extractor that always returns `None`, useful for alignment and content verification without
/// watermark decoding.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopPayloadExtractor;

impl PayloadExtractor for NoopPayloadExtractor {
    fn extract(&self, _image: &ImageView<'_>) -> Option<ExtractedPayload> {
        None
    }
}

/// Adapts any [`crate::watermark::WatermarkEngine`] into a [`PayloadExtractor`] for
/// [`InvestigationPipeline`].
///
/// Maps `Ok(decoded)` into [`ExtractedPayload`] and converts extraction failures into
/// `None` so [`InvestigationPipeline`] can fall through to [`InvestigationOutcome::ContentMatchedNoPayload`]
/// or try subsequent display transforms.
#[cfg(all(feature = "watermark", feature = "investigate"))]
#[derive(Debug, Clone, Copy)]
pub struct WatermarkPayloadExtractor<'a, E: crate::watermark::WatermarkEngine + ?Sized>(pub &'a E);

#[cfg(all(feature = "watermark", feature = "investigate"))]
impl<E: crate::watermark::WatermarkEngine + ?Sized> PayloadExtractor
    for WatermarkPayloadExtractor<'_, E>
{
    fn extract(&self, image: &ImageView<'_>) -> Option<ExtractedPayload> {
        match self.0.extract(image) {
            Ok(decoded) => Some(ExtractedPayload {
                payload: decoded.payload,
                schema: decoded.schema,
                corrected_bits: decoded.corrected_bits,
            }),
            Err(_) => None,
        }
    }
}

/// Errors returned by [`InvestigationPipeline`] setup or execution.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InvestigateError {
    /// Caller supplied an invalid [`InvestigationConfig`] value.
    #[error("invalid investigation configuration: {0}")]
    InvalidConfig(&'static str),
    /// Caller-supplied `reference_fp` used a different [`FingerprintProfile`] than configured.
    #[error("reference fingerprint profile does not match pipeline configuration")]
    FingerprintProfileMismatch,
    /// Fingerprint computation or parsing failed.
    #[error("fingerprint error: {0}")]
    Fingerprint(#[from] FingerprintError),
    /// Pixel view or buffer construction failed.
    #[error("pixel error: {0}")]
    Pixel(#[from] PixelError),
    /// Non-alignment configuration or buffer error returned by `oximatch`.
    #[error("alignment error: {0}")]
    Alignment(#[from] oximatch::MatchError),
}

/// Configuration for [`InvestigationPipeline`].
#[derive(Debug, Clone, PartialEq)]
pub struct InvestigationConfig {
    /// Ordered display-transform hypotheses to evaluate on the suspect image.
    pub transforms: Vec<DisplayTransform>,
    /// Multi-scale keypoint alignment settings forwarded to [`oximatch`].
    pub align_config: oximatch::AlignConfig,
    /// Minimum normalized cross-correlation (NCC) required before invoking the payload
    /// extractor or reporting verified content (default `0.55`).
    pub min_content_ncc: f64,
    /// Multi-resolution fingerprint profile used for content verification.
    pub fingerprint_profile: FingerprintProfile,
}

impl Default for InvestigationConfig {
    fn default() -> Self {
        Self {
            transforms: DisplayTransform::default_suite(),
            align_config: oximatch::AlignConfig::default(),
            min_content_ncc: 0.55,
            fingerprint_profile: FingerprintProfile::standard(),
        }
    }
}

impl InvestigationConfig {
    /// Validates pipeline thresholds, transform list, and nested [`oximatch::AlignConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`InvestigateError::InvalidConfig`] or [`InvestigateError::Alignment`].
    pub fn validate(&self) -> Result<(), InvestigateError> {
        if self.transforms.is_empty() {
            return Err(InvestigateError::InvalidConfig(
                "transforms list must not be empty",
            ));
        }
        for (i, tf) in self.transforms.iter().enumerate() {
            if self.transforms[i + 1..].contains(tf) {
                return Err(InvestigateError::InvalidConfig(
                    "transforms list must not contain duplicate entries",
                ));
            }
        }
        if !self.min_content_ncc.is_finite()
            || self.min_content_ncc <= 0.0
            || self.min_content_ncc > 1.0
        {
            return Err(InvestigateError::InvalidConfig(
                "min_content_ncc must be in (0.0, 1.0]",
            ));
        }
        self.align_config.validate()?;
        Ok(())
    }
}

/// Non-PII per-transform diagnostic record produced during an investigation run.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformAttempt {
    /// Display transform evaluated for this attempt.
    pub transform: DisplayTransform,
    /// Whether `oximatch` found a valid geometric homography.
    pub aligned: bool,
    /// Verified geometric inlier count (`0` when unaligned).
    pub inliers: usize,
    /// Total mutual Lowe-filtered matches evaluated by RANSAC (`0` when unaligned).
    pub total_matches: usize,
    /// Mean inlier reprojection error in reference pixels when aligned.
    pub mean_reprojection_error_px: Option<f64>,
    /// Coarse-plane NCC score against the reference fingerprint when aligned.
    pub content_ncc: Option<f64>,
    /// Coarse-plane cosine similarity against the reference fingerprint when aligned.
    pub content_cosine: Option<f64>,
    /// Whether [`PayloadExtractor::extract`] was invoked for this attempt.
    pub extractor_invoked: bool,
}

/// Structured non-PII forensic outcome returned by [`InvestigationPipeline::investigate`].
#[derive(Debug, Clone, PartialEq)]
pub enum InvestigationOutcome {
    /// Suspect aligned to reference, passed `min_content_ncc`, and yielded a decoded payload.
    Matched {
        /// Decoded opaque watermark payload.
        payload: u64,
        /// Decoded payload schema identifier.
        schema: u8,
        /// Number of error-correction bit flips repaired.
        corrected_bits: usize,
        /// Verified coarse-plane NCC similarity against the reference page.
        content_ncc: f64,
        /// Verified coarse-plane cosine similarity against the reference page.
        content_cosine: f64,
        /// Display transform under which alignment and extraction succeeded.
        transform: DisplayTransform,
        /// Verified geometric inlier count.
        inliers: usize,
        /// Mean inlier reprojection error in reference pixels.
        mean_reprojection_error_px: f64,
    },
    /// Suspect aligned to reference and passed `min_content_ncc`, but no payload decoded.
    ContentMatchedNoPayload {
        /// Verified coarse-plane NCC similarity against the reference page.
        content_ncc: f64,
        /// Verified coarse-plane cosine similarity against the reference page.
        content_cosine: f64,
        /// Best-scoring display transform.
        transform: DisplayTransform,
        /// Verified geometric inlier count.
        inliers: usize,
        /// Mean inlier reprojection error in reference pixels.
        mean_reprojection_error_px: f64,
    },
    /// At least one transform aligned geometrically, but every aligned candidate stayed below
    /// `min_content_ncc`. The payload extractor was never invoked.
    ContentNotVerified {
        /// Highest NCC observed across aligned candidates.
        best_ncc: f64,
    },
    /// No display transform produced a valid geometric alignment against the reference page.
    Unaligned,
}

/// Full structured result of a forensic investigation run.
#[derive(Debug, Clone, PartialEq)]
pub struct InvestigationReport {
    /// Final fail-closed outcome.
    pub outcome: InvestigationOutcome,
    /// Ordered per-transform diagnostics recorded during evaluation.
    pub attempts: Vec<TransformAttempt>,
}

/// Non-blind forensic normalization, alignment, content verification, and extraction pipeline.
#[derive(Debug, Clone)]
pub struct InvestigationPipeline {
    config: InvestigationConfig,
}

impl InvestigationPipeline {
    /// Creates a validated pipeline from `config`.
    ///
    /// # Errors
    ///
    /// Returns [`InvestigateError`] if configuration thresholds or alignment parameters are invalid.
    pub fn new(config: InvestigationConfig) -> Result<Self, InvestigateError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Creates a pipeline with [`InvestigationConfig::default`].
    #[must_use]
    pub fn with_defaults() -> Self {
        Self {
            config: InvestigationConfig::default(),
        }
    }

    /// Returns the active pipeline configuration.
    #[must_use]
    pub const fn config(&self) -> &InvestigationConfig {
        &self.config
    }

    /// Runs display-transform normalization, geometric alignment, fingerprint content
    /// verification, and gated payload extraction against `reference`.
    ///
    /// If `reference_fp` is supplied, its profile must match `config.fingerprint_profile` and
    /// the caller is responsible for ensuring it corresponds to `reference`; otherwise the
    /// reference fingerprint is computed once from `reference`.
    ///
    /// Mixed pixel formats (`Gray8`, `Rgb8`, `Rgba8`) between `suspect` and `reference` are
    /// supported: geometric alignment runs on Rec.709 grayscale planes, and the aligned image
    /// passed to [`PayloadExtractor::extract`] preserves `suspect`'s [`PixelFormat`] (including
    /// its alpha channel when `Rgba8`).
    ///
    /// # Errors
    ///
    /// Returns [`InvestigateError`] on profile mismatch, invalid buffers, or internal errors.
    pub fn investigate(
        &self,
        suspect: &ImageView<'_>,
        reference: &ImageView<'_>,
        reference_fp: Option<&PageFingerprintRef<'_>>,
        extractor: &dyn PayloadExtractor,
    ) -> Result<InvestigationReport, InvestigateError> {
        let computed_ref_fp;
        let ref_fp_ref = match reference_fp {
            Some(fp) => {
                if fp.profile() != self.config.fingerprint_profile {
                    return Err(InvestigateError::FingerprintProfileMismatch);
                }
                *fp
            }
            None => {
                computed_ref_fp =
                    PageFingerprint::compute(*reference, self.config.fingerprint_profile)?;
                computed_ref_fp.as_ref()
            }
        };

        let ref_gray = view_to_packed_gray8(reference);
        let border_fill = estimate_border_fill(reference);
        let mut attempts = Vec::with_capacity(self.config.transforms.len());

        let mut best_content_match: Option<InvestigationOutcome> = None;
        let mut best_content_ncc = f64::NEG_INFINITY;
        let mut best_any_ncc: Option<f64> = None;

        for &transform in &self.config.transforms {
            let transformed = apply_display_transform(suspect, transform);
            let query_gray = view_to_packed_gray8(&transformed.as_view());

            let estimate = match oximatch::estimate_alignment_gray8(
                &ref_gray,
                reference.width(),
                reference.height(),
                &query_gray,
                transformed.width(),
                transformed.height(),
                &self.config.align_config,
            ) {
                Ok(est) => est,
                Err(oximatch::MatchError::InsufficientInliers { .. }) => {
                    attempts.push(TransformAttempt {
                        transform,
                        aligned: false,
                        inliers: 0,
                        total_matches: 0,
                        mean_reprojection_error_px: None,
                        content_ncc: None,
                        content_cosine: None,
                        extractor_invoked: false,
                    });
                    continue;
                }
                Err(err) => return Err(InvestigateError::Alignment(err)),
            };

            let aligned = warp_buffer_to_reference(
                &transformed,
                reference.width(),
                reference.height(),
                &estimate.homography,
                border_fill,
            )?;

            let aligned_fp =
                PageFingerprint::compute(aligned.as_view(), self.config.fingerprint_profile)?;
            let content_ncc = aligned_fp.as_ref().ncc_coarse(&ref_fp_ref);
            let content_cosine = aligned_fp.as_ref().cosine_coarse(&ref_fp_ref);

            best_any_ncc = Some(match best_any_ncc {
                Some(prev) => prev.max(content_ncc),
                None => content_ncc,
            });

            if content_ncc < self.config.min_content_ncc {
                attempts.push(TransformAttempt {
                    transform,
                    aligned: true,
                    inliers: estimate.inliers,
                    total_matches: estimate.total_matches,
                    mean_reprojection_error_px: Some(estimate.mean_reprojection_error_px),
                    content_ncc: Some(content_ncc),
                    content_cosine: Some(content_cosine),
                    extractor_invoked: false,
                });
                continue;
            }

            let extracted = extractor.extract(&aligned.as_view());
            attempts.push(TransformAttempt {
                transform,
                aligned: true,
                inliers: estimate.inliers,
                total_matches: estimate.total_matches,
                mean_reprojection_error_px: Some(estimate.mean_reprojection_error_px),
                content_ncc: Some(content_ncc),
                content_cosine: Some(content_cosine),
                extractor_invoked: true,
            });

            if let Some(decoded) = extracted {
                return Ok(InvestigationReport {
                    outcome: InvestigationOutcome::Matched {
                        payload: decoded.payload,
                        schema: decoded.schema,
                        corrected_bits: decoded.corrected_bits,
                        content_ncc,
                        content_cosine,
                        transform,
                        inliers: estimate.inliers,
                        mean_reprojection_error_px: estimate.mean_reprojection_error_px,
                    },
                    attempts,
                });
            }

            if content_ncc > best_content_ncc {
                best_content_ncc = content_ncc;
                best_content_match = Some(InvestigationOutcome::ContentMatchedNoPayload {
                    content_ncc,
                    content_cosine,
                    transform,
                    inliers: estimate.inliers,
                    mean_reprojection_error_px: estimate.mean_reprojection_error_px,
                });
            }
        }

        let outcome = if let Some(matched) = best_content_match {
            matched
        } else if let Some(best_ncc) = best_any_ncc {
            InvestigationOutcome::ContentNotVerified { best_ncc }
        } else {
            InvestigationOutcome::Unaligned
        };

        Ok(InvestigationReport { outcome, attempts })
    }
}

fn view_to_packed_gray8(view: &ImageView<'_>) -> Vec<u8> {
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
                    let y = (2126u32 * u32::from(px[0])
                        + 7152u32 * u32::from(px[1])
                        + 722u32 * u32::from(px[2])
                        + 5000)
                        / 10_000;
                    out.push(y as u8);
                }
            }
        }
        PixelFormat::Rgba8 => {
            for row in view.rows() {
                for px in row.as_chunks::<4>().0 {
                    let y = (2126u32 * u32::from(px[0])
                        + 7152u32 * u32::from(px[1])
                        + 722u32 * u32::from(px[2])
                        + 5000)
                        / 10_000;
                    out.push(y as u8);
                }
            }
        }
    }
    out
}

/// Estimates a clean background fill pixel `[r, g, b, 255]` from the reference image perimeter
/// so uncovered warp corners blend with page paper instead of introducing dark artifacts.
fn estimate_border_fill(reference: &ImageView<'_>) -> [u8; 4] {
    let w = reference.width() as usize;
    let h = reference.height() as usize;
    let ch = reference.format().channels();
    let mut rs = Vec::with_capacity(2 * (w + h));
    let mut gs = Vec::with_capacity(2 * (w + h));
    let mut bs = Vec::with_capacity(2 * (w + h));

    let mut push_px = |px: &[u8]| match ch {
        1 => {
            rs.push(px[0]);
            gs.push(px[0]);
            bs.push(px[0]);
        }
        3 | 4 => {
            rs.push(px[0]);
            gs.push(px[1]);
            bs.push(px[2]);
        }
        _ => {}
    };

    if let Some(top) = reference.row(0) {
        for px in top.chunks_exact(ch) {
            push_px(px);
        }
    }
    if h > 1
        && let Some(bottom) = reference.row(reference.height() - 1)
    {
        for px in bottom.chunks_exact(ch) {
            push_px(px);
        }
    }
    for y in 1..reference.height().saturating_sub(1) {
        if let Some(row) = reference.row(y) {
            push_px(&row[..ch]);
            if w > 1 {
                push_px(&row[(w - 1) * ch..w * ch]);
            }
        }
    }

    if rs.is_empty() {
        return [255, 255, 255, 255];
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    [rs[mid], gs[mid], bs[mid], 255]
}

fn warp_buffer_to_reference(
    transformed: &PixelBuffer,
    ref_w: u32,
    ref_h: u32,
    homography: &oximatch::Homography,
    fill: [u8; 4],
) -> Result<PixelBuffer, InvestigateError> {
    let warped = match transformed.format() {
        PixelFormat::Gray8 => {
            let g = ((2126u32 * u32::from(fill[0])
                + 7152u32 * u32::from(fill[1])
                + 722u32 * u32::from(fill[2])
                + 5000)
                / 10_000) as u8;
            oximatch::warp_perspective_gray8(
                transformed.bytes(),
                transformed.width(),
                transformed.height(),
                ref_w,
                ref_h,
                homography,
                g,
            )?
        }
        PixelFormat::Rgb8 => oximatch::warp_perspective_rgb8(
            transformed.bytes(),
            transformed.width(),
            transformed.height(),
            ref_w,
            ref_h,
            homography,
            [fill[0], fill[1], fill[2]],
        )?,
        PixelFormat::Rgba8 => oximatch::warp_perspective_rgba8(
            transformed.bytes(),
            transformed.width(),
            transformed.height(),
            ref_w,
            ref_h,
            homography,
            fill,
        )?,
    };

    Ok(PixelBuffer::new_packed(
        warped,
        ref_w,
        ref_h,
        transformed.format(),
    )?)
}
