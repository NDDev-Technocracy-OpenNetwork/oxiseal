//! Pure-Rust multi-scale keypoint matching and RANSAC homography image alignment for
//! document and media forensics.
//!
//! Built by [NDDev](https://nddev.ai). All code compiles under `#![forbid(unsafe_code)]`
//! with zero C/C++ bindings and zero image-codec dependencies.
//!
//! # Pipeline
//!
//! 1. Multi-scale grayscale Gaussian pyramid (`1.0`, `0.78`, `0.61`, `0.47` by default) for
//!    scale invariance across `0.5x..2.0x`.
//! 2. FAST-9 corner detection (`imageproc::corners`), 3x3 non-maximum suppression, Harris
//!    corner scoring, spatial grid bucketing, and sub-pixel parabolic refinement.
//! 3. Intensity-centroid orientation and 256-bit rotated rBRIEF binary descriptors (`[u64; 4]`).
//! 4. Fast Hamming matching (`u64::count_ones`), spatially-aware Lowe's ratio test,
//!    bidirectional mutual consistency, and cross-octave duplicate suppression.
//! 5. Hartley-normalized 4-point DLT with collinear/reflection rejection, adaptive MSAC/RANSAC
//!    with deterministic `SplitMix64` seeding, all-inlier Jacobi DLT, and Levenberg-Marquardt
//!    nonlinear refinement.
//! 6. Bilinear perspective warp onto the exact reference `(width, height)` canvas.
//!
//! # Example
//!
//! ```
//! use oximatch::{AlignConfig, Homography, warp_perspective_gray8};
//!
//! let mut reference = vec![240u8; 256 * 256];
//! for gy in 0..8 {
//!     for gx in 0..8 {
//!         let x0 = 20 + gx * 28;
//!         let y0 = 20 + gy * 28;
//!         let w = 8 + ((gx * 5 + gy * 3) % 11);
//!         let h = 6 + ((gx * 3 + gy * 7) % 11);
//!         for y in y0..y0 + h {
//!             for x in x0..x0 + w {
//!                 reference[y * 256 + x] = 20;
//!             }
//!         }
//!     }
//! }
//! let shift = Homography::from_array([1.0, 0.0, 6.0, 0.0, 1.0, -4.0, 0.0, 0.0, 1.0]);
//! let query = warp_perspective_gray8(&reference, 256, 256, 256, 256, &shift.inverse().unwrap(), 240)?;
//! let result = oximatch::align_gray8(
//!     &reference, 256, 256, &query, 256, 256, 240, &AlignConfig::default(),
//! )?;
//! assert!(result.inliers >= 12);
//! assert!(result.mean_reprojection_error_px <= 2.0);
//! # Ok::<(), oximatch::MatchError>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod features;
mod homography;
mod matching;
mod pyramid;
mod warp;

use thiserror::Error;

pub use pyramid::{rgb8_to_gray8, rgba8_to_gray8};
pub use warp::{warp_perspective_gray8, warp_perspective_rgb8, warp_perspective_rgba8};

/// Default deterministic RANSAC PRNG seed (`"OXIMATCH"` in ASCII).
pub const DEFAULT_SEED: u64 = 0x4f58_494d_4154_4348;
/// Maximum allowed horizontal or vertical spatial grid bucket count per pyramid level.
pub const MAX_GRID_DIMENSION: usize = 64;

/// Errors returned by keypoint alignment, homography estimation, and perspective warping.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MatchError {
    /// Image width or height was zero, or pixel count overflowed `usize`.
    #[error("invalid image dimensions: {width}x{height}")]
    InvalidDimensions {
        /// Supplied width in pixels.
        width: u32,
        /// Supplied height in pixels.
        height: u32,
    },
    /// Supplied pixel buffer length did not equal `width * height * channels`.
    #[error("pixel buffer length mismatch: expected {expected} bytes, got {actual}")]
    BufferLengthMismatch {
        /// Exact required byte length.
        expected: usize,
        /// Supplied byte length.
        actual: usize,
    },
    /// Caller supplied an invalid [`AlignConfig`] parameter.
    #[error("invalid alignment configuration: {0}")]
    InvalidConfig(&'static str),
    /// Fewer geometrically consistent inliers were found than required (`min_inliers` or ratio).
    #[error("insufficient geometric inliers: found {found}, required at least {required}")]
    InsufficientInliers {
        /// Verified inlier count (or `0` when rejected by sanity/spread checks).
        found: usize,
        /// Minimum required inlier count.
        required: usize,
    },
    /// Homography matrix was singular or non-finite and could not be inverted for warping.
    #[error("homography matrix is degenerate or singular")]
    DegenerateHomography,
}

/// Configuration for multi-scale keypoint detection, descriptor matching, and RANSAC alignment.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignConfig {
    /// Maximum total keypoints retained across all pyramid levels (default `1200`).
    pub max_keypoints: usize,
    /// Number of Gaussian pyramid levels (`1..=6`, default `4`).
    pub pyramid_levels: usize,
    /// Per-level downscale multiplier in `(0.4, 0.95)` (default `0.78`).
    pub scale_factor: f64,
    /// Optional working dimension cap before pyramid construction (default `Some(1280)`).
    pub max_working_dimension: Option<u32>,
    /// Initial FAST-9 intensity threshold (default `20`).
    pub fast_threshold: u8,
    /// Number of horizontal spatial grid buckets per pyramid level (default `8`).
    pub grid_cols: usize,
    /// Number of vertical spatial grid buckets per pyramid level (default `8`).
    pub grid_rows: usize,
    /// Lowe's second-nearest-neighbor distance ratio in `(0.0, 1.0]` (default `0.78`).
    pub lowe_ratio: f64,
    /// Maximum Hamming distance (out of 256 bits) for a candidate match (default `64`).
    pub max_hamming_distance: u32,
    /// Maximum RANSAC iterations before adaptive early stopping (default `2000`).
    pub ransac_iterations: usize,
    /// Adaptive RANSAC target confidence in `(0.0, 1.0)` (default `0.995`).
    pub ransac_confidence: f64,
    /// Maximum symmetric transfer error in pixels to classify an inlier (default `3.0`).
    pub reprojection_threshold_px: f64,
    /// Minimum verified inliers required to accept an alignment (`>= 4`, default `12`).
    pub min_inliers: usize,
    /// Minimum inlier-to-match ratio required to accept an alignment (default `0.15`).
    pub min_inlier_ratio: f64,
    /// Deterministic PRNG seed for RANSAC sampling (default [`DEFAULT_SEED`]).
    pub seed: u64,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            max_keypoints: 1200,
            pyramid_levels: 4,
            scale_factor: 0.78,
            max_working_dimension: Some(1280),
            fast_threshold: 20,
            grid_cols: 8,
            grid_rows: 8,
            lowe_ratio: 0.78,
            max_hamming_distance: 64,
            ransac_iterations: 2000,
            ransac_confidence: 0.995,
            reprojection_threshold_px: 3.0,
            min_inliers: 12,
            min_inlier_ratio: 0.15,
            seed: DEFAULT_SEED,
        }
    }
}

impl AlignConfig {
    /// Validates every parameter in this configuration before running alignment.
    ///
    /// # Errors
    ///
    /// Returns [`MatchError::InvalidConfig`] if any threshold, count, or ratio is out of bounds.
    pub fn validate(&self) -> Result<(), MatchError> {
        if self.max_keypoints < 16 {
            return Err(MatchError::InvalidConfig("max_keypoints must be >= 16"));
        }
        if self.pyramid_levels == 0 || self.pyramid_levels > 6 {
            return Err(MatchError::InvalidConfig("pyramid_levels must be in 1..=6"));
        }
        if !self.scale_factor.is_finite() || self.scale_factor <= 0.4 || self.scale_factor >= 0.95 {
            return Err(MatchError::InvalidConfig(
                "scale_factor must be strictly inside (0.4, 0.95)",
            ));
        }
        if let Some(dim) = self.max_working_dimension
            && dim < 64
        {
            return Err(MatchError::InvalidConfig(
                "max_working_dimension must be >= 64 when set",
            ));
        }
        if self.grid_cols == 0
            || self.grid_rows == 0
            || self.grid_cols > MAX_GRID_DIMENSION
            || self.grid_rows > MAX_GRID_DIMENSION
            || self.grid_cols.checked_mul(self.grid_rows).is_none()
        {
            return Err(MatchError::InvalidConfig(
                "grid_cols and grid_rows must each be in 1..=64",
            ));
        }
        if !self.lowe_ratio.is_finite() || self.lowe_ratio <= 0.0 || self.lowe_ratio > 1.0 {
            return Err(MatchError::InvalidConfig(
                "lowe_ratio must be in (0.0, 1.0]",
            ));
        }
        if self.max_hamming_distance == 0 || self.max_hamming_distance > 256 {
            return Err(MatchError::InvalidConfig(
                "max_hamming_distance must be in 1..=256",
            ));
        }
        if self.ransac_iterations == 0 {
            return Err(MatchError::InvalidConfig("ransac_iterations must be >= 1"));
        }
        if !self.ransac_confidence.is_finite()
            || self.ransac_confidence <= 0.0
            || self.ransac_confidence >= 1.0
        {
            return Err(MatchError::InvalidConfig(
                "ransac_confidence must be strictly inside (0.0, 1.0)",
            ));
        }
        if !self.reprojection_threshold_px.is_finite() || self.reprojection_threshold_px <= 0.0 {
            return Err(MatchError::InvalidConfig(
                "reprojection_threshold_px must be > 0.0",
            ));
        }
        if self.min_inliers < 4 {
            return Err(MatchError::InvalidConfig("min_inliers must be >= 4"));
        }
        if !self.min_inlier_ratio.is_finite()
            || self.min_inlier_ratio < 0.0
            || self.min_inlier_ratio > 1.0
        {
            return Err(MatchError::InvalidConfig(
                "min_inlier_ratio must be in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Detected multi-scale image keypoint in full-resolution pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoint {
    /// Horizontal coordinate in full-resolution pixels.
    pub x: f64,
    /// Vertical coordinate in full-resolution pixels.
    pub y: f64,
    /// Scale of the pyramid level where this corner was detected (`level_dim / orig_dim`).
    pub scale: f64,
    /// Intensity-centroid orientation angle in radians.
    pub angle: f64,
    /// Harris corner response score.
    pub response: f64,
    /// Zero-based pyramid level index.
    pub octave: usize,
}

/// 256-bit rotated rBRIEF binary descriptor packed into four 64-bit words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Descriptor {
    /// Four 64-bit little-endian bit words (`256` binary intensity comparisons).
    pub words: [u64; 4],
}

impl Descriptor {
    /// Computes the exact Hamming distance (`0..=256`) between two descriptors using `count_ones`.
    #[inline]
    #[must_use]
    pub const fn hamming_distance(&self, other: &Self) -> u32 {
        (self.words[0] ^ other.words[0]).count_ones()
            + (self.words[1] ^ other.words[1]).count_ones()
            + (self.words[2] ^ other.words[2]).count_ones()
            + (self.words[3] ^ other.words[3]).count_ones()
    }
}

/// Matched pair of query and reference keypoint indices with their Hamming distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureMatch {
    /// Index into the query keypoint/descriptor slice.
    pub query_index: usize,
    /// Index into the reference keypoint/descriptor slice.
    pub reference_index: usize,
    /// Hamming distance in `0..=256`.
    pub distance: u32,
}

/// Row-major `3x3` projective homography matrix mapping query coordinates `(x_q, y_q)`
/// to reference coordinates `(x_r, y_r)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Homography {
    m: [f64; 9],
}

impl Homography {
    /// Returns the `3x3` identity homography.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Creates a homography from a row-major 9-element array.
    #[must_use]
    pub const fn from_array(m: [f64; 9]) -> Self {
        Self { m }
    }

    /// Creates a homography from a `3x3` row-major matrix.
    #[must_use]
    pub const fn from_matrix(mat: [[f64; 3]; 3]) -> Self {
        Self {
            m: [
                mat[0][0], mat[0][1], mat[0][2], mat[1][0], mat[1][1], mat[1][2], mat[2][0],
                mat[2][1], mat[2][2],
            ],
        }
    }

    /// Returns the row-major 9-element array representation.
    #[must_use]
    pub const fn as_array(&self) -> [f64; 9] {
        self.m
    }

    /// Returns the `3x3` row-major matrix representation.
    #[must_use]
    pub const fn as_matrix(&self) -> [[f64; 3]; 3] {
        [
            [self.m[0], self.m[1], self.m[2]],
            [self.m[3], self.m[4], self.m[5]],
            [self.m[6], self.m[7], self.m[8]],
        ]
    }

    /// Returns the maximum absolute entry and unit-max-abs normalized matrix entries, or `None`
    /// if any entry is non-finite or the matrix is identically zero.
    #[inline]
    pub(crate) fn normalized_entries(&self) -> Option<(f64, [f64; 9])> {
        let mut scale = 0.0f64;
        for &v in &self.m {
            if !v.is_finite() {
                return None;
            }
            scale = scale.max(v.abs());
        }
        if scale == 0.0 {
            return None;
        }
        let n = [
            self.m[0] / scale,
            self.m[1] / scale,
            self.m[2] / scale,
            self.m[3] / scale,
            self.m[4] / scale,
            self.m[5] / scale,
            self.m[6] / scale,
            self.m[7] / scale,
            self.m[8] / scale,
        ];
        Some((scale, n))
    }

    /// Projects a 2D point `(x, y)` through this homography, returning `None` if the
    /// matrix is zero/non-finite or the projective denominator vanishes relative to the
    /// normalized matrix scale.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let (_, n) = self.normalized_entries()?;
        let w = n[6] * x + n[7] * y + n[8];
        let w_scale = (n[6].abs() * x.abs() + n[7].abs() * y.abs() + n[8].abs()).max(1e-15);
        if !w.is_finite() || w.abs() < 1e-12 * w_scale {
            return None;
        }
        let u = (n[0] * x + n[1] * y + n[2]) / w;
        let v = (n[3] * x + n[4] * y + n[5]) / w;
        (u.is_finite() && v.is_finite()).then_some((u, v))
    }

    /// Computes the matrix determinant.
    #[must_use]
    pub fn determinant(&self) -> f64 {
        let m = &self.m;
        m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    }

    /// Computes a scale-invariant projective inverse, returning `None` if the matrix is
    /// zero, non-finite, or singular.
    ///
    /// Singularity is tested after normalizing by the maximum absolute entry so `k * H`
    /// behaves identically to `H` for any finite nonzero scalar `k`. When `1 / k` stays
    /// finite in `f64`, the returned matrix is also the exact algebraic inverse `H^-1`;
    /// at extreme subnormal scales it returns the unit-normalized projective inverse.
    #[must_use]
    pub fn inverse(&self) -> Option<Self> {
        let (scale, n) = self.normalized_entries()?;
        let det_n = n[0] * (n[4] * n[8] - n[5] * n[7]) - n[1] * (n[3] * n[8] - n[5] * n[6])
            + n[2] * (n[3] * n[7] - n[4] * n[6]);
        if !det_n.is_finite() || det_n.abs() < 1e-15 {
            return None;
        }
        let inv_det = 1.0 / det_n;
        let inv_n = [
            (n[4] * n[8] - n[5] * n[7]) * inv_det,
            (n[2] * n[7] - n[1] * n[8]) * inv_det,
            (n[1] * n[5] - n[2] * n[4]) * inv_det,
            (n[5] * n[6] - n[3] * n[8]) * inv_det,
            (n[0] * n[8] - n[2] * n[6]) * inv_det,
            (n[2] * n[3] - n[0] * n[5]) * inv_det,
            (n[3] * n[7] - n[4] * n[6]) * inv_det,
            (n[1] * n[6] - n[0] * n[7]) * inv_det,
            (n[0] * n[4] - n[1] * n[3]) * inv_det,
        ];
        if !inv_n.iter().all(|v| v.is_finite()) {
            return None;
        }
        let exact = [
            inv_n[0] / scale,
            inv_n[1] / scale,
            inv_n[2] / scale,
            inv_n[3] / scale,
            inv_n[4] / scale,
            inv_n[5] / scale,
            inv_n[6] / scale,
            inv_n[7] / scale,
            inv_n[8] / scale,
        ];
        if exact.iter().all(|v| v.is_finite()) {
            Some(Self { m: exact })
        } else {
            Some(Self { m: inv_n })
        }
    }

    /// Matrix multiplication `self * rhs` (applying `rhs` first, then `self`).
    #[must_use]
    pub fn compose(&self, rhs: &Self) -> Self {
        let a = &self.m;
        let b = &rhs.m;
        let mut out = [0.0f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                out[r * 3 + c] =
                    a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
            }
        }
        Self { m: out }
    }
}

/// Estimated homography and inlier diagnostics without warping pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentEstimate {
    /// Verified `3x3` homography mapping query coordinates onto reference coordinates.
    pub homography: Homography,
    /// Number of geometrically verified inlier correspondences.
    pub inliers: usize,
    /// Total mutual Lowe-filtered correspondences evaluated by RANSAC.
    pub total_matches: usize,
    /// Mean forward reprojection error over verified inliers in reference pixels.
    pub mean_reprojection_error_px: f64,
}

/// Complete geometric alignment output including diagnostics and the warped image buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentResult {
    /// Verified `3x3` homography mapping query coordinates onto reference coordinates.
    pub homography: Homography,
    /// Number of geometrically verified inlier correspondences.
    pub inliers: usize,
    /// Total mutual Lowe-filtered correspondences evaluated by RANSAC.
    pub total_matches: usize,
    /// Mean forward reprojection error over verified inliers in reference pixels.
    pub mean_reprojection_error_px: f64,
    /// Output aligned image width (equals reference width).
    pub width: u32,
    /// Output aligned image height (equals reference height).
    pub height: u32,
    /// Channel count of `aligned` (`1` for Gray8, `3` for Rgb8, `4` for Rgba8).
    pub channels: u8,
    /// Packed aligned image buffer mapped onto the reference `(width, height)` canvas.
    pub aligned: Vec<u8>,
}

/// Detects multi-scale grid-bucketed keypoints and 256-bit rBRIEF descriptors on an 8-bit
/// packed grayscale image.
///
/// # Errors
///
/// Returns [`MatchError::InvalidConfig`], [`MatchError::InvalidDimensions`], or
/// [`MatchError::BufferLengthMismatch`].
pub fn detect_and_describe_gray8(
    gray: &[u8],
    width: u32,
    height: u32,
    config: &AlignConfig,
) -> Result<(Vec<Keypoint>, Vec<Descriptor>), MatchError> {
    config.validate()?;
    let _ = warp::validate_packed_buffer(gray, width, height, 1)?;
    Ok(features::extract_features_gray8(
        gray, width, height, config,
    ))
}

/// Matches query and reference binary descriptors using Hamming distance, spatially-aware
/// Lowe's ratio test, and mutual nearest-neighbor consistency.
///
/// # Errors
///
/// Returns [`MatchError::InvalidConfig`] if keypoint and descriptor slice lengths differ,
/// `lowe_ratio` is outside `(0.0, 1.0]`, or `max_hamming_distance` is outside `1..=256`.
pub fn match_descriptors(
    query_keypoints: &[Keypoint],
    query_descriptors: &[Descriptor],
    reference_keypoints: &[Keypoint],
    reference_descriptors: &[Descriptor],
    lowe_ratio: f64,
    max_hamming_distance: u32,
) -> Result<Vec<FeatureMatch>, MatchError> {
    if query_keypoints.len() != query_descriptors.len() {
        return Err(MatchError::InvalidConfig(
            "query_keypoints and query_descriptors must have equal length",
        ));
    }
    if reference_keypoints.len() != reference_descriptors.len() {
        return Err(MatchError::InvalidConfig(
            "reference_keypoints and reference_descriptors must have equal length",
        ));
    }
    if !lowe_ratio.is_finite() || lowe_ratio <= 0.0 || lowe_ratio > 1.0 {
        return Err(MatchError::InvalidConfig(
            "lowe_ratio must be in (0.0, 1.0]",
        ));
    }
    if max_hamming_distance == 0 || max_hamming_distance > 256 {
        return Err(MatchError::InvalidConfig(
            "max_hamming_distance must be in 1..=256",
        ));
    }
    Ok(matching::match_binary_descriptors(
        query_keypoints,
        query_descriptors,
        reference_keypoints,
        reference_descriptors,
        lowe_ratio,
        max_hamming_distance,
    ))
}

/// Estimates a verified query-to-reference homography from two packed 8-bit grayscale images
/// without performing the final pixel warp.
///
/// # Errors
///
/// Returns [`MatchError`] if configuration or buffers are invalid, or
/// [`MatchError::InsufficientInliers`] if the images cannot be geometrically aligned.
pub fn estimate_alignment_gray8(
    reference: &[u8],
    ref_w: u32,
    ref_h: u32,
    query: &[u8],
    query_w: u32,
    query_h: u32,
    config: &AlignConfig,
) -> Result<AlignmentEstimate, MatchError> {
    config.validate()?;
    let _ = warp::validate_packed_buffer(reference, ref_w, ref_h, 1)?;
    let _ = warp::validate_packed_buffer(query, query_w, query_h, 1)?;

    let (ref_kps, ref_descs) = features::extract_features_gray8(reference, ref_w, ref_h, config);
    if ref_kps.len() < config.min_inliers {
        return Err(MatchError::InsufficientInliers {
            found: 0,
            required: config.min_inliers,
        });
    }

    let (query_kps, query_descs) =
        features::extract_features_gray8(query, query_w, query_h, config);
    if query_kps.len() < config.min_inliers {
        return Err(MatchError::InsufficientInliers {
            found: 0,
            required: config.min_inliers,
        });
    }

    let matches = matching::match_binary_descriptors(
        &query_kps,
        &query_descs,
        &ref_kps,
        &ref_descs,
        config.lowe_ratio,
        config.max_hamming_distance,
    );

    homography::estimate_homography_from_matches(
        &query_kps,
        &ref_kps,
        &matches,
        homography::FrameSizes {
            query_w,
            query_h,
            ref_w,
            ref_h,
        },
        config,
    )
}

/// Estimates the query-to-reference homography and warps a packed 8-bit grayscale query image
/// onto the reference `(ref_w, ref_h)` canvas.
///
/// # Errors
///
/// Returns [`MatchError`] on invalid inputs or failed geometric verification.
#[allow(clippy::too_many_arguments)]
pub fn align_gray8(
    reference: &[u8],
    ref_w: u32,
    ref_h: u32,
    query: &[u8],
    query_w: u32,
    query_h: u32,
    fill: u8,
    config: &AlignConfig,
) -> Result<AlignmentResult, MatchError> {
    let est = estimate_alignment_gray8(reference, ref_w, ref_h, query, query_w, query_h, config)?;
    let aligned =
        warp_perspective_gray8(query, query_w, query_h, ref_w, ref_h, &est.homography, fill)?;
    Ok(AlignmentResult {
        homography: est.homography,
        inliers: est.inliers,
        total_matches: est.total_matches,
        mean_reprojection_error_px: est.mean_reprojection_error_px,
        width: ref_w,
        height: ref_h,
        channels: 1,
        aligned,
    })
}

/// Estimates the query-to-reference homography from Rec.709 grayscale planes and warps a packed
/// 8-bit RGB query image onto the reference `(ref_w, ref_h)` canvas.
///
/// # Errors
///
/// Returns [`MatchError`] on invalid inputs or failed geometric verification.
#[allow(clippy::too_many_arguments)]
pub fn align_rgb8(
    reference: &[u8],
    ref_w: u32,
    ref_h: u32,
    query: &[u8],
    query_w: u32,
    query_h: u32,
    fill: [u8; 3],
    config: &AlignConfig,
) -> Result<AlignmentResult, MatchError> {
    config.validate()?;
    let _ = warp::validate_packed_buffer(reference, ref_w, ref_h, 3)?;
    let _ = warp::validate_packed_buffer(query, query_w, query_h, 3)?;

    let ref_gray = rgb8_to_gray8(reference, ref_w, ref_h);
    let query_gray = rgb8_to_gray8(query, query_w, query_h);
    let est = estimate_alignment_gray8(
        &ref_gray,
        ref_w,
        ref_h,
        &query_gray,
        query_w,
        query_h,
        config,
    )?;
    let aligned =
        warp_perspective_rgb8(query, query_w, query_h, ref_w, ref_h, &est.homography, fill)?;
    Ok(AlignmentResult {
        homography: est.homography,
        inliers: est.inliers,
        total_matches: est.total_matches,
        mean_reprojection_error_px: est.mean_reprojection_error_px,
        width: ref_w,
        height: ref_h,
        channels: 3,
        aligned,
    })
}

/// Estimates the query-to-reference homography from Rec.709 grayscale planes and warps a packed
/// 8-bit RGBA query image onto the reference `(ref_w, ref_h)` canvas.
///
/// # Errors
///
/// Returns [`MatchError`] on invalid inputs or failed geometric verification.
#[allow(clippy::too_many_arguments)]
pub fn align_rgba8(
    reference: &[u8],
    ref_w: u32,
    ref_h: u32,
    query: &[u8],
    query_w: u32,
    query_h: u32,
    fill: [u8; 4],
    config: &AlignConfig,
) -> Result<AlignmentResult, MatchError> {
    config.validate()?;
    let _ = warp::validate_packed_buffer(reference, ref_w, ref_h, 4)?;
    let _ = warp::validate_packed_buffer(query, query_w, query_h, 4)?;

    let ref_gray = rgba8_to_gray8(reference, ref_w, ref_h);
    let query_gray = rgba8_to_gray8(query, query_w, query_h);
    let est = estimate_alignment_gray8(
        &ref_gray,
        ref_w,
        ref_h,
        &query_gray,
        query_w,
        query_h,
        config,
    )?;
    let aligned =
        warp_perspective_rgba8(query, query_w, query_h, ref_w, ref_h, &est.homography, fill)?;
    Ok(AlignmentResult {
        homography: est.homography,
        inliers: est.inliers,
        total_matches: est.total_matches,
        mean_reprojection_error_px: est.mean_reprojection_error_px,
        width: ref_w,
        height: ref_h,
        channels: 4,
        aligned,
    })
}

/// Computes a 4-point DLT homography directly from four query-to-reference point pairs.
///
/// Returns `None` if the points are collinear or degenerate.
#[must_use]
pub fn solve_homography_4point(
    query_points: &[(f64, f64); 4],
    reference_points: &[(f64, f64); 4],
) -> Option<Homography> {
    homography::dlt_4point(query_points, reference_points)
}
