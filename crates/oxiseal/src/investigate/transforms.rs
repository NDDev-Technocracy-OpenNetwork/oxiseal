//! Versioned display-transform inverse suite for forensic image normalization.

use std::sync::OnceLock;

use crate::pixel::{ImageView, PixelBuffer, PixelFormat};

/// Display-transform hypothesis applied to a suspect image before geometric alignment
/// and content verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DisplayTransform {
    /// Identity pass-through without color or tonal modification.
    Original,
    /// Hue- and chroma-preserving night-mode lightness inversion in OKLab using
    /// sRGB-encoded luminance (`L_srgb = linear_to_srgb(L^3)`,
    /// `L' = srgb_to_linear(1.0 - L_srgb)^(1/3)`), preserving OKLab `(a, b)` hue and
    /// chroma with constant-hue gamut scaling back into sRGB.
    ///
    /// Inverting in sRGB-encoded luminance keeps the transform involutive across all
    /// `0..=255` levels (avoiding 8-bit highlight collapse for `238..=255`) while also
    /// recovering external raw OKLab `L' = 1.0 - L` dark-mode captures at high NCC.
    HuePreservingNightInverse,
    /// Naive per-channel RGB inversion (`255 - c`), preserving alpha when present.
    RgbInvert,
    /// Warm/sepia paper color-cast removal using 95th-percentile white balancing followed
    /// by luminance contrast normalization.
    SepiaPaperNormalize,
    /// Percentile auto-levels contrast stretch (`2nd..98th` luminance percentile) for dim
    /// or low-contrast captures.
    ContrastStretch,
}

impl DisplayTransform {
    /// Default ordered suite of display-transform hypotheses evaluated by
    /// [`crate::investigate::InvestigationPipeline`].
    #[must_use]
    pub fn default_suite() -> Vec<Self> {
        vec![
            Self::Original,
            Self::HuePreservingNightInverse,
            Self::RgbInvert,
            Self::SepiaPaperNormalize,
            Self::ContrastStretch,
        ]
    }
}

fn srgb_to_linear_lut() -> &'static [f64; 256] {
    static LUT: OnceLock<[f64; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0f64; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let c = (i as f64) / 255.0;
            *slot = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        table
    })
}

fn gray_night_lut() -> &'static [u8; 256] {
    static LUT: OnceLock<[u8; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = (255 - i) as u8;
        }
        table
    })
}

#[inline]
fn srgb_f64_to_linear(c: f64) -> f64 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.04045 {
        clamped / 12.92
    } else {
        ((clamped + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_f64(c: f64) -> f64 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.003_130_8 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn linear_to_srgb_u8(c: f64) -> u8 {
    let clamped = c.clamp(0.0, 1.0);
    let srgb = if clamped <= 0.003_130_8 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn oklab_to_linear_rgb(ok_l: f64, ok_a: f64, ok_b: f64) -> (f64, f64, f64) {
    let l_ = ok_l + 0.396_337_777_4 * ok_a + 0.215_803_757_3 * ok_b;
    let m_ = ok_l - 0.105_561_345_8 * ok_a - 0.063_854_172_8 * ok_b;
    let s_ = ok_l - 0.089_484_177_5 * ok_a - 1.291_485_548_0 * ok_b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s;
    let g = -1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s;
    let b = -0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701_0 * s;
    (r, g, b)
}

#[inline]
fn in_unit_gamut(r: f64, g: f64, b: f64) -> bool {
    (0.0..=1.0).contains(&r) && (0.0..=1.0).contains(&g) && (0.0..=1.0).contains(&b)
}

/// Applies involutive OKLab hue- and chroma-preserving night-mode lightness inversion to a
/// single sRGB pixel.
///
/// Converts sRGB to OKLab `(L, a, b)`, inverts sRGB-encoded achromatic luminance
/// (`L_srgb = linear_to_srgb(L^3)`, `L' = srgb_to_linear(1.0 - L_srgb)^(1/3)`), and converts
/// `(L', a, b)` back to sRGB. Inverting in sRGB-encoded luminance avoids 8-bit highlight crush
/// (`238..=255 -> 0`) so applying the transform twice recovers neutral tones exactly and
/// in-gamut document colors within `<= 2` levels.
///
/// If the inverted lightness pushes a highly saturated chroma outside the sRGB gamut, chroma
/// is scaled along the constant-hue ray `(L', t*a, t*b)` back onto the sRGB boundary without
/// shifting hue.
#[must_use]
pub fn oklab_night_invert_rgb(rgb: [u8; 3]) -> [u8; 3] {
    let lut = srgb_to_linear_lut();
    let r = lut[usize::from(rgb[0])];
    let g = lut[usize::from(rgb[1])];
    let b = lut[usize::from(rgb[2])];

    let l = 0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b;
    let m = 0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b;
    let s = 0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    let ok_l = 0.210_454_255_3 * l_ + 0.793_617_785_0 * m_ - 0.004_072_046_8 * s_;
    let ok_a = 1.977_998_495_1 * l_ - 2.428_592_205_0 * m_ + 0.450_593_709_9 * s_;
    let ok_b = 0.025_904_037_1 * l_ + 0.782_771_766_2 * m_ - 0.808_675_766_0 * s_;

    // Invert perceptual lightness in sRGB-encoded luminance (`L^3 -> sRGB -> 1 - sRGB -> L'`)
    // so 8-bit highlights (`238..=255`) do not collapse to `0` while keeping OKLab `(a, b)`
    // hue and chroma strictly preserved.
    let luma_srgb = linear_to_srgb_f64(ok_l.clamp(0.0, 1.0).powi(3));
    let inv_l = srgb_f64_to_linear(1.0 - luma_srgb).cbrt();
    let (mut lr, mut lg, mut lb) = oklab_to_linear_rgb(inv_l, ok_a, ok_b);

    if !in_unit_gamut(lr, lg, lb) {
        let mut lo = 0.0f64;
        let mut hi = 1.0f64;
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            let (tr, tg, tb) = oklab_to_linear_rgb(inv_l, ok_a * mid, ok_b * mid);
            if in_unit_gamut(tr, tg, tb) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (lr, lg, lb) = oklab_to_linear_rgb(inv_l, ok_a * lo, ok_b * lo);
    }

    [
        linear_to_srgb_u8(lr),
        linear_to_srgb_u8(lg),
        linear_to_srgb_u8(lb),
    ]
}

/// Applies `transform` to `image`, returning a tightly packed owned [`PixelBuffer`] in the
/// same [`PixelFormat`] and `(width, height)` as the input.
#[must_use]
pub fn apply_display_transform(image: &ImageView<'_>, transform: DisplayTransform) -> PixelBuffer {
    match transform {
        DisplayTransform::Original => copy_packed(image),
        DisplayTransform::HuePreservingNightInverse => apply_night_inverse(image),
        DisplayTransform::RgbInvert => apply_rgb_invert(image),
        DisplayTransform::SepiaPaperNormalize => apply_sepia_normalize(image),
        DisplayTransform::ContrastStretch => apply_contrast_stretch(image),
    }
}

fn copy_packed(image: &ImageView<'_>) -> PixelBuffer {
    let mut out = Vec::with_capacity((image.height() as usize) * image.row_bytes());
    for row in image.rows() {
        out.extend_from_slice(row);
    }
    PixelBuffer::new_packed(out, image.width(), image.height(), image.format())
        .unwrap_or_else(|_| unreachable!("output matches validated input ImageView"))
}

fn apply_night_inverse(image: &ImageView<'_>) -> PixelBuffer {
    let mut out = Vec::with_capacity((image.height() as usize) * image.row_bytes());
    match image.format() {
        PixelFormat::Gray8 => {
            let lut = gray_night_lut();
            for row in image.rows() {
                for &v in row {
                    out.push(lut[usize::from(v)]);
                }
            }
        }
        PixelFormat::Rgb8 => {
            for row in image.rows() {
                for px in row.as_chunks::<3>().0 {
                    let inv = oklab_night_invert_rgb([px[0], px[1], px[2]]);
                    out.extend_from_slice(&inv);
                }
            }
        }
        PixelFormat::Rgba8 => {
            for row in image.rows() {
                for px in row.as_chunks::<4>().0 {
                    let inv = oklab_night_invert_rgb([px[0], px[1], px[2]]);
                    out.extend_from_slice(&[inv[0], inv[1], inv[2], px[3]]);
                }
            }
        }
    }
    PixelBuffer::new_packed(out, image.width(), image.height(), image.format())
        .unwrap_or_else(|_| unreachable!("output matches validated input ImageView"))
}

fn apply_rgb_invert(image: &ImageView<'_>) -> PixelBuffer {
    let mut out = Vec::with_capacity((image.height() as usize) * image.row_bytes());
    match image.format() {
        PixelFormat::Gray8 => {
            for row in image.rows() {
                for &v in row {
                    out.push(255u8.wrapping_sub(v));
                }
            }
        }
        PixelFormat::Rgb8 => {
            for row in image.rows() {
                for &v in row {
                    out.push(255u8.wrapping_sub(v));
                }
            }
        }
        PixelFormat::Rgba8 => {
            for row in image.rows() {
                for px in row.as_chunks::<4>().0 {
                    out.extend_from_slice(&[
                        255u8.wrapping_sub(px[0]),
                        255u8.wrapping_sub(px[1]),
                        255u8.wrapping_sub(px[2]),
                        px[3],
                    ]);
                }
            }
        }
    }
    PixelBuffer::new_packed(out, image.width(), image.height(), image.format())
        .unwrap_or_else(|_| unreachable!("output matches validated input ImageView"))
}

fn histogram_percentile(hist: &[u64; 256], total: u64, num: u64, den: u64) -> u8 {
    let target = (total.saturating_mul(num) / den).max(1);
    let mut acc = 0u64;
    for (val, &count) in hist.iter().enumerate() {
        acc += count;
        if acc >= target {
            return val as u8;
        }
    }
    255
}

#[inline]
fn rec709_luma(r: u8, g: u8, b: u8) -> u8 {
    ((2126u32 * u32::from(r) + 7152u32 * u32::from(g) + 722u32 * u32::from(b) + 5000) / 10_000)
        as u8
}

fn apply_sepia_normalize(image: &ImageView<'_>) -> PixelBuffer {
    let total = u64::from(image.width()) * u64::from(image.height());
    match image.format() {
        PixelFormat::Gray8 => {
            let mut hist = [0u64; 256];
            for row in image.rows() {
                for &v in row {
                    hist[usize::from(v)] += 1;
                }
            }
            let p02 = histogram_percentile(&hist, total, 2, 100);
            let p95 = histogram_percentile(&hist, total, 95, 100);
            stretch_uniform(image, p02, p95, 8)
        }
        PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
            let ch = image.format().channels();
            let mut hr = [0u64; 256];
            let mut hg = [0u64; 256];
            let mut hb = [0u64; 256];
            for row in image.rows() {
                for px in row.chunks_exact(ch) {
                    hr[usize::from(px[0])] += 1;
                    hg[usize::from(px[1])] += 1;
                    hb[usize::from(px[2])] += 1;
                }
            }
            let p95_r = f64::from(histogram_percentile(&hr, total, 95, 100).max(1));
            let p95_g = f64::from(histogram_percentile(&hg, total, 95, 100).max(1));
            let p95_b = f64::from(histogram_percentile(&hb, total, 95, 100).max(1));

            let scale_r = 255.0 / p95_r;
            let scale_g = 255.0 / p95_g;
            let scale_b = 255.0 / p95_b;

            let mut wb = Vec::with_capacity((image.height() as usize) * image.row_bytes());
            let mut luma_hist = [0u64; 256];
            for row in image.rows() {
                for px in row.chunks_exact(ch) {
                    let r = (f64::from(px[0]) * scale_r).round().clamp(0.0, 255.0) as u8;
                    let g = (f64::from(px[1]) * scale_g).round().clamp(0.0, 255.0) as u8;
                    let b = (f64::from(px[2]) * scale_b).round().clamp(0.0, 255.0) as u8;
                    luma_hist[usize::from(rec709_luma(r, g, b))] += 1;
                    wb.push(r);
                    wb.push(g);
                    wb.push(b);
                    if ch == 4 {
                        wb.push(px[3]);
                    }
                }
            }

            let wb_buf = PixelBuffer::new_packed(wb, image.width(), image.height(), image.format())
                .unwrap_or_else(|_| unreachable!("white-balanced buffer matches input dimensions"));
            let p02 = histogram_percentile(&luma_hist, total, 2, 100);
            let p98 = histogram_percentile(&luma_hist, total, 98, 100);
            stretch_uniform(&wb_buf.as_view(), p02, p98, 8)
        }
    }
}

fn apply_contrast_stretch(image: &ImageView<'_>) -> PixelBuffer {
    let total = u64::from(image.width()) * u64::from(image.height());
    let mut luma_hist = [0u64; 256];
    match image.format() {
        PixelFormat::Gray8 => {
            for row in image.rows() {
                for &v in row {
                    luma_hist[usize::from(v)] += 1;
                }
            }
        }
        PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
            let ch = image.format().channels();
            for row in image.rows() {
                for px in row.chunks_exact(ch) {
                    luma_hist[usize::from(rec709_luma(px[0], px[1], px[2]))] += 1;
                }
            }
        }
    }

    let p02 = histogram_percentile(&luma_hist, total, 2, 100);
    let p98 = histogram_percentile(&luma_hist, total, 98, 100);
    stretch_uniform(image, p02, p98, 4)
}

fn stretch_uniform(image: &ImageView<'_>, lo: u8, hi: u8, min_span: u8) -> PixelBuffer {
    if hi <= lo.saturating_add(min_span) {
        return copy_packed(image);
    }
    let lo_f = f64::from(lo);
    let inv_span = 255.0 / f64::from(hi - lo);
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let mapped = ((i as f64) - lo_f) * inv_span;
        *slot = mapped.round().clamp(0.0, 255.0) as u8;
    }

    let mut out = Vec::with_capacity((image.height() as usize) * image.row_bytes());
    match image.format() {
        PixelFormat::Gray8 | PixelFormat::Rgb8 => {
            for row in image.rows() {
                for &v in row {
                    out.push(lut[usize::from(v)]);
                }
            }
        }
        PixelFormat::Rgba8 => {
            for row in image.rows() {
                for px in row.as_chunks::<4>().0 {
                    out.push(lut[usize::from(px[0])]);
                    out.push(lut[usize::from(px[1])]);
                    out.push(lut[usize::from(px[2])]);
                    out.push(px[3]);
                }
            }
        }
    }

    PixelBuffer::new_packed(out, image.width(), image.height(), image.format())
        .unwrap_or_else(|_| unreachable!("stretched buffer matches input dimensions"))
}
