//! Multi-scale grayscale Gaussian pyramid construction.

use image::GrayImage;

/// One scale level of a grayscale image pyramid.
#[derive(Debug, Clone)]
pub(crate) struct PyramidLevel {
    /// Unblurred (anti-aliased downsampled) grayscale plane for corner detection.
    pub(crate) raw: GrayImage,
    /// Gaussian-smoothed grayscale plane for noise-resistant orientation and rBRIEF sampling.
    pub(crate) blurred: GrayImage,
    /// Exact horizontal scale factor (`level_width / orig_width`).
    pub(crate) scale_x: f64,
    /// Exact vertical scale factor (`level_height / orig_height`).
    pub(crate) scale_y: f64,
    /// Octave/level index (`0` is the finest working level).
    pub(crate) octave: usize,
}

/// Converts interleaved 8-bit RGB pixels to packed Rec.709 8-bit grayscale.
#[must_use]
pub fn rgb8_to_gray8(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut out = Vec::with_capacity(pixel_count);
    for px in rgb.as_chunks::<3>().0.iter().take(pixel_count) {
        let y = (2126u32 * u32::from(px[0])
            + 7152u32 * u32::from(px[1])
            + 722u32 * u32::from(px[2])
            + 5000)
            / 10_000;
        out.push(y as u8);
    }
    out
}

/// Converts interleaved 8-bit RGBA pixels to packed Rec.709 8-bit grayscale, ignoring alpha.
#[must_use]
pub fn rgba8_to_gray8(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut out = Vec::with_capacity(pixel_count);
    for px in rgba.as_chunks::<4>().0.iter().take(pixel_count) {
        let y = (2126u32 * u32::from(px[0])
            + 7152u32 * u32::from(px[1])
            + 722u32 * u32::from(px[2])
            + 5000)
            / 10_000;
        out.push(y as u8);
    }
    out
}

/// Applies a separable 5-tap binomial Gaussian blur (`[1, 4, 6, 4, 1] / 16`).
pub(crate) fn gaussian_blur_5x5(src: &GrayImage) -> GrayImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let input = src.as_raw();
    let mut horiz = vec![0u16; w * h];

    for y in 0..h {
        let row = &input[y * w..(y + 1) * w];
        let out_row = &mut horiz[y * w..(y + 1) * w];
        let max_x = w.saturating_sub(1);
        for (x, slot) in out_row.iter_mut().enumerate() {
            let xm2 = x.saturating_sub(2);
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(max_x);
            let xp2 = (x + 2).min(max_x);
            *slot = u16::from(row[xm2])
                + 4 * u16::from(row[xm1])
                + 6 * u16::from(row[x])
                + 4 * u16::from(row[xp1])
                + u16::from(row[xp2]);
        }
    }

    let mut out = vec![0u8; w * h];
    let max_y = h.saturating_sub(1);
    for y in 0..h {
        let ym2 = y.saturating_sub(2) * w;
        let ym1 = y.saturating_sub(1) * w;
        let y0 = y * w;
        let yp1 = (y + 1).min(max_y) * w;
        let yp2 = (y + 2).min(max_y) * w;
        let out_row = &mut out[y0..y0 + w];
        for (x, slot) in out_row.iter_mut().enumerate() {
            let sum = u32::from(horiz[ym2 + x])
                + 4 * u32::from(horiz[ym1 + x])
                + 6 * u32::from(horiz[y0 + x])
                + 4 * u32::from(horiz[yp1 + x])
                + u32::from(horiz[yp2 + x]);
            *slot = ((sum + 128) >> 8) as u8;
        }
    }

    GrayImage::from_raw(src.width(), src.height(), out)
        .unwrap_or_else(|| unreachable!("output buffer matches input dimensions"))
}

/// Bilinearly resamples a grayscale image to `(dst_w, dst_h)` using pixel-center alignment.
pub(crate) fn resize_bilinear(src: &GrayImage, dst_w: u32, dst_h: u32) -> GrayImage {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    if sw == dw && sh == dh {
        return src.clone();
    }

    let raw = src.as_raw();
    let mut out = vec![0u8; dw * dh];
    let ratio_x = (sw as f64) / (dw as f64);
    let ratio_y = (sh as f64) / (dh as f64);
    let max_sx = (sw - 1) as f64;
    let max_sy = (sh - 1) as f64;

    for dy in 0..dh {
        let sy = (((dy as f64) + 0.5) * ratio_y - 0.5).clamp(0.0, max_sy);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - (y0 as f64);
        let wy0 = 1.0 - fy;
        let row0 = &raw[y0 * sw..(y0 + 1) * sw];
        let row1 = &raw[y1 * sw..(y1 + 1) * sw];
        let dst_row = &mut out[dy * dw..(dy + 1) * dw];

        for (dx, slot) in dst_row.iter_mut().enumerate() {
            let sx = (((dx as f64) + 0.5) * ratio_x - 0.5).clamp(0.0, max_sx);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - (x0 as f64);
            let wx0 = 1.0 - fx;

            let v00 = f64::from(row0[x0]);
            let v10 = f64::from(row0[x1]);
            let v01 = f64::from(row1[x0]);
            let v11 = f64::from(row1[x1]);

            let val = wy0 * (wx0 * v00 + fx * v10) + fy * (wx0 * v01 + fx * v11);
            *slot = val.round().clamp(0.0, 255.0) as u8;
        }
    }

    GrayImage::from_raw(dst_w, dst_h, out)
        .unwrap_or_else(|| unreachable!("output buffer matches target dimensions"))
}

/// Builds a multi-scale grayscale Gaussian pyramid for keypoint detection and description.
///
/// Minimum usable level dimension is `48` pixels so the radius-19 descriptor patch always fits.
pub(crate) fn build_pyramid(
    gray: &[u8],
    width: u32,
    height: u32,
    levels: usize,
    scale_factor: f64,
    max_working_dimension: Option<u32>,
) -> Vec<PyramidLevel> {
    const MIN_LEVEL_DIM: u32 = 48;

    let base_img = GrayImage::from_raw(width, height, gray.to_vec())
        .unwrap_or_else(|| unreachable!("caller validated gray buffer length"));

    // Optionally downscale very large inputs to keep feature extraction fast and bounded.
    let (mut current_raw, mut current_w, mut current_h) = match max_working_dimension {
        Some(limit) if width.max(height) > limit && limit >= MIN_LEVEL_DIM => {
            let factor = f64::from(limit) / f64::from(width.max(height));
            let nw = ((f64::from(width) * factor).round() as u32).max(MIN_LEVEL_DIM);
            let nh = ((f64::from(height) * factor).round() as u32).max(MIN_LEVEL_DIM);
            let pre = gaussian_blur_5x5(&base_img);
            (resize_bilinear(&pre, nw, nh), nw, nh)
        }
        _ => (base_img, width, height),
    };

    let mut result = Vec::with_capacity(levels);
    for octave in 0..levels {
        if current_w < MIN_LEVEL_DIM || current_h < MIN_LEVEL_DIM {
            break;
        }
        let blur1 = gaussian_blur_5x5(&current_raw);
        let blur2 = gaussian_blur_5x5(&blur1);
        let scale_x = f64::from(current_w) / f64::from(width);
        let scale_y = f64::from(current_h) / f64::from(height);

        result.push(PyramidLevel {
            raw: current_raw,
            blurred: blur2,
            scale_x,
            scale_y,
            octave,
        });

        if octave + 1 < levels {
            let next_w = (f64::from(current_w) * scale_factor).round() as u32;
            let next_h = (f64::from(current_h) * scale_factor).round() as u32;
            if next_w < MIN_LEVEL_DIM
                || next_h < MIN_LEVEL_DIM
                || (next_w == current_w && next_h == current_h)
            {
                break;
            }
            // Resample from the Gaussian-smoothed plane to avoid aliasing on fine text.
            current_raw = resize_bilinear(&blur1, next_w, next_h);
            current_w = next_w;
            current_h = next_h;
        } else {
            break;
        }
    }

    result
}
