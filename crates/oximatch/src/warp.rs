//! Bilinear perspective image warping for 8-bit grayscale, RGB, and RGBA buffers.

use crate::{Homography, MatchError};

/// Validates dimensions and packed buffer length for an interleaved `CHANNELS`-byte image.
pub(crate) fn validate_packed_buffer(
    buf: &[u8],
    width: u32,
    height: u32,
    channels: usize,
) -> Result<usize, MatchError> {
    if width == 0 || height == 0 {
        return Err(MatchError::InvalidDimensions { width, height });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or(MatchError::InvalidDimensions { width, height })?;
    if buf.len() != expected {
        return Err(MatchError::BufferLengthMismatch {
            expected,
            actual: buf.len(),
        });
    }
    Ok(expected)
}

fn warp_perspective_interleaved<const C: usize>(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    homography_query_to_ref: &Homography,
    fill: [u8; C],
) -> Result<Vec<u8>, MatchError> {
    let _ = validate_packed_buffer(src, src_w, src_h, C)?;
    if dst_w == 0 || dst_h == 0 {
        return Err(MatchError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        });
    }
    let dst_len = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|px| px.checked_mul(C))
        .ok_or(MatchError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        })?;

    let inv = homography_query_to_ref
        .inverse()
        .ok_or(MatchError::DegenerateHomography)?;
    let (_, m) = inv
        .normalized_entries()
        .ok_or(MatchError::DegenerateHomography)?;

    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let max_sx = (sw - 1) as f64;
    let max_sy = (sh - 1) as f64;
    let row_stride = sw * C;

    let mut out = vec![0u8; dst_len];

    for dy in 0..dh {
        let dy_f = dy as f64;
        let mut u = m[1] * dy_f + m[2];
        let mut v = m[4] * dy_f + m[5];
        let mut w = m[7] * dy_f + m[8];
        let dst_row = &mut out[dy * dw * C..(dy + 1) * dw * C];

        for dx in 0..dw {
            let dst_px = &mut dst_row[dx * C..(dx + 1) * C];
            if w.abs() > 1e-12 {
                let inv_w = 1.0 / w;
                let sx = u * inv_w;
                let sy = v * inv_w;

                if sx >= 0.0 && sy >= 0.0 && sx <= max_sx && sy <= max_sy {
                    let x0 = sx.floor() as usize;
                    let y0 = sy.floor() as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let y1 = (y0 + 1).min(sh - 1);
                    let fx = sx - (x0 as f64);
                    let fy = sy - (y0 as f64);
                    let wx0 = 1.0 - fx;
                    let wy0 = 1.0 - fy;

                    let w00 = wx0 * wy0;
                    let w10 = fx * wy0;
                    let w01 = wx0 * fy;
                    let w11 = fx * fy;

                    let base00 = y0 * row_stride + x0 * C;
                    let base10 = y0 * row_stride + x1 * C;
                    let base01 = y1 * row_stride + x0 * C;
                    let base11 = y1 * row_stride + x1 * C;

                    for ch in 0..C {
                        let val = w00 * f64::from(src[base00 + ch])
                            + w10 * f64::from(src[base10 + ch])
                            + w01 * f64::from(src[base01 + ch])
                            + w11 * f64::from(src[base11 + ch]);
                        dst_px[ch] = val.round().clamp(0.0, 255.0) as u8;
                    }
                } else {
                    dst_px.copy_from_slice(&fill);
                }
            } else {
                dst_px.copy_from_slice(&fill);
            }

            u += m[0];
            v += m[3];
            w += m[6];
        }
    }

    Ok(out)
}

/// Warps a packed 8-bit grayscale query image onto a `(dst_w, dst_h)` reference canvas using
/// bilinear interpolation and the inverse of `homography_query_to_ref`.
///
/// # Errors
///
/// Returns [`MatchError::InvalidDimensions`], [`MatchError::BufferLengthMismatch`], or
/// [`MatchError::DegenerateHomography`].
pub fn warp_perspective_gray8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    homography_query_to_ref: &Homography,
    fill: u8,
) -> Result<Vec<u8>, MatchError> {
    warp_perspective_interleaved::<1>(
        src,
        src_w,
        src_h,
        dst_w,
        dst_h,
        homography_query_to_ref,
        [fill],
    )
}

/// Warps a packed 8-bit RGB query image onto a `(dst_w, dst_h)` reference canvas using
/// bilinear interpolation and the inverse of `homography_query_to_ref`.
///
/// # Errors
///
/// Returns [`MatchError::InvalidDimensions`], [`MatchError::BufferLengthMismatch`], or
/// [`MatchError::DegenerateHomography`].
pub fn warp_perspective_rgb8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    homography_query_to_ref: &Homography,
    fill: [u8; 3],
) -> Result<Vec<u8>, MatchError> {
    warp_perspective_interleaved::<3>(
        src,
        src_w,
        src_h,
        dst_w,
        dst_h,
        homography_query_to_ref,
        fill,
    )
}

/// Warps a packed 8-bit RGBA query image onto a `(dst_w, dst_h)` reference canvas using
/// bilinear interpolation and the inverse of `homography_query_to_ref`.
///
/// # Errors
///
/// Returns [`MatchError::InvalidDimensions`], [`MatchError::BufferLengthMismatch`], or
/// [`MatchError::DegenerateHomography`].
pub fn warp_perspective_rgba8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    homography_query_to_ref: &Homography,
    fill: [u8; 4],
) -> Result<Vec<u8>, MatchError> {
    warp_perspective_interleaved::<4>(
        src,
        src_w,
        src_h,
        dst_w,
        dst_h,
        homography_query_to_ref,
        fill,
    )
}
