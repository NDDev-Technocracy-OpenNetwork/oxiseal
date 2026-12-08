//! Grid-bucketed FAST + Harris keypoint detection and orientation-normalized 256-bit rBRIEF descriptors.

use image::GrayImage;
use imageproc::corners::corners_fast9;

use crate::pyramid::{PyramidLevel, build_pyramid};
use crate::{AlignConfig, Descriptor, Keypoint, MAX_GRID_DIMENSION};

/// Minimum distance in pixels from level edges so orientation (radius 15) and rotated rBRIEF
/// (radius <= 17 + bilinear neighborhood) always stay strictly inside bounds.
const PATCH_MARGIN: u32 = 19;
/// Radius of the circular patch used for intensity-centroid orientation estimation.
const ORIENTATION_RADIUS: i32 = 15;
/// Harris corner response sensitivity parameter (`det(M) - k * trace(M)^2`).
const HARRIS_K: f64 = 0.04;

/// Deterministic 256-pair rotated-BRIEF sampling pattern generated at compile time.
const RBRIEF_PATTERN: [(i8, i8, i8, i8); 256] = generate_rbrief_pattern();

const fn splitmix64_step(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Samples a discrete zero-mean bell-shaped offset in `[-12, 12]` (`sigma = 4.0`).
const fn sample_offset(state: &mut u64) -> i8 {
    let r = splitmix64_step(state);
    let a = ((r & 0xffff) % 7) as i8 - 3;
    let b = (((r >> 16) & 0xffff) % 7) as i8 - 3;
    let c = (((r >> 32) & 0xffff) % 7) as i8 - 3;
    let d = (((r >> 48) & 0xffff) % 7) as i8 - 3;
    a + b + c + d
}

const fn generate_rbrief_pattern() -> [(i8, i8, i8, i8); 256] {
    let mut pattern = [(0i8, 0i8, 0i8, 0i8); 256];
    let mut state = 0x5242_5249_4546_3235u64; // "RBRIEF25"
    let mut count = 0usize;

    while count < 256 {
        let x1 = sample_offset(&mut state);
        let y1 = sample_offset(&mut state);
        let x2 = sample_offset(&mut state);
        let y2 = sample_offset(&mut state);

        let dx = (x1 as i32) - (x2 as i32);
        let dy = (y1 as i32) - (y2 as i32);
        if dx * dx + dy * dy < 9 {
            continue;
        }

        let mut duplicate = false;
        let mut i = 0usize;
        while i < count {
            let (px1, py1, px2, py2) = pattern[i];
            if (px1 == x1 && py1 == y1 && px2 == x2 && py2 == y2)
                || (px1 == x2 && py1 == y2 && px2 == x1 && py2 == y1)
            {
                duplicate = true;
                break;
            }
            i += 1;
        }
        if duplicate {
            continue;
        }

        pattern[count] = (x1, y1, x2, y2);
        count += 1;
    }

    pattern
}

/// Detects multi-scale grid-bucketed keypoints and extracts 256-bit rBRIEF descriptors
/// from a packed 8-bit grayscale buffer.
pub(crate) fn extract_features_gray8(
    gray: &[u8],
    width: u32,
    height: u32,
    config: &AlignConfig,
) -> (Vec<Keypoint>, Vec<Descriptor>) {
    let pyramid = build_pyramid(
        gray,
        width,
        height,
        config.pyramid_levels,
        config.scale_factor,
        config.max_working_dimension,
    );
    if pyramid.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let budgets = allocate_level_budgets(&pyramid, config.max_keypoints);
    let mut keypoints = Vec::with_capacity(config.max_keypoints);
    let mut descriptors = Vec::with_capacity(config.max_keypoints);

    for (level, &budget) in pyramid.iter().zip(&budgets) {
        if budget == 0 {
            continue;
        }
        extract_level_features(level, budget, config, &mut keypoints, &mut descriptors);
    }

    (keypoints, descriptors)
}

fn allocate_level_budgets(pyramid: &[PyramidLevel], max_keypoints: usize) -> Vec<usize> {
    if pyramid.is_empty() || max_keypoints == 0 {
        return vec![0; pyramid.len()];
    }
    let weights: Vec<f64> = pyramid
        .iter()
        .map(|lvl| lvl.scale_x * lvl.scale_y)
        .collect();
    let total_weight: f64 = weights.iter().sum();
    if total_weight <= 0.0 {
        return vec![0; pyramid.len()];
    }

    let mut budgets = Vec::with_capacity(pyramid.len());
    let mut assigned = 0usize;
    for (idx, &w) in weights.iter().enumerate() {
        let share = if idx + 1 == pyramid.len() {
            max_keypoints.saturating_sub(assigned)
        } else {
            ((max_keypoints as f64) * (w / total_weight)).round() as usize
        };
        let clamped = share.min(max_keypoints.saturating_sub(assigned));
        budgets.push(clamped);
        assigned += clamped;
    }
    budgets
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    x: u32,
    y: u32,
    harris: f64,
    fast_score: u16,
}

fn extract_level_features(
    level: &PyramidLevel,
    budget: usize,
    config: &AlignConfig,
    out_keypoints: &mut Vec<Keypoint>,
    out_descriptors: &mut Vec<Descriptor>,
) {
    let w = level.raw.width();
    let h = level.raw.height();
    if w <= 2 * PATCH_MARGIN + 2 || h <= 2 * PATCH_MARGIN + 2 {
        return;
    }

    // Adaptive FAST threshold fallback for low-contrast captures.
    let mut fast_corners = corners_fast9(&level.raw, config.fast_threshold);
    if fast_corners.len() < budget * 2 && config.fast_threshold > 10 {
        fast_corners = corners_fast9(&level.raw, (config.fast_threshold / 2).max(8));
    }
    if fast_corners.len() < budget && config.fast_threshold > 6 {
        fast_corners = corners_fast9(&level.raw, 6);
    }
    if fast_corners.is_empty() {
        return;
    }

    // 3x3 non-maximum suppression over FAST scores inside the valid patch interior.
    let wu = w as usize;
    let hu = h as usize;
    let mut score_map = vec![0u16; wu * hu];
    let mut interior = Vec::with_capacity(fast_corners.len());
    let max_x = w - PATCH_MARGIN;
    let max_y = h - PATCH_MARGIN;

    for c in fast_corners {
        if c.x >= PATCH_MARGIN && c.x < max_x && c.y >= PATCH_MARGIN && c.y < max_y {
            let s = (c.score.round().clamp(1.0, f32::from(u16::MAX))) as u16;
            let idx = (c.y as usize) * wu + (c.x as usize);
            score_map[idx] = s;
            interior.push((c.x, c.y, s));
        }
    }
    if interior.is_empty() {
        return;
    }

    let raw_bytes = level.raw.as_raw();
    let mut positive_candidates = Vec::with_capacity(interior.len() / 2 + 1);
    let mut fallback_candidates = Vec::new();

    for &(x, y, s) in &interior {
        let xu = x as usize;
        let yu = y as usize;
        let center_idx = yu * wu + xu;
        if !is_local_maximum_3x3(&score_map, wu, xu, yu, s, center_idx) {
            continue;
        }
        let harris = harris_response(raw_bytes, wu, xu, yu);
        let cand = Candidate {
            x,
            y,
            harris,
            fast_score: s,
        };
        if harris > 0.0 {
            positive_candidates.push(cand);
        } else {
            fallback_candidates.push(cand);
        }
    }

    let candidates = if positive_candidates.len() >= budget / 2 || fallback_candidates.is_empty() {
        positive_candidates
    } else {
        positive_candidates.extend(fallback_candidates);
        positive_candidates
    };
    if candidates.is_empty() {
        return;
    }

    // Spatial grid bucketing with round-robin selection across active cells so corners
    // spread evenly across text columns even when margins are blank.
    let grid_cols = config.grid_cols.clamp(1, MAX_GRID_DIMENSION);
    let grid_rows = config.grid_rows.clamp(1, MAX_GRID_DIMENSION);
    let cell_count = grid_cols.saturating_mul(grid_rows).max(1);
    let mut cells: Vec<Vec<Candidate>> = vec![Vec::new(); cell_count];

    for cand in candidates {
        let gx = ((u64::from(cand.x) * (grid_cols as u64)) / u64::from(w))
            .min((grid_cols - 1) as u64) as usize;
        let gy = ((u64::from(cand.y) * (grid_rows as u64)) / u64::from(h))
            .min((grid_rows - 1) as u64) as usize;
        cells[gy * grid_cols + gx].push(cand);
    }

    for cell in &mut cells {
        cell.sort_by(|a, b| {
            b.harris
                .total_cmp(&a.harris)
                .then_with(|| b.fast_score.cmp(&a.fast_score))
                .then_with(|| a.y.cmp(&b.y))
                .then_with(|| a.x.cmp(&b.x))
        });
    }

    let mut selected = Vec::with_capacity(budget.min(interior.len()));
    let mut cursors = vec![0usize; cell_count];
    while selected.len() < budget {
        let mut progressed = false;
        for (cell_idx, cell) in cells.iter().enumerate() {
            let cur = cursors[cell_idx];
            if cur < cell.len() {
                selected.push(cell[cur]);
                cursors[cell_idx] = cur + 1;
                progressed = true;
                if selected.len() >= budget {
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
    }

    let blurred_bytes = level.blurred.as_raw();
    let inv_scale_x = 1.0 / level.scale_x;
    let inv_scale_y = 1.0 / level.scale_y;
    let avg_scale = 0.5 * (level.scale_x + level.scale_y);

    for cand in selected {
        let (rx, ry) = refine_subpixel_harris(raw_bytes, wu, cand.x as usize, cand.y as usize);
        let angle = intensity_centroid_angle(blurred_bytes, wu, cand.x as usize, cand.y as usize);
        let desc = compute_rbrief_descriptor(&level.blurred, rx, ry, angle);

        // Map pixel-center coordinates back to original full-resolution space.
        let orig_x = (rx + 0.5) * inv_scale_x - 0.5;
        let orig_y = (ry + 0.5) * inv_scale_y - 0.5;

        out_keypoints.push(Keypoint {
            x: orig_x,
            y: orig_y,
            scale: avg_scale,
            angle,
            response: cand.harris,
            octave: level.octave,
        });
        out_descriptors.push(desc);
    }
}

#[inline]
fn is_local_maximum_3x3(
    score_map: &[u16],
    width: usize,
    x: usize,
    y: usize,
    score: u16,
    center_idx: usize,
) -> bool {
    for dy in [-1isize, 0, 1] {
        let row = ((y as isize + dy) as usize) * width;
        for dx in [-1isize, 0, 1] {
            if dx == 0 && dy == 0 {
                continue;
            }
            let idx = row + (x as isize + dx) as usize;
            let ns = score_map[idx];
            if ns > score || (ns == score && idx < center_idx) {
                return false;
            }
        }
    }
    true
}

/// Computes Harris corner response `det(M) - k * trace(M)^2` over a 5x5 gradient window.
#[inline]
fn harris_response(raw: &[u8], width: usize, cx: usize, cy: usize) -> f64 {
    let mut ixx = 0.0f64;
    let mut iyy = 0.0f64;
    let mut ixy = 0.0f64;

    for dy in -2isize..=2 {
        let y = (cy as isize + dy) as usize;
        let row_prev = (y - 1) * width;
        let row_curr = y * width;
        let row_next = (y + 1) * width;

        for dx in -2isize..=2 {
            let x = (cx as isize + dx) as usize;
            let gx = -f64::from(raw[row_prev + x - 1]) + f64::from(raw[row_prev + x + 1])
                - 2.0 * f64::from(raw[row_curr + x - 1])
                + 2.0 * f64::from(raw[row_curr + x + 1])
                - f64::from(raw[row_next + x - 1])
                + f64::from(raw[row_next + x + 1]);
            let gy = -f64::from(raw[row_prev + x - 1])
                - 2.0 * f64::from(raw[row_prev + x])
                - f64::from(raw[row_prev + x + 1])
                + f64::from(raw[row_next + x - 1])
                + 2.0 * f64::from(raw[row_next + x])
                + f64::from(raw[row_next + x + 1]);

            ixx += gx * gx;
            iyy += gy * gy;
            ixy += gx * gy;
        }
    }

    let det = ixx * iyy - ixy * ixy;
    let trace = ixx + iyy;
    det - HARRIS_K * trace * trace
}

/// Refines a corner location within `[-0.5, 0.5]` pixels via separable 1D parabolic
/// interpolation of the Harris response around `(cx, cy)`.
#[inline]
fn refine_subpixel_harris(raw: &[u8], width: usize, cx: usize, cy: usize) -> (f64, f64) {
    let c = harris_response(raw, width, cx, cy);
    let l = harris_response(raw, width, cx - 1, cy);
    let r = harris_response(raw, width, cx + 1, cy);
    let u = harris_response(raw, width, cx, cy - 1);
    let d = harris_response(raw, width, cx, cy + 1);

    let denom_x = l - 2.0 * c + r;
    let ox = if denom_x < -1e-6 {
        (0.5 * (l - r) / denom_x).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    let denom_y = u - 2.0 * c + d;
    let oy = if denom_y < -1e-6 {
        (0.5 * (u - d) / denom_y).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    ((cx as f64) + ox, (cy as f64) + oy)
}

/// Computes the intensity-centroid orientation `atan2(m01, m10)` over a circular patch of
/// radius `15`.
#[inline]
fn intensity_centroid_angle(blurred: &[u8], width: usize, cx: usize, cy: usize) -> f64 {
    let mut m10 = 0i64;
    let mut m01 = 0i64;
    let r2 = ORIENTATION_RADIUS * ORIENTATION_RADIUS;

    for dy in -ORIENTATION_RADIUS..=ORIENTATION_RADIUS {
        let row = ((cy as isize + dy as isize) as usize) * width;
        let max_dx2 = r2 - dy * dy;
        for dx in -ORIENTATION_RADIUS..=ORIENTATION_RADIUS {
            if dx * dx <= max_dx2 {
                let intensity = i64::from(blurred[row + (cx as isize + dx as isize) as usize]);
                m10 += i64::from(dx) * intensity;
                m01 += i64::from(dy) * intensity;
            }
        }
    }

    (m01 as f64).atan2(m10 as f64)
}

/// Samples a grayscale image bilinearly at `(x, y)` (caller guarantees bounds).
#[inline]
fn sample_bilinear(raw: &[u8], width: usize, x: f64, y: f64) -> f64 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let fx = x - (x0 as f64);
    let fy = y - (y0 as f64);
    let row0 = y0 * width;
    let row1 = (y0 + 1) * width;

    let v00 = f64::from(raw[row0 + x0]);
    let v10 = f64::from(raw[row0 + x0 + 1]);
    let v01 = f64::from(raw[row1 + x0]);
    let v11 = f64::from(raw[row1 + x0 + 1]);

    (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)
}

/// Computes a 256-bit orientation-normalized rBRIEF descriptor on the Gaussian-blurred plane.
fn compute_rbrief_descriptor(blurred: &GrayImage, cx: f64, cy: f64, angle: f64) -> Descriptor {
    let raw = blurred.as_raw();
    let width = blurred.width() as usize;
    let (sin_a, cos_a) = angle.sin_cos();
    let mut words = [0u64; 4];

    for (bit_idx, &(x1, y1, x2, y2)) in RBRIEF_PATTERN.iter().enumerate() {
        let fx1 = f64::from(x1);
        let fy1 = f64::from(y1);
        let fx2 = f64::from(x2);
        let fy2 = f64::from(y2);

        let px1 = cx + cos_a * fx1 - sin_a * fy1;
        let py1 = cy + sin_a * fx1 + cos_a * fy1;
        let px2 = cx + cos_a * fx2 - sin_a * fy2;
        let py2 = cy + sin_a * fx2 + cos_a * fy2;

        if sample_bilinear(raw, width, px1, py1) < sample_bilinear(raw, width, px2, py2) {
            words[bit_idx / 64] |= 1u64 << (bit_idx % 64);
        }
    }

    Descriptor { words }
}
