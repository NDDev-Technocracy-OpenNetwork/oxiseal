//! Pure-Rust Hartley-normalized DLT, adaptive MSAC/RANSAC, Jacobi eigensolver, and
//! Levenberg-Marquardt homography refinement.

use std::f64::consts::SQRT_2;

use crate::{AlignConfig, AlignmentEstimate, FeatureMatch, Homography, Keypoint, MatchError};

type Point2 = (f64, f64);
type PointPair = (Point2, Point2);
type NormalizedPoints = (Vec<Point2>, Homography, Homography);

/// Image dimensions for homography sanity and spatial-spread checks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameSizes {
    pub(crate) query_w: u32,
    pub(crate) query_h: u32,
    pub(crate) ref_w: u32,
    pub(crate) ref_h: u32,
}

/// Deterministic SplitMix64 PRNG for reproducible RANSAC sampling.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() as usize) % bound
    }
}

/// Estimates a query-to-reference homography from keypoint matches using adaptive MSAC/RANSAC
/// with degenerate-quad rejection, followed by normalized all-inlier DLT and Levenberg-Marquardt
/// nonlinear refinement.
pub(crate) fn estimate_homography_from_matches(
    query_kps: &[Keypoint],
    ref_kps: &[Keypoint],
    matches: &[FeatureMatch],
    frames: FrameSizes,
    config: &AlignConfig,
) -> Result<AlignmentEstimate, MatchError> {
    let FrameSizes {
        query_w,
        query_h,
        ref_w,
        ref_h,
    } = frames;
    if matches.len() < config.min_inliers {
        return Err(MatchError::InsufficientInliers {
            found: matches.len(),
            required: config.min_inliers,
        });
    }

    let pairs: Vec<PointPair> = matches
        .iter()
        .map(|m| {
            let q = &query_kps[m.query_index];
            let r = &ref_kps[m.reference_index];
            ((q.x, q.y), (r.x, r.y))
        })
        .collect();

    let n = pairs.len();
    let thresh = config.reprojection_threshold_px;
    let thresh_sq = thresh * thresh;
    let mut rng = SplitMix64::new(config.seed);

    let mut best_h: Option<Homography> = None;
    let mut best_inliers = 0usize;
    let mut best_cost = f64::INFINITY;

    let min_iters = 64usize.min(config.ransac_iterations);
    let mut max_iters = config.ransac_iterations;
    let mut iter = 0usize;

    while iter < max_iters {
        iter += 1;

        let idx = sample_four_distinct(&mut rng, n);
        let q4 = [
            pairs[idx[0]].0,
            pairs[idx[1]].0,
            pairs[idx[2]].0,
            pairs[idx[3]].0,
        ];
        let r4 = [
            pairs[idx[0]].1,
            pairs[idx[1]].1,
            pairs[idx[2]].1,
            pairs[idx[3]].1,
        ];

        if !quad_is_nondegenerate_and_consistent(&q4, &r4) {
            continue;
        }

        let Some(candidate) = dlt_4point(&q4, &r4) else {
            continue;
        };
        if !homography_is_sane(&candidate, query_w, query_h, None) {
            continue;
        }
        let Some(inv) = candidate.inverse() else {
            continue;
        };

        let (inlier_count, msac_cost) = evaluate_msac(&candidate, &inv, &pairs, thresh_sq);
        if inlier_count >= 4
            && (msac_cost < best_cost
                || ((msac_cost - best_cost).abs() <= 1e-9 && inlier_count > best_inliers))
        {
            best_cost = msac_cost;
            best_inliers = inlier_count;
            best_h = Some(candidate);

            // Adaptive stopping bound: N = ceil(ln(1 - p) / ln(1 - w^4)).
            let ratio = (best_inliers as f64) / (n as f64);
            let p_all = ratio.powi(4);
            if p_all >= 1.0 - 1e-12 {
                max_iters = min_iters;
            } else if p_all > 1e-9 {
                let needed = ((1.0 - config.ransac_confidence).ln() / (1.0 - p_all).ln()).ceil();
                if needed.is_finite() && needed > 0.0 {
                    max_iters = max_iters.min((needed as usize).max(min_iters));
                }
            }
        }
    }

    let mut current_h = best_h.ok_or(MatchError::InsufficientInliers {
        found: 0,
        required: config.min_inliers,
    })?;

    // Collect inliers from the best RANSAC hypothesis and perform up to two rounds of
    // all-inlier Hartley-normalized DLT refinement.
    for _ in 0..2 {
        let Some(inv) = current_h.inverse() else {
            break;
        };
        let inlier_pairs = collect_inliers(&current_h, &inv, &pairs, thresh_sq);
        if inlier_pairs.len() < 4 {
            break;
        }
        if let Some(refined) = dlt_all_inliers(&inlier_pairs)
            && homography_is_sane(&refined, query_w, query_h, Some(&inlier_pairs))
        {
            current_h = refined;
        }
    }

    // Nonlinear Levenberg-Marquardt refinement minimizing reference-space reprojection error.
    if let Some(inv) = current_h.inverse() {
        let inlier_pairs = collect_inliers(&current_h, &inv, &pairs, thresh_sq);
        if inlier_pairs.len() >= 4
            && let Some(lm_h) =
                refine_levenberg_marquardt(&current_h, &inlier_pairs, query_w, query_h)
        {
            current_h = lm_h;
        }
    }

    let current_inv = current_h.inverse().ok_or(MatchError::InsufficientInliers {
        found: 0,
        required: config.min_inliers,
    })?;
    let final_inliers = collect_inliers(&current_h, &current_inv, &pairs, thresh_sq);
    let inlier_count = final_inliers.len();
    let inlier_ratio = (inlier_count as f64) / (n as f64);

    if inlier_count < config.min_inliers || inlier_ratio < config.min_inlier_ratio {
        return Err(MatchError::InsufficientInliers {
            found: inlier_count,
            required: config.min_inliers,
        });
    }

    if !inliers_have_spatial_spread(&final_inliers, query_w, query_h, ref_w, ref_h)
        || !homography_is_sane(&current_h, query_w, query_h, Some(&final_inliers))
    {
        return Err(MatchError::InsufficientInliers {
            found: 0,
            required: config.min_inliers,
        });
    }

    let mean_reprojection_error_px = mean_forward_error(&current_h, &final_inliers);
    if !mean_reprojection_error_px.is_finite() || mean_reprojection_error_px > thresh {
        return Err(MatchError::InsufficientInliers {
            found: 0,
            required: config.min_inliers,
        });
    }

    Ok(AlignmentEstimate {
        homography: current_h,
        inliers: inlier_count,
        total_matches: n,
        mean_reprojection_error_px,
    })
}

fn sample_four_distinct(rng: &mut SplitMix64, n: usize) -> [usize; 4] {
    let mut out = [0usize; 4];
    let mut count = 0usize;
    while count < 4 {
        let pick = rng.gen_usize(n);
        if !out[..count].contains(&pick) {
            out[count] = pick;
            count += 1;
        }
    }
    out
}

#[inline]
fn signed_triangle_area2(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

/// Rejects collinear triples and orientation-reversing (reflection/twist) quads before DLT.
fn quad_is_nondegenerate_and_consistent(q: &[(f64, f64); 4], r: &[(f64, f64); 4]) -> bool {
    const MIN_AREA2: f64 = 16.0;
    const TRIPLES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];

    for (i, j, k) in TRIPLES {
        let aq = signed_triangle_area2(q[i], q[j], q[k]);
        let ar = signed_triangle_area2(r[i], r[j], r[k]);
        if aq.abs() < MIN_AREA2 || ar.abs() < MIN_AREA2 {
            return false;
        }
        // Reject reflections and twisted self-intersecting quads.
        if (aq > 0.0) != (ar > 0.0) {
            return false;
        }
    }
    true
}

/// Computes Hartley isotropic normalization `(normalized_pts, T, T_inv)` so centroid is `(0, 0)`
/// and mean distance from origin is `sqrt(2)`.
fn hartley_normalize(pts: &[Point2]) -> Option<NormalizedPoints> {
    if pts.is_empty() {
        return None;
    }
    let inv_n = 1.0 / (pts.len() as f64);
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &(x, y) in pts {
        cx += x;
        cy += y;
    }
    cx *= inv_n;
    cy *= inv_n;

    let mut mean_dist = 0.0;
    for &(x, y) in pts {
        mean_dist += (x - cx).hypot(y - cy);
    }
    mean_dist *= inv_n;
    if !mean_dist.is_finite() || mean_dist < 1e-9 {
        return None;
    }

    let s = SQRT_2 / mean_dist;
    let inv_s = mean_dist / SQRT_2;

    let norm: Vec<Point2> = pts
        .iter()
        .map(|&(x, y)| ((x - cx) * s, (y - cy) * s))
        .collect();
    let t = Homography::from_array([s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0]);
    let t_inv = Homography::from_array([inv_s, 0.0, cx, 0.0, inv_s, cy, 0.0, 0.0, 1.0]);
    Some((norm, t, t_inv))
}

/// Normalized 4-point DLT solved via 8x8 Gaussian elimination with partial pivoting.
pub(crate) fn dlt_4point(q: &[(f64, f64); 4], r: &[(f64, f64); 4]) -> Option<Homography> {
    let (qn, tq, _) = hartley_normalize(q)?;
    let (rn, _, tr_inv) = hartley_normalize(r)?;

    let mut a = [[0.0f64; 8]; 8];
    let mut b = [0.0f64; 8];

    for i in 0..4 {
        let (x, y) = qn[i];
        let (u, v) = rn[i];
        let r0 = 2 * i;
        let r1 = r0 + 1;

        a[r0] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y];
        b[r0] = u;

        a[r1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y];
        b[r1] = v;
    }

    let h = solve_8x8(a, b)?;
    let h_norm = Homography::from_array([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0]);
    let unnorm = tr_inv.compose(&h_norm).compose(&tq);
    canonicalize_homography(unnorm)
}

/// Solves an 8x8 linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_8x8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (row_idx, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row_idx;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < 1e-12 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for row in (col + 1)..8 {
            let factor = a[row][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            for k in (col + 1)..8 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut sum = b[row];
        for k in (row + 1)..8 {
            sum -= a[row][k] * x[k];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

/// Hartley-normalized DLT over all `N >= 4` inliers using the smallest eigenvector of `A^T A`
/// computed via cyclic Jacobi symmetric eigendecomposition.
fn dlt_all_inliers(inliers: &[PointPair]) -> Option<Homography> {
    if inliers.len() < 4 {
        return None;
    }
    let q_pts: Vec<Point2> = inliers.iter().map(|p| p.0).collect();
    let r_pts: Vec<Point2> = inliers.iter().map(|p| p.1).collect();
    let (qn, tq, _) = hartley_normalize(&q_pts)?;
    let (rn, _, tr_inv) = hartley_normalize(&r_pts)?;

    let mut ata = [[0.0f64; 9]; 9];
    for (&(x, y), &(u, v)) in qn.iter().zip(&rn) {
        let row1 = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u];
        let row2 = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v];
        for i in 0..9 {
            for j in i..9 {
                ata[i][j] += row1[i] * row1[j] + row2[i] * row2[j];
            }
        }
    }
    for i in 0..9 {
        for j in 0..i {
            ata[i][j] = ata[j][i];
        }
    }

    let eig = smallest_eigenvector_9x9(ata)?;
    let h_norm = Homography::from_array(eig);
    let unnorm = tr_inv.compose(&h_norm).compose(&tq);
    canonicalize_homography(unnorm)
}

/// Computes the unit eigenvector corresponding to the smallest eigenvalue of a symmetric 9x9
/// matrix using cyclic Jacobi rotations.
fn smallest_eigenvector_9x9(mut a: [[f64; 9]; 9]) -> Option<[f64; 9]> {
    let mut v = [[0.0f64; 9]; 9];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _sweep in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..9 {
            for q in (p + 1)..9 {
                let apq = a[p][q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-15 {
                    continue;
                }

                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for k in 0..9 {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        let new_kp = c * akp - s * akq;
                        let new_kq = s * akp + c * akq;
                        a[k][p] = new_kp;
                        a[p][k] = new_kp;
                        a[k][q] = new_kq;
                        a[q][k] = new_kq;
                    }
                }

                for row in &mut v {
                    let vkp = row[p];
                    let vkq = row[q];
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }

    let mut min_col = 0usize;
    let mut min_val = a[0][0];
    for (i, row) in a.iter().enumerate().skip(1) {
        if row[i] < min_val {
            min_val = row[i];
            min_col = i;
        }
    }

    let mut eig = [0.0f64; 9];
    for i in 0..9 {
        let val = v[i][min_col];
        if !val.is_finite() {
            return None;
        }
        eig[i] = val;
    }
    Some(eig)
}

/// Refines a homography with Levenberg-Marquardt nonlinear least squares minimizing
/// reference-space reprojection error over all inliers.
fn refine_levenberg_marquardt(
    initial: &Homography,
    inliers: &[PointPair],
    query_w: u32,
    query_h: u32,
) -> Option<Homography> {
    let base = canonicalize_homography(*initial)?;
    let arr = base.as_array();
    if arr[8].abs() < 1e-12 {
        return Some(base);
    }
    let mut p = [
        arr[0] / arr[8],
        arr[1] / arr[8],
        arr[2] / arr[8],
        arr[3] / arr[8],
        arr[4] / arr[8],
        arr[5] / arr[8],
        arr[6] / arr[8],
        arr[7] / arr[8],
    ];

    let mut err = total_forward_sq_error(&p, inliers)?;
    let mut lambda = 1e-3f64;

    for _ in 0..16 {
        let mut jtj = [[0.0f64; 8]; 8];
        let mut jtr = [0.0f64; 8];

        for &((x, y), (rx, ry)) in inliers {
            let u = p[0] * x + p[1] * y + p[2];
            let v = p[3] * x + p[4] * y + p[5];
            let w = p[6] * x + p[7] * y + 1.0;
            if w.abs() < 1e-9 {
                return Some(Homography::from_array([
                    p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 1.0,
                ]));
            }
            let inv_w = 1.0 / w;
            let px = u * inv_w;
            let py = v * inv_w;
            let ex = px - rx;
            let ey = py - ry;

            let jx = [
                x * inv_w,
                y * inv_w,
                inv_w,
                0.0,
                0.0,
                0.0,
                -x * px * inv_w,
                -y * px * inv_w,
            ];
            let jy = [
                0.0,
                0.0,
                0.0,
                x * inv_w,
                y * inv_w,
                inv_w,
                -x * py * inv_w,
                -y * py * inv_w,
            ];

            for i in 0..8 {
                jtr[i] += jx[i] * ex + jy[i] * ey;
                for j in i..8 {
                    jtj[i][j] += jx[i] * jx[j] + jy[i] * jy[j];
                }
            }
        }

        for i in 0..8 {
            for j in 0..i {
                jtj[i][j] = jtj[j][i];
            }
            let diag = jtj[i][i].abs().max(1e-6);
            jtj[i][i] += lambda * diag;
        }

        let mut rhs = [0.0f64; 8];
        for i in 0..8 {
            rhs[i] = -jtr[i];
        }

        let Some(delta) = solve_8x8(jtj, rhs) else {
            lambda *= 10.0;
            if lambda > 1e12 {
                break;
            }
            continue;
        };

        let mut cand = p;
        let mut step_norm_sq = 0.0;
        for i in 0..8 {
            cand[i] += delta[i];
            step_norm_sq += delta[i] * delta[i];
        }

        let cand_h = Homography::from_array([
            cand[0], cand[1], cand[2], cand[3], cand[4], cand[5], cand[6], cand[7], 1.0,
        ]);

        if let Some(cand_err) = total_forward_sq_error(&cand, inliers)
            && cand_err < err
            && homography_is_sane(&cand_h, query_w, query_h, Some(inliers))
        {
            let improvement = err - cand_err;
            p = cand;
            err = cand_err;
            lambda = (lambda * 0.3).max(1e-9);
            if improvement < 1e-10 || step_norm_sq < 1e-18 {
                break;
            }
        } else {
            lambda *= 5.0;
            if lambda > 1e12 {
                break;
            }
        }
    }

    canonicalize_homography(Homography::from_array([
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 1.0,
    ]))
}

fn total_forward_sq_error(p: &[f64; 8], inliers: &[PointPair]) -> Option<f64> {
    let mut sum = 0.0;
    for &((x, y), (rx, ry)) in inliers {
        let w = p[6] * x + p[7] * y + 1.0;
        if !w.is_finite() || w.abs() < 1e-9 {
            return None;
        }
        let px = (p[0] * x + p[1] * y + p[2]) / w;
        let py = (p[3] * x + p[4] * y + p[5]) / w;
        let dx = px - rx;
        let dy = py - ry;
        sum += dx * dx + dy * dy;
    }
    sum.is_finite().then_some(sum)
}

fn canonicalize_homography(h: Homography) -> Option<Homography> {
    let m = h.as_array();
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    if m[8].abs() > 1e-12 {
        let inv = 1.0 / m[8];
        Some(Homography::from_array([
            m[0] * inv,
            m[1] * inv,
            m[2] * inv,
            m[3] * inv,
            m[4] * inv,
            m[5] * inv,
            m[6] * inv,
            m[7] * inv,
            1.0,
        ]))
    } else {
        let norm = m.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm < 1e-12 {
            return None;
        }
        let inv = 1.0 / norm;
        Some(Homography::from_array([
            m[0] * inv,
            m[1] * inv,
            m[2] * inv,
            m[3] * inv,
            m[4] * inv,
            m[5] * inv,
            m[6] * inv,
            m[7] * inv,
            m[8] * inv,
        ]))
    }
}

/// Checks invertibility, positive projective depth across query corners, positive local
/// Jacobian determinant (no flip/reflection), and sane scale/anisotropy bounds.
fn homography_is_sane(
    h: &Homography,
    query_w: u32,
    query_h: u32,
    inliers: Option<&[PointPair]>,
) -> bool {
    let Some((_, m)) = h.normalized_entries() else {
        return false;
    };
    let det_n = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if !det_n.is_finite() || det_n.abs() < 1e-12 || h.inverse().is_none() {
        return false;
    }

    let qw = f64::from(query_w);
    let qh = f64::from(query_h);
    let cx = 0.5 * qw;
    let cy = 0.5 * qh;

    let w_center = m[6] * cx + m[7] * cy + m[8];
    if !w_center.is_finite() || w_center.abs() < 1e-9 {
        return false;
    }
    let sign = if w_center > 0.0 { 1.0 } else { -1.0 };

    // Every query corner must remain strictly on the positive side of the camera plane.
    let corners = [(0.0, 0.0), (qw, 0.0), (qw, qh), (0.0, qh)];
    for (x, y) in corners {
        let w = (m[6] * x + m[7] * y + m[8]) * sign;
        if !w.is_finite() || w <= 1e-3 * w_center.abs() {
            return false;
        }
    }

    if !local_jacobian_is_sane(&m, sign, cx, cy) {
        return false;
    }

    if let Some(pts) = inliers
        && !pts.is_empty()
    {
        let mut ix = 0.0;
        let mut iy = 0.0;
        for &((qx, qy), _) in pts {
            let w = (m[6] * qx + m[7] * qy + m[8]) * sign;
            if !w.is_finite() || w <= 1e-6 {
                return false;
            }
            ix += qx;
            iy += qy;
        }
        ix /= pts.len() as f64;
        iy /= pts.len() as f64;
        if !local_jacobian_is_sane(&m, sign, ix, iy) {
            return false;
        }
    }

    true
}

fn local_jacobian_is_sane(m: &[f64; 9], sign: f64, x: f64, y: f64) -> bool {
    let h00 = m[0] * sign;
    let h01 = m[1] * sign;
    let h02 = m[2] * sign;
    let h10 = m[3] * sign;
    let h11 = m[4] * sign;
    let h12 = m[5] * sign;
    let h20 = m[6] * sign;
    let h21 = m[7] * sign;
    let h22 = m[8] * sign;

    let u = h00 * x + h01 * y + h02;
    let v = h10 * x + h11 * y + h12;
    let w = h20 * x + h21 * y + h22;
    if w <= 1e-9 {
        return false;
    }
    let px = u / w;
    let py = v / w;

    let j00 = (h00 - px * h20) / w;
    let j01 = (h01 - px * h21) / w;
    let j10 = (h10 - py * h20) / w;
    let j11 = (h11 - py * h21) / w;

    let det = j00 * j11 - j01 * j10;
    if !det.is_finite() || det <= 0.0 {
        return false;
    }

    let f2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
    let disc = (f2 * f2 - 4.0 * det * det).max(0.0).sqrt();
    let s_max = (0.5 * (f2 + disc)).sqrt();
    let s_min = det / s_max.max(1e-12);

    s_min >= 0.1 && s_max <= 10.0 && (s_max / s_min) <= 8.0
}

#[inline]
fn symmetric_transfer_error_sq(
    h: &Homography,
    inv: &Homography,
    q: (f64, f64),
    r: (f64, f64),
) -> Option<f64> {
    let (rx_pred, ry_pred) = h.transform_point(q.0, q.1)?;
    let (qx_pred, qy_pred) = inv.transform_point(r.0, r.1)?;
    let fwd_sq = (rx_pred - r.0).powi(2) + (ry_pred - r.1).powi(2);
    let bwd_sq = (qx_pred - q.0).powi(2) + (qy_pred - q.1).powi(2);
    let sym_sq = 0.5 * (fwd_sq + bwd_sq);
    sym_sq.is_finite().then_some(sym_sq)
}

fn evaluate_msac(
    h: &Homography,
    inv: &Homography,
    pairs: &[PointPair],
    thresh_sq: f64,
) -> (usize, f64) {
    let mut inliers = 0usize;
    let mut cost = 0.0f64;
    for &(q, r) in pairs {
        match symmetric_transfer_error_sq(h, inv, q, r) {
            Some(e2) if e2 <= thresh_sq => {
                inliers += 1;
                cost += e2;
            }
            _ => {
                cost += thresh_sq;
            }
        }
    }
    (inliers, cost)
}

fn collect_inliers(
    h: &Homography,
    inv: &Homography,
    pairs: &[PointPair],
    thresh_sq: f64,
) -> Vec<PointPair> {
    pairs
        .iter()
        .copied()
        .filter(|&(q, r)| {
            symmetric_transfer_error_sq(h, inv, q, r).is_some_and(|e2| e2 <= thresh_sq)
        })
        .collect()
}

fn mean_forward_error(h: &Homography, inliers: &[PointPair]) -> f64 {
    if inliers.is_empty() {
        return f64::INFINITY;
    }
    let mut sum = 0.0;
    for &(q, r) in inliers {
        let Some((px, py)) = h.transform_point(q.0, q.1) else {
            return f64::INFINITY;
        };
        sum += (px - r.0).hypot(py - r.1);
    }
    sum / (inliers.len() as f64)
}

/// Ensures inliers span a non-degenerate 2D area in both query and reference coordinates,
/// preventing false alignments caused by localized repetitive textures.
fn inliers_have_spatial_spread(
    inliers: &[PointPair],
    query_w: u32,
    query_h: u32,
    ref_w: u32,
    ref_h: u32,
) -> bool {
    if inliers.len() < 4 {
        return false;
    }
    let (mut q_min_x, mut q_max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut q_min_y, mut q_max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut r_min_x, mut r_max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut r_min_y, mut r_max_y) = (f64::INFINITY, f64::NEG_INFINITY);

    for &((qx, qy), (rx, ry)) in inliers {
        q_min_x = q_min_x.min(qx);
        q_max_x = q_max_x.max(qx);
        q_min_y = q_min_y.min(qy);
        q_max_y = q_max_y.max(qy);
        r_min_x = r_min_x.min(rx);
        r_max_x = r_max_x.max(rx);
        r_min_y = r_min_y.min(ry);
        r_max_y = r_max_y.max(ry);
    }

    let min_q_span = (0.05 * f64::from(query_w.min(query_h))).clamp(8.0, 24.0);
    let min_r_span = (0.05 * f64::from(ref_w.min(ref_h))).clamp(8.0, 24.0);

    (q_max_x - q_min_x) >= min_q_span
        && (q_max_y - q_min_y) >= min_q_span
        && (r_max_x - r_min_x) >= min_r_span
        && (r_max_y - r_min_y) >= min_r_span
}
