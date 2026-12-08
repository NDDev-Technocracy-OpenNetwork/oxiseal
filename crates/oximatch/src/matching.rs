//! Fast Hamming descriptor matching with Lowe's ratio test and mutual consistency filtering.

use crate::{Descriptor, FeatureMatch, Keypoint};

/// Minimum separation in full-image pixels required for a reference keypoint to count as an
/// independent second-nearest neighbor in Lowe's ratio test. Prevents multi-scale copies of
/// the same physical corner from suppressing each other.
const DISTINCT_NEIGHBOR_RADIUS_SQ: f64 = 64.0; // 8.0 px

/// Radius for deduplicating near-identical matches detected across adjacent pyramid octaves.
const DEDUP_RADIUS_SQ: f64 = 9.0; // 3.0 px

/// Matches query descriptors against reference descriptors using Hamming distance,
/// spatially-aware Lowe's ratio filtering, bidirectional mutual consistency, and
/// cross-octave duplicate suppression.
pub(crate) fn match_binary_descriptors(
    query_kps: &[Keypoint],
    query_descs: &[Descriptor],
    ref_kps: &[Keypoint],
    ref_descs: &[Descriptor],
    lowe_ratio: f64,
    max_hamming_distance: u32,
) -> Vec<FeatureMatch> {
    if query_descs.is_empty() || ref_descs.len() < 2 {
        return Vec::new();
    }

    // Precompute best query index for each reference descriptor for mutual consistency.
    let mut best_query_for_ref = vec![0usize; ref_descs.len()];
    let mut best_dist_for_ref = vec![u32::MAX; ref_descs.len()];

    // Forward pass: for each query descriptor, track top-6 reference candidates so we can
    // pick the nearest neighbor and the nearest spatially distinct runner-up.
    let mut candidates = Vec::new();

    for (qi, qd) in query_descs.iter().enumerate() {
        let mut top = [(usize::MAX, u32::MAX); 6];

        for (ri, rd) in ref_descs.iter().enumerate() {
            let d = qd.hamming_distance(rd);

            if d < best_dist_for_ref[ri] {
                best_dist_for_ref[ri] = d;
                best_query_for_ref[ri] = qi;
            }

            if d < top[5].1 {
                top[5] = (ri, d);
                let mut k = 5;
                while k > 0 && top[k].1 < top[k - 1].1 {
                    top.swap(k, k - 1);
                    k -= 1;
                }
            }
        }

        let (best_ri, d1) = top[0];
        if best_ri == usize::MAX || d1 > max_hamming_distance {
            continue;
        }

        let best_rk = &ref_kps[best_ri];
        let mut d2 = None;
        for &(cand_ri, cand_d) in &top[1..] {
            if cand_ri == usize::MAX {
                break;
            }
            let dx = ref_kps[cand_ri].x - best_rk.x;
            let dy = ref_kps[cand_ri].y - best_rk.y;
            if dx * dx + dy * dy > DISTINCT_NEIGHBOR_RADIUS_SQ {
                d2 = Some(cand_d);
                break;
            }
        }

        let d2 = match d2 {
            Some(v) => v,
            None => {
                let mut min_far = u32::MAX;
                for (ri, rd) in ref_descs.iter().enumerate() {
                    let dx = ref_kps[ri].x - best_rk.x;
                    let dy = ref_kps[ri].y - best_rk.y;
                    if dx * dx + dy * dy > DISTINCT_NEIGHBOR_RADIUS_SQ {
                        min_far = min_far.min(qd.hamming_distance(rd));
                    }
                }
                min_far
            }
        };

        if d2 == u32::MAX || d2 == 0 {
            continue;
        }
        if f64::from(d1) <= lowe_ratio * f64::from(d2) {
            candidates.push(FeatureMatch {
                query_index: qi,
                reference_index: best_ri,
                distance: d1,
            });
        }
    }

    // Mutual nearest-neighbor check (allowing same physical query corner across octaves).
    let mut mutual: Vec<FeatureMatch> = candidates
        .into_iter()
        .filter(|m| {
            let reverse_qi = best_query_for_ref[m.reference_index];
            if reverse_qi == m.query_index {
                return true;
            }
            let dx = query_kps[reverse_qi].x - query_kps[m.query_index].x;
            let dy = query_kps[reverse_qi].y - query_kps[m.query_index].y;
            dx * dx + dy * dy <= DISTINCT_NEIGHBOR_RADIUS_SQ
        })
        .collect();

    mutual.sort_by(|a, b| {
        a.distance
            .cmp(&b.distance)
            .then_with(|| a.query_index.cmp(&b.query_index))
            .then_with(|| a.reference_index.cmp(&b.reference_index))
    });

    // Deduplicate near-identical matches from adjacent pyramid octaves so RANSAC inlier
    // counts reflect genuinely distinct spatial correspondences.
    let mut deduped: Vec<FeatureMatch> = Vec::with_capacity(mutual.len());
    for m in mutual {
        let qk = &query_kps[m.query_index];
        let rk = &ref_kps[m.reference_index];
        let is_dup = deduped.iter().any(|kept| {
            let kq = &query_kps[kept.query_index];
            let kr = &ref_kps[kept.reference_index];
            let dq2 = (qk.x - kq.x).powi(2) + (qk.y - kq.y).powi(2);
            let dr2 = (rk.x - kr.x).powi(2) + (rk.y - kr.y).powi(2);
            dq2 <= DEDUP_RADIUS_SQ || dr2 <= DEDUP_RADIUS_SQ
        });
        if !is_dup {
            deduped.push(m);
        }
    }

    deduped
}
