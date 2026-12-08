#![forbid(unsafe_code)]

use std::time::Instant;

use oximatch::{
    AlignConfig, Descriptor, Homography, Keypoint, MAX_GRID_DIMENSION, MatchError, align_gray8,
    align_rgb8, align_rgba8, match_descriptors, solve_homography_4point, warp_perspective_gray8,
};

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_rect(buf: &mut [u8], w: u32, h: u32, x0: u32, y0: u32, rw: u32, rh: u32, val: u8) {
    let x1 = (x0 + rw).min(w);
    let y1 = (y0 + rh).min(h);
    for y in y0..y1 {
        let row = (y as usize) * (w as usize);
        for x in x0..x1 {
            buf[row + (x as usize)] = val;
        }
    }
}

/// Generates a realistic high-contrast synthetic document page (`640x800`) containing dense
/// non-repeating glyph-like geometric clusters, headers, rules, and an embedded figure.
fn synthetic_document_page(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut img = vec![244u8; (width as usize) * (height as usize)];

    // Subtle paper grain so flat backgrounds are not perfectly synthetic.
    for px in &mut img {
        let jitter = (rng.next_u64() % 5) as i16 - 2;
        *px = (i16::from(*px) + jitter).clamp(0, 255) as u8;
    }

    // Header bar and double rules.
    fill_rect(&mut img, width, height, 40, 32, width - 80, 4, 30);
    fill_rect(&mut img, width, height, 40, 42, width - 80, 2, 70);
    fill_rect(&mut img, width, height, 40, height - 48, width - 80, 3, 40);

    // Dense text-like blocks made of distinct stroke glyphs (unique L/T/H/U/C/F/Z motifs).
    let mut y = 68u32;
    let mut line_idx = 0u32;
    while y + 22 < height - 64 {
        // Reserve a central diagram box on lines 12..19 to add varied multi-scale structure.
        if (12..19).contains(&line_idx) {
            let bx = 64 + (seed as u32 % 40);
            if line_idx == 12 {
                // Diagram frame + unique inner geometric primitives.
                fill_rect(&mut img, width, height, bx, y, 220, 3, 25);
                fill_rect(&mut img, width, height, bx, y + 145, 220, 3, 25);
                fill_rect(&mut img, width, height, bx, y, 3, 148, 25);
                fill_rect(&mut img, width, height, bx + 217, y, 3, 148, 25);
                for k in 0..9u32 {
                    let gx = bx + 14 + (rng.next_usize(165) as u32);
                    let gy = y + 12 + (rng.next_usize(105) as u32);
                    let gw = 10 + (rng.next_usize(26) as u32);
                    let gh = 10 + (rng.next_usize(24) as u32);
                    let ink = 20 + ((k * 17) as u8 % 80);
                    fill_rect(&mut img, width, height, gx, gy, gw, gh, ink);
                    fill_rect(
                        &mut img,
                        width,
                        height,
                        gx + 3,
                        gy + 3,
                        gw.saturating_sub(6),
                        gh.saturating_sub(6),
                        238,
                    );
                }
            }
            // Right column beside diagram.
            draw_glyph_row(&mut img, width, height, bx + 242, width - 48, y, &mut rng);
        } else {
            let indent = if line_idx.is_multiple_of(5) { 24 } else { 0 };
            draw_glyph_row(
                &mut img,
                width,
                height,
                48 + indent,
                width - 48,
                y,
                &mut rng,
            );
        }
        y += 22 + (if line_idx % 5 == 4 { 10 } else { 0 });
        line_idx += 1;
    }

    img
}

fn draw_glyph_row(
    img: &mut [u8],
    width: u32,
    height: u32,
    x_start: u32,
    x_end: u32,
    y: u32,
    rng: &mut Rng,
) {
    let mut x = x_start;
    while x + 16 < x_end {
        let gw = 8 + (rng.next_usize(7) as u32);
        let gh = 10 + (rng.next_usize(7) as u32);
        let ink = 16 + (rng.next_usize(36) as u8);
        let shape = rng.next_usize(8);

        match shape {
            0 => {
                // Vertical stem + top bar (T / F)
                fill_rect(img, width, height, x, y, gw, 3, ink);
                fill_rect(img, width, height, x + gw / 2, y, 3, gh, ink);
                fill_rect(img, width, height, x, y + gh / 2, gw - 2, 2, ink);
            }
            1 => {
                // Left stem + bottom foot + serif (L)
                fill_rect(img, width, height, x, y, 3, gh, ink);
                fill_rect(img, width, height, x, y + gh - 3, gw, 3, ink);
                fill_rect(img, width, height, x + gw - 3, y + gh - 6, 3, 6, ink);
            }
            2 => {
                // Hollow box with asymmetric notch (O / D)
                fill_rect(img, width, height, x, y, gw, gh, ink);
                fill_rect(
                    img,
                    width,
                    height,
                    x + 3,
                    y + 3,
                    gw.saturating_sub(6),
                    gh.saturating_sub(6),
                    242,
                );
                fill_rect(img, width, height, x + gw - 3, y + 4, 3, 4, 242);
            }
            3 => {
                // Double vertical pillars with offset crossbar (H)
                fill_rect(img, width, height, x, y, 3, gh, ink);
                fill_rect(img, width, height, x + gw - 3, y, 3, gh, ink);
                let mid = y + 3 + (rng.next_usize((gh - 5).max(1) as usize) as u32);
                fill_rect(img, width, height, x, mid, gw, 3, ink);
            }
            4 => {
                // Stepped diagonal / Z-like glyph
                fill_rect(img, width, height, x, y, gw, 3, ink);
                fill_rect(img, width, height, x + gw / 3, y + gh / 3, gw / 2, 3, ink);
                fill_rect(img, width, height, x, y + gh - 3, gw, 3, ink);
                fill_rect(img, width, height, x + gw - 3, y, 3, gh / 2, ink);
            }
            5 => {
                // Right hook (J / 7)
                fill_rect(img, width, height, x, y, gw, 3, ink);
                fill_rect(img, width, height, x + gw - 3, y, 3, gh, ink);
                fill_rect(img, width, height, x + 2, y + gh - 3, gw - 2, 3, ink);
            }
            6 => {
                // E / comb glyph
                fill_rect(img, width, height, x, y, 3, gh, ink);
                fill_rect(img, width, height, x, y, gw, 2, ink);
                fill_rect(img, width, height, x, y + gh / 2, gw - 2, 2, ink);
                fill_rect(img, width, height, x, y + gh - 2, gw, 2, ink);
            }
            _ => {
                // Asymmetric checkerboard block (dense corner cluster)
                let half_w = gw / 2;
                let half_h = gh / 2;
                fill_rect(img, width, height, x, y, half_w + 1, half_h + 1, ink);
                fill_rect(
                    img,
                    width,
                    height,
                    x + half_w,
                    y + half_h,
                    gw - half_w,
                    gh - half_h,
                    ink,
                );
                fill_rect(img, width, height, x, y + gh - 3, 4, 3, ink);
            }
        }

        let gap = if rng.next_usize(5) == 0 {
            10 + (rng.next_usize(6) as u32)
        } else {
            4 + (rng.next_usize(3) as u32)
        };
        x += gw + gap;
    }
}

/// Computes the mean Euclidean error in reference pixels across the four query image corners.
fn mean_corner_error_px(
    estimated_q_to_r: &Homography,
    true_q_to_r: &Homography,
    query_w: u32,
    query_h: u32,
) -> f64 {
    let corners = [
        (0.0, 0.0),
        (f64::from(query_w - 1), 0.0),
        (f64::from(query_w - 1), f64::from(query_h - 1)),
        (0.0, f64::from(query_h - 1)),
    ];
    let mut sum = 0.0;
    for (qx, qy) in corners {
        let (ex, ey) = estimated_q_to_r
            .transform_point(qx, qy)
            .expect("estimated homography projects query corner");
        let (tx, ty) = true_q_to_r
            .transform_point(qx, qy)
            .expect("ground-truth homography projects query corner");
        sum += (ex - tx).hypot(ey - ty);
    }
    sum / 4.0
}

fn rotation_homography_query_to_ref(width: u32, height: u32, angle_deg: f64) -> Homography {
    let cx = 0.5 * f64::from(width - 1);
    let cy = 0.5 * f64::from(height - 1);
    let (s, c) = angle_deg.to_radians().sin_cos();
    let t_to_origin = Homography::from_array([1.0, 0.0, -cx, 0.0, 1.0, -cy, 0.0, 0.0, 1.0]);
    let rot = Homography::from_array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]);
    let t_back = Homography::from_array([1.0, 0.0, cx, 0.0, 1.0, cy, 0.0, 0.0, 1.0]);
    t_back.compose(&rot).compose(&t_to_origin)
}

/// Generates a perspective camera-tilt homography mapping query -> reference by projecting
/// the four reference corners under a 3D yaw/pitch camera tilt.
fn keystone_homography_query_to_ref(
    width: u32,
    height: u32,
    yaw_deg: f64,
    pitch_deg: f64,
) -> Homography {
    let w = f64::from(width);
    let h = f64::from(height);
    let cx = 0.5 * w;
    let cy = 0.5 * h;
    let focal = 1.6 * w.max(h);

    let (sy, cy_a) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();

    let ref_corners = [
        (0.0, 0.0),
        (w - 1.0, 0.0),
        (w - 1.0, h - 1.0),
        (0.0, h - 1.0),
    ];

    let mut query_corners = [(0.0, 0.0); 4];
    for (i, &(rx, ry)) in ref_corners.iter().enumerate() {
        let x = rx - cx;
        let y = ry - cy;
        let x1 = cy_a * x;
        let z1 = -sy * x;
        let y2 = cp * y - sp * z1;
        let z2 = sp * y + cp * z1;

        let depth = focal + z2;
        let qx = cx + focal * x1 / depth;
        let qy = cy + focal * y2 / depth;
        query_corners[i] = (qx, qy);
    }

    solve_homography_4point(&query_corners, &ref_corners)
        .expect("keystone perspective corners are non-degenerate")
}

#[test]
fn aligns_60_percent_partial_crop_within_2px() {
    let (w, h) = (640u32, 800u32);
    let reference = synthetic_document_page(w, h, 0x101);

    for (label, cw, ch, ox, oy) in [
        ("60%-area-crop", 496u32, 620u32, 72u32, 90u32),
        ("60%-linear-crop", 384u32, 480u32, 128u32, 150u32),
    ] {
        let mut query = vec![0u8; (cw as usize) * (ch as usize)];
        for y in 0..ch {
            let src_start = ((oy + y) as usize) * (w as usize) + (ox as usize);
            let dst_start = (y as usize) * (cw as usize);
            query[dst_start..dst_start + (cw as usize)]
                .copy_from_slice(&reference[src_start..src_start + (cw as usize)]);
        }

        let true_h = Homography::from_array([
            1.0,
            0.0,
            f64::from(ox),
            0.0,
            1.0,
            f64::from(oy),
            0.0,
            0.0,
            1.0,
        ]);
        let start = Instant::now();
        let res = align_gray8(
            &reference,
            w,
            h,
            &query,
            cw,
            ch,
            244,
            &AlignConfig::default(),
        )
        .expect("crop must align");
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let corner_err = mean_corner_error_px(&res.homography, &true_h, cw, ch);

        eprintln!(
            "[oximatch] {label}: corner_err={corner_err:.3}px reproj={:.3}px inliers={}/{} time={elapsed_ms:.1}ms",
            res.mean_reprojection_error_px, res.inliers, res.total_matches
        );
        assert!(
            corner_err <= 2.0,
            "{label}: corner error {corner_err:.3}px exceeded 2.0px"
        );
        assert_eq!(res.width, w);
        assert_eq!(res.height, h);
        assert_eq!(res.aligned.len(), (w * h) as usize);
    }
}

#[test]
fn aligns_rotations_plus_15_and_minus_12_deg_within_2px() {
    let (w, h) = (640u32, 800u32);
    let reference = synthetic_document_page(w, h, 0x202);

    for deg in [15.0f64, -12.0f64] {
        let true_h = rotation_homography_query_to_ref(w, h, deg);
        let ref_to_query = true_h.inverse().unwrap();
        let query = warp_perspective_gray8(&reference, w, h, w, h, &ref_to_query, 244).unwrap();

        let start = Instant::now();
        let res = align_gray8(&reference, w, h, &query, w, h, 244, &AlignConfig::default())
            .expect("rotated image must align");
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let corner_err = mean_corner_error_px(&res.homography, &true_h, w, h);

        eprintln!(
            "[oximatch] rotation {deg:+.1}deg: corner_err={corner_err:.3}px reproj={:.3}px inliers={}/{} time={elapsed_ms:.1}ms",
            res.mean_reprojection_error_px, res.inliers, res.total_matches
        );
        assert!(
            corner_err <= 2.0,
            "rotation {deg}deg: corner error {corner_err:.3}px exceeded 2.0px"
        );
    }
}

#[test]
fn aligns_perspective_keystone_tilt_within_2px() {
    let (w, h) = (640u32, 800u32);
    let reference = synthetic_document_page(w, h, 0x303);

    for (yaw, pitch) in [(10.0f64, -8.0f64), (-10.0f64, 10.0f64)] {
        let true_h = keystone_homography_query_to_ref(w, h, yaw, pitch);
        let ref_to_query = true_h.inverse().unwrap();
        let query = warp_perspective_gray8(&reference, w, h, w, h, &ref_to_query, 244).unwrap();

        let start = Instant::now();
        let res = align_gray8(&reference, w, h, &query, w, h, 244, &AlignConfig::default())
            .expect("keystone perspective image must align");
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let corner_err = mean_corner_error_px(&res.homography, &true_h, w, h);

        eprintln!(
            "[oximatch] keystone yaw={yaw:+.1} pitch={pitch:+.1}: corner_err={corner_err:.3}px reproj={:.3}px inliers={}/{} time={elapsed_ms:.1}ms",
            res.mean_reprojection_error_px, res.inliers, res.total_matches
        );
        assert!(
            corner_err <= 2.0,
            "keystone ({yaw}, {pitch}): corner error {corner_err:.3}px exceeded 2.0px"
        );
    }
}

#[test]
fn aligns_downscale_noise_and_brightness_shift_within_2px() {
    let (w, h) = (640u32, 800u32);
    let reference = synthetic_document_page(w, h, 0x404);

    let scale = 0.7f64;
    let qw = (f64::from(w) * scale).round() as u32;
    let qh = (f64::from(h) * scale).round() as u32;
    let sx = f64::from(w) / f64::from(qw);
    let sy = f64::from(h) / f64::from(qh);
    let true_h = Homography::from_array([sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0]);
    let ref_to_query = true_h.inverse().unwrap();

    let mut query = warp_perspective_gray8(&reference, w, h, qw, qh, &ref_to_query, 244).unwrap();

    let mut rng = Rng::new(0x55aa_1234);
    for px in &mut query {
        let n1 = (rng.next_u64() % 11) as i32 - 5;
        let n2 = (rng.next_u64() % 11) as i32 - 5;
        let shifted = (f64::from(*px) * 0.78 + 22.0).round() as i32 + n1 + n2;
        *px = shifted.clamp(0, 255) as u8;
    }

    let start = Instant::now();
    let res = align_gray8(
        &reference,
        w,
        h,
        &query,
        qw,
        qh,
        244,
        &AlignConfig::default(),
    )
    .expect("0.7x downscaled noisy image must align");
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let corner_err = mean_corner_error_px(&res.homography, &true_h, qw, qh);

    eprintln!(
        "[oximatch] 0.7x+noise+brightness: corner_err={corner_err:.3}px reproj={:.3}px inliers={}/{} time={elapsed_ms:.1}ms",
        res.mean_reprojection_error_px, res.inliers, res.total_matches
    );
    assert!(
        corner_err <= 2.0,
        "0.7x downscale + noise + brightness: corner error {corner_err:.3}px exceeded 2.0px"
    );
}

#[test]
fn rejects_unrelated_blank_and_noise_images_with_zero_false_alignments() {
    let (w, h) = (640u32, 800u32);
    let page_a = synthetic_document_page(w, h, 0x1111);
    let page_b = synthetic_document_page(w, h, 0x9999);
    let blank_white = vec![255u8; (w * h) as usize];
    let blank_black = vec![0u8; (w * h) as usize];
    let mut rng = Rng::new(0xdead_beef);
    let random_noise: Vec<u8> = (0..(w * h) as usize)
        .map(|_| (rng.next_u64() & 0xff) as u8)
        .collect();

    let cfg = AlignConfig::default();

    for (label, suspect) in [
        ("unrelated-page", &page_b),
        ("blank-white", &blank_white),
        ("blank-black", &blank_black),
        ("random-noise", &random_noise),
    ] {
        let err = align_gray8(&page_a, w, h, suspect, w, h, 244, &cfg)
            .expect_err(&format!("{label} must fail closed"));
        assert!(
            matches!(err, MatchError::InsufficientInliers { .. }),
            "{label}: expected InsufficientInliers, got {err:?}"
        );
    }
}

#[test]
fn rgb8_rgba8_determinism_and_error_validation() {
    let (w, h) = (320u32, 400u32);
    let gray = synthetic_document_page(w, h, 0x707);

    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for &g in &gray {
        rgb.extend_from_slice(&[g, g.saturating_sub(4), g.saturating_sub(10)]);
        rgba.extend_from_slice(&[g, g.saturating_sub(4), g.saturating_sub(10), 255]);
    }

    let true_h = rotation_homography_query_to_ref(w, h, 8.0);
    let ref_to_q = true_h.inverse().unwrap();
    let q_rgb =
        oximatch::warp_perspective_rgb8(&rgb, w, h, w, h, &ref_to_q, [244, 240, 234]).unwrap();
    let q_rgba =
        oximatch::warp_perspective_rgba8(&rgba, w, h, w, h, &ref_to_q, [244, 240, 234, 255])
            .unwrap();

    let cfg = AlignConfig::default();
    let r1 = align_rgb8(&rgb, w, h, &q_rgb, w, h, [244, 240, 234], &cfg).unwrap();
    let r2 = align_rgb8(&rgb, w, h, &q_rgb, w, h, [244, 240, 234], &cfg).unwrap();
    assert_eq!(
        r1, r2,
        "alignment must be 100% deterministic for fixed seed"
    );
    assert_eq!(r1.channels, 3);
    assert!(mean_corner_error_px(&r1.homography, &true_h, w, h) <= 2.0);

    let ra = align_rgba8(&rgba, w, h, &q_rgba, w, h, [244, 240, 234, 255], &cfg).unwrap();
    assert_eq!(ra.channels, 4);
    assert!(mean_corner_error_px(&ra.homography, &true_h, w, h) <= 2.0);

    assert_eq!(
        align_gray8(&[], 0, 10, &[], 0, 10, 0, &cfg),
        Err(MatchError::InvalidDimensions {
            width: 0,
            height: 10
        })
    );
    assert_eq!(
        align_gray8(&[0u8; 4], 4, 4, &[0u8; 16], 4, 4, 0, &cfg),
        Err(MatchError::BufferLengthMismatch {
            expected: 16,
            actual: 4
        })
    );
    let bad_cfg = AlignConfig {
        min_inliers: 3,
        ..AlignConfig::default()
    };
    assert!(matches!(
        align_gray8(&gray, w, h, &gray, w, h, 0, &bad_cfg),
        Err(MatchError::InvalidConfig(_))
    ));
    let singular = Homography::from_array([0.0; 9]);
    assert_eq!(
        warp_perspective_gray8(&gray, w, h, w, h, &singular, 0),
        Err(MatchError::DegenerateHomography)
    );
}

#[test]
fn match_descriptors_rejects_mismatched_slice_lengths_without_panicking() {
    let kp = Keypoint {
        x: 10.0,
        y: 20.0,
        scale: 1.0,
        angle: 0.0,
        response: 1.0,
        octave: 0,
    };
    let d0 = Descriptor { words: [0; 4] };
    let d1 = Descriptor { words: [1; 4] };
    let d2 = Descriptor { words: [2; 4] };

    assert!(matches!(
        match_descriptors(&[], &[d0], &[], &[d1, d2], 0.78, 64),
        Err(MatchError::InvalidConfig(_))
    ));
    assert!(matches!(
        match_descriptors(&[kp], &[d0], &[], &[d1, d2], 0.78, 64),
        Err(MatchError::InvalidConfig(_))
    ));
    assert!(matches!(
        match_descriptors(&[], &[d0], &[kp, kp], &[d1, d2], 0.78, 64),
        Err(MatchError::InvalidConfig(_))
    ));
    let matches = match_descriptors(&[kp], &[d0], &[kp, kp], &[d1, d2], 0.78, 64).unwrap();
    assert!(matches.len() <= 1);
}

#[test]
fn homography_is_projectively_scale_invariant_for_transform_inverse_and_warp() {
    let img: Vec<u8> = (0u8..16).collect();
    let expected_identity_warp =
        warp_perspective_gray8(&img, 4, 4, 4, 4, &Homography::identity(), 0).unwrap();

    for k in [1e-13f64, -1e-13, 1e-100, 1e+100] {
        let scaled_id = Homography::from_array([k, 0.0, 0.0, 0.0, k, 0.0, 0.0, 0.0, k]);
        let (px, py) = scaled_id
            .transform_point(1.5, 2.5)
            .expect("scaled identity transforms point");
        assert!((px - 1.5).abs() < 1e-12 && (py - 2.5).abs() < 1e-12);

        let inv = scaled_id.inverse().expect("scaled identity is invertible");
        let (ix, iy) = inv
            .transform_point(1.5, 2.5)
            .expect("inverse of scaled identity transforms point");
        assert!((ix - 1.5).abs() < 1e-12 && (iy - 2.5).abs() < 1e-12);

        let warped = warp_perspective_gray8(&img, 4, 4, 4, 4, &scaled_id, 0)
            .expect("warp accepts scaled identity");
        assert_eq!(warped, expected_identity_warp);
    }

    for k in [1e-13f64, -1e-20, 1e+20] {
        let scaled_t = Homography::from_array([k, 0.0, 5.0 * k, 0.0, k, -3.0 * k, 0.0, 0.0, k]);
        let (tx, ty) = scaled_t
            .transform_point(10.0, 20.0)
            .expect("scaled translation transforms point");
        assert!((tx - 15.0).abs() < 1e-10 && (ty - 17.0).abs() < 1e-10);

        let inv = scaled_t
            .inverse()
            .expect("scaled translation is invertible");
        let (bx, by) = inv
            .transform_point(tx, ty)
            .expect("inverse recovers original point");
        assert!((bx - 10.0).abs() < 1e-10 && (by - 20.0).abs() < 1e-10);
    }

    let zero = Homography::from_array([0.0; 9]);
    assert!(zero.transform_point(1.0, 1.0).is_none());
    assert!(zero.inverse().is_none());
    let rank1 = Homography::from_array([1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]);
    assert!(rank1.inverse().is_none());
}

#[test]
fn align_config_rejects_oversized_and_overflowing_grid_dimensions() {
    let huge = usize::MAX / 2;
    let oversized_overflow = AlignConfig {
        grid_cols: huge,
        grid_rows: huge,
        ..AlignConfig::default()
    };
    assert!(matches!(
        oversized_overflow.validate(),
        Err(MatchError::InvalidConfig(_))
    ));

    let just_over = AlignConfig {
        grid_cols: MAX_GRID_DIMENSION + 1,
        grid_rows: 8,
        ..AlignConfig::default()
    };
    assert!(matches!(
        just_over.validate(),
        Err(MatchError::InvalidConfig(_))
    ));

    let at_limit = AlignConfig {
        grid_cols: MAX_GRID_DIMENSION,
        grid_rows: MAX_GRID_DIMENSION,
        ..AlignConfig::default()
    };
    assert!(at_limit.validate().is_ok());

    let blank = vec![128u8; 64 * 64];
    assert!(matches!(
        align_gray8(&blank, 64, 64, &blank, 64, 64, 0, &oversized_overflow),
        Err(MatchError::InvalidConfig(_))
    ));
}
