#![forbid(unsafe_code)]
#![cfg(feature = "investigate")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use oxiseal::fingerprint::{FingerprintProfile, PageFingerprint};
use oxiseal::investigate::{
    DisplayTransform, ExtractedPayload, InvestigateError, InvestigationConfig,
    InvestigationOutcome, InvestigationPipeline, NoopPayloadExtractor, PayloadExtractor,
    apply_display_transform, oklab_night_invert_rgb,
};
use oxiseal::pixel::{Gray8Image, ImageView, Rgb8Image, Rgba8Image};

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
fn fill_rect_rgb(buf: &mut [u8], w: u32, h: u32, x0: u32, y0: u32, rw: u32, rh: u32, rgb: [u8; 3]) {
    let x1 = (x0 + rw).min(w);
    let y1 = (y0 + rh).min(h);
    for y in y0..y1 {
        let row = (y as usize) * (w as usize) * 3;
        for x in x0..x1 {
            let off = row + (x as usize) * 3;
            buf[off..off + 3].copy_from_slice(&rgb);
        }
    }
}

/// Generates a crisp color synthetic document page (`640x800` RGB) with colored header accents,
/// dark text-like glyphs on off-white paper, and a muted color diagram.
fn synthetic_color_page(width: u32, height: u32, seed: u64) -> Rgb8Image {
    let mut rng = Rng::new(seed);
    let mut bytes = vec![0u8; (width as usize) * (height as usize) * 3];
    for px in bytes.as_chunks_mut::<3>().0 {
        let j = (rng.next_u64() % 5) as i16 - 2;
        px[0] = (246 + j).clamp(0, 255) as u8;
        px[1] = (244 + j).clamp(0, 255) as u8;
        px[2] = (238 + j).clamp(0, 255) as u8;
    }

    // Muted blue title bar & amber rule.
    fill_rect_rgb(
        &mut bytes,
        width,
        height,
        40,
        28,
        width - 80,
        10,
        [48, 86, 148],
    );
    fill_rect_rgb(
        &mut bytes,
        width,
        height,
        40,
        44,
        width - 80,
        3,
        [168, 102, 42],
    );
    fill_rect_rgb(
        &mut bytes,
        width,
        height,
        40,
        height - 46,
        width - 80,
        3,
        [55, 58, 62],
    );

    let mut y = 68u32;
    let mut line_idx = 0u32;
    while y + 22 < height - 60 {
        if (11..18).contains(&line_idx) {
            let bx = 56 + (seed as u32 % 32);
            if line_idx == 11 {
                fill_rect_rgb(&mut bytes, width, height, bx, y, 210, 140, [226, 232, 238]);
                fill_rect_rgb(&mut bytes, width, height, bx, y, 210, 3, [40, 50, 60]);
                fill_rect_rgb(&mut bytes, width, height, bx, y + 137, 210, 3, [40, 50, 60]);
                fill_rect_rgb(&mut bytes, width, height, bx, y, 3, 140, [40, 50, 60]);
                fill_rect_rgb(&mut bytes, width, height, bx + 207, y, 3, 140, [40, 50, 60]);
                let palette = [[62, 114, 152], [156, 78, 68], [68, 134, 92], [140, 106, 54]];
                for k in 0..8usize {
                    let gx = bx + 14 + (rng.next_usize(155) as u32);
                    let gy = y + 12 + (rng.next_usize(95) as u32);
                    let gw = 12 + (rng.next_usize(26) as u32);
                    let gh = 12 + (rng.next_usize(24) as u32);
                    fill_rect_rgb(&mut bytes, width, height, gx, gy, gw, gh, palette[k % 4]);
                    fill_rect_rgb(
                        &mut bytes,
                        width,
                        height,
                        gx + 4,
                        gy + 4,
                        gw.saturating_sub(8),
                        gh.saturating_sub(8),
                        [240, 240, 238],
                    );
                }
            }
            draw_rgb_glyph_row(&mut bytes, width, height, bx + 230, width - 48, y, &mut rng);
        } else {
            let indent = if line_idx.is_multiple_of(4) { 22 } else { 0 };
            draw_rgb_glyph_row(
                &mut bytes,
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

    Rgb8Image::from_vec(width, height, bytes).unwrap()
}

fn draw_rgb_glyph_row(
    bytes: &mut [u8],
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
        let ink_v = 20 + (rng.next_usize(30) as u8);
        let ink = [ink_v, ink_v.saturating_add(2), ink_v.saturating_add(4)];
        match rng.next_usize(6) {
            0 => {
                fill_rect_rgb(bytes, width, height, x, y, gw, 3, ink);
                fill_rect_rgb(bytes, width, height, x + gw / 2, y, 3, gh, ink);
                fill_rect_rgb(bytes, width, height, x, y + gh / 2, gw - 2, 2, ink);
            }
            1 => {
                fill_rect_rgb(bytes, width, height, x, y, 3, gh, ink);
                fill_rect_rgb(bytes, width, height, x, y + gh - 3, gw, 3, ink);
                fill_rect_rgb(bytes, width, height, x + gw - 3, y + gh - 6, 3, 6, ink);
            }
            2 => {
                fill_rect_rgb(bytes, width, height, x, y, gw, gh, ink);
                fill_rect_rgb(
                    bytes,
                    width,
                    height,
                    x + 3,
                    y + 3,
                    gw.saturating_sub(6),
                    gh.saturating_sub(6),
                    [244, 242, 236],
                );
                fill_rect_rgb(
                    bytes,
                    width,
                    height,
                    x + gw - 3,
                    y + 4,
                    3,
                    4,
                    [244, 242, 236],
                );
            }
            3 => {
                fill_rect_rgb(bytes, width, height, x, y, 3, gh, ink);
                fill_rect_rgb(bytes, width, height, x + gw - 3, y, 3, gh, ink);
                fill_rect_rgb(bytes, width, height, x, y + gh / 2, gw, 3, ink);
            }
            4 => {
                fill_rect_rgb(bytes, width, height, x, y, gw, 3, ink);
                fill_rect_rgb(bytes, width, height, x + gw - 3, y, 3, gh, ink);
                fill_rect_rgb(bytes, width, height, x + 2, y + gh - 3, gw - 2, 3, ink);
            }
            _ => {
                let hw = gw / 2;
                let hh = gh / 2;
                fill_rect_rgb(bytes, width, height, x, y, hw + 1, hh + 1, ink);
                fill_rect_rgb(bytes, width, height, x + hw, y + hh, gw - hw, gh - hh, ink);
                fill_rect_rgb(bytes, width, height, x, y + gh - 3, 4, 3, ink);
            }
        }
        let gap = if rng.next_usize(5) == 0 { 11 } else { 5 };
        x += gw + gap;
    }
}

struct CountingExtractor {
    calls: AtomicUsize,
    payload: Option<ExtractedPayload>,
}

impl CountingExtractor {
    fn returning(payload: ExtractedPayload) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            payload: Some(payload),
        }
    }

    fn count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl PayloadExtractor for CountingExtractor {
    fn extract(&self, _image: &ImageView<'_>) -> Option<ExtractedPayload> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.payload
    }
}

#[test]
fn oklab_night_inverse_round_trips_within_2_levels_and_preserves_alpha() {
    // 1. Every single grayscale level 0..=255 round-trips within <= 2 levels.
    let ramp: Vec<u8> = (0u8..=255).collect();
    let gray = Gray8Image::from_vec(16, 16, ramp.clone()).unwrap();
    let once = apply_display_transform(
        &gray.as_image_view(),
        DisplayTransform::HuePreservingNightInverse,
    );
    let twice =
        apply_display_transform(&once.as_view(), DisplayTransform::HuePreservingNightInverse);
    let max_gray_err = ramp
        .iter()
        .zip(twice.bytes())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap();
    assert!(
        max_gray_err <= 2,
        "gray OKLab night inverse round-trip error {max_gray_err} exceeded 2 levels"
    );

    // 2. Document-relevant neutral and moderate-chroma RGB colors round-trip within <= 2 levels.
    let samples = [
        [255, 255, 255],
        [0, 0, 0],
        [244, 240, 232],
        [28, 30, 34],
        [128, 128, 128],
        [92, 122, 160],
        [164, 112, 98],
        [102, 146, 116],
        [168, 148, 96],
        [136, 108, 152],
    ];
    for rgb in samples {
        let inv = oklab_night_invert_rgb(rgb);
        let back = oklab_night_invert_rgb(inv);
        for ch in 0..3 {
            let diff = rgb[ch].abs_diff(back[ch]);
            assert!(
                diff <= 2,
                "RGB {rgb:?} -> {inv:?} -> {back:?} channel {ch} diff {diff} > 2"
            );
        }
    }

    // 3. RGBA alpha channel is preserved verbatim across transforms.
    let rgba = Rgba8Image::from_vec(
        2,
        2,
        vec![
            240, 230, 220, 123, 40, 50, 60, 200, 120, 140, 160, 77, 80, 90, 100, 255,
        ],
    )
    .unwrap();
    for tf in DisplayTransform::default_suite() {
        let out = apply_display_transform(&rgba.as_image_view(), tf);
        let alphas: Vec<u8> = out
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[3])
            .collect();
        assert_eq!(
            alphas,
            vec![123, 200, 77, 255],
            "alpha changed under {tf:?}"
        );
    }
}

#[test]
fn recovers_hue_preserving_night_inverted_and_rotated_page_with_high_ncc() {
    let (w, h) = (640u32, 800u32);
    let reference = synthetic_color_page(w, h, 0x3141);
    let ref_fp =
        PageFingerprint::compute(reference.as_view(), FingerprintProfile::standard()).unwrap();

    // Simulate involutive OKLab sRGB-luminance night mode + 9-degree capture rotation.
    let night = apply_display_transform(
        &reference.as_image_view(),
        DisplayTransform::HuePreservingNightInverse,
    );

    let cx = 0.5 * f64::from(w - 1);
    let cy = 0.5 * f64::from(h - 1);
    let (s, c) = 9.0f64.to_radians().sin_cos();
    let t0 = oximatch::Homography::from_array([1.0, 0.0, -cx, 0.0, 1.0, -cy, 0.0, 0.0, 1.0]);
    let rot = oximatch::Homography::from_array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]);
    let t1 = oximatch::Homography::from_array([1.0, 0.0, cx, 0.0, 1.0, cy, 0.0, 0.0, 1.0]);
    let q_to_r = t1.compose(&rot).compose(&t0);
    let r_to_q = q_to_r.inverse().unwrap();
    let suspect_bytes =
        oximatch::warp_perspective_rgb8(night.bytes(), w, h, w, h, &r_to_q, [14, 14, 16]).unwrap();
    let suspect = Rgb8Image::from_vec(w, h, suspect_bytes).unwrap();

    let expected = ExtractedPayload {
        payload: 0x0012_3456_789a_bcde,
        schema: 0b0001,
        corrected_bits: 2,
    };
    let extractor = CountingExtractor::returning(expected);
    let pipeline = InvestigationPipeline::with_defaults();

    let start = Instant::now();
    let report = pipeline
        .investigate(
            &suspect.as_image_view(),
            &reference.as_image_view(),
            Some(&ref_fp.as_ref()),
            &extractor,
        )
        .unwrap();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    match report.outcome {
        InvestigationOutcome::Matched {
            payload,
            schema,
            corrected_bits,
            content_ncc,
            content_cosine,
            transform,
            inliers,
            mean_reprojection_error_px,
        } => {
            eprintln!(
                "[investigate] night+rot9deg: transform={transform:?} ncc={content_ncc:.4} cosine={content_cosine:.4} inliers={inliers} reproj={mean_reprojection_error_px:.3}px time={elapsed_ms:.1}ms"
            );
            assert_eq!(payload, expected.payload);
            assert_eq!(schema, expected.schema);
            assert_eq!(corrected_bits, expected.corrected_bits);
            assert_eq!(transform, DisplayTransform::HuePreservingNightInverse);
            assert!(
                content_ncc >= 0.90,
                "expected NCC >= 0.90 on night-inverted page, got {content_ncc:.4}"
            );
            assert!(
                content_cosine >= 0.90,
                "expected cosine >= 0.90 on night-inverted page, got {content_cosine:.4}"
            );
            assert!(inliers >= 12);
            assert!(mean_reprojection_error_px <= 2.0);
        }
        other => panic!("expected Matched outcome on night-inverted page, got {other:?}"),
    }

    // Original arm must NOT have invoked extractor before night-mode reversal.
    assert_eq!(extractor.count(), 1);
    assert!(!report.attempts[0].extractor_invoked);
}

#[test]
fn recovers_rgb_invert_sepia_and_dim_contrast_pages() {
    let (w, h) = (640u32, 800u32);
    let reference = synthetic_color_page(w, h, 0x2718);
    let ref_fp =
        PageFingerprint::compute(reference.as_view(), FingerprintProfile::standard()).unwrap();
    let pipeline = InvestigationPipeline::with_defaults();

    // 1. Naive RGB invert
    let rgb_inv = apply_display_transform(&reference.as_image_view(), DisplayTransform::RgbInvert);
    let r_inv = pipeline
        .investigate(
            &rgb_inv.as_view(),
            &reference.as_image_view(),
            Some(&ref_fp.as_ref()),
            &NoopPayloadExtractor,
        )
        .unwrap();
    match r_inv.outcome {
        InvestigationOutcome::ContentMatchedNoPayload {
            content_ncc,
            content_cosine,
            ..
        } => {
            assert!(content_ncc >= 0.90, "rgb invert ncc={content_ncc:.4}");
            assert!(
                content_cosine >= 0.90,
                "rgb invert cosine={content_cosine:.4}"
            );
        }
        other => panic!("expected ContentMatchedNoPayload for rgb invert, got {other:?}"),
    }

    // 2. Strong warm sepia paper cast
    let mut sepia_bytes = Vec::with_capacity(reference.bytes().len());
    for px in reference.bytes().as_chunks::<3>().0 {
        let r = (f64::from(px[0]) * 0.85 + 34.0).clamp(0.0, 255.0) as u8;
        let g = (f64::from(px[1]) * 0.76 + 30.0).clamp(0.0, 255.0) as u8;
        let b = (f64::from(px[2]) * 0.60 + 24.0).clamp(0.0, 255.0) as u8;
        sepia_bytes.extend_from_slice(&[r, g, b]);
    }
    let sepia_img = Rgb8Image::from_vec(w, h, sepia_bytes).unwrap();
    let sepia_norm = apply_display_transform(
        &sepia_img.as_image_view(),
        DisplayTransform::SepiaPaperNormalize,
    );
    let sepia_fp =
        PageFingerprint::compute(sepia_norm.as_view(), FingerprintProfile::standard()).unwrap();
    let sepia_ncc = sepia_fp.as_ref().ncc_coarse(&ref_fp.as_ref());
    assert!(
        sepia_ncc >= 0.90,
        "SepiaPaperNormalize NCC {sepia_ncc:.4} < 0.90"
    );

    // 3. Dim low-contrast capture
    let mut dim_bytes = Vec::with_capacity(reference.bytes().len());
    for &c in reference.bytes() {
        dim_bytes.push((f64::from(c) * 0.35 + 45.0).round().clamp(0.0, 255.0) as u8);
    }
    let dim_img = Rgb8Image::from_vec(w, h, dim_bytes).unwrap();
    let stretched =
        apply_display_transform(&dim_img.as_image_view(), DisplayTransform::ContrastStretch);
    let stretch_fp =
        PageFingerprint::compute(stretched.as_view(), FingerprintProfile::standard()).unwrap();
    let stretch_ncc = stretch_fp.as_ref().ncc_coarse(&ref_fp.as_ref());
    assert!(
        stretch_ncc >= 0.90,
        "ContrastStretch NCC {stretch_ncc:.4} < 0.90"
    );
}

#[test]
fn fails_closed_on_unrelated_pages_and_never_invokes_extractor_below_ncc() {
    let (w, h) = (640u32, 800u32);
    let page_a = synthetic_color_page(w, h, 0xaaaa);
    let page_b = synthetic_color_page(w, h, 0xbbbb);

    let extractor = CountingExtractor::returning(ExtractedPayload {
        payload: 0xdead_beef,
        schema: 1,
        corrected_bits: 0,
    });
    let pipeline = InvestigationPipeline::with_defaults();

    // 1. Completely unrelated page -> Unaligned, extractor invoked 0 times.
    let report = pipeline
        .investigate(
            &page_b.as_image_view(),
            &page_a.as_image_view(),
            None,
            &extractor,
        )
        .unwrap();
    assert_eq!(report.outcome, InvestigationOutcome::Unaligned);
    assert_eq!(extractor.count(), 0);
    assert!(report.attempts.iter().all(|a| !a.extractor_invoked));

    // 2. Same geometry but content threshold set unrealistically high -> ContentNotVerified,
    //    extractor still invoked 0 times!
    let mut perturbed = page_a.bytes().to_vec();
    for (i, b) in perturbed.iter_mut().enumerate() {
        if i.is_multiple_of(3) {
            *b = b.saturating_sub(35);
        }
    }
    let perturbed_img = Rgb8Image::from_vec(w, h, perturbed).unwrap();
    let strict_cfg = InvestigationConfig {
        transforms: vec![DisplayTransform::Original],
        min_content_ncc: 0.999_999,
        ..InvestigationConfig::default()
    };
    let strict_pipeline = InvestigationPipeline::new(strict_cfg).unwrap();
    let report_strict = strict_pipeline
        .investigate(
            &perturbed_img.as_image_view(),
            &page_a.as_image_view(),
            None,
            &extractor,
        )
        .unwrap();
    assert!(matches!(
        report_strict.outcome,
        InvestigationOutcome::ContentNotVerified { .. }
    ));
    assert_eq!(extractor.count(), 0);

    // 3. Validation errors: profile mismatch & invalid config.
    let prefilter_fp =
        PageFingerprint::compute(page_a.as_view(), FingerprintProfile::with_prefilter()).unwrap();
    assert_eq!(
        pipeline.investigate(
            &page_a.as_image_view(),
            &page_a.as_image_view(),
            Some(&prefilter_fp.as_ref()),
            &NoopPayloadExtractor,
        ),
        Err(InvestigateError::FingerprintProfileMismatch)
    );

    let bad_cfg = InvestigationConfig {
        transforms: Vec::new(),
        ..InvestigationConfig::default()
    };
    assert!(matches!(
        InvestigationPipeline::new(bad_cfg),
        Err(InvestigateError::InvalidConfig(_))
    ));
}

#[test]
fn recovers_external_pure_oklab_lightness_inverted_page_with_high_ncc() {
    let (w, h) = (640u32, 800u32);
    let reference = synthetic_color_page(w, h, 0x6283);
    let ref_fp =
        PageFingerprint::compute(reference.as_view(), FingerprintProfile::standard()).unwrap();

    // Simulate an external reader inverting raw OKLab L' = 1.0 - L directly.
    let mut external_dark = Vec::with_capacity(reference.bytes().len());
    for px in reference.bytes().as_chunks::<3>().0 {
        let to_lin = |v: u8| {
            let c = f64::from(v) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let to_srgb = |c: f64| {
            let cl = c.clamp(0.0, 1.0);
            let s = if cl <= 0.003_130_8 {
                12.92 * cl
            } else {
                1.055 * cl.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0).round().clamp(0.0, 255.0) as u8
        };
        let (r, g, b) = (to_lin(px[0]), to_lin(px[1]), to_lin(px[2]));
        let l = (0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b).cbrt();
        let m = (0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b).cbrt();
        let s = (0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b).cbrt();
        let ok_l = 0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s;
        let ok_a = 1.977_998_495_1 * l - 2.428_592_205_0 * m + 0.450_593_709_9 * s;
        let ok_b = 0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766_0 * s;

        let inv_l = (1.0 - ok_l).clamp(0.0, 1.0);
        let l_ = (inv_l + 0.396_337_777_4 * ok_a + 0.215_803_757_3 * ok_b).powi(3);
        let m_ = (inv_l - 0.105_561_345_8 * ok_a - 0.063_854_172_8 * ok_b).powi(3);
        let s_ = (inv_l - 0.089_484_177_5 * ok_a - 1.291_485_548_0 * ok_b).powi(3);
        let nr = 4.076_741_662_1 * l_ - 3.307_711_591_3 * m_ + 0.230_969_929_2 * s_;
        let ng = -1.268_438_004_6 * l_ + 2.609_757_401_1 * m_ - 0.341_319_396_5 * s_;
        let nb = -0.004_196_086_3 * l_ - 0.703_418_614_7 * m_ + 1.707_614_701_0 * s_;
        external_dark.extend_from_slice(&[to_srgb(nr), to_srgb(ng), to_srgb(nb)]);
    }
    let dark_img = Rgb8Image::from_vec(w, h, external_dark).unwrap();

    let pipeline = InvestigationPipeline::with_defaults();
    let report = pipeline
        .investigate(
            &dark_img.as_image_view(),
            &reference.as_image_view(),
            Some(&ref_fp.as_ref()),
            &NoopPayloadExtractor,
        )
        .unwrap();
    match report.outcome {
        InvestigationOutcome::ContentMatchedNoPayload {
            content_ncc,
            content_cosine,
            ..
        } => {
            eprintln!(
                "[investigate] external pure-OKLab L\'=1-L: ncc={content_ncc:.4} cosine={content_cosine:.4}"
            );
            assert!(
                content_ncc >= 0.90,
                "expected NCC >= 0.90 on external pure-OKLab dark page, got {content_ncc:.4}"
            );
            assert!(
                content_cosine >= 0.90,
                "expected cosine >= 0.90 on external pure-OKLab dark page, got {content_cosine:.4}"
            );
        }
        other => panic!("expected ContentMatchedNoPayload, got {other:?}"),
    }
}

#[test]
fn rejects_duplicate_transforms_and_preserves_suspect_format_on_mixed_inputs() {
    let dup_cfg = InvestigationConfig {
        transforms: vec![
            DisplayTransform::Original,
            DisplayTransform::HuePreservingNightInverse,
            DisplayTransform::Original,
        ],
        ..InvestigationConfig::default()
    };
    assert!(matches!(
        InvestigationPipeline::new(dup_cfg),
        Err(InvestigateError::InvalidConfig(_))
    ));

    // Verify mixed-format investigation (Rgb8 suspect vs Gray8 reference) passes Rgb8
    // to PayloadExtractor while succeeding with high NCC.
    let (w, h) = (320u32, 400u32);
    let suspect_rgb = synthetic_color_page(w, h, 0x9001);
    let gray_bytes = oximatch::rgb8_to_gray8(suspect_rgb.bytes(), w, h);
    let reference_gray = Gray8Image::from_vec(w, h, gray_bytes).unwrap();

    struct FormatCheckExtractor {
        seen_rgb8: AtomicUsize,
    }
    impl PayloadExtractor for FormatCheckExtractor {
        fn extract(&self, image: &ImageView<'_>) -> Option<ExtractedPayload> {
            assert_eq!(image.format(), oxiseal::pixel::PixelFormat::Rgb8);
            self.seen_rgb8.fetch_add(1, Ordering::SeqCst);
            Some(ExtractedPayload {
                payload: 42,
                schema: 1,
                corrected_bits: 0,
            })
        }
    }

    let extractor = FormatCheckExtractor {
        seen_rgb8: AtomicUsize::new(0),
    };
    let pipeline = InvestigationPipeline::new(InvestigationConfig {
        transforms: vec![DisplayTransform::Original],
        ..InvestigationConfig::default()
    })
    .unwrap();
    let report = pipeline
        .investigate(
            &suspect_rgb.as_image_view(),
            &reference_gray.as_image_view(),
            None,
            &extractor,
        )
        .unwrap();
    assert!(matches!(
        report.outcome,
        InvestigationOutcome::Matched { payload: 42, .. }
    ));
    assert_eq!(extractor.seen_rgb8.load(Ordering::SeqCst), 1);
}

#[cfg(all(feature = "watermark", feature = "investigate"))]
#[test]
fn watermark_payload_extractor_bridge_runs_only_when_content_verifies() {
    use oxiseal::investigate::WatermarkPayloadExtractor;
    use oxiseal::pixel::PixelBuffer;
    use oxiseal::watermark::{DecodedWatermark, WatermarkEngine, WatermarkError};

    struct MockWatermarkEngine {
        calls: AtomicUsize,
        result: Result<DecodedWatermark, &'static str>,
    }

    impl WatermarkEngine for MockWatermarkEngine {
        fn scheme_id(&self) -> &str {
            "mock-watermark"
        }

        fn embed(
            &self,
            _image: &ImageView<'_>,
            _payload: u64,
        ) -> Result<PixelBuffer, WatermarkError> {
            Err(WatermarkError::InvalidConfig("not used in test".into()))
        }

        fn extract(&self, _image: &ImageView<'_>) -> Result<DecodedWatermark, WatermarkError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match &self.result {
                Ok(decoded) => Ok(decoded.clone()),
                Err(msg) => Err(WatermarkError::InvalidConfig((*msg).to_string())),
            }
        }
    }

    let (w, h) = (320u32, 400u32);
    let page_a = synthetic_color_page(w, h, 0x7711);
    let page_b = synthetic_color_page(w, h, 0x8822);
    let pipeline = InvestigationPipeline::new(InvestigationConfig {
        transforms: vec![DisplayTransform::Original],
        ..InvestigationConfig::default()
    })
    .unwrap();

    // 1. Matching content drives WatermarkPayloadExtractor end to end.
    let ok_engine = MockWatermarkEngine {
        calls: AtomicUsize::new(0),
        result: Ok(DecodedWatermark {
            payload: 0x00ab_cdef_0123_4567,
            schema: 0b0001,
            corrected_bits: 3,
            scheme: "mock-watermark".to_string(),
        }),
    };
    let bridge = WatermarkPayloadExtractor(&ok_engine);
    let matched = pipeline
        .investigate(
            &page_a.as_image_view(),
            &page_a.as_image_view(),
            None,
            &bridge,
        )
        .unwrap();
    assert!(matches!(
        matched.outcome,
        InvestigationOutcome::Matched {
            payload: 0x00ab_cdef_0123_4567,
            schema: 0b0001,
            corrected_bits: 3,
            ..
        }
    ));
    assert_eq!(ok_engine.calls.load(Ordering::SeqCst), 1);

    // 2. Unrelated content skips WatermarkPayloadExtractor completely (0 calls).
    let skipped = pipeline
        .investigate(
            &page_b.as_image_view(),
            &page_a.as_image_view(),
            None,
            &bridge,
        )
        .unwrap();
    assert_eq!(skipped.outcome, InvestigationOutcome::Unaligned);
    assert_eq!(ok_engine.calls.load(Ordering::SeqCst), 1);

    // 3. Extraction error maps cleanly to None -> ContentMatchedNoPayload.
    let err_engine = MockWatermarkEngine {
        calls: AtomicUsize::new(0),
        result: Err("no watermark present"),
    };
    let err_bridge = WatermarkPayloadExtractor(&err_engine);
    let no_payload = pipeline
        .investigate(
            &page_a.as_image_view(),
            &page_a.as_image_view(),
            None,
            &err_bridge,
        )
        .unwrap();
    assert!(matches!(
        no_payload.outcome,
        InvestigationOutcome::ContentMatchedNoPayload { .. }
    ));
    assert_eq!(err_engine.calls.load(Ordering::SeqCst), 1);
}
