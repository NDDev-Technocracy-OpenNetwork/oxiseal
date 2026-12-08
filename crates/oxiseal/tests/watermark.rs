#![forbid(unsafe_code)]
#![cfg(feature = "watermark")]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use oxibch::{Bch5Codec, DEFAULT_SCHEMA, MAX_PAYLOAD_61};
use oxiseal::pixel::{Gray8Image, ImageView, PixelBuffer, PixelFormat, Rgb8Image, Rgba8Image};
use oxiseal::watermark::{
    DecodedWatermark, MarginPlacement, MarginStampConfig, MarginStamper, NormalizedCropBox,
    OrtRuntimeConfig, TRUSTMARK_P_DECODER_SHA256, TRUSTMARK_P_ENCODER_SHA256,
    TRUSTMARK_P_SCHEME_ID, TrustMarkConfig, TrustMarkEngine, WatermarkEngine, WatermarkError,
    verify_model_file,
};
use sha2::{Digest, Sha256};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("oxiseal-{prefix}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Builds a minimal spec-compliant TrueType font in memory supporting space (`U+0020`),
/// printable ASCII (`U+0021..=U+007E`), and Cyrillic/Kazakh (`U+0400..=U+04FF`) glyphs.
fn build_synthetic_utf8_ttf() -> Vec<u8> {
    fn push_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    fn push_i16(buf: &mut Vec<u8>, v: i16) {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    fn checksum(data: &[u8]) -> u32 {
        let mut sum = 0u32;
        for chunk in data.chunks(4) {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            sum = sum.wrapping_add(u32::from_be_bytes(word));
        }
        sum
    }

    // 1. glyf: glyph 0 (.notdef empty), glyph 1 (space empty), glyph 2 (filled box contour).
    let mut glyf = Vec::new();
    push_i16(&mut glyf, 1); // numberOfContours
    push_i16(&mut glyf, 80); // xMin
    push_i16(&mut glyf, 100); // yMin
    push_i16(&mut glyf, 520); // xMax
    push_i16(&mut glyf, 720); // yMax
    push_u16(&mut glyf, 3); // endPtsOfContours[0] = 3 (4 points)
    push_u16(&mut glyf, 0); // instructionLength
    glyf.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]); // 4 on-curve points, 16-bit deltas
    // Clockwise outer contour: (80,100) -> (80,720) -> (520,720) -> (520,100)
    push_i16(&mut glyf, 80); // dx0
    push_i16(&mut glyf, 0); // dx1
    push_i16(&mut glyf, 440); // dx2
    push_i16(&mut glyf, 0); // dx3
    push_i16(&mut glyf, 100); // dy0
    push_i16(&mut glyf, 620); // dy1
    push_i16(&mut glyf, 0); // dy2
    push_i16(&mut glyf, -620); // dy3
    while glyf.len() % 4 != 0 {
        glyf.push(0);
    }
    let glyf_len = glyf.len() as u32;

    // 2. loca (32-bit offsets, numGlyphs + 1 = 4 entries).
    let mut loca = Vec::new();
    push_u32(&mut loca, 0); // glyph 0: [0..0)
    push_u32(&mut loca, 0); // glyph 1: [0..0)
    push_u32(&mut loca, 0); // glyph 2: [0..glyf_len)
    push_u32(&mut loca, glyf_len);

    // 3. cmap (platform 3 encoding 1, Format 4 covering ASCII + Cyrillic/Kazakh).
    let ascii_count: usize = (0x007E - 0x0021) + 1; // 94
    let cyr_count: usize = (0x04FF - 0x0400) + 1; // 256
    let seg_count: u16 = 4;
    let seg_count_x2 = seg_count * 2;
    let mut subtable = Vec::new();
    push_u16(&mut subtable, 4); // format
    let subtable_len = 14 + 4 * usize::from(seg_count_x2) + 2 + 2 * (ascii_count + cyr_count);
    push_u16(&mut subtable, subtable_len as u16); // length
    push_u16(&mut subtable, 0); // language
    push_u16(&mut subtable, seg_count_x2);
    push_u16(&mut subtable, 8); // searchRange = 2 * 2^floor(log2(4))
    push_u16(&mut subtable, 2); // entrySelector = log2(4)
    push_u16(&mut subtable, 0); // rangeShift
    // endCode
    for v in [0x0020u16, 0x007E, 0x04FF, 0xFFFF] {
        push_u16(&mut subtable, v);
    }
    push_u16(&mut subtable, 0); // reservedPad
    // startCode
    for v in [0x0020u16, 0x0021, 0x0400, 0xFFFF] {
        push_u16(&mut subtable, v);
    }
    // idDelta
    push_i16(&mut subtable, 1 - 0x0020); // 0x0020 -> glyph 1
    push_i16(&mut subtable, 0); // uses glyphIdArray
    push_i16(&mut subtable, 0); // uses glyphIdArray
    push_i16(&mut subtable, 1); // 0xFFFF -> glyph 0
    // idRangeOffset
    push_u16(&mut subtable, 0); // seg 0
    push_u16(&mut subtable, (seg_count - 1) * 2); // seg 1 -> start of glyphIdArray
    push_u16(
        &mut subtable,
        (seg_count - 2) * 2 + (ascii_count as u16) * 2,
    ); // seg 2
    push_u16(&mut subtable, 0); // seg 3
    // glyphIdArray: every ASCII and Cyrillic/Kazakh visible codepoint maps to glyph 2.
    for _ in 0..(ascii_count + cyr_count) {
        push_u16(&mut subtable, 2);
    }
    assert_eq!(subtable.len(), subtable_len);

    let mut cmap = Vec::new();
    push_u16(&mut cmap, 0); // version
    push_u16(&mut cmap, 1); // numTables
    push_u16(&mut cmap, 3); // platformID (Windows)
    push_u16(&mut cmap, 1); // encodingID (Unicode BMP)
    push_u32(&mut cmap, 12); // offset to subtable
    cmap.extend_from_slice(&subtable);

    // 4. head (54 bytes).
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // version
    head[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // fontRevision
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head[16..18].copy_from_slice(&0x000Bu16.to_be_bytes()); // flags
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    head[36..38].copy_from_slice(&0i16.to_be_bytes()); // xMin
    head[38..40].copy_from_slice(&0i16.to_be_bytes()); // yMin
    head[40..42].copy_from_slice(&600i16.to_be_bytes()); // xMax
    head[42..44].copy_from_slice(&800i16.to_be_bytes()); // yMax
    head[46..48].copy_from_slice(&8u16.to_be_bytes()); // lowestRecPPEM
    head[48..50].copy_from_slice(&2i16.to_be_bytes()); // fontDirectionHint
    head[50..52].copy_from_slice(&1i16.to_be_bytes()); // indexToLocFormat (32-bit)

    // 5. hhea (36 bytes).
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascent
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descent
    hhea[8..10].copy_from_slice(&0i16.to_be_bytes()); // lineGap
    hhea[10..12].copy_from_slice(&600u16.to_be_bytes()); // advanceWidthMax
    hhea[34..36].copy_from_slice(&3u16.to_be_bytes()); // numberOfHMetrics

    // 6. hmtx (3 longHorMetric entries).
    let mut hmtx = Vec::new();
    for (adv, lsb) in [(500u16, 0i16), (300, 0), (600, 80)] {
        push_u16(&mut hmtx, adv);
        push_i16(&mut hmtx, lsb);
    }

    // 7. maxp (32 bytes, version 1.0).
    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&3u16.to_be_bytes()); // numGlyphs
    maxp[6..8].copy_from_slice(&4u16.to_be_bytes()); // maxPoints
    maxp[8..10].copy_from_slice(&1u16.to_be_bytes()); // maxContours

    // Assemble SFNT directory in sorted tag order.
    let tables: [([u8; 4], Vec<u8>); 7] = [
        (*b"cmap", cmap),
        (*b"glyf", glyf),
        (*b"head", head),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"maxp", maxp),
    ];

    let num_tables = tables.len() as u16;
    let mut font = Vec::new();
    push_u32(&mut font, 0x0001_0000); // sfntVersion
    push_u16(&mut font, num_tables);
    push_u16(&mut font, 64); // searchRange
    push_u16(&mut font, 2); // entrySelector
    push_u16(&mut font, 48); // rangeShift

    let mut offset = 12 + usize::from(num_tables) * 16;
    for (tag, data) in &tables {
        font.extend_from_slice(tag);
        push_u32(&mut font, checksum(data));
        push_u32(&mut font, offset as u32);
        push_u32(&mut font, data.len() as u32);
        offset += (data.len() + 3) & !3;
    }

    for (_, data) in &tables {
        font.extend_from_slice(data);
        while font.len() % 4 != 0 {
            font.push(0);
        }
    }

    font
}

#[test]
fn sha256_weight_verification_fails_closed_on_missing_tampered_and_bad_hex() {
    let dir = TempDirGuard::new("weights");
    let encoder_path = dir.path.join("encoder_P.onnx");
    let decoder_path = dir.path.join("decoder_P.onnx");
    let enc_bytes = b"synthetic encoder model bytes for digest test";
    let dec_bytes = b"synthetic decoder model bytes for digest test";
    std::fs::write(&encoder_path, enc_bytes).unwrap();
    std::fs::write(&decoder_path, dec_bytes).unwrap();

    let enc_sha = hex::encode(Sha256::digest(enc_bytes));
    let dec_sha = hex::encode(Sha256::digest(dec_bytes));

    // Exact match succeeds (lowercase and uppercase hex accepted).
    let got_enc = verify_model_file("encoder", &encoder_path, &enc_sha).unwrap();
    assert_eq!(hex::encode(got_enc), enc_sha);
    let got_upper =
        verify_model_file("decoder", &decoder_path, &dec_sha.to_ascii_uppercase()).unwrap();
    assert_eq!(hex::encode(got_upper), dec_sha);

    // Missing artifact fails closed before ORT loading.
    let missing_path = dir.path.join("missing.onnx");
    assert!(matches!(
        verify_model_file("encoder", &missing_path, &enc_sha),
        Err(WatermarkError::MissingArtifact {
            label: "encoder",
            ..
        })
    ));

    // Malformed expected digest rejected cleanly.
    assert!(matches!(
        verify_model_file("encoder", &encoder_path, "not-a-hex-digest"),
        Err(WatermarkError::InvalidConfig(_))
    ));

    // Tampered file fails closed in TrustMarkEngine::new before touching libonnxruntime.
    let mut cfg = TrustMarkConfig::new(&encoder_path, &decoder_path);
    cfg.expected_encoder_sha256 = enc_sha;
    cfg.expected_decoder_sha256 = dec_sha;

    // Flip 1 byte in encoder weights on disk.
    let mut tampered = enc_bytes.to_vec();
    tampered[0] ^= 0x01;
    std::fs::write(&encoder_path, &tampered).unwrap();
    assert!(matches!(
        TrustMarkEngine::new(cfg.clone()),
        Err(WatermarkError::WeightDigestMismatch {
            label: "encoder",
            ..
        })
    ));

    // Restore encoder and tamper decoder weights: must reject decoder before ORT load.
    std::fs::write(&encoder_path, enc_bytes).unwrap();
    let mut tampered_dec = dec_bytes.to_vec();
    tampered_dec[0] ^= 0x01;
    std::fs::write(&decoder_path, &tampered_dec).unwrap();
    assert!(matches!(
        TrustMarkEngine::new(cfg),
        Err(WatermarkError::WeightDigestMismatch {
            label: "decoder",
            ..
        })
    ));
}

#[test]
fn trustmark_config_and_runtime_bounds_enforce_invariants() {
    let cfg = TrustMarkConfig::new("encoder_P.onnx", "decoder_P.onnx");
    assert_eq!(cfg.expected_encoder_sha256, TRUSTMARK_P_ENCODER_SHA256);
    assert_eq!(cfg.expected_decoder_sha256, TRUSTMARK_P_DECODER_SHA256);
    assert_eq!(cfg.strength, 1.0);
    assert_eq!(cfg.schema, DEFAULT_SCHEMA);
    assert!(!cfg.strict_schema);
    assert_eq!(cfg.runtime, OrtRuntimeConfig::default());
    assert_eq!(cfg.runtime.intra_op_num_threads, 1);
    assert_eq!(cfg.runtime.inter_op_num_threads, 1);
    assert!(!cfg.runtime.enable_cpu_mem_arena);
    assert!(!cfg.runtime.enable_mem_pattern);
    assert_eq!(cfg.runtime.max_concurrent_inferences, 2);
    cfg.validate().unwrap();

    for bad_runtime in [
        OrtRuntimeConfig {
            intra_op_num_threads: 0,
            ..OrtRuntimeConfig::default()
        },
        OrtRuntimeConfig {
            inter_op_num_threads: 0,
            ..OrtRuntimeConfig::default()
        },
        OrtRuntimeConfig {
            max_concurrent_inferences: 0,
            ..OrtRuntimeConfig::default()
        },
    ] {
        assert!(matches!(
            bad_runtime.validate(),
            Err(WatermarkError::InvalidConfig(_))
        ));
    }

    for bad_strength in [0.0, 0.09, 2.01, f32::NAN, f32::INFINITY] {
        let mut bad = cfg.clone();
        bad.strength = bad_strength;
        assert!(matches!(
            bad.validate(),
            Err(WatermarkError::InvalidConfig(_))
        ));
    }

    let mut bad_schema = cfg.clone();
    bad_schema.schema = 16;
    assert!(matches!(
        bad_schema.validate(),
        Err(WatermarkError::InvalidConfig(_))
    ));
}

/// Pure-Rust swappable mock engine verifying `WatermarkEngine` trait object safety,
/// `Send + Sync`, RGBA alpha preservation, Gray8 promotion, and `oxibch::Bch5Codec` wiring.
struct BitplaneTestEngine {
    codec: Bch5Codec,
}

impl WatermarkEngine for BitplaneTestEngine {
    fn scheme_id(&self) -> &str {
        "test-lsb-bch5"
    }

    fn embed(&self, image: &ImageView<'_>, payload: u64) -> Result<PixelBuffer, WatermarkError> {
        let bits = self.codec.encode(payload)?;
        let out_fmt = match image.format() {
            PixelFormat::Rgba8 => PixelFormat::Rgba8,
            PixelFormat::Rgb8 | PixelFormat::Gray8 => PixelFormat::Rgb8,
        };
        let mut bytes = Vec::with_capacity(
            (image.width() as usize) * (image.height() as usize) * out_fmt.channels(),
        );
        for row in image.rows() {
            match image.format() {
                PixelFormat::Rgb8 | PixelFormat::Rgba8 => bytes.extend_from_slice(row),
                PixelFormat::Gray8 => {
                    for &g in row {
                        bytes.extend_from_slice(&[g, g, g]);
                    }
                }
            }
        }
        let step = out_fmt.channels();
        for (i, &bit) in bits.iter().enumerate() {
            let slot = i * step;
            bytes[slot] = (bytes[slot] & !1) | bit;
        }
        Ok(PixelBuffer::new_packed(
            bytes,
            image.width(),
            image.height(),
            out_fmt,
        )?)
    }

    fn extract(&self, image: &ImageView<'_>) -> Result<DecodedWatermark, WatermarkError> {
        let mut bits = [0u8; oxibch::CODEWORD_BITS];
        let step = image.format().channels();
        let mut idx = 0usize;
        'outer: for row in image.rows() {
            for px in row.chunks_exact(step) {
                bits[idx] = px[0] & 1;
                idx += 1;
                if idx == bits.len() {
                    break 'outer;
                }
            }
        }
        let decoded = self.codec.decode(&bits)?;
        Ok(DecodedWatermark {
            payload: decoded.payload,
            schema: decoded.schema,
            corrected_bits: decoded.corrected_bits,
            scheme: self.scheme_id().to_owned(),
        })
    }
}

#[test]
fn swappable_watermark_engine_trait_round_trips_bch5_and_preserves_alpha() {
    let engine: Arc<dyn WatermarkEngine> = Arc::new(BitplaneTestEngine {
        codec: Bch5Codec::new(),
    });
    assert_eq!(engine.scheme_id(), "test-lsb-bch5");

    let payload = 0x0abc_def1_2345_6789 & MAX_PAYLOAD_61;
    let rgba = Rgba8Image::new_filled(16, 16, [120, 140, 160, 199]).unwrap();
    let mut marked = engine.embed(&rgba.as_image_view(), payload).unwrap();
    assert_eq!(marked.format(), PixelFormat::Rgba8);
    assert!(
        marked
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 199)
    );

    // Flip 5 bits in the embedded codeword to prove oxibch error recovery through the trait.
    for bit_idx in [0usize, 17, 55, 72, 99] {
        marked.bytes_mut()[bit_idx * 4] ^= 1;
    }
    let decoded = engine.extract(&marked.as_view()).unwrap();
    assert_eq!(decoded.payload, payload);
    assert_eq!(decoded.schema, DEFAULT_SCHEMA);
    assert_eq!(decoded.corrected_bits, 5);
    assert_eq!(decoded.scheme, "test-lsb-bch5");

    // 61-bit overflow rejected fail-closed.
    assert!(matches!(
        engine.embed(&rgba.as_image_view(), MAX_PAYLOAD_61 + 1),
        Err(WatermarkError::Bch(oxibch::BchError::PayloadOutOfRange))
    ));
}

#[test]
fn margin_stamp_renders_utf8_cyrillic_kazakh_latin_with_subtle_adaptive_opacity() {
    let font_bytes = build_synthetic_utf8_ttf();
    let stamper = MarginStamper::from_font_bytes(&font_bytes).unwrap();
    let text = "ID-42 Қазақстан ӘӨҮҰҚҒҺІ";

    // Light paper (RGBA): dark ink at 2.5% opacity (~6/255 delta), alpha preserved verbatim.
    let light_rgba = Rgba8Image::new_filled(480, 120, [255, 255, 255, 173]).unwrap();
    let cfg = MarginStampConfig::new(text);
    let stamped_light = stamper.stamp(&light_rgba.as_image_view(), &cfg).unwrap();
    assert_eq!(stamped_light.format(), PixelFormat::Rgba8);
    let mut changed_light = 0usize;
    let mut max_delta_light = 0u8;
    for px in stamped_light.bytes().as_chunks::<4>().0 {
        assert_eq!(px[3], 173);
        let delta = 255 - px[0];
        if delta > 0 {
            changed_light += 1;
            max_delta_light = max_delta_light.max(delta);
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
        }
    }
    assert!(changed_light > 100);
    // 2.5% of 255 = 6.375 -> 6 (strictly within 2-3% band).
    assert!(
        (5..=8).contains(&max_delta_light),
        "delta={max_delta_light}"
    );

    // Dark/inverted background (Gray8): light ink at 2.5% opacity (~6/255 brightening).
    let dark_gray = Gray8Image::new_filled(480, 120, [0]).unwrap();
    let stamped_dark = stamper.stamp(&dark_gray.as_image_view(), &cfg).unwrap();
    assert_eq!(stamped_dark.format(), PixelFormat::Gray8);
    let max_delta_dark = *stamped_dark.bytes().iter().max().unwrap();
    assert!((5..=8).contains(&max_delta_dark), "delta={max_delta_dark}");
}

#[test]
fn margin_stamp_respects_crop_box_without_touching_content_pixels() {
    let font_bytes = build_synthetic_utf8_ttf();
    let stamper = MarginStamper::from_font_bytes(&font_bytes).unwrap();

    let width = 640u32;
    let height = 480u32;
    let crop_box = NormalizedCropBox::new(0.10, 0.08, 0.90, 0.92).unwrap();
    let (cl, ct, cr, cb_y) = crop_box.to_pixel_bounds(width, height);

    let placements = [
        MarginPlacement::SafeOuterMargin,
        MarginPlacement::TopLeft,
        MarginPlacement::TopRight,
        MarginPlacement::BottomLeft,
        MarginPlacement::BottomRight,
        MarginPlacement::BottomCenter,
    ];

    for placement in placements {
        let mut buf = Rgb8Image::new_filled(width, height, [245, 242, 236])
            .unwrap()
            .into_buffer();
        let mut cfg = MarginStampConfig::new("ID-42 Қазақстан ӘӨҮҰҚҒҺІ");
        cfg.placement = placement;
        cfg.crop_box = Some(crop_box);

        let bounds = stamper.stamp_in_place(&mut buf, &cfg).unwrap();
        assert!(
            bounds.drawn_pixels > 0,
            "expected drawn pixels for placement {placement:?}"
        );

        // Verify zero pixels inside crop_box were modified.
        let view = buf.as_view();
        for y in ct..cb_y {
            let row = view.row(y).unwrap();
            for x in cl..cr {
                let i = (x as usize) * 3;
                assert_eq!(
                    &row[i..i + 3],
                    &[245, 242, 236],
                    "pixel ({x}, {y}) inside crop_box modified for {placement:?}"
                );
            }
        }
    }

    // Top-only outer margin: SafeOuterMargin must stay strictly in y < ct.
    let top_only = NormalizedCropBox::new(0.0, 0.15, 1.0, 1.0).unwrap();
    let (_, top_ct, _, _) = top_only.to_pixel_bounds(width, height);
    let mut top_buf = Rgb8Image::new_filled(width, height, [250, 250, 250])
        .unwrap()
        .into_buffer();
    let mut top_cfg = MarginStampConfig::new("ID-99 ӘӨҮҰ");
    top_cfg.crop_box = Some(top_only);
    let top_bounds = stamper.stamp_in_place(&mut top_buf, &top_cfg).unwrap();
    assert!(top_bounds.drawn_pixels > 0);
    assert!(top_bounds.y + top_bounds.height <= top_ct);

    // Right-only outer margin: SafeOuterMargin must stay strictly in x >= cr.
    let right_only = NormalizedCropBox::new(0.0, 0.0, 0.80, 1.0).unwrap();
    let (_, _, right_cr, _) = right_only.to_pixel_bounds(width, height);
    let mut right_buf = Rgb8Image::new_filled(width, height, [250, 250, 250])
        .unwrap()
        .into_buffer();
    let mut right_cfg = MarginStampConfig::new("ID-99");
    right_cfg.crop_box = Some(right_only);
    let right_bounds = stamper.stamp_in_place(&mut right_buf, &right_cfg).unwrap();
    assert!(right_bounds.drawn_pixels > 0);
    assert!(right_bounds.x >= right_cr);

    // Full-bleed crop_box (zero outer margins): falls back cleanly to bottom-right padding.
    let full_bleed = NormalizedCropBox::new(0.0, 0.0, 1.0, 1.0).unwrap();
    let mut full_buf = Rgb8Image::new_filled(width, height, [250, 250, 250])
        .unwrap()
        .into_buffer();
    let mut full_cfg = MarginStampConfig::new("ID-99");
    full_cfg.crop_box = Some(full_bleed);
    let full_bounds = stamper.stamp_in_place(&mut full_buf, &full_cfg).unwrap();
    assert!(full_bounds.drawn_pixels > 0);
}

#[test]
fn trustmark_engine_rejects_nonexistent_ort_dylib_after_weight_verification() {
    let dir = TempDirGuard::new("missing-dylib");
    let encoder_path = dir.path.join("encoder_P.onnx");
    let decoder_path = dir.path.join("decoder_P.onnx");
    let enc_bytes = b"verified encoder placeholder bytes";
    let dec_bytes = b"verified decoder placeholder bytes";
    std::fs::write(&encoder_path, enc_bytes).unwrap();
    std::fs::write(&decoder_path, dec_bytes).unwrap();

    let mut cfg = TrustMarkConfig::new(&encoder_path, &decoder_path);
    cfg.expected_encoder_sha256 = hex::encode(Sha256::digest(enc_bytes));
    cfg.expected_decoder_sha256 = hex::encode(Sha256::digest(dec_bytes));
    cfg.ort_dylib_path = Some(dir.path.join("does-not-exist-libonnxruntime.so"));

    assert!(matches!(
        TrustMarkEngine::new(cfg),
        Err(WatermarkError::MissingArtifact {
            label: "onnxruntime",
            ..
        })
    ));
}

#[test]
fn margin_stamp_fails_closed_when_margin_strip_too_small_without_partial_drawing() {
    let font_bytes = build_synthetic_utf8_ttf();
    let stamper = MarginStamper::from_font_bytes(&font_bytes).unwrap();

    // 1000x1000 page with only a 10 px right outer margin: long identifier cannot fit even at 6 px.
    let mut page = Rgb8Image::new_filled(1000, 1000, [248, 246, 240])
        .unwrap()
        .into_buffer();
    let before_page = page.bytes().to_vec();
    let mut cfg = MarginStampConfig::new("OXISEAL-2026-000000000000000001");
    cfg.placement = MarginPlacement::SafeOuterMargin;
    cfg.crop_box = Some(NormalizedCropBox::new(0.0, 0.0, 0.99, 1.0).unwrap());

    let err = stamper.stamp_in_place(&mut page, &cfg).unwrap_err();
    match err {
        WatermarkError::MarginTooSmall {
            required_width,
            required_height,
            available_width,
            available_height,
        } => {
            assert_eq!(available_width, 10);
            assert_eq!(available_height, 1000);
            assert!(required_width > available_width);
            assert!(required_height > 0);
        }
        other => panic!("expected MarginTooSmall, got {other:?}"),
    }
    assert_eq!(
        page.bytes(),
        before_page.as_slice(),
        "buffer must remain unmodified on MarginTooSmall"
    );

    // Tiny image with no crop_box: even minimum 6 px text cannot fit horizontally or vertically.
    let mut tiny = Rgb8Image::new_filled(12, 8, [240, 240, 240])
        .unwrap()
        .into_buffer();
    let before_tiny = tiny.bytes().to_vec();
    let tiny_cfg = MarginStampConfig::new("ID-42");
    let tiny_err = stamper.stamp_in_place(&mut tiny, &tiny_cfg).unwrap_err();
    assert!(matches!(
        tiny_err,
        WatermarkError::MarginTooSmall {
            available_width: 12,
            available_height: 8,
            ..
        }
    ));
    assert_eq!(
        tiny.bytes(),
        before_tiny.as_slice(),
        "tiny buffer must remain unmodified on MarginTooSmall"
    );
}

fn synthetic_scanned_page_rgb(width: u32, height: u32) -> Rgb8Image {
    let mut img = Rgb8Image::new_filled(width, height, [242, 237, 224]).unwrap();
    let mut rng: u64 = 0x517c_c1b7_2722_0a95;
    let mut next_byte = || -> u8 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        (rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8
    };

    let bytes = img.bytes_mut();
    for y in 0..height {
        let in_y_body = y > height / 10 && y < height - height / 10;
        let line_phase = y % 36;
        let is_text_band = in_y_body && (6..22).contains(&line_phase);

        for x in 0..width {
            let in_x_body = x > width / 10 && x < width - width / 10;
            let noise = i16::from(next_byte() % 9) - 4;
            let (mut r, mut g, mut b) = (242i16 + noise, 236i16 + noise, 222i16 + noise);

            // Simulate realistic printed typography strokes and textured illustrations inside body.
            if is_text_band && in_x_body {
                let word_block = (x / 18 + y / 36 * 7) % 11 != 0;
                let stroke = ((x * 7 + y * 13) ^ (x >> 2)) % 5 < 2;
                if word_block && stroke {
                    r = (48 + noise).clamp(20, 90);
                    g = (44 + noise).clamp(20, 90);
                    b = (42 + noise).clamp(20, 90);
                }
            } else if in_x_body
                && y > height / 3
                && y < (height * 2) / 3
                && x > width / 4
                && x < (width * 3) / 4
            {
                // Textured sepia figure block in the center square.
                let wave = (((x as f32 * 0.025).sin() + (y as f32 * 0.021).cos()) * 40.0) as i16;
                r = (165 + wave + noise).clamp(20, 240);
                g = (140 + wave / 2 + noise).clamp(20, 235);
                b = (115 - wave / 2 + noise).clamp(20, 230);
            }

            let idx = ((y * width + x) as usize) * 3;
            bytes[idx] = r.clamp(0, 255) as u8;
            bytes[idx + 1] = g.clamp(0, 255) as u8;
            bytes[idx + 2] = b.clamp(0, 255) as u8;
        }
    }
    img
}

fn compute_psnr(original: &[u8], modified: &[u8]) -> f64 {
    assert_eq!(original.len(), modified.len());
    let mse: f64 = original
        .iter()
        .zip(modified)
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum::<f64>()
        / (original.len() as f64);
    if mse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0_f64 * 255.0 / mse).log10()
}

fn read_linux_vm_hwm_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

#[test]
#[ignore = "requires external libonnxruntime and TrustMark-P ONNX weights via env vars"]
fn live_trustmark_p_roundtrip_and_latency() {
    let dylib = std::env::var_os("OXISEAL_TEST_ORT_DYLIB")
        .expect("set OXISEAL_TEST_ORT_DYLIB to path of libonnxruntime shared library");
    let encoder_path = std::env::var_os("OXISEAL_TEST_ENCODER_ONNX")
        .expect("set OXISEAL_TEST_ENCODER_ONNX to path of encoder_P.onnx");
    let decoder_path = std::env::var_os("OXISEAL_TEST_DECODER_ONNX")
        .expect("set OXISEAL_TEST_DECODER_ONNX to path of decoder_P.onnx");

    let mut config = TrustMarkConfig::new(PathBuf::from(encoder_path), PathBuf::from(decoder_path));
    config.ort_dylib_path = Some(PathBuf::from(dylib));
    assert_eq!(config.runtime, OrtRuntimeConfig::default());

    let t_init = Instant::now();
    let engine = TrustMarkEngine::new(config).expect("failed to initialize TrustMarkEngine");
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(engine.scheme_id(), TRUSTMARK_P_SCHEME_ID);

    let page = synthetic_scanned_page_rgb(1600, 2200);
    let payloads = [
        0x1234_5678_9abc_def0 & MAX_PAYLOAD_61,
        0x0fed_cba9_8765_4321 & MAX_PAYLOAD_61,
    ];

    for (idx, &payload) in payloads.iter().enumerate() {
        let t_enc = Instant::now();
        let watermarked = engine
            .embed(&page.as_image_view(), payload)
            .expect("embed failed");
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let psnr = compute_psnr(page.bytes(), watermarked.bytes());
        assert!(psnr > 35.0, "unexpectedly low PSNR {psnr:.2} dB");

        let t_dec = Instant::now();
        let decoded = engine
            .extract(&watermarked.as_view())
            .expect("extract failed");
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(decoded.payload, payload);
        assert_eq!(decoded.schema, DEFAULT_SCHEMA);
        assert_eq!(decoded.scheme, TRUSTMARK_P_SCHEME_ID);

        eprintln!(
            "live_trustmark_p[page {idx} 1600x2200]: init={init_ms:.1}ms encode={enc_ms:.1}ms decode={dec_ms:.1}ms psnr={psnr:.2}dB corrected_bits={}",
            decoded.corrected_bits
        );
    }

    // Verify RGBA8 alpha preservation + margin stamp outside crop_box keeps 100% recovery.
    let mut rgba_bytes = Vec::with_capacity(1600 * 2200 * 4);
    for px in page.bytes().as_chunks::<3>().0 {
        rgba_bytes.extend_from_slice(&[px[0], px[1], px[2], 213]);
    }
    let rgba = Rgba8Image::from_vec(1600, 2200, rgba_bytes).unwrap();
    let payload = 0x1555_aaaa_3333_cccc & MAX_PAYLOAD_61;
    let mut marked_rgba = engine.embed(&rgba.as_image_view(), payload).unwrap();
    assert_eq!(marked_rgba.format(), PixelFormat::Rgba8);
    assert!(
        marked_rgba
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 213)
    );

    let stamper = MarginStamper::from_font_bytes(&build_synthetic_utf8_ttf()).unwrap();
    let mut stamp_cfg = MarginStampConfig::new("ID-42 Қазақстан ӘӨҮҰҚҒҺІ");
    stamp_cfg.crop_box = Some(NormalizedCropBox::new(0.08, 0.06, 0.92, 0.94).unwrap());
    let bounds = stamper
        .stamp_in_place(&mut marked_rgba, &stamp_cfg)
        .unwrap();
    assert!(bounds.drawn_pixels > 0);
    assert!(
        marked_rgba
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 213)
    );

    let decoded_after_stamp = engine.extract(&marked_rgba.as_view()).unwrap();
    assert_eq!(decoded_after_stamp.payload, payload);
    assert_eq!(decoded_after_stamp.schema, DEFAULT_SCHEMA);

    if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
        eprintln!(
            "live_trustmark_p peak RSS (VmHWM): {:.1} MiB ({hwm_kib} KiB)",
            hwm_kib as f64 / 1024.0
        );
    }
}
