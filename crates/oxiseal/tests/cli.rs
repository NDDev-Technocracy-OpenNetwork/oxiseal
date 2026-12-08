#![forbid(unsafe_code)]
#![cfg(feature = "cli")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use ed25519_dalek::SigningKey;
use oxiseal::container::{
    ContainerProfile, ContainerWriter, ExpectedContainer, Key256, NONCE_LEN, Sha256Digest,
};
use oxiseal::investigate::{DisplayTransform, apply_display_transform};
use oxiseal::lease::{EmptyMetadata, LeaseBuilder, LeaseProfile};
use oxiseal::pixel::Rgb8View;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("oxiseal-cli-{prefix}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn oxiseal_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_oxiseal"))
}

fn synthetic_page_rgb(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = vec![244u8; (width as usize) * (height as usize) * 3];
    let mut state = 0x1357_9bdf_u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    let mut fill = |x0: u32, y0: u32, rw: u32, rh: u32, rgb: [u8; 3]| {
        for y in y0..(y0 + rh).min(height) {
            let row = (y as usize) * (width as usize) * 3;
            for x in x0..(x0 + rw).min(width) {
                let off = row + (x as usize) * 3;
                bytes[off..off + 3].copy_from_slice(&rgb);
            }
        }
    };

    fill(24, 20, width - 48, 6, [40, 75, 130]);
    let mut y = 44u32;
    while y + 18 < height - 30 {
        let mut x = 30u32;
        while x + 16 < width - 30 {
            let gw = 8 + ((next_u64() % 6) as u32);
            let gh = 9 + ((next_u64() % 6) as u32);
            let ink = [24u8, 26, 30];
            match next_u64() % 4 {
                0 => {
                    fill(x, y, gw, 3, ink);
                    fill(x + gw / 2, y, 3, gh, ink);
                }
                1 => {
                    fill(x, y, 3, gh, ink);
                    fill(x, y + gh - 3, gw, 3, ink);
                }
                2 => {
                    fill(x, y, gw, gh, ink);
                    fill(
                        x + 3,
                        y + 3,
                        gw.saturating_sub(6),
                        gh.saturating_sub(6),
                        [244, 244, 244],
                    );
                }
                _ => {
                    fill(x, y, 3, gh, ink);
                    fill(x + gw - 3, y, 3, gh, ink);
                    fill(x, y + gh / 2, gw, 3, ink);
                }
            }
            x += gw + 5 + ((next_u64() % 4) as u32);
        }
        y += 20;
    }
    bytes
}

#[test]
fn cli_bch_encode_decode_and_reject_invalid() {
    let enc = oxiseal_bin()
        .args(["bch", "encode", "--payload", "0x123456789abcdef0"])
        .output()
        .unwrap();
    assert!(
        enc.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    let bits = String::from_utf8(enc.stdout).unwrap().trim().to_string();
    assert_eq!(bits.len(), 100);

    // Flip 5 bits and verify CLI BCH-5 decode corrects all 5.
    let mut corrupted: Vec<u8> = bits.into_bytes();
    for pos in [0usize, 17, 42, 61, 95] {
        corrupted[pos] = if corrupted[pos] == b'0' { b'1' } else { b'0' };
    }
    let corrupted_str = String::from_utf8(corrupted).unwrap();

    let dec = oxiseal_bin()
        .args(["--verbose", "bch", "decode", "--bits", &corrupted_str])
        .output()
        .unwrap();
    assert!(
        dec.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    let out = String::from_utf8(dec.stdout).unwrap();
    assert!(out.contains("payload_hex=0x123456789abcdef0"), "out={out}");
    assert!(out.contains("corrected_bits=5"), "out={out}");

    // Invalid bitstring must return non-zero exit code without panicking.
    let bad = oxiseal_bin()
        .args(["bch", "decode", "--bits", "not-a-valid-bitstring"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(!stderr.contains("panicked at"), "stderr={stderr}");
}

#[test]
fn cli_container_inspect_and_lease_verify_and_check_expiry() {
    let dir = TempDir::new("container-lease");

    // 1. Write synthetic container file and inspect it.
    let profile = ContainerProfile::default();
    let dek = Key256::from_bytes([0x42; 32]);
    let doc = Sha256Digest::digest(b"cli test doc");
    let expected = ExpectedContainer {
        document_sha256: &doc,
        object_name: "pages.oxis",
        rendition: "avif-1600",
    };
    let p0 = b"first page";
    let p1 = b"second page bytes";
    let mut writer = ContainerWriter::new(
        Vec::new(),
        profile,
        &dek,
        &expected,
        &[p0.len() as u32, p1.len() as u32],
    )
    .unwrap();
    writer.write_page_with_nonce([0x11; NONCE_LEN], p0).unwrap();
    writer.write_page_with_nonce([0x22; NONCE_LEN], p1).unwrap();
    let (container_bytes, _) = writer.finish().unwrap();
    let container_path = dir.join("sample.oxis");
    fs::write(&container_path, &container_bytes).unwrap();

    let inspect = oxiseal_bin()
        .args(["container", "inspect", container_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(inspect.status.success());
    let inspect_out = String::from_utf8(inspect.stdout).unwrap();
    assert!(inspect_out.contains("page_count=2"), "out={inspect_out}");
    assert!(
        inspect_out.contains("rendition=avif-1600"),
        "out={inspect_out}"
    );

    // 2. Write synthetic signed lease file and verify it.
    let signing_key = SigningKey::from_bytes(&[0x33; 32]);
    let pub_hex = hex::encode(signing_key.verifying_key().to_bytes());
    let user = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    let device = "00000000-0000-4000-8000-000000000001";
    let asset = "00000000-0000-4000-8000-000000000002";
    let issuance = "00000000-0000-4000-8000-000000000003";
    let mut lb = LeaseBuilder::<EmptyMetadata>::new(
        LeaseProfile::default(),
        &signing_key,
        &dek,
        user,
        device,
        asset,
        issuance,
        1_800_000_000,
        1_800_003_600,
    )
    .unwrap();
    lb.add_page_with_nonce(1, [0x44; NONCE_LEN], b"leased p1", EmptyMetadata {})
        .unwrap();
    let lease_bytes = lb.build().unwrap();
    let lease_path = dir.join("sample.oxil");
    fs::write(&lease_path, &lease_bytes).unwrap();

    let verify = oxiseal_bin()
        .args([
            "lease",
            "verify",
            lease_path.to_str().unwrap(),
            "--public-key",
            &pub_hex,
            "--user-id-hash",
            user,
            "--device-id",
            device,
        ])
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let verify_out = String::from_utf8(verify.stdout).unwrap();
    assert!(verify_out.contains("verified=true"), "out={verify_out}");
    assert!(verify_out.contains("page_count=1"), "out={verify_out}");

    // Tampered lease fails verification with exit code 1.
    let mut tampered = lease_bytes;
    tampered[12] ^= 1;
    let tampered_path = dir.join("tampered.oxil");
    fs::write(&tampered_path, &tampered).unwrap();
    let bad_verify = oxiseal_bin()
        .args([
            "lease",
            "verify",
            tampered_path.to_str().unwrap(),
            "--public-key",
            &pub_hex,
        ])
        .output()
        .unwrap();
    assert_eq!(bad_verify.status.code(), Some(1));

    // 3. Monotonic lease expiry boundary exit codes (`0` valid, `2` expired).
    let valid_exp = oxiseal_bin()
        .args([
            "lease",
            "check-expiry",
            "--elapsed-ms",
            "3599999",
            "--lease-seconds",
            "3600",
        ])
        .output()
        .unwrap();
    assert_eq!(valid_exp.status.code(), Some(0));
    assert!(
        String::from_utf8(valid_exp.stdout)
            .unwrap()
            .contains("status=valid")
    );

    let expired_exp = oxiseal_bin()
        .args([
            "lease",
            "check-expiry",
            "--elapsed-ms",
            "3600000",
            "--issued-at",
            "1800000000",
            "--expires-at",
            "1800003600",
        ])
        .output()
        .unwrap();
    assert_eq!(expired_exp.status.code(), Some(2));
    assert!(
        String::from_utf8(expired_exp.stdout)
            .unwrap()
            .contains("status=expired")
    );
}

#[test]
fn cli_fingerprint_align_and_vectors_verify() {
    let dir = TempDir::new("fp-align");
    let (w, h) = (320u32, 400u32);
    let ref_rgb = synthetic_page_rgb(w, h);
    let ref_path = dir.join("ref.png");
    image::RgbImage::from_raw(w, h, ref_rgb.clone())
        .unwrap()
        .save(&ref_path)
        .unwrap();

    // Night-invert + slight rotation for suspect image.
    let ref_view = Rgb8View::new_packed(&ref_rgb, w, h).unwrap();
    let night = apply_display_transform(
        &ref_view.into(),
        DisplayTransform::HuePreservingNightInverse,
    );
    let cx = 0.5 * f64::from(w - 1);
    let cy = 0.5 * f64::from(h - 1);
    let (s, c) = 6.0f64.to_radians().sin_cos();
    let h_q_to_r = oximatch::Homography::from_array([1.0, 0.0, cx, 0.0, 1.0, cy, 0.0, 0.0, 1.0])
        .compose(&oximatch::Homography::from_array([
            c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0,
        ]))
        .compose(&oximatch::Homography::from_array([
            1.0, 0.0, -cx, 0.0, 1.0, -cy, 0.0, 0.0, 1.0,
        ]));
    let sus_rgb = oximatch::warp_perspective_rgb8(
        night.bytes(),
        w,
        h,
        w,
        h,
        &h_q_to_r.inverse().unwrap(),
        [12, 12, 12],
    )
    .unwrap();
    let sus_path = dir.join("suspect.png");
    image::RgbImage::from_raw(w, h, sus_rgb)
        .unwrap()
        .save(&sus_path)
        .unwrap();

    // 1. Align suspect onto reference with night-inverse transform.
    let aligned_path = dir.join("aligned.png");
    let align_out = oxiseal_bin()
        .args([
            "align",
            "--reference",
            ref_path.to_str().unwrap(),
            "--suspect",
            sus_path.to_str().unwrap(),
            "--output",
            aligned_path.to_str().unwrap(),
            "--transform",
            "night-inverse",
        ])
        .output()
        .unwrap();
    assert!(
        align_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&align_out.stderr)
    );
    assert!(aligned_path.exists());
    let aligned_img = image::open(&aligned_path).unwrap().to_rgb8();
    assert_eq!(aligned_img.dimensions(), (w, h));

    // 2. Compute & compare fingerprints of reference vs aligned output.
    let ref_fp = dir.join("ref.oxfp");
    let aligned_fp = dir.join("aligned.oxfp");
    for (img, out) in [(&ref_path, &ref_fp), (&aligned_path, &aligned_fp)] {
        let res = oxiseal_bin()
            .args([
                "fingerprint",
                "compute",
                img.to_str().unwrap(),
                "--output",
                out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(res.status.success());
    }

    let cmp = oxiseal_bin()
        .args([
            "fingerprint",
            "compare",
            ref_fp.to_str().unwrap(),
            aligned_fp.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cmp.status.success());
    let cmp_out = String::from_utf8(cmp.stdout).unwrap();
    let ncc_line = cmp_out
        .lines()
        .find(|l| l.starts_with("ncc_coarse="))
        .expect("ncc_coarse line");
    let ncc: f64 = ncc_line
        .strip_prefix("ncc_coarse=")
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        ncc >= 0.90,
        "expected aligned night-inverse NCC >= 0.90, got {ncc}"
    );

    // 3. Verify built-in + repository golden vector JSON fixtures.
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let container_fixture = manifest_dir.join("tests/fixtures/container-golden-vectors.json");
    let lease_fixture = manifest_dir.join("tests/fixtures/lease-golden-vectors.json");

    let vec_out = oxiseal_bin()
        .args([
            "vectors",
            "verify",
            "--container",
            container_fixture.to_str().unwrap(),
            "--lease",
            lease_fixture.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        vec_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&vec_out.stderr)
    );
    let vec_stdout = String::from_utf8(vec_out.stdout).unwrap();
    assert!(vec_stdout.contains("builtin_bch=ok"));
    assert!(vec_stdout.contains("fixture_container=ok"));
    assert!(vec_stdout.contains("fixture_lease=ok"));
}

#[test]
fn cli_exit_codes_truncated_fixture_header_only_inspect_and_validation_regressions() {
    let dir = TempDir::new("round1-regressions");

    // P1-4: Unknown flag must exit 1 (never 2, which is reserved for expired leases).
    let unknown = oxiseal_bin().arg("--definitely-unknown").output().unwrap();
    assert_eq!(
        unknown.status.code(),
        Some(1),
        "unknown flag must return exit 1, got {:?}",
        unknown.status.code()
    );
    assert!(!String::from_utf8_lossy(&unknown.stderr).contains("panicked at"));

    // P1-4: --help returns exit 0.
    let help = oxiseal_bin().arg("--help").output().unwrap();
    assert_eq!(help.status.code(), Some(0));

    // P1-5: container inspect reads only the bounded header (works even on a header-only slice).
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let container_fixture_text =
        fs::read_to_string(manifest_dir.join("tests/fixtures/container-golden-vectors.json"))
            .unwrap();
    let mut container_json: serde_json::Value =
        serde_json::from_str(&container_fixture_text).unwrap();
    let header_hex = container_json["header_hex"].as_str().unwrap().to_string();
    let header_only_bytes = hex::decode(&header_hex).unwrap();
    let header_only_path = dir.join("header_only.oxis");
    fs::write(&header_only_path, &header_only_bytes).unwrap();

    let inspect_hdr = oxiseal_bin()
        .args(["container", "inspect", header_only_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        inspect_hdr.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&inspect_hdr.stderr)
    );
    assert!(
        String::from_utf8(inspect_hdr.stdout)
            .unwrap()
            .contains("page_count=3")
    );

    // P2-2: Non-ASCII 4-byte magic is rejected cleanly with exit 1.
    let non_ascii_magic = oxiseal_bin()
        .args([
            "container",
            "inspect",
            header_only_path.to_str().unwrap(),
            "--magic",
            "\u{00e9}\u{00e9}",
        ])
        .output()
        .unwrap();
    assert_eq!(non_ascii_magic.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&non_ascii_magic.stderr).contains("panicked at"));

    // P1-1: Truncated header-only container fixture must exit 1 with zero panic.
    container_json["container_hex"] = serde_json::Value::String(header_hex);
    let truncated_fixture = dir.join("truncated_container_fixture.json");
    fs::write(
        &truncated_fixture,
        serde_json::to_string_pretty(&container_json).unwrap(),
    )
    .unwrap();
    let trunc_out = oxiseal_bin()
        .args([
            "vectors",
            "verify",
            "--container",
            truncated_fixture.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(trunc_out.status.code(), Some(1));
    let trunc_stderr = String::from_utf8_lossy(&trunc_out.stderr);
    assert!(
        !trunc_stderr.contains("panicked at"),
        "truncated fixture must not panic: {trunc_stderr}"
    );
    assert!(
        trunc_stderr.contains("out of bounds"),
        "expected structured bounds error, got: {trunc_stderr}"
    );

    // P2-1: Lease fixture page_number > u32::MAX must be rejected cleanly with exit 1.
    let lease_fixture_text =
        fs::read_to_string(manifest_dir.join("tests/fixtures/lease-golden-vectors.json")).unwrap();
    let mut lease_json: serde_json::Value = serde_json::from_str(&lease_fixture_text).unwrap();
    lease_json["pages"][0]["page_number"] = serde_json::json!(u64::from(u32::MAX) + 1);
    let bad_lease_fixture = dir.join("overflow_lease_fixture.json");
    fs::write(
        &bad_lease_fixture,
        serde_json::to_string_pretty(&lease_json).unwrap(),
    )
    .unwrap();
    let bad_lease_out = oxiseal_bin()
        .args([
            "vectors",
            "verify",
            "--lease",
            bad_lease_fixture.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(bad_lease_out.status.code(), Some(1));
    let bad_lease_stderr = String::from_utf8_lossy(&bad_lease_out.stderr);
    assert!(
        bad_lease_stderr.contains("exceeds u32::MAX"),
        "expected u32 overflow error, got: {bad_lease_stderr}"
    );
}
