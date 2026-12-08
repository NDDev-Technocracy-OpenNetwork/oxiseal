# oximatch

Pure-Rust multi-scale keypoint matching and RANSAC homography image alignment for document and media forensics. Built by [NDDev](https://nddev.ai).

## Features

- `#![forbid(unsafe_code)]`, zero C/C++ bindings, and zero image-codec dependencies.
- Multi-scale grayscale Gaussian pyramid (`0.5x..2.0x` scale invariance).
- FAST-9 corner detection (`imageproc::corners`), 3x3 non-maximum suppression, Harris corner scoring, spatial grid bucketing, and sub-pixel parabolic refinement.
- Intensity-centroid orientation and 256-bit rotated rBRIEF binary descriptors (`[u64; 4]`) with popcount Hamming matching, spatially-aware Lowe's ratio test, and bidirectional mutual consistency.
- Hartley-normalized 4-point DLT with collinear and reflection rejection, deterministic seeded adaptive MSAC/RANSAC (`SplitMix64`), all-inlier Jacobi eigensolver DLT, and Levenberg-Marquardt nonlinear refinement.
- Bilinear perspective warp onto the reference `(width, height)` canvas for `Gray8`, `Rgb8`, and `Rgba8` buffers.
- Fails closed (`MatchError::InsufficientInliers`) on unrelated or blank images.

## Example

```rust
use oximatch::{AlignConfig, Homography, align_gray8, warp_perspective_gray8};

let mut reference = vec![240u8; 256 * 256];
for gy in 0..8 {
    for gx in 0..8 {
        let x0 = 20 + gx * 28;
        let y0 = 20 + gy * 28;
        let w = 8 + ((gx * 5 + gy * 3) % 11);
        let h = 6 + ((gx * 3 + gy * 7) % 11);
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                reference[y * 256 + x] = 20;
            }
        }
    }
}

let shift = Homography::from_array([1.0, 0.0, 6.0, 0.0, 1.0, -4.0, 0.0, 0.0, 1.0]);
let query = warp_perspective_gray8(&reference, 256, 256, 256, 256, &shift.inverse().unwrap(), 240)?;
let result = align_gray8(&reference, 256, 256, &query, 256, 256, 240, &AlignConfig::default())?;
assert!(result.inliers >= 12);
assert!(result.mean_reprojection_error_px <= 2.0);
# Ok::<(), oximatch::MatchError>(())
```

## License and attribution

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

When using or redistributing this crate, credit NDDev and link to
[https://github.com/NDDev-Technocracy-OpenNetwork/oxiseal](https://github.com/NDDev-Technocracy-OpenNetwork/oxiseal)
and [https://nddev.ai](https://nddev.ai).
