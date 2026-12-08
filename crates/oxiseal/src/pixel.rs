//! Zero-copy stride-explicit pixel views and owned pixel buffers.
//!
//! This module has zero external image-codec dependencies so callers can compose pixel
//! pipelines without extra buffer copies.

//! # Example
//!
//! ```
//! use oxiseal::pixel::{ImageView, PixelFormat, Rgb8View};
//!
//! let raw = vec![10u8, 20, 30, 40, 50, 60, 0, 0, 70, 80, 90, 100, 110, 120];
//! let view = Rgb8View::new(&raw, 2, 2, 8)?;
//! let generic: ImageView<'_> = view.into();
//! assert_eq!(generic.format(), PixelFormat::Rgb8);
//! assert_eq!(generic.row(1), Some(&[70, 80, 90, 100, 110, 120][..]));
//! # Ok::<(), oxiseal::pixel::PixelError>(())
//! ```

use thiserror::Error;

/// Pixel channel layout for 8-bit unsigned interleaved pixel data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// 1 channel per pixel: 8-bit luminance (`Y`).
    Gray8,
    /// 3 channels per pixel: interleaved 8-bit red, green, blue (`R, G, B`).
    Rgb8,
    /// 4 channels per pixel: interleaved 8-bit red, green, blue, alpha (`R, G, B, A`).
    Rgba8,
}

impl PixelFormat {
    /// Number of bytes per pixel for this format.
    #[must_use]
    pub const fn channels(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }
}

/// Errors returned when validating image dimensions, strides, or pixel buffers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PixelError {
    /// Image width or height was zero.
    #[error("image dimensions must be non-zero (got {width}x{height})")]
    ZeroDimension {
        /// Supplied width in pixels.
        width: u32,
        /// Supplied height in pixels.
        height: u32,
    },
    /// Byte size calculation overflowed `usize`.
    #[error("image byte dimensions overflow usize")]
    DimensionOverflow,
    /// Row stride was smaller than `width * channels`.
    #[error("row stride {stride} is smaller than minimum row width {min_stride}")]
    StrideTooSmall {
        /// Supplied row stride in bytes.
        stride: usize,
        /// Minimum valid row stride in bytes (`width * channels`).
        min_stride: usize,
    },
    /// Backing slice was shorter than required for `(width, height, stride)`.
    #[error("pixel buffer too small: need at least {required} bytes, got {actual}")]
    BufferTooSmall {
        /// Minimum required buffer length in bytes.
        required: usize,
        /// Supplied buffer length in bytes.
        actual: usize,
    },
    /// Packed owned buffer length did not match `width * height * channels`.
    #[error("packed buffer length mismatch: expected {expected} bytes, got {actual}")]
    ExactLengthMismatch {
        /// Exact required buffer length in bytes.
        expected: usize,
        /// Supplied buffer length in bytes.
        actual: usize,
    },
    /// View pixel format did not match the requested typed view.
    #[error("pixel format mismatch: expected {expected:?}, got {actual:?}")]
    FormatMismatch {
        /// Expected pixel format.
        expected: PixelFormat,
        /// Actual pixel format.
        actual: PixelFormat,
    },
}

/// Validates `(width, height, stride)` and returns `(row_bytes, required_buffer_len)`.
fn validate_layout(
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
    actual_len: usize,
) -> Result<(usize, usize), PixelError> {
    if width == 0 || height == 0 {
        return Err(PixelError::ZeroDimension { width, height });
    }
    let width_usize = usize::try_from(width).map_err(|_| PixelError::DimensionOverflow)?;
    let height_usize = usize::try_from(height).map_err(|_| PixelError::DimensionOverflow)?;
    let row_bytes = width_usize
        .checked_mul(format.channels())
        .ok_or(PixelError::DimensionOverflow)?;
    if stride < row_bytes {
        return Err(PixelError::StrideTooSmall {
            stride,
            min_stride: row_bytes,
        });
    }
    let required = (height_usize - 1)
        .checked_mul(stride)
        .and_then(|prefix| prefix.checked_add(row_bytes))
        .ok_or(PixelError::DimensionOverflow)?;
    if actual_len < required {
        return Err(PixelError::BufferTooSmall {
            required,
            actual: actual_len,
        });
    }
    Ok((row_bytes, required))
}

fn checked_packed_len(
    width: u32,
    height: u32,
    format: PixelFormat,
) -> Result<(usize, usize), PixelError> {
    if width == 0 || height == 0 {
        return Err(PixelError::ZeroDimension { width, height });
    }
    let width_usize = usize::try_from(width).map_err(|_| PixelError::DimensionOverflow)?;
    let height_usize = usize::try_from(height).map_err(|_| PixelError::DimensionOverflow)?;
    let row_bytes = width_usize
        .checked_mul(format.channels())
        .ok_or(PixelError::DimensionOverflow)?;
    let total = row_bytes
        .checked_mul(height_usize)
        .ok_or(PixelError::DimensionOverflow)?;
    Ok((row_bytes, total))
}

/// Borrowed zero-copy pixel view with explicit dimensions, row stride, and [`PixelFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageView<'a> {
    bytes: &'a [u8],
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
}

impl<'a> ImageView<'a> {
    /// Creates a validated zero-copy pixel view with an explicit row stride in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`PixelError`] if dimensions are zero, arithmetic overflows, `stride` is smaller
    /// than `width * format.channels()`, or `bytes` is shorter than `(height - 1) * stride + width * channels`.
    pub fn new(
        bytes: &'a [u8],
        width: u32,
        height: u32,
        stride: usize,
        format: PixelFormat,
    ) -> Result<Self, PixelError> {
        let _ = validate_layout(width, height, stride, format, bytes.len())?;
        Ok(Self {
            bytes,
            width,
            height,
            stride,
            format,
        })
    }

    /// Creates a tightly packed view where `stride == width * format.channels()`.
    ///
    /// # Errors
    ///
    /// Returns [`PixelError`] on zero dimensions, overflow, or insufficient bytes.
    pub fn new_packed(
        bytes: &'a [u8],
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<Self, PixelError> {
        let (row_bytes, _) = checked_packed_len(width, height, format)?;
        Self::new(bytes, width, height, row_bytes, format)
    }

    /// Underlying borrowed byte slice.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Image width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Distance in bytes between the start of consecutive rows.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Pixel channel format.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    /// Active pixel bytes per row (`width * format.channels()`).
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.width as usize) * self.format.channels()
    }

    /// Returns `true` when rows are tightly packed without padding (`stride == row_bytes()`).
    #[must_use]
    pub const fn is_contiguous(&self) -> bool {
        self.stride == self.row_bytes()
    }

    /// Returns the active pixel slice for row `y`, or `None` if `y >= height`.
    #[must_use]
    pub fn row(&self, y: u32) -> Option<&'a [u8]> {
        if y >= self.height {
            return None;
        }
        let start = (y as usize) * self.stride;
        let end = start + self.row_bytes();
        self.bytes.get(start..end)
    }

    /// Iterates over every active row slice from top (`y = 0`) to bottom (`y = height - 1`).
    pub fn rows(&self) -> impl Iterator<Item = &'a [u8]> + '_ {
        let row_bytes = self.row_bytes();
        (0..self.height as usize).map(move |y| {
            let start = y * self.stride;
            &self.bytes[start..start + row_bytes]
        })
    }

    /// Converts into a typed [`Gray8View`] if `self.format() == PixelFormat::Gray8`.
    ///
    /// # Errors
    ///
    /// Returns [`PixelError::FormatMismatch`] for any other format.
    pub fn as_gray8(self) -> Result<Gray8View<'a>, PixelError> {
        Gray8View::try_from(self)
    }

    /// Converts into a typed [`Rgb8View`] if `self.format() == PixelFormat::Rgb8`.
    ///
    /// # Errors
    ///
    /// Returns [`PixelError::FormatMismatch`] for any other format.
    pub fn as_rgb8(self) -> Result<Rgb8View<'a>, PixelError> {
        Rgb8View::try_from(self)
    }

    /// Converts into a typed [`Rgba8View`] if `self.format() == PixelFormat::Rgba8`.
    ///
    /// # Errors
    ///
    /// Returns [`PixelError::FormatMismatch`] for any other format.
    pub fn as_rgba8(self) -> Result<Rgba8View<'a>, PixelError> {
        Rgba8View::try_from(self)
    }
}

/// Owned pixel buffer with explicit dimensions, row stride, and [`PixelFormat`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixelBuffer {
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
}

impl PixelBuffer {
    /// Wraps an owned byte vector with explicit dimensions, stride, and format.
    ///
    /// # Errors
    ///
    /// Returns [`PixelError`] if dimensions are zero, arithmetic overflows, `stride` is too
    /// small, or `bytes.len()` is shorter than required.
    pub fn new(
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        stride: usize,
        format: PixelFormat,
    ) -> Result<Self, PixelError> {
        let _ = validate_layout(width, height, stride, format, bytes.len())?;
        Ok(Self {
            bytes,
            width,
            height,
            stride,
            format,
        })
    }

    /// Wraps a tightly packed owned byte vector (`bytes.len() == width * height * channels`).
    ///
    /// # Errors
    ///
    /// Returns [`PixelError`] on zero dimensions, overflow, or exact length mismatch.
    pub fn new_packed(
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<Self, PixelError> {
        let (row_bytes, total) = checked_packed_len(width, height, format)?;
        if bytes.len() != total {
            return Err(PixelError::ExactLengthMismatch {
                expected: total,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            bytes,
            width,
            height,
            stride: row_bytes,
            format,
        })
    }

    /// Allocates a zero-initialized tightly packed buffer.
    ///
    /// # Errors
    ///
    /// Returns [`PixelError`] on zero dimensions or overflow.
    pub fn zeros(width: u32, height: u32, format: PixelFormat) -> Result<Self, PixelError> {
        let (row_bytes, total) = checked_packed_len(width, height, format)?;
        Ok(Self {
            bytes: vec![0u8; total],
            width,
            height,
            stride: row_bytes,
            format,
        })
    }

    /// Borrows this buffer as an [`ImageView`].
    #[must_use]
    pub fn as_view(&self) -> ImageView<'_> {
        ImageView {
            bytes: &self.bytes,
            width: self.width,
            height: self.height,
            stride: self.stride,
            format: self.format,
        }
    }

    /// Backing bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Mutable backing bytes.
    #[must_use]
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    /// Consumes the buffer and returns the underlying vector.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Image width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row stride in bytes.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Pixel channel format.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }
}

macro_rules! define_typed_pixel_types {
    ($view:ident, $image:ident, $format:expr, $channels:literal, $doc_label:literal) => {
        #[doc = concat!("Borrowed zero-copy ", $doc_label, " pixel view with explicit stride validation.")]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $view<'a> {
            inner: ImageView<'a>,
        }

        impl<'a> $view<'a> {
            /// Bytes per pixel for this typed view.
            pub const CHANNELS: usize = $channels;

            /// Creates a validated view with explicit `(width, height, stride)`.
            ///
            /// # Errors
            ///
            /// Returns [`PixelError`] on zero dimensions, overflow, too-small stride, or short buffer.
            pub fn new(
                bytes: &'a [u8],
                width: u32,
                height: u32,
                stride: usize,
            ) -> Result<Self, PixelError> {
                Ok(Self {
                    inner: ImageView::new(bytes, width, height, stride, $format)?,
                })
            }

            /// Creates a tightly packed view (`stride == width * CHANNELS`).
            ///
            /// # Errors
            ///
            /// Returns [`PixelError`] on zero dimensions, overflow, or short buffer.
            pub fn new_packed(bytes: &'a [u8], width: u32, height: u32) -> Result<Self, PixelError> {
                Ok(Self {
                    inner: ImageView::new_packed(bytes, width, height, $format)?,
                })
            }

            /// Underlying borrowed byte slice.
            #[must_use]
            pub const fn bytes(&self) -> &'a [u8] {
                self.inner.bytes()
            }

            /// Image width in pixels.
            #[must_use]
            pub const fn width(&self) -> u32 {
                self.inner.width()
            }

            /// Image height in pixels.
            #[must_use]
            pub const fn height(&self) -> u32 {
                self.inner.height()
            }

            /// Distance in bytes between consecutive rows.
            #[must_use]
            pub const fn stride(&self) -> usize {
                self.inner.stride()
            }

            /// Active pixel bytes per row (`width * CHANNELS`).
            #[must_use]
            pub const fn row_bytes(&self) -> usize {
                self.inner.row_bytes()
            }

            /// Returns `true` when `stride == row_bytes()`.
            #[must_use]
            pub const fn is_contiguous(&self) -> bool {
                self.inner.is_contiguous()
            }

            /// Returns the active pixel slice for row `y`, or `None` if `y >= height`.
            #[must_use]
            pub fn row(&self, y: u32) -> Option<&'a [u8]> {
                self.inner.row(y)
            }

            /// Iterates over every active row slice from top to bottom.
            pub fn rows(&self) -> impl Iterator<Item = &'a [u8]> + '_ {
                self.inner.rows()
            }

            /// Returns the format-tagged [`ImageView`].
            #[must_use]
            pub const fn as_image_view(&self) -> ImageView<'a> {
                self.inner
            }
        }

        impl<'a> From<$view<'a>> for ImageView<'a> {
            fn from(view: $view<'a>) -> Self {
                view.inner
            }
        }

        impl<'a> TryFrom<ImageView<'a>> for $view<'a> {
            type Error = PixelError;

            fn try_from(inner: ImageView<'a>) -> Result<Self, Self::Error> {
                if inner.format() == $format {
                    Ok(Self { inner })
                } else {
                    Err(PixelError::FormatMismatch {
                        expected: $format,
                        actual: inner.format(),
                    })
                }
            }
        }

        #[doc = concat!("Owned tightly packed ", $doc_label, " image buffer.")]
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct $image {
            inner: PixelBuffer,
        }

        impl $image {
            /// Bytes per pixel for this owned image type.
            pub const CHANNELS: usize = $channels;

            /// Wraps a tightly packed byte vector (`bytes.len() == width * height * CHANNELS`).
            ///
            /// # Errors
            ///
            /// Returns [`PixelError`] on zero dimensions, overflow, or length mismatch.
            pub fn from_vec(width: u32, height: u32, bytes: Vec<u8>) -> Result<Self, PixelError> {
                Ok(Self {
                    inner: PixelBuffer::new_packed(bytes, width, height, $format)?,
                })
            }

            /// Allocates an owned image filled with `pixel`.
            ///
            /// # Errors
            ///
            /// Returns [`PixelError`] on zero dimensions or overflow.
            pub fn new_filled(
                width: u32,
                height: u32,
                pixel: [u8; $channels],
            ) -> Result<Self, PixelError> {
                let (row_bytes, total) = checked_packed_len(width, height, $format)?;
                let mut bytes = Vec::with_capacity(total);
                let pixel_count = total / $channels;
                for _ in 0..pixel_count {
                    bytes.extend_from_slice(&pixel);
                }
                Ok(Self {
                    inner: PixelBuffer {
                        bytes,
                        width,
                        height,
                        stride: row_bytes,
                        format: $format,
                    },
                })
            }

            /// Borrows this image as a typed zero-copy view.
            #[must_use]
            pub fn as_view(&self) -> $view<'_> {
                $view {
                    inner: self.inner.as_view(),
                }
            }

            /// Borrows this image as an [`ImageView`].
            #[must_use]
            pub fn as_image_view(&self) -> ImageView<'_> {
                self.inner.as_view()
            }

            /// Image width in pixels.
            #[must_use]
            pub const fn width(&self) -> u32 {
                self.inner.width()
            }

            /// Image height in pixels.
            #[must_use]
            pub const fn height(&self) -> u32 {
                self.inner.height()
            }

            /// Row stride in bytes (`width * CHANNELS`).
            #[must_use]
            pub const fn stride(&self) -> usize {
                self.inner.stride()
            }

            /// Backing byte slice.
            #[must_use]
            pub fn bytes(&self) -> &[u8] {
                self.inner.bytes()
            }

            /// Mutable backing byte slice.
            #[must_use]
            pub fn bytes_mut(&mut self) -> &mut [u8] {
                self.inner.bytes_mut()
            }

            /// Consumes the image and returns the backing byte vector.
            #[must_use]
            pub fn into_bytes(self) -> Vec<u8> {
                self.inner.into_bytes()
            }

            /// Consumes the image and returns the underlying [`PixelBuffer`].
            #[must_use]
            pub fn into_buffer(self) -> PixelBuffer {
                self.inner
            }
        }
    };
}

define_typed_pixel_types!(
    Gray8View,
    Gray8Image,
    PixelFormat::Gray8,
    1,
    "8-bit grayscale"
);
define_typed_pixel_types!(Rgb8View, Rgb8Image, PixelFormat::Rgb8, 3, "8-bit RGB");
define_typed_pixel_types!(Rgba8View, Rgba8Image, PixelFormat::Rgba8, 4, "8-bit RGBA");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_and_strided_views_validate_and_iterate_rows() {
        // 2x2 RGB with 2-byte row padding (stride = 8, active row = 6)
        let raw = vec![
            1, 2, 3, 4, 5, 6, 0xff, 0xff, // row 0 + padding
            7, 8, 9, 10, 11, 12, // row 1 without trailing padding
        ];
        let view = Rgb8View::new(&raw, 2, 2, 8).unwrap();
        assert_eq!(view.width(), 2);
        assert_eq!(view.height(), 2);
        assert_eq!(view.stride(), 8);
        assert_eq!(view.row_bytes(), 6);
        assert!(!view.is_contiguous());
        assert_eq!(view.row(0), Some(&[1, 2, 3, 4, 5, 6][..]));
        assert_eq!(view.row(1), Some(&[7, 8, 9, 10, 11, 12][..]));
        assert_eq!(view.row(2), None);
        let rows: Vec<&[u8]> = view.rows().collect();
        assert_eq!(
            rows,
            vec![&[1, 2, 3, 4, 5, 6][..], &[7, 8, 9, 10, 11, 12][..]]
        );

        let generic: ImageView<'_> = view.into();
        assert_eq!(generic.format(), PixelFormat::Rgb8);
        assert_eq!(generic.as_rgb8().unwrap(), view);
        assert_eq!(
            generic.as_gray8(),
            Err(PixelError::FormatMismatch {
                expected: PixelFormat::Gray8,
                actual: PixelFormat::Rgb8,
            })
        );
    }

    #[test]
    fn rejects_zero_dimensions_small_stride_short_buffer_and_overflow() {
        assert_eq!(
            ImageView::new_packed(&[0u8; 4], 0, 1, PixelFormat::Gray8),
            Err(PixelError::ZeroDimension {
                width: 0,
                height: 1
            })
        );
        assert_eq!(
            ImageView::new_packed(&[0u8; 4], 1, 0, PixelFormat::Rgb8),
            Err(PixelError::ZeroDimension {
                width: 1,
                height: 0
            })
        );
        assert_eq!(
            Rgb8View::new(&[0u8; 16], 3, 2, 8),
            Err(PixelError::StrideTooSmall {
                stride: 8,
                min_stride: 9
            })
        );
        assert_eq!(
            Rgba8View::new(&[0u8; 15], 2, 2, 8),
            Err(PixelError::BufferTooSmall {
                required: 16,
                actual: 15
            })
        );
        assert_eq!(
            ImageView::new(
                &[0u8; 1],
                u32::MAX,
                u32::MAX,
                usize::MAX,
                PixelFormat::Rgba8
            ),
            Err(PixelError::DimensionOverflow)
        );
    }

    #[test]
    fn owned_buffers_and_typed_images_round_trip() {
        let gray = Gray8Image::new_filled(4, 3, [42]).unwrap();
        assert_eq!(gray.bytes().len(), 12);
        assert!(gray.as_view().is_contiguous());
        assert_eq!(gray.as_image_view().format(), PixelFormat::Gray8);

        let rgb = Rgb8Image::new_filled(2, 2, [10, 20, 30]).unwrap();
        assert_eq!(
            rgb.bytes(),
            &[10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30]
        );

        let rgba = Rgba8Image::from_vec(1, 2, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let buf = rgba.into_buffer();
        assert_eq!(buf.format(), PixelFormat::Rgba8);
        assert_eq!(buf.as_view().row(1), Some(&[5, 6, 7, 8][..]));

        assert_eq!(
            PixelBuffer::new_packed(vec![0u8; 5], 2, 2, PixelFormat::Gray8),
            Err(PixelError::ExactLengthMismatch {
                expected: 4,
                actual: 5
            })
        );
        let zeros = PixelBuffer::zeros(3, 2, PixelFormat::Rgb8).unwrap();
        assert_eq!(zeros.bytes().len(), 18);
    }
}
