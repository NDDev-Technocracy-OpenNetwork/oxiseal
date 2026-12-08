//! Pure-Rust low-opacity visible margin stamping with `crop_box` content protection.
//!
//! Renders caller-supplied UTF-8 text (including Latin, Cyrillic, and Kazakh scripts) using
//! caller-supplied TrueType/OpenType font bytes via `fontdue`, with zero system font access.

use fontdue::layout::{CoordinateSystem, Layout, LayoutSettings, TextStyle};
use fontdue::{Font, FontSettings};

use crate::pixel::{ImageView, PixelBuffer, PixelFormat};

use super::WatermarkError;

/// Default stamp opacity (`0.025`, i.e., `2.5%`).
pub const DEFAULT_STAMP_OPACITY: f32 = 0.025;

/// Minimum allowed stamp opacity (`0.005`, i.e., `0.5%`).
pub const MIN_STAMP_OPACITY: f32 = 0.005;

/// Maximum allowed stamp opacity (`0.15`, i.e., `15%`).
pub const MAX_STAMP_OPACITY: f32 = 0.15;

/// Default stamp font size in pixels (`14.0`).
pub const DEFAULT_STAMP_FONT_SIZE_PX: f32 = 14.0;

/// Minimum allowed stamp font size in pixels (`6.0`).
pub const MIN_STAMP_FONT_SIZE_PX: f32 = 6.0;

/// Maximum allowed stamp font size in pixels (`96.0`).
pub const MAX_STAMP_FONT_SIZE_PX: f32 = 96.0;

/// Default margin padding in pixels (`8`).
pub const DEFAULT_STAMP_PADDING_PX: u32 = 8;

/// Normalized page content bounding box in `[0.0, 1.0]` image coordinates.
///
/// Pixels strictly outside this box form the safe outer margins where visible stamps may be
/// placed without overlapping page content.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedCropBox {
    /// Left edge of content in `0.0..=1.0` (must satisfy `left < right`).
    pub left: f32,
    /// Top edge of content in `0.0..=1.0` (must satisfy `top < bottom`).
    pub top: f32,
    /// Right edge of content in `0.0..=1.0` (must satisfy `left < right`).
    pub right: f32,
    /// Bottom edge of content in `0.0..=1.0` (must satisfy `top < bottom`).
    pub bottom: f32,
}

impl NormalizedCropBox {
    /// Constructs and validates a normalized content crop box.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError::InvalidConfig`] if any coordinate is non-finite, outside
    /// `0.0..=1.0`, or if `left >= right` or `top >= bottom`.
    pub fn new(left: f32, top: f32, right: f32, bottom: f32) -> Result<Self, WatermarkError> {
        let box_val = Self {
            left,
            top,
            right,
            bottom,
        };
        box_val.validate()?;
        Ok(box_val)
    }

    /// Validates coordinate bounds.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError::InvalidConfig`] on invalid or non-finite coordinates.
    pub fn validate(&self) -> Result<(), WatermarkError> {
        let coords = [self.left, self.top, self.right, self.bottom];
        if coords
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(WatermarkError::InvalidConfig(format!(
                "crop_box coordinates must be finite and within 0.0..=1.0: {self:?}"
            )));
        }
        if self.left >= self.right || self.top >= self.bottom {
            return Err(WatermarkError::InvalidConfig(format!(
                "crop_box must satisfy left < right and top < bottom: {self:?}"
            )));
        }
        Ok(())
    }

    /// Converts this normalized box to conservative pixel bounds `(left, top, right, bottom)` on
    /// an image of dimensions `(width, height)`.
    ///
    /// `left` and `top` round down while `right` and `bottom` round up so no partially covered
    /// content pixel is classified as outer margin.
    #[must_use]
    pub fn to_pixel_bounds(&self, width: u32, height: u32) -> (u32, u32, u32, u32) {
        let wf = width as f32;
        let hf = height as f32;
        let left = (self.left * wf).floor().clamp(0.0, wf) as u32;
        let top = (self.top * hf).floor().clamp(0.0, hf) as u32;
        let right = (self.right * wf).ceil().clamp(left as f32, wf) as u32;
        let bottom = (self.bottom * hf).ceil().clamp(top as f32, hf) as u32;
        (left, top, right, bottom)
    }
}

/// Target placement policy for a low-opacity visible margin stamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MarginPlacement {
    /// Top-left margin region.
    TopLeft,
    /// Top-right margin region.
    TopRight,
    /// Bottom-left margin region.
    BottomLeft,
    /// Bottom-right margin region.
    BottomRight,
    /// Horizontally centered bottom margin region.
    BottomCenter,
    /// Automatically chooses the widest safe outer margin outside `crop_box`, falling back to
    /// bottom-right padding when no `crop_box` is provided or outer margins are zero.
    #[default]
    SafeOuterMargin,
}

/// Configuration for rendering a subtle visible margin stamp.
#[derive(Debug, Clone, PartialEq)]
pub struct MarginStampConfig {
    /// UTF-8 text to render (must contain at least one non-whitespace character).
    pub text: String,
    /// Blend opacity in `0.005..=0.15` (default `0.025`, i.e. `2.5%`).
    pub opacity: f32,
    /// Requested font size in pixels in `6.0..=96.0` (default `14.0`).
    pub font_size_px: f32,
    /// Margin placement strategy (default [`MarginPlacement::SafeOuterMargin`]).
    pub placement: MarginPlacement,
    /// Optional normalized content region that the stamp must not overlap when any outer margin
    /// exists.
    pub crop_box: Option<NormalizedCropBox>,
    /// Padding in pixels from the chosen margin edges (default `8`).
    pub padding_px: u32,
}

impl MarginStampConfig {
    /// Creates a configuration with default subtle opacity (`0.025`), `14.0` px font size,
    /// [`MarginPlacement::SafeOuterMargin`], and `8` px padding.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            opacity: DEFAULT_STAMP_OPACITY,
            font_size_px: DEFAULT_STAMP_FONT_SIZE_PX,
            placement: MarginPlacement::SafeOuterMargin,
            crop_box: None,
            padding_px: DEFAULT_STAMP_PADDING_PX,
        }
    }

    /// Validates all stamp configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError::InvalidConfig`] if `text` is blank, `opacity` or `font_size_px`
    /// is non-finite or out of range, or `crop_box` is invalid.
    pub fn validate(&self) -> Result<(), WatermarkError> {
        if self.text.trim().is_empty() {
            return Err(WatermarkError::InvalidConfig(
                "margin stamp text must not be empty".to_owned(),
            ));
        }
        if !self.opacity.is_finite()
            || !(MIN_STAMP_OPACITY..=MAX_STAMP_OPACITY).contains(&self.opacity)
        {
            return Err(WatermarkError::InvalidConfig(format!(
                "opacity must be finite and within {MIN_STAMP_OPACITY}..={MAX_STAMP_OPACITY}, got {}",
                self.opacity
            )));
        }
        if !self.font_size_px.is_finite()
            || !(MIN_STAMP_FONT_SIZE_PX..=MAX_STAMP_FONT_SIZE_PX).contains(&self.font_size_px)
        {
            return Err(WatermarkError::InvalidConfig(format!(
                "font_size_px must be finite and within {MIN_STAMP_FONT_SIZE_PX}..={MAX_STAMP_FONT_SIZE_PX}, got {}",
                self.font_size_px
            )));
        }
        if let Some(crop_box) = &self.crop_box {
            crop_box.validate()?;
        }
        Ok(())
    }
}

/// Pixel bounding box actually composited by [`MarginStamper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StampBounds {
    /// Leftmost modified bounding box coordinate in pixels.
    pub x: u32,
    /// Topmost modified bounding box coordinate in pixels.
    pub y: u32,
    /// Width of the composited bounding box in pixels.
    pub width: u32,
    /// Height of the composited bounding box in pixels.
    pub height: u32,
    /// Count of individual pixels with non-zero glyph coverage composited.
    pub drawn_pixels: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PixelRect {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl PixelRect {
    const fn width(self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    const fn height(self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }

    const fn is_empty(self) -> bool {
        self.width() == 0 || self.height() == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarginStripKind {
    FullImage,
    Top,
    Bottom,
    Left,
    Right,
}

/// Pure-Rust UTF-8 visible margin stamper backed by a caller-supplied TrueType/OpenType font.
pub struct MarginStamper {
    font: Font,
}

impl std::fmt::Debug for MarginStamper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MarginStamper").finish_non_exhaustive()
    }
}

impl MarginStamper {
    /// Parses a TrueType or OpenType font from caller-supplied bytes with zero system font access.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError::InvalidFont`] if `bytes` cannot be parsed by `fontdue`.
    pub fn from_font_bytes(bytes: &[u8]) -> Result<Self, WatermarkError> {
        let font = Font::from_bytes(bytes, FontSettings::default())
            .map_err(|err| WatermarkError::InvalidFont(err.to_owned()))?;
        Ok(Self { font })
    }

    /// Renders a low-opacity margin stamp onto a tightly packed copy of `image`.
    ///
    /// Supports [`PixelFormat::Gray8`], [`PixelFormat::Rgb8`], and [`PixelFormat::Rgba8`]
    /// (preserving alpha verbatim).
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError`] if `config` validation fails or pixel buffer allocation fails.
    pub fn stamp(
        &self,
        image: &ImageView<'_>,
        config: &MarginStampConfig,
    ) -> Result<PixelBuffer, WatermarkError> {
        config.validate()?;
        let mut buffer = copy_view_to_packed_buffer(image)?;
        let _ = self.stamp_in_place(&mut buffer, config)?;
        Ok(buffer)
    }

    /// Renders a low-opacity margin stamp directly into `buffer`, returning the exact pixel
    /// bounds modified.
    ///
    /// When `config.crop_box` leaves at least one non-zero outer margin, all drawn pixels are
    /// strictly clipped to that outer margin and never modify pixels inside `crop_box`.
    ///
    /// # Errors
    ///
    /// Returns [`WatermarkError::InvalidConfig`] if `config` validation fails, or
    /// [`WatermarkError::MarginTooSmall`] if the text cannot fit inside the selected margin strip
    /// without clipping even at [`MIN_STAMP_FONT_SIZE_PX`] (leaving `buffer` unmodified).
    pub fn stamp_in_place(
        &self,
        buffer: &mut PixelBuffer,
        config: &MarginStampConfig,
    ) -> Result<StampBounds, WatermarkError> {
        config.validate()?;

        let img_w = buffer.width();
        let img_h = buffer.height();

        let initial_bitmap = self.rasterize_text(&config.text, config.font_size_px);
        let (strip, strip_kind) = select_target_strip(
            img_w,
            img_h,
            config.placement,
            config.crop_box,
            initial_bitmap.height,
        );

        // Shrink font size proportionally down to MIN_STAMP_FONT_SIZE_PX whenever the initial
        // raster exceeds either dimension of the selected strip.
        let mut bitmap = initial_bitmap;
        let mut current_px = config.font_size_px;
        for _ in 0..2 {
            if bitmap.width <= strip.width() && bitmap.height <= strip.height() {
                break;
            }
            if current_px <= MIN_STAMP_FONT_SIZE_PX || strip.is_empty() {
                break;
            }
            let ratio_w = if bitmap.width > strip.width() {
                (strip.width() as f32) / (bitmap.width as f32)
            } else {
                1.0
            };
            let ratio_h = if bitmap.height > strip.height() {
                (strip.height() as f32) / (bitmap.height as f32)
            } else {
                1.0
            };
            let ratio = ratio_w.min(ratio_h) * 0.98;
            let next_px = (current_px * ratio).clamp(MIN_STAMP_FONT_SIZE_PX, current_px);
            if (next_px - current_px).abs() < f32::EPSILON {
                current_px = MIN_STAMP_FONT_SIZE_PX;
            } else {
                current_px = next_px;
            }
            bitmap = self.rasterize_text(&config.text, current_px);
        }

        if bitmap.width == 0 || bitmap.height == 0 {
            return Ok(StampBounds {
                x: strip.x0,
                y: strip.y0,
                width: 0,
                height: 0,
                drawn_pixels: 0,
            });
        }

        // Fail closed before drawing any pixel if the text still cannot fit without clipping.
        if bitmap.width > strip.width() || bitmap.height > strip.height() {
            return Err(WatermarkError::MarginTooSmall {
                required_width: bitmap.width,
                required_height: bitmap.height,
                available_width: strip.width(),
                available_height: strip.height(),
            });
        }

        let (origin_x, origin_y) = place_in_strip(
            strip,
            strip_kind,
            config.placement,
            bitmap.width,
            bitmap.height,
            config.padding_px,
        );

        let draw_x0 = origin_x.max(strip.x0);
        let draw_y0 = origin_y.max(strip.y0);
        let draw_x1 = origin_x.saturating_add(bitmap.width).min(strip.x1);
        let draw_y1 = origin_y.saturating_add(bitmap.height).min(strip.y1);

        if draw_x0 >= draw_x1 || draw_y0 >= draw_y1 {
            return Ok(StampBounds {
                x: draw_x0,
                y: draw_y0,
                width: 0,
                height: 0,
                drawn_pixels: 0,
            });
        }

        let ink = adaptive_ink_value(buffer, draw_x0, draw_y0, draw_x1, draw_y1);
        let drawn_pixels = composite_bitmap(
            buffer,
            &bitmap,
            origin_x,
            origin_y,
            PixelRect {
                x0: draw_x0,
                y0: draw_y0,
                x1: draw_x1,
                y1: draw_y1,
            },
            ink,
            config.opacity,
        );

        Ok(StampBounds {
            x: draw_x0,
            y: draw_y0,
            width: draw_x1 - draw_x0,
            height: draw_y1 - draw_y0,
            drawn_pixels,
        })
    }

    fn rasterize_text(&self, text: &str, px: f32) -> AlphaBitmap {
        let mut layout = Layout::new(CoordinateSystem::PositiveYDown);
        layout.reset(&LayoutSettings::default());
        layout.append(
            std::slice::from_ref(&self.font),
            &TextStyle::new(text, px, 0),
        );

        let mut glyphs = Vec::new();
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;

        for glyph in layout.glyphs() {
            if glyph.width == 0 || glyph.height == 0 {
                continue;
            }
            let (metrics, coverage) = self.font.rasterize_config(glyph.key);
            if metrics.width == 0 || metrics.height == 0 {
                continue;
            }
            let gx = glyph.x.floor() as i32;
            let gy = glyph.y.floor() as i32;
            min_x = min_x.min(gx);
            min_y = min_y.min(gy);
            max_x = max_x.max(gx.saturating_add(metrics.width as i32));
            max_y = max_y.max(gy.saturating_add(metrics.height as i32));
            glyphs.push((gx, gy, metrics.width, metrics.height, coverage));
        }

        if glyphs.is_empty() || max_x <= min_x || max_y <= min_y {
            return AlphaBitmap {
                width: 0,
                height: 0,
                alpha: Vec::new(),
            };
        }

        let width = (max_x - min_x) as usize;
        let height = (max_y - min_y) as usize;
        let mut alpha = vec![0u8; width * height];

        for (gx, gy, gw, gh, cov) in glyphs {
            let ox = (gx - min_x) as usize;
            let oy = (gy - min_y) as usize;
            for row in 0..gh {
                let dst_row = (oy + row) * width + ox;
                let src_row = row * gw;
                for col in 0..gw {
                    let existing = alpha[dst_row + col];
                    let incoming = cov[src_row + col];
                    if incoming > existing {
                        alpha[dst_row + col] = incoming;
                    }
                }
            }
        }

        AlphaBitmap {
            width: width as u32,
            height: height as u32,
            alpha,
        }
    }
}

struct AlphaBitmap {
    width: u32,
    height: u32,
    alpha: Vec<u8>,
}

fn copy_view_to_packed_buffer(image: &ImageView<'_>) -> Result<PixelBuffer, WatermarkError> {
    let row_bytes = image.row_bytes();
    let mut bytes = Vec::with_capacity(row_bytes * (image.height() as usize));
    for row in image.rows() {
        bytes.extend_from_slice(row);
    }
    Ok(PixelBuffer::new_packed(
        bytes,
        image.width(),
        image.height(),
        image.format(),
    )?)
}

fn select_target_strip(
    img_w: u32,
    img_h: u32,
    placement: MarginPlacement,
    crop_box: Option<NormalizedCropBox>,
    stamp_h: u32,
) -> (PixelRect, MarginStripKind) {
    let full = PixelRect {
        x0: 0,
        y0: 0,
        x1: img_w,
        y1: img_h,
    };
    let Some(cb) = crop_box else {
        return (full, MarginStripKind::FullImage);
    };

    let (cl, ct, cr, cb_y) = cb.to_pixel_bounds(img_w, img_h);
    let bottom = PixelRect {
        x0: 0,
        y0: cb_y,
        x1: img_w,
        y1: img_h,
    };
    let top = PixelRect {
        x0: 0,
        y0: 0,
        x1: img_w,
        y1: ct,
    };
    let right = PixelRect {
        x0: cr,
        y0: 0,
        x1: img_w,
        y1: img_h,
    };
    let left = PixelRect {
        x0: 0,
        y0: 0,
        x1: cl,
        y1: img_h,
    };

    if bottom.is_empty() && top.is_empty() && right.is_empty() && left.is_empty() {
        return (full, MarginStripKind::FullImage);
    }

    let best_safe = || -> (PixelRect, MarginStripKind) {
        let best_h = if bottom.height() >= top.height() {
            (bottom, MarginStripKind::Bottom, bottom.height())
        } else {
            (top, MarginStripKind::Top, top.height())
        };
        let best_v = if right.width() >= left.width() {
            (right, MarginStripKind::Right, right.width())
        } else {
            (left, MarginStripKind::Left, left.width())
        };

        // Prefer a horizontal margin when it can accommodate the stamp height or is at least
        // as thick as the widest vertical margin.
        let min_preferred_h = stamp_h.clamp(1, 8);
        if best_h.2 >= min_preferred_h || best_h.2 >= best_v.2 {
            (best_h.0, best_h.1)
        } else {
            (best_v.0, best_v.1)
        }
    };

    match placement {
        MarginPlacement::SafeOuterMargin => best_safe(),
        MarginPlacement::BottomRight => {
            if !bottom.is_empty() {
                (bottom, MarginStripKind::Bottom)
            } else if !right.is_empty() {
                (right, MarginStripKind::Right)
            } else {
                best_safe()
            }
        }
        MarginPlacement::BottomLeft => {
            if !bottom.is_empty() {
                (bottom, MarginStripKind::Bottom)
            } else if !left.is_empty() {
                (left, MarginStripKind::Left)
            } else {
                best_safe()
            }
        }
        MarginPlacement::BottomCenter => {
            if !bottom.is_empty() {
                (bottom, MarginStripKind::Bottom)
            } else if !top.is_empty() {
                (top, MarginStripKind::Top)
            } else {
                best_safe()
            }
        }
        MarginPlacement::TopRight => {
            if !top.is_empty() {
                (top, MarginStripKind::Top)
            } else if !right.is_empty() {
                (right, MarginStripKind::Right)
            } else {
                best_safe()
            }
        }
        MarginPlacement::TopLeft => {
            if !top.is_empty() {
                (top, MarginStripKind::Top)
            } else if !left.is_empty() {
                (left, MarginStripKind::Left)
            } else {
                best_safe()
            }
        }
    }
}

fn place_in_strip(
    strip: PixelRect,
    kind: MarginStripKind,
    placement: MarginPlacement,
    stamp_w: u32,
    stamp_h: u32,
    padding_px: u32,
) -> (u32, u32) {
    let slack_x = strip.width().saturating_sub(stamp_w);
    let slack_y = strip.height().saturating_sub(stamp_h);
    let pad_x = padding_px.min(slack_x);
    let pad_y = padding_px.min(slack_y);

    let x = match placement {
        MarginPlacement::TopLeft | MarginPlacement::BottomLeft => strip.x0 + pad_x,
        MarginPlacement::BottomCenter => strip.x0 + slack_x / 2,
        MarginPlacement::TopRight | MarginPlacement::BottomRight => {
            strip.x0 + slack_x.saturating_sub(pad_x)
        }
        MarginPlacement::SafeOuterMargin => match kind {
            MarginStripKind::Left | MarginStripKind::Right => strip.x0 + slack_x / 2,
            MarginStripKind::FullImage | MarginStripKind::Top | MarginStripKind::Bottom => {
                strip.x0 + slack_x.saturating_sub(pad_x)
            }
        },
    };

    let y = match placement {
        MarginPlacement::TopLeft | MarginPlacement::TopRight => strip.y0 + pad_y,
        MarginPlacement::BottomLeft
        | MarginPlacement::BottomRight
        | MarginPlacement::BottomCenter => strip.y0 + slack_y.saturating_sub(pad_y),
        MarginPlacement::SafeOuterMargin => match kind {
            MarginStripKind::Top | MarginStripKind::Bottom => strip.y0 + slack_y / 2,
            MarginStripKind::FullImage | MarginStripKind::Left | MarginStripKind::Right => {
                strip.y0 + slack_y.saturating_sub(pad_y)
            }
        },
    };

    (x, y)
}

fn adaptive_ink_value(buffer: &PixelBuffer, x0: u32, y0: u32, x1: u32, y1: u32) -> u8 {
    let format = buffer.format();
    let stride = buffer.stride();
    let bytes = buffer.bytes();
    let mut sum_luma = 0.0f64;
    let mut count = 0u64;

    for y in y0..y1 {
        let row_offset = (y as usize) * stride;
        for x in x0..x1 {
            let luma = match format {
                PixelFormat::Gray8 => f64::from(bytes[row_offset + x as usize]),
                PixelFormat::Rgb8 => {
                    let i = row_offset + (x as usize) * 3;
                    0.2126 * f64::from(bytes[i])
                        + 0.7152 * f64::from(bytes[i + 1])
                        + 0.0722 * f64::from(bytes[i + 2])
                }
                PixelFormat::Rgba8 => {
                    let i = row_offset + (x as usize) * 4;
                    0.2126 * f64::from(bytes[i])
                        + 0.7152 * f64::from(bytes[i + 1])
                        + 0.0722 * f64::from(bytes[i + 2])
                }
            };
            sum_luma += luma;
            count += 1;
        }
    }

    if count == 0 || (sum_luma / count as f64) >= 128.0 {
        0u8
    } else {
        255u8
    }
}

fn composite_bitmap(
    buffer: &mut PixelBuffer,
    bitmap: &AlphaBitmap,
    origin_x: u32,
    origin_y: u32,
    clip: PixelRect,
    ink: u8,
    opacity: f32,
) -> usize {
    let format = buffer.format();
    let stride = buffer.stride();
    let bytes = buffer.bytes_mut();
    let bmp_w = bitmap.width as usize;
    let ink_f = f32::from(ink);
    let mut drawn = 0usize;

    for y in clip.y0..clip.y1 {
        let by = (y - origin_y) as usize;
        let row_offset = (y as usize) * stride;
        for x in clip.x0..clip.x1 {
            let bx = (x - origin_x) as usize;
            let cov = bitmap.alpha[by * bmp_w + bx];
            if cov == 0 {
                continue;
            }
            let alpha = (f32::from(cov) / 255.0) * opacity;
            let inv = 1.0 - alpha;
            match format {
                PixelFormat::Gray8 => {
                    let i = row_offset + x as usize;
                    bytes[i] = blend_u8(bytes[i], ink_f, alpha, inv);
                }
                PixelFormat::Rgb8 => {
                    let i = row_offset + (x as usize) * 3;
                    bytes[i] = blend_u8(bytes[i], ink_f, alpha, inv);
                    bytes[i + 1] = blend_u8(bytes[i + 1], ink_f, alpha, inv);
                    bytes[i + 2] = blend_u8(bytes[i + 2], ink_f, alpha, inv);
                }
                PixelFormat::Rgba8 => {
                    let i = row_offset + (x as usize) * 4;
                    bytes[i] = blend_u8(bytes[i], ink_f, alpha, inv);
                    bytes[i + 1] = blend_u8(bytes[i + 1], ink_f, alpha, inv);
                    bytes[i + 2] = blend_u8(bytes[i + 2], ink_f, alpha, inv);
                    // Alpha channel is preserved verbatim.
                }
            }
            drawn += 1;
        }
    }

    drawn
}

#[inline]
fn blend_u8(src: u8, ink: f32, alpha: f32, inv_alpha: f32) -> u8 {
    (inv_alpha * f32::from(src) + alpha * ink)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn stamper_is_send_and_sync() {
        assert_send_sync::<MarginStamper>();
    }

    #[test]
    fn rejects_invalid_font_and_configs() {
        assert!(matches!(
            MarginStamper::from_font_bytes(b"not a ttf"),
            Err(WatermarkError::InvalidFont(_))
        ));

        let mut cfg = MarginStampConfig::new("   ");
        assert!(matches!(
            cfg.validate(),
            Err(WatermarkError::InvalidConfig(_))
        ));

        cfg = MarginStampConfig::new("ID-42");
        cfg.opacity = 0.0;
        assert!(matches!(
            cfg.validate(),
            Err(WatermarkError::InvalidConfig(_))
        ));
        cfg.opacity = 0.5;
        assert!(matches!(
            cfg.validate(),
            Err(WatermarkError::InvalidConfig(_))
        ));

        cfg = MarginStampConfig::new("ID-42");
        cfg.font_size_px = 4.0;
        assert!(matches!(
            cfg.validate(),
            Err(WatermarkError::InvalidConfig(_))
        ));
        cfg.font_size_px = 128.0;
        assert!(matches!(
            cfg.validate(),
            Err(WatermarkError::InvalidConfig(_))
        ));

        assert!(matches!(
            NormalizedCropBox::new(0.5, 0.1, 0.5, 0.9),
            Err(WatermarkError::InvalidConfig(_))
        ));
        assert!(matches!(
            NormalizedCropBox::new(-0.1, 0.1, 0.9, 0.9),
            Err(WatermarkError::InvalidConfig(_))
        ));
        assert!(matches!(
            NormalizedCropBox::new(0.1, 0.1, 1.1, 0.9),
            Err(WatermarkError::InvalidConfig(_))
        ));
        assert!(matches!(
            NormalizedCropBox::new(f32::NAN, 0.1, 0.9, 0.9),
            Err(WatermarkError::InvalidConfig(_))
        ));
    }
}
