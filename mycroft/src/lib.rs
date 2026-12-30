#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::needless_range_loop,
    clippy::precedence,
    clippy::similar_names,
    clippy::unreadable_literal
)]

#[cfg(panic = "abort")]
compile_error!("mycroft crate requires panic = \"unwind\" to isolate third-party decoder panics");

mod choice;
mod codec;
mod colour;
mod container;
mod encoder;
mod obu;
mod orientation;
mod photo;
mod planes;
mod profile;
mod source;
mod stored;

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use mixing::{Coder, Knowledge};
use rav1d::src::packed::{self, Picture};

pub use choice::Judge;
pub use codec::{CloseCodec, Codec, CodecError, CodecId, Codecs, Raw};
pub use encoder::{Format, Settings};
pub use mixing::TableError;
pub use photo::Photo;
pub use photo::tables::TableError as PhotoTableError;
pub use photo::v2::{DEFAULT_STRIP_MCU_ROWS, Photo2};
pub use still::{Effort, EncodeError, Quality};
pub use stored::{STILL_1, StillCodec, register};

/// Maximum pixel count accepted when decoding or encoding a still image.
pub const MOST_PIXELS: usize = 2_560 * 2_560;
/// Stable wire codec identifier for `photo-1`.
pub const PHOTO_1: CodecId = CodecId(3);
/// Stable wire codec identifier for `photo-2`.
pub const PHOTO_2: CodecId = CodecId(6);

const TILE_PADDING: [u8; 16] = [0x80; 16];

thread_local! {
    static CONTAINED: Cell<bool> = const { Cell::new(false) };
}

/// Errors returned when encoding or decoding `still-1` images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum MediaError {
    #[error("still image is damaged: {0}")]
    Damaged(&'static str),
    #[error("still image uses unknown version {0}")]
    UnknownVersion(u8),
    #[error("jpeg cannot be read")]
    Source,
    #[error("jpeg colours cannot be converted to srgb")]
    Colours,
    #[error("image of {width} by {height} is too large")]
    TooLarge { width: usize, height: usize },
    #[error("av1 stream cannot be packed: {0}")]
    Unpackable(&'static str),
    #[error("av1 encoding failed")]
    Encode(#[from] EncodeError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Colour {
    Opponent = 0,
    Video = 1,
}

/// Decoded 8-bit sRGB image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Loaded `still-1` encoder/decoder holding shared probability-mixing tables.
#[derive(Debug, Clone)]
pub struct Still {
    knowledge: Arc<Knowledge>,
}

impl Still {
    /// Load built-in `still-1` probability-mixing tables.
    pub fn load() -> Result<Self, TableError> {
        Ok(Self {
            knowledge: Arc::new(Knowledge::load()?),
        })
    }

    /// Decode a `still-1` compact payload into an 8-bit sRGB [`Image`].
    pub fn decode(&self, file: &[u8]) -> Result<Image, MediaError> {
        let (colour, picture) = self.unpack(file)?;
        let rgb = contained(|| {
            Some(match colour {
                Colour::Opponent => colour::rgb_from_opponent(&picture),
                Colour::Video => colour::rgb_from_video(&picture),
            })
        })
        .ok_or(MediaError::Damaged("colour decode"))?;
        Ok(Image {
            width: picture.width,
            height: picture.height,
            rgb,
        })
    }

    fn unpack(&self, file: &[u8]) -> Result<(Colour, Picture), MediaError> {
        let (colour, payload) = container::open(file)?;
        let picture = contained(|| self.read(payload)).ok_or(MediaError::Damaged("contents"))?;
        let fits = match colour {
            Colour::Opponent => picture.halved == (true, true),
            Colour::Video => picture.halved.0 == picture.halved.1,
        };
        if fits && !picture.planes[1].is_empty() {
            Ok((colour, picture))
        } else {
            Err(MediaError::Damaged("colour layout"))
        }
    }

    fn read(&self, payload: &[u8]) -> Option<Picture> {
        let (mut coder, [sequence, mut frame]) = Coder::decoder(&self.knowledge, payload.to_vec());
        if coder.is_exhausted() {
            return None;
        }
        let (width, height) = obu::dimensions(&sequence)?;
        if width.checked_mul(height)? > payload.len().saturating_mul(16_384).max(16_384) {
            return None;
        }
        coder.resize(width, height);
        frame.extend(TILE_PADDING);
        let stream = obu::join(&sequence, &frame);
        let (picture, coder) = packed::decode(&stream, Some(coder)).ok()?;
        coder.filter(|c| !c.is_exhausted()).map(|_| picture)
    }
}

/// Configure the maximum worker thread count for both `still-1` and `photo-2`.
///
/// Passing `None` restores automatic detection based on available parallelism.
pub fn configure_max_threads(max_threads: Option<usize>) {
    stored::configure_max_threads(max_threads);
    photo::v2::configure_max_threads(max_threads);
}

/// Register `photo-1`, `photo-2`, and `still-1` into `codecs`.
pub fn register_all(codecs: &mut Codecs, quality: Quality) -> Result<(), CodecError> {
    codecs.add(Photo::default())?;
    codecs.add(Photo2::new())?;
    register(codecs, quality)?;
    Ok(())
}

/// Return `true` if the current thread is inside a panic-contained decoder call.
pub fn is_contained() -> bool {
    CONTAINED.get()
}

fn contained<T>(work: impl FnOnce() -> Option<T>) -> Option<T> {
    let before = CONTAINED.replace(true);
    let outcome = catch_unwind(AssertUnwindSafe(work));
    CONTAINED.set(before);
    outcome.ok().flatten()
}
