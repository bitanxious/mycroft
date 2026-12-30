use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::available_parallelism;
use std::time::{Duration, Instant};

use mixing::TableError;
use parking_lot::{Condvar, Mutex};
use png::{BitDepth, ColorType, Encoder, SrgbRenderingIntent};

use crate::codec::{CloseCodec, CodecError, CodecId, Codecs};
use crate::{Image, MediaError, Quality, Still};

/// Stable wire codec identifier for `still-1`.
pub const STILL_1: CodecId = CodecId(4);

const MOST_READERS: usize = 2;
const MAX_MEDIA_BYTES: usize = 1 << 26;
const LIMIT_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

static MAX_MEDIA_THREADS: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn configure_max_threads(max_threads: Option<usize>) {
    MAX_MEDIA_THREADS.store(max_threads.unwrap_or(0), Ordering::Release);
}

/// Lossy AV1 still [`CloseCodec`] implementation (`still-1`).
pub struct StillCodec {
    still: OnceLock<Result<Still, TableError>>,
    quality: Quality,
    writers: Limit,
    readers: Limit,
}

/// Register `still-1` into `codecs` using the given encoding `quality`.
pub fn register(codecs: &mut Codecs, quality: Quality) -> Result<(), CodecError> {
    codecs.add_close(StillCodec::new(quality))
}

struct Limit {
    free: Mutex<usize>,
    freed: Condvar,
}

struct Turn<'a>(&'a Limit);

impl Limit {
    fn new(most: usize) -> Self {
        Self {
            free: Mutex::new(most),
            freed: Condvar::new(),
        }
    }

    fn turn(&self) -> Option<Turn<'_>> {
        let deadline = Instant::now() + LIMIT_WAIT_TIMEOUT;
        let mut free = self.free.lock();
        while *free == 0 {
            if self.freed.wait_until(&mut free, deadline).timed_out() && *free == 0 {
                return None;
            }
        }
        *free -= 1;
        Some(Turn(self))
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.free.lock() += 1;
        self.0.freed.notify_one();
    }
}

impl StillCodec {
    pub fn new(quality: Quality) -> Self {
        let cap = MAX_MEDIA_THREADS.load(Ordering::Acquire);
        let cores = if cap > 0 {
            cap
        } else {
            available_parallelism().map_or(1, usize::from)
        };
        let readers = if cap > 0 {
            MOST_READERS.min(cap).max(1)
        } else {
            MOST_READERS
        };
        Self {
            still: OnceLock::new(),
            quality,
            writers: Limit::new((cores / 2).max(1)),
            readers: Limit::new(readers),
        }
    }

    fn still(&self) -> Result<&Still, CodecError> {
        let still = self.still.get_or_init(Still::load);
        still
            .as_ref()
            .map_err(|_| CodecError::Damaged("built-in image table"))
    }
}

impl CloseCodec for StillCodec {
    fn id(&self) -> CodecId {
        STILL_1
    }

    fn name(&self) -> &'static str {
        "still-1"
    }

    fn shrink(&self, file: &[u8]) -> Result<Vec<u8>, CodecError> {
        if file.len() > MAX_MEDIA_BYTES {
            return Err(CodecError::TooLarge(file.len()));
        }
        let still = self.still()?;
        let _turn = self
            .writers
            .turn()
            .ok_or(CodecError::Unsuitable("still encoder busy"))?;
        Ok(still.encode(file, self.quality)?)
    }

    fn restore(&self, packed: &[u8]) -> Result<Vec<u8>, CodecError> {
        if packed.len() > MAX_MEDIA_BYTES {
            return Err(CodecError::TooLarge(packed.len()));
        }
        let still = self.still()?;
        let _turn = self
            .readers
            .turn()
            .ok_or(CodecError::Unsuitable("still decoder busy"))?;
        png(&still.decode(packed)?).ok_or(CodecError::Damaged("image size"))
    }
}

impl From<MediaError> for CodecError {
    fn from(error: MediaError) -> Self {
        match error {
            MediaError::Damaged(reason) => Self::Damaged(reason),
            MediaError::UnknownVersion(_) => Self::Damaged("unknown image version"),
            MediaError::Source => Self::Unsuitable("jpeg cannot be read"),
            MediaError::Colours => Self::Unsuitable("colours cannot be converted"),
            MediaError::TooLarge { .. } => Self::Unsuitable("image is too large"),
            MediaError::Unpackable(reason) => Self::Unsuitable(reason),
            MediaError::Encode(_) => Self::Unsuitable("av1 encoding failed"),
        }
    }
}

fn png(image: &Image) -> Option<Vec<u8>> {
    let size = |side: usize| u32::try_from(side).ok();
    let mut file = Vec::new();
    let mut encoder = Encoder::new(&mut file, size(image.width)?, size(image.height)?);
    encoder.set_color(ColorType::Rgb);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_source_srgb(SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header().ok()?;
    writer.write_image_data(&image.rgb).ok()?;
    writer.finish().ok()?;
    Some(file)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    const JPEG: &[u8] = include_bytes!("../tests/samples/first.jpg");

    #[test]
    fn restored_files_are_pngs_with_the_decoded_pixels() {
        let codec = StillCodec::new(Quality::new(55).unwrap());
        let packed = codec.shrink(JPEG).unwrap();
        assert!(packed.len() < JPEG.len());
        let file = codec.restore(&packed).unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(file))
            .read_info()
            .unwrap();
        let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut pixels).unwrap();
        assert_eq!(pixels, codec.still().unwrap().decode(&packed).unwrap().rgb);
    }

    #[test]
    fn unsuitable_and_damaged_files_are_told_apart() {
        let codec = StillCodec::new(Quality::new(55).unwrap());
        assert!(matches!(
            codec.shrink(b"not a picture"),
            Err(CodecError::Unsuitable(_))
        ));
        assert!(matches!(codec.restore(b"no"), Err(CodecError::Damaged(_))));
    }

    #[test]
    fn a_limit_is_never_passed() {
        let limit = Limit::new(2);
        let (inside, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let _turn = limit.turn().unwrap();
                    let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(5));
                    inside.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(most.into_inner(), 2);
        assert_eq!(*limit.free.lock(), 2);
    }
}
