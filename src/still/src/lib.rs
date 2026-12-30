use std::ffi::{CStr, c_int, c_uint};
use std::mem::MaybeUninit;
use std::ptr::{NonNull, null, null_mut};

use libaom_sys as aom;

pub const MOST_PIXELS: usize = 4_096 * 4_096;
pub const HIGHEST_SAMPLE: u16 = 1_023;

const WORST_QUANTIZER: c_uint = 63;
const DESCRIPTION: [(c_uint, c_int); 4] = [
    (aom::AV1E_SET_COLOR_PRIMARIES, 1),
    (aom::AV1E_SET_TRANSFER_CHARACTERISTICS, 13),
    (aom::AV1E_SET_MATRIX_COEFFICIENTS, 6),
    (aom::AV1E_SET_COLOR_RANGE, 1),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum EncodeError {
    #[error("planes do not match a picture of {width} by {height}")]
    Shape { width: usize, height: usize },
    #[error("libaom failed at {step} with code {code}")]
    Library { step: &'static str, code: c_uint },
    #[error("libaom returned no picture")]
    Empty,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Quality(u8);

impl Quality {
    pub const fn new(value: u8) -> Option<Self> {
        if value <= 99 { Some(Self(value)) } else { None }
    }

    pub const fn get(self) -> u8 {
        self.0
    }

    fn quantizer(self) -> c_int {
        ((100 - c_int::from(self.0)) * 63 + 50) / 100
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Effort {
    #[default]
    Standard,
    Slow,
}

impl Effort {
    fn speed(self) -> c_int {
        match self {
            Self::Standard => 2,
            Self::Slow => 0,
        }
    }

    fn options(self) -> &'static [(&'static CStr, &'static CStr)] {
        match self {
            Self::Standard => &[(c"tune", c"ssimulacra2")],
            Self::Slow => &[(c"tune", c"ssimulacra2"), (c"deltaq-strength", c"50")],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Chroma {
    Halved,
    Full,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Planes {
    pub width: usize,
    pub height: usize,
    pub chroma: Chroma,
    pub samples: [Vec<u16>; 3],
}

impl Planes {
    fn size(&self, plane: usize) -> (usize, usize) {
        match (plane, self.chroma) {
            (1.., Chroma::Halved) => (self.width.div_ceil(2), self.height.div_ceil(2)),
            _ => (self.width, self.height),
        }
    }

    fn checked_size(&self) -> Result<(c_uint, c_uint), EncodeError> {
        let (width, height) = (self.width, self.height);
        let error = EncodeError::Shape { width, height };
        let fits = (0..3).all(|plane| {
            let (width, height) = self.size(plane);
            let samples = &self.samples[plane];
            samples.len() == width * height && samples.iter().all(|&s| s <= HIGHEST_SAMPLE)
        });
        if width == 0 || height == 0 || width.saturating_mul(height) > MOST_PIXELS || !fits {
            return Err(error);
        }
        let narrow = |size: usize| c_uint::try_from(size).map_err(|_| error);
        Ok((narrow(width)?, narrow(height)?))
    }
}

pub fn encode(planes: &Planes, quality: Quality, effort: Effort) -> Result<Vec<u8>, EncodeError> {
    let (width, height) = planes.checked_size()?;
    let frame = Frame::copy_from(planes, width, height)?;
    let mut encoder = Encoder::open(planes.chroma, width, height)?;
    encoder.configure(quality, effort)?;
    let mut stream = encoder.submit(Some(&frame))?;
    loop {
        let more = encoder.submit(None)?;
        if more.is_empty() {
            break;
        }
        stream.extend(more);
    }
    if stream.is_empty() {
        return Err(EncodeError::Empty);
    }
    Ok(stream)
}

fn check(step: &'static str, code: aom::aom_codec_err_t) -> Result<(), EncodeError> {
    if code == aom::AOM_CODEC_OK {
        Ok(())
    } else {
        Err(EncodeError::Library { step, code })
    }
}

struct Frame(NonNull<aom::aom_image_t>);

impl Frame {
    fn copy_from(planes: &Planes, width: c_uint, height: c_uint) -> Result<Self, EncodeError> {
        let format = match planes.chroma {
            Chroma::Halved => aom::AOM_IMG_FMT_I42016,
            Chroma::Full => aom::AOM_IMG_FMT_I44416,
        };
        let raw = unsafe { aom::aom_img_alloc(null_mut(), format, width, height, 16) };
        let frame = Self(NonNull::new(raw).ok_or(EncodeError::Library {
            step: "allocating the frame",
            code: aom::AOM_CODEC_MEM_ERROR,
        })?);
        let image = unsafe { frame.0.as_ref() };
        for (plane, samples) in planes.samples.iter().enumerate() {
            let (width, _) = planes.size(plane);
            let stride = usize::try_from(image.stride[plane]).map_err(|_| EncodeError::Empty)?;
            for (row, line) in samples.chunks_exact(width).enumerate() {
                unsafe {
                    let start = image.planes[plane].add(row * stride);
                    start.copy_from_nonoverlapping(line.as_ptr().cast(), size_of_val(line));
                }
            }
        }
        Ok(frame)
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        unsafe { aom::aom_img_free(self.0.as_ptr()) };
    }
}

struct Encoder(Box<aom::aom_codec_ctx_t>);

impl Encoder {
    fn open(chroma: Chroma, width: c_uint, height: c_uint) -> Result<Self, EncodeError> {
        let interface = unsafe { aom::aom_codec_av1_cx() };
        let mut config = MaybeUninit::zeroed();
        let code = unsafe {
            aom::aom_codec_enc_config_default(
                interface,
                config.as_mut_ptr(),
                aom::AOM_USAGE_ALL_INTRA,
            )
        };
        check("reading the default settings", code)?;
        let mut config: aom::aom_codec_enc_cfg_t = unsafe { config.assume_init() };
        config.rc_end_usage = aom::AOM_Q;
        config.g_profile = c_uint::from(chroma == Chroma::Full);
        config.g_bit_depth = aom::AOM_BITS_10;
        config.g_input_bit_depth = 10;
        config.g_w = width;
        config.g_h = height;
        config.g_limit = 1;
        config.g_threads = 1;
        config.rc_min_quantizer = 0;
        config.rc_max_quantizer = WORST_QUANTIZER;
        let mut context = Box::new(unsafe { MaybeUninit::zeroed().assume_init() });
        let code = unsafe {
            aom::aom_codec_enc_init_ver(
                &raw mut *context,
                interface,
                &raw const config,
                aom::AOM_CODEC_USE_HIGHBITDEPTH.into(),
                aom::AOM_ENCODER_ABI_VERSION.cast_signed(),
            )
        };
        check("opening the encoder", code)?;
        Ok(Self(context))
    }

    fn configure(&mut self, quality: Quality, effort: Effort) -> Result<(), EncodeError> {
        self.control(aom::AOME_SET_CQ_LEVEL, quality.quantizer())?;
        self.control(aom::AOME_SET_CPUUSED, effort.speed())?;
        for (control, value) in DESCRIPTION {
            self.control(control, value)?;
        }
        self.control(aom::AV1E_SET_SKIP_POSTPROC_FILTERING, 1)?;
        for (name, value) in effort.options() {
            let code = unsafe {
                aom::aom_codec_set_option(&raw mut *self.0, name.as_ptr(), value.as_ptr())
            };
            check("setting an option", code)?;
        }
        Ok(())
    }

    fn control(&mut self, control: c_uint, value: c_int) -> Result<(), EncodeError> {
        let code =
            unsafe { aom::aom_codec_control(&raw mut *self.0, control.cast_signed(), value) };
        check("changing a setting", code)
    }

    fn submit(&mut self, frame: Option<&Frame>) -> Result<Vec<u8>, EncodeError> {
        let image = frame.map_or(null(), |frame| frame.0.as_ptr().cast_const());
        let code = unsafe { aom::aom_codec_encode(&raw mut *self.0, image, 0, 1, 0) };
        check("encoding", code)?;
        let mut stream = Vec::new();
        let mut position = null();
        loop {
            let packet =
                unsafe { aom::aom_codec_get_cx_data(&raw mut *self.0, &raw mut position).as_ref() };
            let Some(packet) = packet else {
                return Ok(stream);
            };
            if packet.kind == aom::AOM_CODEC_CX_FRAME_PKT {
                let data = unsafe { packet.data.frame };
                if data.sz > 0 {
                    if data.buf.is_null() {
                        return Err(EncodeError::Empty);
                    }
                    let bytes =
                        unsafe { std::slice::from_raw_parts(data.buf.cast::<u8>(), data.sz) };
                    stream.extend_from_slice(bytes);
                }
            }
        }
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { aom::aom_codec_destroy(&raw mut *self.0) };
    }
}
