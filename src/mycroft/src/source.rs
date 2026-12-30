use std::io::Cursor;

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::profile::Conversion;
use crate::{Image, MOST_PIXELS, MediaError, orientation};

const LONGEST_SIDE: usize = 1 << 14;
const PROFILE_SEGMENT: u8 = 0xe2;
const LAST_HEADER: u8 = 0xda;

pub(crate) fn read(jpeg: &[u8]) -> Result<Image, MediaError> {
    let options = DecoderOptions::default()
        .set_max_width(LONGEST_SIDE)
        .set_max_height(LONGEST_SIDE)
        .set_strict_mode(true)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(Cursor::new(jpeg), options);
    decoder.decode_headers().map_err(|_| MediaError::Source)?;
    let (width, height) = decoder.dimensions().ok_or(MediaError::Source)?;
    let pixels = width.saturating_mul(height);
    if pixels == 0 || pixels > MOST_PIXELS {
        return Err(MediaError::TooLarge { width, height });
    }
    let grey = match decoder.input_colorspace() {
        Some(ColorSpace::Luma) => true,
        Some(ColorSpace::YCbCr | ColorSpace::RGB) => false,
        _ => return Err(MediaError::Colours),
    };
    let conversion = match decoder.icc_profile() {
        Some(profile) => Some(Conversion::from_profile(&profile, grey).ok_or(MediaError::Colours)?),
        None if has_profile(jpeg) => return Err(MediaError::Colours),
        None => None,
    };
    let rgb = decoder.decode().map_err(|_| MediaError::Source)?;
    if rgb.len() != pixels * 3 {
        return Err(MediaError::Source);
    }
    let mut image = Image { width, height, rgb };
    if let Some(conversion) = conversion.filter(Conversion::is_needed) {
        conversion.apply(&mut image);
    }
    Ok(match decoder.exif() {
        Some(exif) => orientation::upright(image, exif),
        None => image,
    })
}

fn has_profile(jpeg: &[u8]) -> bool {
    let mut rest = jpeg.get(2..).unwrap_or_default();
    while let [0xff, marker, tail @ ..] = rest {
        if *marker == 0xff {
            rest = &rest[1..];
            continue;
        }
        let Some(size) = tail.first_chunk().map(|size| u16::from_be_bytes(*size)) else {
            return false;
        };
        let Some((segment, next)) = tail.split_at_checked(usize::from(size)) else {
            return false;
        };
        if *marker == LAST_HEADER {
            return false;
        }
        if *marker == PROFILE_SEGMENT
            && segment
                .get(2..)
                .is_some_and(|s| s.starts_with(b"ICC_PROFILE\0"))
        {
            return true;
        }
        rest = next;
    }
    false
}
