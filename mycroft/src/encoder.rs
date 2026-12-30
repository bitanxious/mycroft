use mixing::Coder;
use rav1d::src::packed;
use still::{Chroma, Effort, Quality};

use crate::choice::{Trial, relative_size};
use crate::{Colour, Image, Judge, MediaError, Still, contained, container, obu, planes, source};

const TRIAL_QUALITIES: [Option<Quality>; 4] = [
    Quality::new(15),
    Quality::new(35),
    Quality::new(55),
    Quality::new(75),
];

const LARGE_PIXELS: usize = 300_000;
const MOST_LOST_COLOUR: f64 = 14.0 / 255.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    Opponent,
    Video,
    VideoFull,
}

impl Format {
    pub const ALL: [Self; 3] = [Self::Opponent, Self::Video, Self::VideoFull];

    fn suited_to(image: &Image) -> Self {
        if planes::lost_colour(image) > MOST_LOST_COLOUR {
            Self::VideoFull
        } else if image.width * image.height > LARGE_PIXELS {
            Self::Video
        } else {
            Self::Opponent
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Settings {
    pub quality: Quality,
    pub format: Option<Format>,
    pub effort: Effort,
}

impl From<Quality> for Settings {
    fn from(quality: Quality) -> Self {
        Self {
            quality,
            format: None,
            effort: Effort::default(),
        }
    }
}

impl Still {
    pub fn encode(
        &self,
        jpeg: &[u8],
        settings: impl Into<Settings>,
    ) -> Result<Vec<u8>, MediaError> {
        let settings = settings.into();
        let image = read(jpeg)?;
        let format = settings.format.unwrap_or_else(|| Format::suited_to(&image));
        self.encode_image(&image, settings.quality, format, settings.effort)
    }

    pub fn choose_format(&self, jpeg: &[u8], judge: &impl Judge) -> Result<Format, MediaError> {
        let image = read(jpeg)?;
        let base = self.trials(&image, Format::Opponent, judge)?;
        let mut best = (Format::Opponent, 0.0);
        for format in [Format::Video, Format::VideoFull] {
            let size = relative_size(&base, &self.trials(&image, format, judge)?);
            if size < best.1 {
                best = (format, size);
            }
        }
        Ok(best.0)
    }

    fn trials(
        &self,
        image: &Image,
        format: Format,
        judge: &impl Judge,
    ) -> Result<Vec<Trial>, MediaError> {
        let qualities = TRIAL_QUALITIES.into_iter().flatten();
        qualities
            .map(|quality| {
                let file = self.encode_image(image, quality, format, Effort::default())?;
                Ok(Trial {
                    bytes: file.len(),
                    distances: judge.distances(image, &self.decode(&file)?),
                })
            })
            .collect()
    }

    fn encode_image(
        &self,
        image: &Image,
        quality: Quality,
        format: Format,
        effort: Effort,
    ) -> Result<Vec<u8>, MediaError> {
        let (planes, colour) = match format {
            Format::Opponent => (planes::opponent(image), Colour::Opponent),
            Format::Video => (planes::video(image, Chroma::Halved), Colour::Video),
            Format::VideoFull => (planes::video(image, Chroma::Full), Colour::Video),
        };
        self.pack(&still::encode(&planes, quality, effort)?, colour)
    }

    fn pack(&self, stream: &[u8], colour: Colour) -> Result<Vec<u8>, MediaError> {
        let parts = obu::still_parts(stream);
        let [sequence, frame] = parts.ok_or(MediaError::Unpackable("not one still picture"))?;
        let (width, height) =
            obu::dimensions(sequence).ok_or(MediaError::Unpackable("sequence header"))?;
        let mut coder = Coder::encoder(&self.knowledge, sequence.to_vec(), frame.to_vec());
        coder.resize(width, height);
        let (picture, coder) = contained(|| packed::decode(stream, Some(coder)).ok())
            .ok_or(MediaError::Unpackable("not decodable"))?;
        let payload = coder
            .and_then(|coder| coder.finish().ok())
            .ok_or(MediaError::Unpackable("headers too long"))?;
        let file = container::seal(colour, &payload);
        let (_, unpacked) = self.unpack(&file)?;
        if unpacked.planes == picture.planes {
            Ok(file)
        } else {
            Err(MediaError::Unpackable("did not survive packing"))
        }
    }
}

fn read(jpeg: &[u8]) -> Result<Image, MediaError> {
    contained(|| Some(source::read(jpeg))).unwrap_or(Err(MediaError::Source))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: usize, height: usize, pixel: impl Fn(usize) -> [u8; 3]) -> Image {
        let rgb = (0..width * height).flat_map(pixel).collect();
        Image { width, height, rgb }
    }

    #[test]
    fn the_format_follows_size_and_lost_colour() {
        let soft = |at: usize| [(at % 5) as u8 + 120; 3];
        let sharp = |at: usize| if at % 7 < 3 { [255, 0, 0] } else { [0, 0, 255] };
        let cases = [
            (picture(320, 320, soft), Format::Opponent),
            (picture(640, 640, soft), Format::Video),
            (picture(320, 320, sharp), Format::VideoFull),
            (picture(640, 640, sharp), Format::VideoFull),
            (picture(1, 1, soft), Format::Opponent),
        ];
        for (image, format) in cases {
            assert_eq!(Format::suited_to(&image), format);
        }
    }

    #[test]
    fn grey_pictures_have_constant_opponent_colour() {
        let greys = picture(256, 2, |at| [(at % 256) as u8; 3]);
        let [_, red_green, blue] = planes::opponent(&greys).samples;
        assert!(red_green.iter().chain(&blue).all(|&sample| sample == 512));
    }
}
