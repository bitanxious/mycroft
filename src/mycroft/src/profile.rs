use crate::Image;

const HEADER_BYTES: usize = 128;
const ENTRY_BYTES: usize = 12;
const STEPS_APART: usize = 17;
const UNNOTICEABLE: u8 = 2;

type Row = [f64; 3];

const LINEAR_FROM_XYZ: [Row; 3] = [
    [3.133_856_1, -1.616_866_7, -0.490_614_6],
    [-0.978_768_4, 1.916_141_5, 0.033_454_0],
    [0.071_945_3, -0.228_991_4, 1.405_242_7],
];

#[derive(Debug)]
pub(crate) struct Conversion {
    light: [Vec<f64>; 3],
    mix: [Row; 3],
}

impl Conversion {
    pub(crate) fn from_profile(profile: &[u8], grey: bool) -> Option<Self> {
        let tags = Tags::read(profile)?;
        let tables = [*b"A2B0", *b"A2B1", *b"D2B0", *b"D2B1"];
        if tables.into_iter().any(|name| tags.find(name).is_some()) {
            return None;
        }
        let conversion = match profile.get(16..24)? {
            b"RGB XYZ " => {
                let [red, green, blue] =
                    [*b"rXYZ", *b"gXYZ", *b"bXYZ"].map(|name| tags.colour(name));
                let columns = [red?, green?, blue?];
                let mix = LINEAR_FROM_XYZ.map(|row| {
                    columns.map(|column| row.iter().zip(column).map(|(a, b)| a * b).sum())
                });
                let [red, green, blue] =
                    [*b"rTRC", *b"gTRC", *b"bTRC"].map(|name| tags.curve(name));
                let light = [red?, green?, blue?];
                Self { light, mix }
            }
            b"GRAYXYZ " if grey => {
                let curve = tags.curve(*b"kTRC")?;
                let mix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                let light = [curve.clone(), curve.clone(), curve];
                Self { light, mix }
            }
            _ => return None,
        };
        let light = conversion.light.iter().flatten();
        let mut values = light.chain(conversion.mix.iter().flatten());
        values.all(|value| value.is_finite()).then_some(conversion)
    }

    pub(crate) fn is_needed(&self) -> bool {
        let levels = || (0..=u8::MAX).step_by(STEPS_APART);
        levels().any(|r| {
            levels().any(|g| {
                levels().any(|b| {
                    let pairs = self.convert([r, g, b]).into_iter().zip([r, g, b]);
                    pairs
                        .into_iter()
                        .any(|(new, old)| new.abs_diff(old) > UNNOTICEABLE)
                })
            })
        })
    }

    pub(crate) fn apply(&self, image: &mut Image) {
        for pixel in image.rgb.as_chunks_mut::<3>().0 {
            *pixel = self.convert(*pixel);
        }
    }

    fn convert(&self, [r, g, b]: [u8; 3]) -> [u8; 3] {
        let [red, green, blue] = &self.light;
        let light = [
            red[usize::from(r)],
            green[usize::from(g)],
            blue[usize::from(b)],
        ];
        self.mix.map(|row| {
            let linear = row[0] * light[0] + row[1] * light[1] + row[2] * light[2];
            let linear = linear.clamp(0.0, 1.0);
            let value = if linear <= 0.003_130_8 {
                linear * 12.92
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            };
            (value * 255.0).round() as u8
        })
    }
}

struct Tags<'a> {
    profile: &'a [u8],
    entries: &'a [[u8; ENTRY_BYTES]],
}

impl<'a> Tags<'a> {
    fn read(profile: &'a [u8]) -> Option<Self> {
        if profile.get(36..40)? != b"acsp" {
            return None;
        }
        let count = word(profile, HEADER_BYTES)?;
        let entries = profile.get(HEADER_BYTES + 4..)?.as_chunks().0;
        let entries = entries.get(..count)?;
        Some(Self { profile, entries })
    }

    fn find(&self, name: [u8; 4]) -> Option<&'a [u8]> {
        let entry = self.entries.iter().find(|entry| entry.starts_with(&name))?;
        let (start, size) = (word(entry, 4)?, word(entry, 8)?);
        self.profile.get(start..start.checked_add(size)?)
    }

    fn colour(&self, name: [u8; 4]) -> Option<Row> {
        let tag = self.find(name)?;
        let values = tag.strip_prefix(b"XYZ ")?;
        Some([
            fraction(values, 4)?,
            fraction(values, 8)?,
            fraction(values, 12)?,
        ])
    }

    fn curve(&self, name: [u8; 4]) -> Option<Vec<f64>> {
        let tag = self.find(name)?;
        let shape = match tag.first_chunk()? {
            b"curv" => Shape::sampled(tag)?,
            b"para" => Shape::formula(tag)?,
            _ => return None,
        };
        let levels = (0..=u8::MAX).map(|level| shape.at(f64::from(level) / 255.0));
        Some(levels.map(|value| value.clamp(0.0, 1.0)).collect())
    }
}

enum Shape {
    Samples(Vec<f64>),
    Formula {
        power: f64,
        inner: [f64; 2],
        below: [f64; 2],
        from: f64,
        offset: f64,
    },
}

impl Shape {
    fn power(power: f64) -> Self {
        Self::Formula {
            power,
            inner: [1.0, 0.0],
            below: [0.0, 0.0],
            from: 0.0,
            offset: 0.0,
        }
    }

    fn sampled(tag: &[u8]) -> Option<Self> {
        let count = word(tag, 8)?;
        let samples = tag.get(12..)?.as_chunks::<2>().0.get(..count)?;
        let value = |sample: &[u8; 2]| f64::from(u16::from_be_bytes(*sample));
        Some(match samples {
            [] => Self::power(1.0),
            [gamma] => Self::power(value(gamma) / 256.0),
            _ => Self::Samples(samples.iter().map(|s| value(s) / 65_535.0).collect()),
        })
    }

    fn formula(tag: &[u8]) -> Option<Self> {
        let kind = u16::from_be_bytes(*tag.get(8..)?.first_chunk()?);
        let value = |index: usize| fraction(tag, 12 + index * 4);
        let power = value(0)?;
        if kind == 0 {
            return Some(Self::power(power));
        }
        let inner = [value(1)?, value(2)?];
        let start = -inner[1] / inner[0];
        let (below, from, offset) = match kind {
            1 => ([0.0, 0.0], start, 0.0),
            2 => ([0.0, value(3)?], start, value(3)?),
            3 => ([value(3)?, 0.0], value(4)?, 0.0),
            4 => ([value(3)?, value(6)?], value(4)?, value(5)?),
            _ => return None,
        };
        Some(Self::Formula {
            power,
            inner,
            below,
            from,
            offset,
        })
    }

    fn at(&self, level: f64) -> f64 {
        match self {
            Self::Samples(samples) => {
                let position = level * (samples.len() - 1) as f64;
                let index = (position as usize).min(samples.len() - 2);
                let share = position - index as f64;
                samples[index] * (1.0 - share) + samples[index + 1] * share
            }
            Self::Formula {
                power,
                inner,
                below,
                from,
                offset,
            } => {
                if level >= *from {
                    (inner[0] * level + inner[1]).powf(*power) + offset
                } else {
                    below[0] * level + below[1]
                }
            }
        }
    }
}

fn word(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..)?.first_chunk()?;
    usize::try_from(u32::from_be_bytes(*bytes)).ok()
}

fn fraction(data: &[u8], at: usize) -> Option<f64> {
    let bytes = data.get(at..)?.first_chunk()?;
    Some(f64::from(i32::from_be_bytes(*bytes)) / 65_536.0)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    const SRGB: [Row; 3] = [
        [0.4361, 0.2225, 0.0139],
        [0.3851, 0.7169, 0.0971],
        [0.1431, 0.0606, 0.7141],
    ];
    const DISPLAY_P3: [Row; 3] = [
        [0.5151, 0.2412, -0.0011],
        [0.2920, 0.6922, 0.0419],
        [0.1571, 0.0666, 0.7841],
    ];
    const SRGB_CURVE: [f64; 5] = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.040_45];

    fn fixed(value: f64) -> [u8; 4] {
        ((value * 65_536.0).round() as i32).to_be_bytes()
    }

    fn profile(space: [u8; 8], tags: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut file = vec![0; HEADER_BYTES];
        file[16..24].copy_from_slice(&space);
        file[36..40].copy_from_slice(b"acsp");
        file.extend((tags.len() as u32).to_be_bytes());
        let mut start = file.len() + tags.len() * ENTRY_BYTES;
        for (name, data) in tags {
            file.extend(name);
            file.extend((start as u32).to_be_bytes());
            file.extend((data.len() as u32).to_be_bytes());
            start += data.len();
        }
        file.extend(tags.iter().flat_map(|(_, data)| data));
        file
    }

    fn screen(colours: [Row; 3]) -> Vec<([u8; 4], Vec<u8>)> {
        let mut curve = b"para\0\0\0\0\0\x03\0\0".to_vec();
        curve.extend(SRGB_CURVE.into_iter().flat_map(fixed));
        let mut tags: Vec<_> = [*b"rTRC", *b"gTRC", *b"bTRC"]
            .map(|name| (name, curve.clone()))
            .into();
        for (name, colour) in [*b"rXYZ", *b"gXYZ", *b"bXYZ"].into_iter().zip(colours) {
            let mut data = b"XYZ \0\0\0\0".to_vec();
            data.extend(colour.into_iter().flat_map(fixed));
            tags.push((name, data));
        }
        tags
    }

    #[test]
    fn standard_srgb_counts_as_no_profile() {
        let file = profile(*b"RGB XYZ ", &screen(SRGB));
        assert!(!Conversion::from_profile(&file, false).unwrap().is_needed());
    }

    #[test]
    fn wide_colours_are_converted() {
        let file = profile(*b"RGB XYZ ", &screen(DISPLAY_P3));
        let conversion = Conversion::from_profile(&file, false).unwrap();
        assert!(conversion.is_needed());
        assert_eq!(conversion.convert([128; 3]), [128; 3]);
        assert_eq!(conversion.convert([200, 100, 50]), [215, 93, 31]);
    }

    #[test]
    fn grey_profiles_need_a_grey_picture() {
        let gamma = b"curv\0\0\0\0\0\0\0\x01\x01\xcd".to_vec();
        let file = profile(*b"GRAYXYZ ", &[(*b"kTRC", gamma)]);
        let conversion = Conversion::from_profile(&file, true).unwrap();
        assert!(conversion.is_needed());
        assert_eq!(conversion.convert([128; 3]), [146; 3]);
        assert!(Conversion::from_profile(&file, false).is_none());
    }

    #[test]
    fn other_profiles_are_refused() {
        let good = profile(*b"RGB XYZ ", &screen(DISPLAY_P3));
        for length in 0..good.len() {
            assert!(Conversion::from_profile(&good[..length], false).is_none());
        }
        let mut tags = screen(DISPLAY_P3);
        assert!(Conversion::from_profile(&profile(*b"CMYKLab ", &tags), false).is_none());
        tags.push((*b"A2B0", vec![0; 32]));
        assert!(Conversion::from_profile(&profile(*b"RGB XYZ ", &tags), false).is_none());
    }
}
