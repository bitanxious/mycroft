use crate::Image;

const ORIENTATION: u16 = 0x0112;
const ENTRY_BYTES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Order {
    Little,
    Big,
}

impl Order {
    fn short(self, data: &[u8], at: usize) -> Option<u16> {
        let bytes = data.get(at..)?.first_chunk()?;
        Some(match self {
            Self::Little => u16::from_le_bytes(*bytes),
            Self::Big => u16::from_be_bytes(*bytes),
        })
    }

    fn long(self, data: &[u8], at: usize) -> Option<usize> {
        let bytes = data.get(at..)?.first_chunk()?;
        let value = match self {
            Self::Little => u32::from_le_bytes(*bytes),
            Self::Big => u32::from_be_bytes(*bytes),
        };
        usize::try_from(value).ok()
    }
}

pub(crate) fn upright(image: Image, exif: &[u8]) -> Image {
    let (swapped, mirrored, flipped) = match orientation(exif) {
        Some(2) => (false, true, false),
        Some(3) => (false, true, true),
        Some(4) => (false, false, true),
        Some(5) => (true, false, false),
        Some(6) => (true, false, true),
        Some(7) => (true, true, true),
        Some(8) => (true, true, false),
        _ => return image,
    };
    let (width, height) = if swapped {
        (image.height, image.width)
    } else {
        (image.width, image.height)
    };
    let pixels = image.rgb.as_chunks::<3>().0;
    let mut rgb = Vec::with_capacity(image.rgb.len());
    for y in 0..height {
        for x in 0..width {
            let (across, down) = if swapped { (y, x) } else { (x, y) };
            let across = if mirrored {
                image.width - 1 - across
            } else {
                across
            };
            let down = if flipped {
                image.height - 1 - down
            } else {
                down
            };
            rgb.extend(pixels[down * image.width + across]);
        }
    }
    Image { width, height, rgb }
}

fn orientation(exif: &[u8]) -> Option<u16> {
    let order = match exif.get(..4)? {
        b"II*\0" => Order::Little,
        b"MM\0*" => Order::Big,
        _ => return None,
    };
    let start = order.long(exif, 4)?;
    let count = usize::from(order.short(exif, start)?);
    let mut entries = (0..count).map(|entry| start + 2 + entry * ENTRY_BYTES);
    let entry = entries.find(|&at| order.short(exif, at) == Some(ORIENTATION))?;
    order.short(exif, entry + 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: usize, rows: &str) -> Image {
        let rgb: Vec<u8> = rows.bytes().flat_map(|name| [name; 3]).collect();
        let height = rows.len() / width;
        Image { width, height, rgb }
    }

    fn little(value: u8) -> Vec<u8> {
        let mut exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
        exif.extend([value, 0, 0, 0]);
        exif
    }

    fn big(value: u8) -> Vec<u8> {
        let mut exif = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01".to_vec();
        exif.extend([0, value, 0, 0]);
        exif
    }

    #[test]
    fn every_orientation_is_undone() {
        let stored = picture(3, "abcdef");
        let cases = [
            (3, "abcdef"),
            (3, "cbafed"),
            (3, "fedcba"),
            (3, "defabc"),
            (2, "adbecf"),
            (2, "daebfc"),
            (2, "fcebda"),
            (2, "cfbead"),
        ];
        for (value, (width, rows)) in (1..).zip(cases) {
            for exif in [little(value), big(value)] {
                assert_eq!(upright(stored.clone(), &exif), picture(width, rows));
            }
        }
    }

    #[test]
    fn unusable_orientations_change_nothing() {
        let stored = picture(3, "abcdef");
        for value in [0, 9, 255] {
            assert_eq!(upright(stored.clone(), &little(value)), stored);
        }
        for length in 0..20 {
            assert_eq!(upright(stored.clone(), &little(6)[..length]), stored);
        }
    }
}
