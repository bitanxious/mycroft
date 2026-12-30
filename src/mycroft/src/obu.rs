use crate::MOST_PIXELS;

const SEQUENCE: u8 = 1;
const FRAME: u8 = 6;
const STILL_REDUCED: usize = 3;
const LONGEST_SIDE: usize = 16_384;

pub(crate) fn still_parts(stream: &[u8]) -> Option<[&[u8]; 2]> {
    let mut sequence = None;
    let mut frame = None;
    let mut rest = stream;
    while let Some((&header, after)) = rest.split_first() {
        let skipped = usize::from(header >> 2 & 1);
        rest = after.get(skipped..)?;
        let size = if header & 2 == 0 {
            rest.len()
        } else {
            take_size(&mut rest)?
        };
        let (body, after) = rest.split_at_checked(size)?;
        rest = after;
        let part = match header >> 3 & 15 {
            SEQUENCE => &mut sequence,
            FRAME => &mut frame,
            _ => continue,
        };
        if part.replace(body).is_some() {
            return None;
        }
    }
    Some([sequence?, frame?])
}

pub(crate) fn join(sequence: &[u8], frame: &[u8]) -> Vec<u8> {
    let mut stream = Vec::with_capacity(sequence.len() + frame.len() + 8);
    for (kind, body) in [(SEQUENCE, sequence), (FRAME, frame)] {
        stream.push(kind << 3 | 2);
        let mut size = body.len();
        while size > 127 {
            stream.push(size as u8 | 128);
            size >>= 7;
        }
        stream.push(size as u8);
        stream.extend_from_slice(body);
    }
    stream
}

pub(crate) fn dimensions(sequence: &[u8]) -> Option<(usize, usize)> {
    let mut bits = Bits {
        bytes: sequence,
        position: 3,
    };
    if bits.take(2)? != STILL_REDUCED {
        return None;
    }
    bits.take(5)?;
    let (width_bits, height_bits) = (bits.take(4)? + 1, bits.take(4)? + 1);
    let (width, height) = (bits.take(width_bits)? + 1, bits.take(height_bits)? + 1);
    let ok = width <= LONGEST_SIDE
        && height <= LONGEST_SIDE
        && width
            .checked_mul(height)
            .is_some_and(|pixels| pixels <= MOST_PIXELS);
    ok.then_some((width, height))
}

fn take_size(rest: &mut &[u8]) -> Option<usize> {
    let mut size = 0;
    for place in 0..4 {
        let (&byte, after) = rest.split_first()?;
        *rest = after;
        size |= usize::from(byte & 127) << (7 * place);
        if byte & 128 == 0 {
            return Some(size);
        }
    }
    None
}

struct Bits<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl Bits<'_> {
    fn take(&mut self, count: usize) -> Option<usize> {
        let mut value = 0;
        for _ in 0..count {
            let byte = self.bytes.get(self.position / 8)?;
            value = value * 2 + usize::from(byte >> (7 - self.position % 8) & 1);
            self.position += 1;
        }
        Some(value)
    }
}
