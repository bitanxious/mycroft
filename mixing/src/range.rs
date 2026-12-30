#[derive(Debug, Clone)]
pub(crate) struct RangeEncoder {
    low: u64,
    range: u32,
    bytes: Vec<u8>,
}

impl RangeEncoder {
    pub(crate) fn new() -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            bytes: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn put(&mut self, bit: bool, probability: u32) {
        let bound = split(self.range, probability);
        if bit {
            self.range = bound;
        } else {
            self.low += u64::from(bound);
            self.range -= bound;
        }
        if self.low >> 32 != 0 {
            self.low &= 0xffff_ffff;
            self.carry();
        }
        while self.range < 1 << 24 {
            self.bytes.push((self.low >> 24) as u8);
            self.low = (self.low << 8) & 0xffff_ffff;
            self.range <<= 8;
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        let top = self.low + u64::from(self.range) - 1;
        for keep in 1..=4 {
            let shift = 32 - 8 * keep;
            let value = top >> shift << shift;
            if value >= self.low {
                if value >> 32 != 0 {
                    self.carry();
                }
                let tail = (value as u32).to_be_bytes();
                self.bytes.extend(tail.iter().take(keep));
                break;
            }
        }
        let used = self.bytes.iter().rposition(|&byte| byte != 0);
        self.bytes.truncate(used.map_or(0, |last| last + 1));
        self.bytes
    }

    fn carry(&mut self) {
        for byte in self.bytes.iter_mut().rev() {
            *byte = byte.wrapping_add(1);
            if *byte != 0 {
                break;
            }
        }
    }
}

const MAX_DECODE_OVERREAD: usize = 32;

#[derive(Debug, Clone)]
pub(crate) struct RangeDecoder {
    bytes: Vec<u8>,
    position: usize,
    range: u32,
    code: u32,
}

impl RangeDecoder {
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        let mut decoder = Self {
            bytes,
            position: 0,
            range: u32::MAX,
            code: 0,
        };
        for _ in 0..4 {
            decoder.code = decoder.code << 8 | decoder.next_byte();
        }
        decoder
    }

    #[inline]
    pub(crate) fn get(&mut self, probability: u32) -> bool {
        let bound = split(self.range, probability);
        let bit = self.code < bound;
        if bit {
            self.range = bound;
        } else {
            self.code -= bound;
            self.range -= bound;
        }
        while self.range < 1 << 24 {
            self.code = self.code << 8 | self.next_byte();
            self.range <<= 8;
        }
        bit
    }

    #[inline]
    fn next_byte(&mut self) -> u32 {
        if self.position > self.bytes.len().saturating_add(MAX_DECODE_OVERREAD) {
            return 0;
        }
        let byte = self.bytes.get(self.position).copied().unwrap_or(0);
        self.position += 1;
        u32::from(byte)
    }

    pub(crate) const fn is_exhausted(&self) -> bool {
        self.position > self.bytes.len().saturating_add(MAX_DECODE_OVERREAD)
    }
}

#[inline]
fn split(range: u32, probability: u32) -> u32 {
    ((u64::from(range) * u64::from(probability)) >> 16) as u32
}
