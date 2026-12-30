use std::hint::select_unpredictable;

const TAIL_BYTES: u32 = 8;
const MAX_OVERREAD_BYTES: usize = 32;

pub(super) trait Coder {
    const DECODES: bool;

    fn code(&mut self, probability: u32, bit: bool) -> bool;

    fn exhausted(&self) -> bool {
        false
    }
}

pub(super) struct Encoder {
    out: Vec<u8>,
    low: u64,
    range: u64,
}

pub(super) struct Decoder<'a> {
    packed: &'a [u8],
    code: u64,
    range: u64,
    overread: usize,
}

impl Encoder {
    pub(super) const fn new() -> Self {
        Self {
            out: Vec::new(),
            low: 0,
            range: u64::MAX,
        }
    }

    pub(super) fn finish(mut self) -> (Vec<u8>, usize) {
        for bytes in 1..=TAIL_BYTES {
            let mask = u64::MAX.checked_shr(8 * bytes).unwrap_or(0);
            let (sum, carried) = self.low.overflowing_add(mask);
            let value = sum & !mask;
            if value.wrapping_sub(self.low) < self.range {
                if carried {
                    self.carry();
                }
                let tail = value.to_be_bytes().into_iter().take(bytes as usize);
                self.out.extend(tail);
                break;
            }
        }
        let mut stripped_zeros = 0usize;
        while self.out.last() == Some(&0) {
            self.out.pop();
            stripped_zeros += 1;
        }
        (self.out, stripped_zeros)
    }

    fn carry(&mut self) {
        for byte in self.out.iter_mut().rev() {
            *byte = byte.wrapping_add(1);
            if *byte != 0 {
                break;
            }
        }
    }
}

impl<'a> Decoder<'a> {
    pub(super) fn new(packed: &'a [u8]) -> Self {
        let mut decoder = Self {
            packed,
            code: 0,
            range: u64::MAX,
            overread: 0,
        };
        let high = u64::from(decoder.word());
        decoder.code = high << 32 | u64::from(decoder.word());
        decoder
    }

    #[inline(always)]
    fn word(&mut self) -> u32 {
        if let Some((word, rest)) = self.packed.split_first_chunk() {
            self.packed = rest;
            return u32::from_be_bytes(*word);
        }
        let avail = self.packed.len();
        self.overread = self.overread.saturating_add(4 - avail);
        let mut word = [0; 4];
        for (to, from) in word.iter_mut().zip(self.packed) {
            *to = *from;
        }
        self.packed = &[];
        u32::from_be_bytes(word)
    }
}

impl Coder for Encoder {
    const DECODES: bool = false;

    #[inline(always)]
    fn code(&mut self, probability: u32, bit: bool) -> bool {
        let middle = (self.range >> 16) * u64::from(probability);
        if bit {
            self.range = middle;
        } else {
            let (low, carried) = self.low.overflowing_add(middle);
            self.low = low;
            self.range -= middle;
            if carried {
                self.carry();
            }
        }
        if self.range >> 32 == 0 {
            let word = (self.low >> 32) as u32;
            self.out.extend_from_slice(&word.to_be_bytes());
            self.low <<= 32;
            self.range <<= 32;
        }
        bit
    }
}

impl Coder for Decoder<'_> {
    const DECODES: bool = true;

    #[inline(always)]
    fn code(&mut self, probability: u32, _: bool) -> bool {
        let middle = (self.range >> 16) * u64::from(probability);
        let bit = self.code < middle;
        self.range = select_unpredictable(bit, middle, self.range - middle);
        self.code = select_unpredictable(bit, self.code, self.code.wrapping_sub(middle));
        if self.range >> 32 == 0 {
            self.code = self.code << 32 | u64::from(self.word());
            self.range <<= 32;
        }
        bit
    }

    #[inline(always)]
    fn exhausted(&self) -> bool {
        self.overread > MAX_OVERREAD_BYTES
    }
}
