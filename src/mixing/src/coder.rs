use std::sync::Arc;

use crate::block::{Block, Cell};
use crate::range::{RangeDecoder, RangeEncoder};
use crate::tables::{
    CDF_SLOTS, HEADER_SLOTS, INPUTS, Knowledge, RECENT_SLOTS, SELECTORS, TOKEN_SETS,
};

const LEARNING_RATE: i32 = 150;
const HEADER_LENGTH_BITS: usize = 7;
const MOST_HEADER_BYTES: usize = (1 << HEADER_LENGTH_BITS) - 1;
const HEADER_SELECTOR: usize = 900;
const EVEN: u32 = 1 << 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("picture headers are too long")]
pub struct HeaderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stage {
    #[default]
    Modes = 0,
    Skip = 1,
    TransformKind = 2,
    EndOfBlock = 3,
    Levels = 9,
}

#[derive(Debug)]
enum Range {
    Encode(RangeEncoder),
    Decode(RangeDecoder),
}

#[derive(Debug)]
pub struct Coder {
    range: Range,
    headers: Option<[Vec<u8>; 2]>,
    pub(crate) knowledge: Arc<Knowledge>,
    slots: Vec<u32>,
    weights: Vec<i32>,
    stage: Stage,
    recent: [usize; 2],
    pub(crate) step_bucket: usize,
    pub(crate) stride: usize,
    pub(crate) cells: [Vec<Cell>; 3],
    pub(crate) block: Block,
}

impl Coder {
    pub fn encoder(knowledge: &Arc<Knowledge>, sequence: Vec<u8>, frame: Vec<u8>) -> Self {
        let mut coder = Self::new(knowledge, Range::Encode(RangeEncoder::new()));
        coder.headers = Some([sequence, frame]);
        coder
    }

    pub fn decoder(knowledge: &Arc<Knowledge>, bytes: Vec<u8>) -> (Self, [Vec<u8>; 2]) {
        let mut coder = Self::new(knowledge, Range::Decode(RangeDecoder::new(bytes)));
        let headers = [coder.header(0, None), coder.header(1, None)];
        (coder, headers)
    }

    fn new(knowledge: &Arc<Knowledge>, range: Range) -> Self {
        Self {
            range,
            headers: None,
            knowledge: Arc::clone(knowledge),
            slots: knowledge.slots.clone(),
            weights: knowledge.weights.clone(),
            stage: Stage::Modes,
            recent: [0; 2],
            step_bucket: 0,
            stride: 0,
            cells: Default::default(),
            block: Block::default(),
        }
    }

    pub fn is_encoding(&self) -> bool {
        matches!(self.range, Range::Encode(_))
    }

    pub fn is_exhausted(&self) -> bool {
        matches!(&self.range, Range::Decode(decoder) if decoder.is_exhausted())
    }

    pub fn finish(self) -> Result<Vec<u8>, HeaderError> {
        match (self.range, self.headers) {
            (Range::Encode(encoder), None) => Ok(encoder.finish()),
            _ => Err(HeaderError),
        }
    }

    pub fn begin_tile(&mut self, length: usize) {
        let Some([sequence, mut frame]) = self.headers.take() else {
            return;
        };
        frame.truncate(frame.len().saturating_sub(length));
        if sequence.len().max(frame.len()) > MOST_HEADER_BYTES {
            self.headers = Some([sequence, frame]);
            return;
        }
        self.header(0, Some(&sequence));
        self.header(1, Some(&frame));
    }

    pub fn resize(&mut self, width: usize, height: usize) {
        self.stride = width.div_ceil(4) + 32;
        let count = self.stride * (height.div_ceil(4) + 32);
        self.cells = std::array::from_fn(|_| vec![Cell::default(); count]);
    }

    pub fn enter(&mut self, stage: Stage) {
        self.stage = stage;
    }

    fn header(&mut self, section: usize, given: Option<&[u8]>) -> Vec<u8> {
        let mut length = 0;
        for at in 0..HEADER_LENGTH_BITS {
            let bit = given.map(|bytes| bytes.len() >> (HEADER_LENGTH_BITS - 1 - at) & 1 != 0);
            length = length * 2 + usize::from(self.header_bit(bit, 2 + section, at, length));
        }
        let mut bytes = Vec::with_capacity(length);
        let mut history = 0;
        for at in 0..length * 8 {
            let bit = given.map(|bytes| bytes[at / 8] >> (7 - at % 8) & 1 != 0);
            history = history << 1 | usize::from(self.header_bit(bit, section, at, history));
            if at % 8 == 7 {
                bytes.push(history as u8);
            }
        }
        bytes
    }

    fn header_bit(&mut self, bit: Option<bool>, section: usize, at: usize, history: usize) -> bool {
        let place = section * 1_024 + at.min(1_023);
        let mixed = (place as u64 * 2_654_435_761) ^ (((history as u64 & 63) * 40_503) >> 2);
        let slots = [
            HEADER_SLOTS + place,
            HEADER_SLOTS + 4_096 + (mixed % 12_288) as usize,
            RECENT_SLOTS + ((history & 2_047) * 8 + section) % CDF_SLOTS,
        ];
        let selector = HEADER_SELECTOR + section;
        self.mix(bit, EVEN, &slots, [selector, selector], None)
    }

    pub fn symbol(&mut self, value: Option<u8>, cdf: &[u16], count: u8, slot: usize) -> u8 {
        if self.block.expects_token {
            return self.token(value, cdf, count);
        }
        self.mode(value, cdf, count, slot)
    }

    pub fn mode(&mut self, value: Option<u8>, cdf: &[u16], count: u8, slot: usize) -> u8 {
        let selector = self.stage as usize * 16;
        let mut above = EVEN;
        let mut got = count;
        for step in 0..count {
            let next = u32::from(cdf[usize::from(step)]);
            let slot = (slot + usize::from(step)).min(CDF_SLOTS - 1);
            let trail = slot.wrapping_mul(7) + self.recent[0] * 977 + self.recent[1] * 131;
            let slots = [
                slot,
                CDF_SLOTS * (1 + self.step_bucket.min(3)) + slot,
                RECENT_SLOTS + trail % CDF_SLOTS,
            ];
            let selectors = [selector + usize::from(step), selector + usize::from(count)];
            let bit = value.map(|value| value == step);
            if self.mix(bit, stop_probability(above, next), &slots, selectors, None) {
                got = step;
                break;
            }
            above = next;
        }
        self.recent = [usize::from(got), self.recent[0]];
        got
    }

    fn token(&mut self, value: Option<u8>, cdf: &[u16], count: u8) -> u8 {
        let mut above = EVEN;
        let base = self.block.token_base;
        let token_slots = self.block.token_slots;
        let selectors = self.block.token_selectors;
        let mut got = count;
        for step in 0..count {
            let next = u32::from(cdf[usize::from(step)]);
            let level = (base + usize::from(step)).min(15);
            let slots: [usize; TOKEN_SETS] = token_slots.map(|slot| slot + level);
            let hint = self.block.hints[level.min(14)];
            let selectors = [selectors[0] + level, selectors[1] + level.min(2)];
            let bit = value.map(|value| value == step);
            if self.mix(
                bit,
                stop_probability(above, next),
                &slots,
                selectors,
                Some(hint),
            ) {
                got = step;
                break;
            }
            above = next;
        }
        self.block.token_base += usize::from(got);
        got
    }

    pub fn even_bit(&mut self, bit: Option<bool>) -> bool {
        self.code(bit, EVEN)
    }

    pub fn biased_bit(&mut self, bit: Option<bool>, probability: u32) -> bool {
        self.code(bit, probability.clamp(64, 65_472))
    }

    #[inline]
    fn code(&mut self, bit: Option<bool>, probability: u32) -> bool {
        match (&mut self.range, bit) {
            (Range::Encode(encoder), bit) => {
                let bit = bit.unwrap_or_default();
                encoder.put(bit, probability);
                bit
            }
            (Range::Decode(decoder), _) => decoder.get(probability),
        }
    }

    #[inline]
    pub(crate) fn mix(
        &mut self,
        bit: Option<bool>,
        base: u32,
        slots: &[usize],
        selectors: [usize; 2],
        hint: Option<i32>,
    ) -> bool {
        let mut inputs = [0; INPUTS];
        let count = if hint.is_some() {
            INPUTS
        } else {
            slots.len() + 2
        };
        inputs[0] = self.knowledge.stretch(base.clamp(64, 65_472));
        inputs[1] = 256;
        for (input, &slot) in inputs[2..].iter_mut().zip(slots) {
            *input = self.knowledge.stretch(self.slots[slot] >> 8);
        }
        if let Some(hint) = hint {
            inputs[INPUTS - 1] = hint;
        }
        let inputs = &inputs[..count];
        let rows = [selectors[0] * INPUTS, (SELECTORS + selectors[1]) * INPUTS];
        let dot: i64 = rows
            .iter()
            .flat_map(|&row| self.weights[row..row + count].iter().zip(inputs))
            .map(|(&weight, &input)| i64::from(weight) * i64::from(input))
            .sum();
        let probability = self
            .knowledge
            .squash((dot >> 16).clamp(-4_096, 4_096) as i32);
        let bit = self.code(bit, probability);
        let step = (((i32::from(bit) << 16) - probability as i32) * LEARNING_RATE) >> 6;
        for row in rows {
            for (weight, &input) in self.weights[row..row + count].iter_mut().zip(inputs) {
                *weight += (input * (step >> 4) + (1 << 13)) >> 14;
            }
        }
        for &slot in slots {
            self.learn(slot, bit);
        }
        bit
    }

    #[inline]
    fn learn(&mut self, slot: usize, bit: bool) {
        let packed = self.slots[slot];
        let (probability, seen) = (i64::from(packed >> 8), packed & 255);
        let target = if bit { 65_535 } else { 0 };
        let rate = i64::from(self.knowledge.rates[seen as usize]);
        let moved = probability + (((target - probability) * rate) >> 16);
        self.slots[slot] = (moved.clamp(32, 65_503) as u32) << 8 | (seen + 1).min(255);
    }
}

#[inline]
fn stop_probability(above: u32, next: u32) -> u32 {
    65_536 - ((next << 16) / above.max(1)).min(65_535)
}
