use std::array::from_fn;

use crate::photo::coder::Coder;
use crate::photo::curves::{SIGMOID, SQUASH, STRETCH};

pub(super) const INPUTS: usize = STAGES + 3;
pub(super) const SLOTS: usize = STAGES * STAGE_SLOTS;
pub(super) const GROUPS: usize = 2 * SHARED_GROUPS;
pub(super) const START_WEIGHTS: [i32; INPUTS] = [4096, 4096, 4096, 32768, 0, 16384];
pub(super) const STAGE_SLOTS: usize = 77_824;
pub(super) const NODE_SLOTS: usize = 512;
pub(super) const TREE_FROM: usize = 1 << 16;
pub(super) const TREE_SLOTS: usize = 2048;

const STAGES: usize = 3;
const SHARED_GROUPS: usize = 2048;
const RATE: i32 = 5;
const MOST_SEEN: u32 = 255;
const WEIGHT_LIMIT: i32 = 1 << 18;
const MAX_LOGIT: i32 = 2047;
const LONGEST_SIZE: usize = 14;
const REACH: i64 = 20 << 14;

static STEP: [u32; 1024] = {
    let mut table = [0; 1024];
    let mut seen = 0;
    while seen < 1024 {
        table[seen as usize] = 131_072 / (2 * seen + 3);
        seen += 1;
    }
    table
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Mixture {
    pub(super) shares: [i64; 3],
    pub(super) centres: [i64; 3],
    pub(super) sharpness: [i64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Place {
    pub(super) stages: [usize; STAGES],
    pub(super) group: usize,
    pub(super) nodes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Mixer {
    slots: Vec<u32>,
    weights: Vec<[i32; INPUTS]>,
    pub(super) logits: [i32; 64],
}

impl Mixture {
    #[inline(always)]
    fn above(&self, negative: bool, threshold: i64) -> i64 {
        let mut total = 8;
        for at in 0..self.shares.len() {
            let centre = self.centres[at];
            let centre = if negative { -centre } else { centre };
            let distance = ((centre - (threshold << 12) + 2048) * self.sharpness[at]) >> 10;
            let distance = (distance.clamp(-REACH, REACH - 1) + REACH) as usize;
            let (step, part) = (distance >> 8, (distance & 255) as i64);
            let height = (SIGMOID[step] * (256 - part) + SIGMOID[step + 1] * part) >> 8;
            total += (self.shares[at] * height) >> 16;
        }
        total
    }
}

impl Mixer {
    pub(super) const fn new(slots: Vec<u32>, weights: Vec<[i32; INPUTS]>) -> Self {
        Self {
            slots,
            weights,
            logits: [0; 64],
        }
    }

    pub(super) fn reset_from(&mut self, source: &Self) {
        if self.slots.len() == source.slots.len() {
            self.slots.copy_from_slice(&source.slots);
        } else {
            self.slots.clone_from(&source.slots);
        }
        if self.weights.len() == source.weights.len() {
            self.weights.copy_from_slice(&source.weights);
        } else {
            self.weights.clone_from(&source.weights);
        }
        self.logits = [0; 64];
    }

    #[inline(always)]
    fn code<K: Coder>(
        &mut self,
        coder: &mut K,
        place: &Place,
        (node, group): (usize, usize),
        guess: i32,
        bit: bool,
    ) -> bool {
        let logit = self.logits[node & 63].clamp(-MAX_LOGIT, MAX_LOGIT);
        let best = if guess == 0 { logit } else { guess };
        let offset = node * 32 + ((best + 2048) >> 7) as usize;
        let at: [usize; STAGES] = from_fn(|stage| place.stages[stage] + offset);
        let held: [u32; STAGES] = from_fn(|stage| self.slots[at[stage]]);
        let mut inputs = [0, 0, 0, logit, 256, guess];
        for stage in 0..STAGES {
            inputs[stage] = i32::from(STRETCH[(held[stage] >> 20) as usize]);
        }
        let (shared, own) = self.weights.split_at_mut(SHARED_GROUPS);
        let shared = &mut shared[place.nodes + group];
        let own = &mut own[place.group * 16 + node.min(15)];
        let mut sum = 0;
        for input in 0..INPUTS {
            sum += (inputs[input] * (shared[input] + own[input])) >> 9;
        }
        let squashed = SQUASH[((sum >> 8).clamp(-MAX_LOGIT, MAX_LOGIT) + 2048) as usize];
        let chance = u32::from(squashed);
        let bit = coder.code(chance, bit);
        let error = ((i32::from(bit) << 16) - i32::from(squashed)) >> 2;
        let error = (error * RATE) >> 6;
        for input in 0..INPUTS {
            let step = (inputs[input] * error + 2048) >> 12;
            shared[input] = (shared[input] + step).clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT - 1);
            own[input] = (own[input] + step).clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT - 1);
        }
        let target = if bit { (1 << 22) - 1 } else { 0 };
        for stage in 0..STAGES {
            let seen = held[stage] & 1023;
            let chance = (held[stage] >> 10) as i32;
            let step = (i64::from(target - chance) * i64::from(STEP[seen as usize])) >> 16;
            let chance = (chance + step as i32) as u32;
            self.slots[at[stage]] = chance << 10 | (seen + u32::from(seen < MOST_SEEN));
        }
        bit
    }

    pub(super) fn tree<K: Coder>(
        &mut self,
        coder: &mut K,
        place: &Place,
        bits: usize,
        value: usize,
    ) -> usize {
        let mut node = 1;
        for at in (0..bits).rev() {
            let bit = value >> at & 1 != 0;
            let bit = self.code(coder, place, (node, bits - 1 - at), 0, bit);
            node = node << 1 | usize::from(bit);
        }
        node - (1 << bits)
    }

    #[inline(always)]
    pub(super) fn value<K: Coder>(
        &mut self,
        coder: &mut K,
        place: &Place,
        mixture: Mixture,
        flip: bool,
        value: i32,
    ) -> i32 {
        if !self.code(coder, place, (0, 0), 0, value != 0) {
            return 0;
        }
        let negative = self.code(coder, place, (1, 1), 0, (value < 0) ^ flip) ^ flip;
        let size = value.unsigned_abs();
        let bits = 32 - size.leading_zeros() as usize;
        let (mut low, mut high) = (mixture.above(negative, 1), 0);
        let mut length = 1;
        while length < LONGEST_SIZE {
            let middle = mixture.above(negative, 1 << length);
            let guess = odds(low, middle, 0);
            let step = (1 + length.min(7), (1 + length).min(5));
            if !self.code(coder, place, step, guess, bits > length) {
                high = middle;
                break;
            }
            low = middle;
            length += 1;
        }
        let mut found = 1;
        for at in (0..length - 1).rev() {
            let step = if at == length - 2 {
                (9 + (length - 2).min(3), 6)
            } else if at + 3 == length {
                (13, 7)
            } else {
                (14, 7)
            };
            let middle = mixture.above(negative, i64::from((found << 1 | 1) << at));
            let guess = odds(low, middle, high);
            let bit = self.code(coder, place, step, guess, size >> at & 1 != 0);
            if bit {
                low = middle;
            } else {
                high = middle;
            }
            found = found << 1 | i32::from(bit);
        }
        if negative { -found } else { found }
    }
}

#[inline(always)]
fn odds(low: i64, middle: i64, high: i64) -> i32 {
    let share = ((middle - high).max(0) << 16) / (low - high).max(1);
    let guess = i32::from(STRETCH[(share.clamp(16, 65520) >> 4) as usize]);
    if guess == 0 { 1 } else { guess }
}
