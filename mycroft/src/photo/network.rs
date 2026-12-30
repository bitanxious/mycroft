use std::array::from_fn;

use crate::photo::curves::{log2, power2, signed_log};
use crate::photo::mixer::Mixture;
use crate::photo::predictor::{Around, ORDER, places};
use crate::photo::tables::{Cursor, TableError};

const HOLD_BITS: u32 = 20;
const FINEST: u32 = 12;
const CHUNK: usize = 64;
const CUES: usize = 16;
const OUTPUTS: usize = 24;
const TRAINED_OUTPUTS: usize = 23;
const LOGITS: usize = 14;
const POSITIONS: usize = 64;
const COMMON: [i16; 4] = [-2, -1, 1, 2];
const COMMON_SHIFT: u32 = 11;
const LARGEST_WEIGHT: u16 = 32;
const LONGEST_HIDDEN: usize = 1024;
const SOURCES: usize = 6 * 64;
const SETTLED: i32 = 64;
const REFRESH: i32 = 8;

const LOG_FROM: usize = SOURCES;
const HISTORY_FROM: usize = 768;
const SHARP_FROM: usize = 832;
const REACH_FROM: usize = 834;
const AGE_ROW: usize = 838;
const LIGHT_FROM: usize = 839;
const ACROSS_FROM: usize = 842;
const LAST_ROW: usize = 1098;

const ONE: i32 = 256;
const WHOLE_BIAS: i32 = 14 * ONE;
const MOST_INPUT: u64 = 2048;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Matrix {
    weights: Vec<i16>,
    bits: u32,
}

struct Head {
    weights: Vec<i8>,
    scales: Vec<i32>,
    biases: Vec<i32>,
    cues: Matrix,
    outputs: Matrix,
    shortcuts: Matrix,
    output_biases: Vec<i32>,
}

struct Branch {
    inner: Matrix,
    inner_biases: Vec<i32>,
    outer: Matrix,
    outer_biases: Vec<i32>,
    known: Matrix,
}

pub(super) struct Network {
    hidden: usize,
    scales: [u32; 64],
    across_scales: [u32; 192],
    inputs: Matrix,
    biases: Vec<i32>,
    updates: Matrix,
    common_inputs: Vec<i16>,
    common_updates: Vec<i32>,
    heads: Vec<Head>,
    branches: Vec<Branch>,
}

pub(super) struct State {
    hidden: Vec<i32>,
    history: Vec<i32>,
    active: Vec<u8>,
    live: Vec<u16>,
    facts: Facts,
    fresh: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Setting {
    pub(super) averages: [i32; 64],
    pub(super) seen: i32,
    pub(super) step: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Cue {
    pub(super) mean: i32,
    pub(super) spread: i32,
    pub(super) remaining: usize,
    pub(super) left: usize,
    pub(super) edges: [i32; 4],
}

struct Facts {
    rows: Vec<(usize, i16)>,
    common: Vec<usize>,
}

impl Matrix {
    fn read(cursor: &mut Cursor<'_>, expected: usize) -> Result<Self, TableError> {
        let bits = cursor.number()?;
        let count = cursor.size()?;
        let matrix = if bits >> 31 == 1 {
            Self::read_bytes(cursor, count)?
        } else {
            let weights = cursor.words(count)?;
            Self { weights, bits }
        };
        if matrix.weights.len() != expected || matrix.bits > FINEST {
            return Err(TableError::Invalid("matrix shape"));
        }
        Ok(matrix)
    }

    fn read_bytes(cursor: &mut Cursor<'_>, count: usize) -> Result<Self, TableError> {
        let rows = cursor.size()?;
        let shifts = cursor.take(rows)?;
        let bytes = cursor.take(count)?;
        let smallest = shifts.iter().copied().min().unwrap_or(0);
        let bits = FINEST.min(u32::from(smallest) + 8);
        let mut weights = Vec::with_capacity(count);
        for (row, &shift) in bytes.chunks(count.div_ceil(rows.max(1)).max(1)).zip(shifts) {
            let up = bits as i32 - i32::from(shift);
            weights.extend(row.iter().map(|&byte| {
                let weight = i32::from(byte.cast_signed());
                let scaled = if up >= 0 {
                    weight << up.min(15)
                } else {
                    let down = -up.max(-15);
                    (weight + (1 << (down - 1))) >> down
                };
                scaled as i16
            }));
        }
        Ok(Self { weights, bits })
    }

    fn read_biases(cursor: &mut Cursor<'_>, expected: usize) -> Result<Vec<i32>, TableError> {
        Ok(Self::read(cursor, expected)?.lift())
    }

    fn lift(&self) -> Vec<i32> {
        let shift = HOLD_BITS - self.bits;
        let lifted = |&weight: &i16| i32::from(weight) << shift;
        self.weights.iter().map(lifted).collect()
    }

    fn parts(&self, size: usize) -> impl Iterator<Item = Self> {
        self.weights.chunks(size).map(|weights| Self {
            weights: weights.to_vec(),
            bits: self.bits,
        })
    }

    fn widen(&self) -> Self {
        let rows = self.weights.chunks(TRAINED_OUTPUTS);
        Self {
            weights: rows
                .flat_map(|row| row.iter().copied().chain([0]))
                .collect(),
            bits: self.bits,
        }
    }

    #[inline(always)]
    fn multiply<const PARTS: usize>(
        &self,
        inputs: impl Iterator<Item = (usize, i16)>,
        out: &mut [i32],
    ) {
        let rows = inputs.map(|(row, value)| (row * PARTS * 8, value));
        add_rows::<PARTS>(out, rows, &self.weights);
        for value in out {
            *value <<= FINEST - self.bits;
        }
    }
}

impl Network {
    pub(super) fn read(cursor: &mut Cursor<'_>, expect_chroma: bool) -> Result<Self, TableError> {
        cursor.number()?;
        let (hidden, width) = (cursor.size()?, cursor.size()?);
        let (deeper, chroma) = (cursor.number()?, cursor.number()? != 0);
        let known = matches!(width, 32 | 48 | 64) && deeper == 0 && chroma == expect_chroma;
        if !known || !(CHUNK..=LONGEST_HIDDEN).contains(&hidden) || !hidden.is_multiple_of(CHUNK) {
            return Err(TableError::Invalid("network shape"));
        }
        let rows = if chroma { LAST_ROW + 1 } else { ACROSS_FROM };
        let (mut scales, mut across_scales) = ([0; 64], [0; 192]);
        for scale in scales.iter_mut().chain(&mut across_scales) {
            *scale = cursor.number()?;
        }
        let inputs = Matrix::read(cursor, rows * hidden)?;
        let biases = Matrix::read_biases(cursor, hidden)?;
        let updates = Matrix::read(cursor, 63 * 2 * hidden)?;
        let known = [50, 8, 8].map(|rows| Matrix::read(cursor, rows * hidden));
        let heads = read_heads(cursor, hidden, width)?;
        let mut branches = Vec::with_capacity(known.len());
        for (known, (inner, outer)) in known.into_iter().zip([(64, 64), (32, 8), (32, 8)]) {
            branches.push(Branch {
                inner: Matrix::read(cursor, hidden * inner)?,
                inner_biases: Matrix::read_biases(cursor, inner)?,
                outer: Matrix::read(cursor, inner * outer)?,
                outer_biases: Matrix::read_biases(cursor, outer)?,
                known: known?,
            });
        }
        Ok(Self {
            common_inputs: common_inputs(&inputs, &scales, hidden),
            common_updates: common_updates(&updates, &scales, hidden),
            hidden,
            scales,
            across_scales,
            inputs,
            biases,
            updates,
            heads,
            branches,
        })
    }

    pub(super) fn state(&self) -> State {
        State {
            hidden: vec![0; self.hidden],
            history: vec![0; self.hidden],
            active: vec![0; self.hidden],
            live: Vec::with_capacity(self.hidden),
            facts: Facts {
                rows: Vec::with_capacity(LAST_ROW),
                common: Vec::with_capacity(SOURCES),
            },
            fresh: false,
        }
    }

    pub(super) fn begin(&self, state: &mut State, around: &Around<'_>, setting: &Setting) {
        state.fresh = false;
        if setting.seen < SETTLED || setting.seen % REFRESH == 0 {
            self.remember(state, &setting.averages);
        }
        self.fill_facts(&mut state.facts, around, setting);
        let shift = FINEST - self.inputs.bits;
        let chunks = state.hidden.as_chunks_mut::<CHUNK>().0;
        let history = state.history.as_chunks::<CHUNK>().0;
        let facts = &state.facts;
        for (part, (out, history)) in chunks.iter_mut().zip(history).enumerate() {
            let place = |&(row, value): &(usize, i16)| (row * self.hidden + part * CHUNK, value);
            add_rows::<8>(out, facts.rows.iter().map(place), &self.inputs.weights);
            let mut common = [0i16; CHUNK];
            for &row in &facts.common {
                let from = row * self.hidden + part * CHUNK;
                let row = &self.common_inputs[from..from + CHUNK];
                mycroft_simd::sat_add_i16_slices(&mut common, row);
            }
            mycroft_simd::combine_common_history(out, &common, history, shift, COMMON_SHIFT);
        }
    }

    fn remember(&self, state: &mut State, averages: &[i32; 64]) {
        let values: [i16; 64] = from_fn(|at| {
            let average = (averages[at] >> 6).min(32000);
            (log2(average * 64 + 328) - WHOLE_BIAS) as i16
        });
        let shift = FINEST - self.inputs.bits;
        let chunks = state.history.as_chunks_mut::<CHUNK>().0;
        let biases = self.biases.as_chunks::<CHUNK>().0;
        for (part, (out, biases)) in chunks.iter_mut().zip(biases).enumerate() {
            let rows = values.iter().enumerate().map(|(at, &value)| {
                let from = (HISTORY_FROM + at) * self.hidden + part * CHUNK;
                (from, value)
            });
            add_rows::<8>(out, rows, &self.inputs.weights);
            for (value, &bias) in out.iter_mut().zip(biases) {
                *value = (*value << shift).wrapping_add(bias);
            }
        }
    }

    fn fill_facts(&self, facts: &mut Facts, around: &Around<'_>, setting: &Setting) {
        facts.rows.clear();
        facts.common.clear();
        let above = i32::from(around.blocks[0][0]);
        let left = i32::from(around.blocks[1][0]);
        let both = above != 0 && left != 0;
        let level = (above + left) * if both { 1 } else { 2 };
        for (source, (block, &mask)) in around.blocks.iter().zip(&around.masks).enumerate() {
            for at in places(mask) {
                let value = block[at & 63];
                let row = source * 64 + at;
                let scaled = if at == 0 {
                    scale(2 * i32::from(value) - level, self.scales[0]) / 2
                } else if let Some(kind) = common(value) {
                    facts.common.push(row * COMMON.len() + kind);
                    continue;
                } else {
                    scale(i32::from(value), self.scales[at])
                };
                facts.rows.push((row, scaled as i16));
                facts.rows.push((LOG_FROM + row, size_of(scaled)));
            }
        }
        let sharp = usize::from(setting.step <= 3);
        let age = 12_800 / (50 + setting.seen.min(30_000));
        let light = ((i64::from(level) * i64::from(setting.step)) >> 2).clamp(-512, 512) as i32;
        facts.rows.extend([
            (SHARP_FROM + sharp, ONE as i16),
            (REACH_FROM + around.reach.index(), ONE as i16),
            (AGE_ROW, age as i16),
            (LIGHT_FROM, light as i16),
            (LIGHT_FROM + 1, ((light - 416).max(0) * 8) as i16),
            (LIGHT_FROM + 2, ((-light - 416).max(0) * 8) as i16),
        ]);
        self.add_across(around, &mut facts.rows);
    }

    fn add_across(&self, around: &Around<'_>, rows: &mut Vec<(usize, i16)>) {
        let Some(across) = &around.across else {
            return;
        };
        for at in 1..64 {
            let scaled = |block: &[i16; 64], kind: usize| {
                let value = i32::from(block[at]);
                (value != 0).then(|| scale(value, self.across_scales[kind * 64 + at]))
            };
            if let Some(value) = scaled(&across.sibling, 0) {
                rows.push((ACROSS_FROM + at, value as i16));
                rows.push((ACROSS_FROM + 64 + at, size_of(value)));
            }
            if let Some(value) = scaled(&across.sizes, 1) {
                rows.push((ACROSS_FROM + 128 + at, size_of(value)));
            }
            if let Some(value) = scaled(&across.signed, 2) {
                rows.push((ACROSS_FROM + 192 + at, value as i16));
            }
        }
        if across.last {
            rows.push((LAST_ROW, ONE as i16));
        }
    }

    pub(super) fn count_logits(&self, state: &State, branch: usize, out: &mut [i32; 64]) {
        let branch = &self.branches[branch];
        let mut clipped = [0i16; LONGEST_HIDDEN];
        for (to, &from) in clipped.iter_mut().zip(&state.hidden) {
            *to = (from.wrapping_add(2048) >> 12).clamp(0, 4 * ONE) as i16;
        }
        let live = clipped[..self.hidden].iter().copied().enumerate();
        let live = live.filter(|&(_, value)| value != 0);
        if branch.outer_biases.len() == 64 {
            branch.logits::<8, 64, 8, 64>(live, out);
        } else {
            branch.logits::<4, 32, 1, 8>(live, out);
        }
    }

    pub(super) fn note_count(&self, state: &mut State, branch: usize, count: usize) -> Option<()> {
        state.fresh = false;
        let known = &self.branches[branch].known;
        let row = known.weights.chunks_exact(self.hidden).nth(count)?;
        let shift = HOLD_BITS - known.bits;
        mycroft_simd::add_shifted_i16_slices(&mut state.hidden, row, shift);
        Some(())
    }

    #[inline(always)]
    pub(super) fn note_value(&self, state: &mut State, position: usize, value: i16) {
        state.fresh = false;
        if let Some(kind) = common(value) {
            let from = (position * COMMON.len() + kind) * self.hidden;
            add(
                &mut state.hidden,
                &self.common_updates[from..from + self.hidden],
            );
            return;
        }
        let scaled = scale(i32::from(value), self.scales[usize::from(ORDER[position])]);
        let from = position * 2 * self.hidden;
        let rows = &self.updates.weights[from..from + 2 * self.hidden];
        let (values, sizes) = rows.split_at(self.hidden);
        let (size, shift) = (i32::from(size_of(scaled)), FINEST - self.updates.bits);
        mycroft_simd::add_weighted_pair_shifted_i16(
            &mut state.hidden,
            values,
            scaled,
            sizes,
            size,
            shift,
        );
    }

    pub(super) fn guess(
        &self,
        state: &mut State,
        position: usize,
        cue: &Cue,
        logits: &mut [i32; 64],
    ) -> Mixture {
        state.refresh();
        let head = &self.heads[position];
        let cues = cue.values();
        let mut out = match head.biases.len() {
            32 => head.outputs::<4, 32>(state, &cues),
            48 => head.outputs::<6, 48>(state, &cues),
            _ => head.outputs::<8, 64>(state, &cues),
        };
        let mut extra = [0; OUTPUTS];
        let cues = cues.iter().copied().enumerate();
        head.shortcuts.multiply::<3>(cues, &mut extra);
        add(&mut out, &extra);
        add(&mut out, &head.output_biases);
        for (to, from) in logits.iter_mut().zip(&out[..LOGITS]) {
            *to = from >> 12;
        }
        logits[LOGITS..CUES].fill(0);
        cue.mixture(&out)
    }
}

impl Head {
    #[inline(always)]
    fn outputs<const PARTS: usize, const WIDTH: usize>(
        &self,
        state: &State,
        cues: &[i16; CUES],
    ) -> [i32; OUTPUTS] {
        let mut inner = [0; WIDTH];
        mycroft_simd::add_live_i8(&mut inner, &state.active, &state.live, &self.weights);
        for (value, &scale) in inner.iter_mut().zip(&self.scales) {
            *value = ((i64::from(*value) * i64::from(scale)) >> 8) as i32;
        }
        let mut extra = [0; WIDTH];
        let cues = cues.iter().copied().enumerate();
        self.cues.multiply::<PARTS>(cues, &mut extra);
        add(&mut inner, &extra);
        add(&mut inner, &self.biases);
        let active = inner.map(activate);
        let (places, count) = live_places(&active);
        let places = places[..count.min(WIDTH)].iter();
        let live = places.map(|&at| (usize::from(at), active[usize::from(at) % WIDTH]));
        let mut out = [0; OUTPUTS];
        self.outputs.multiply::<3>(live, &mut out);
        out
    }
}

impl Branch {
    #[inline(always)]
    fn logits<const FIRST: usize, const INNER: usize, const SECOND: usize, const OUTER: usize>(
        &self,
        live: impl Iterator<Item = (usize, i16)>,
        logits: &mut [i32; 64],
    ) {
        let mut inner = [0; INNER];
        self.inner.multiply::<FIRST>(live, &mut inner);
        add(&mut inner, &self.inner_biases);
        let active = inner.map(activate);
        let mut outer = [0; OUTER];
        let active = active.iter().copied().enumerate();
        self.outer.multiply::<SECOND>(active, &mut outer);
        add(&mut outer, &self.outer_biases);
        for (to, from) in logits.iter_mut().zip(outer) {
            *to = from >> 12;
        }
    }
}

impl State {
    #[inline(always)]
    fn refresh(&mut self) {
        if self.fresh {
            return;
        }
        mycroft_simd::refresh_active_live(&self.hidden, &mut self.active, &mut self.live);
        self.fresh = true;
    }
}

impl Cue {
    const fn width(&self) -> i32 {
        self.spread * ONE + 328
    }

    fn values(&self) -> [i16; CUES] {
        let width = self.width();
        let size = log2(width) - WHOLE_BIAS;
        let ratio = ((i64::from(self.mean) << 16) / i64::from(width)).clamp(-1536, 1536) as i32;
        let share = ((self.remaining * 256 / self.left) as i32).min(ONE);
        let fill = ((self.remaining * 16384 / self.left) as i32).min(16384);
        let fill = log2(fill + 328) - WHOLE_BIAS;
        let flag = |on: bool| if on { ONE } else { 0 };
        let [first, second, third, fourth] = self.edges;
        [
            size,
            ratio / 2,
            ratio.abs() / 2,
            log2(self.mean.abs() * ONE + 819) - WHOLE_BIAS,
            (self.mean * 4).clamp(-1024, 1024) / 2,
            (self.mean * 4).abs().min(1024) / 2,
            share * 2,
            log2(self.remaining as i32),
            flag(self.remaining == 1),
            flag(self.remaining >= self.left),
            fill,
            size * fill / 1024,
            first,
            second,
            third,
            fourth,
        ]
        .map(|value| value as i16)
    }

    #[inline(always)]
    fn mixture(&self, out: &[i32; OUTPUTS]) -> Mixture {
        let width = self.width();
        let size = log2(width) - WHOLE_BIAS;
        let output = |at: usize| (out[LOGITS + at] >> 12).clamp(-32000, 32000);
        let shares: [i32; 3] = from_fn(|at| (output(at) * 369) >> 8);
        let most = shares[0].max(shares[1]).max(shares[2]);
        let centre = i64::from(self.mean) << 6;
        Mixture {
            shares: shares.map(|share| power2(share - most, 16)),
            centres: from_fn(|at| {
                let step = i64::from(output(3 + at).clamp(-15360, 15360));
                centre + ((step * i64::from(width)) >> 10)
            }),
            sharpness: from_fn(|at| {
                let blur = (output(6 + at) + size).clamp(-1280, 2560);
                power2(-blur, 12)
            }),
        }
    }
}

pub(super) fn edge_cues(gaps: [i32; 2], roughness: [i32; 2]) -> [i32; 4] {
    let [above, left] = gaps.map(signed_log);
    let [rows, columns] = roughness.map(|value| log2(value + 1) / 4);
    [above, left, rows, columns]
}

fn read_heads(
    cursor: &mut Cursor<'_>,
    hidden: usize,
    width: usize,
) -> Result<Vec<Head>, TableError> {
    let shape = [cursor.size()?, cursor.size()?, cursor.size()?];
    if shape != [POSITIONS, hidden, width] {
        return Err(TableError::Invalid("head shape"));
    }
    let mut scales = Vec::with_capacity(POSITIONS * width);
    for _ in 0..POSITIONS * width {
        scales.push(cursor.number()?.cast_signed());
    }
    let weights = cursor.take(POSITIONS * hidden * width)?;
    let weights: Vec<i8> = weights.iter().map(|&byte| byte.cast_signed()).collect();
    if weights
        .iter()
        .any(|weight| u16::from(weight.unsigned_abs()) > LARGEST_WEIGHT)
    {
        return Err(TableError::Invalid("head weight"));
    }
    let biases = Matrix::read_biases(cursor, POSITIONS * width)?;
    let cues = Matrix::read(cursor, POSITIONS * CUES * width)?;
    let outputs = Matrix::read(cursor, POSITIONS * width * TRAINED_OUTPUTS)?.widen();
    let output_biases = Matrix::read(cursor, POSITIONS * TRAINED_OUTPUTS)?.widen();
    let output_biases = output_biases.lift();
    let shortcuts = Matrix::read(cursor, POSITIONS * CUES * TRAINED_OUTPUTS)?.widen();
    let matrices = cues
        .parts(CUES * width)
        .zip(outputs.parts(width * OUTPUTS))
        .zip(shortcuts.parts(CUES * OUTPUTS));
    let rows = scales
        .chunks(width)
        .zip(weights.chunks(hidden * width))
        .zip(biases.chunks(width))
        .zip(output_biases.chunks(OUTPUTS));
    let heads = matrices.zip(rows);
    Ok(heads
        .map(
            |(((cues, outputs), shortcuts), (((scales, weights), biases), output_biases))| Head {
                weights: weights.to_vec(),
                scales: scales.to_vec(),
                biases: biases.to_vec(),
                cues,
                outputs,
                shortcuts,
                output_biases: output_biases.to_vec(),
            },
        )
        .collect())
}

fn common_inputs(inputs: &Matrix, scales: &[u32; 64], hidden: usize) -> Vec<i16> {
    let mut rows = Vec::with_capacity(SOURCES * COMMON.len() * hidden);
    for row in 0..SOURCES {
        let values = &inputs.weights[row * hidden..(row + 1) * hidden];
        let sizes = &inputs.weights[(LOG_FROM + row) * hidden..(LOG_FROM + row + 1) * hidden];
        for value in COMMON {
            let input = scale(i32::from(value), scales[row % 64]);
            let (one, other) = (i64::from(input), i64::from(size_of(input)));
            rows.extend(values.iter().zip(sizes).map(|(&value, &size)| {
                let sum = i64::from(value) * one + i64::from(size) * other;
                let sum = (sum << (FINEST - inputs.bits)) + (1 << (COMMON_SHIFT - 1));
                (sum >> COMMON_SHIFT).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
            }));
        }
    }
    rows
}

fn common_updates(updates: &Matrix, scales: &[u32; 64], hidden: usize) -> Vec<i32> {
    let mut rows = Vec::with_capacity(63 * COMMON.len() * hidden);
    for (pair, &at) in updates.weights.chunks(2 * hidden).zip(&ORDER) {
        let (values, sizes) = pair.split_at(hidden);
        for value in COMMON {
            let input = scale(i32::from(value), scales[usize::from(at)]);
            let other = i32::from(size_of(input));
            rows.extend(values.iter().zip(sizes).map(|(&value, &size)| {
                (i32::from(value) * input + i32::from(size) * other) << (FINEST - updates.bits)
            }));
        }
    }
    rows
}

#[inline(always)]
const fn common(value: i16) -> Option<usize> {
    match value {
        -2 => Some(0),
        -1 => Some(1),
        1 => Some(2),
        2 => Some(3),
        _ => None,
    }
}

#[inline(always)]
fn scale(value: i32, scale: u32) -> i32 {
    let size = u64::from(value.unsigned_abs()) * u64::from(scale) + 128;
    let size = (size >> 8).min(MOST_INPUT) as i32;
    if value < 0 { -size } else { size }
}

#[inline(always)]
fn size_of(scaled: i32) -> i16 {
    (log2(scaled.abs() + ONE) - 8 * ONE) as i16
}

#[inline(always)]
fn activate(value: i32) -> i16 {
    (value.wrapping_add(2048) >> 12).clamp(0, i32::from(i16::MAX)) as i16
}

#[inline(always)]
fn live_places<const WIDTH: usize>(active: &[i16; WIDTH]) -> ([u8; WIDTH], usize) {
    let mut places = [0; WIDTH];
    let mut count = 0;
    for (at, &value) in active.iter().enumerate() {
        places[count % WIDTH] = at as u8;
        count += usize::from(value != 0);
    }
    (places, count)
}

#[inline(always)]
fn add(sums: &mut [i32], steps: &[i32]) {
    mycroft_simd::add_i32_slices(sums, steps);
}

#[inline(always)]
fn add_rows<const PARTS: usize>(
    out: &mut [i32],
    rows: impl Iterator<Item = (usize, i16)>,
    weights: &[i16],
) {
    let width = PARTS * 8;
    let target = &mut out[..width];
    target.fill(0);
    let mut batch = [(0usize, 0i16); 64];
    let mut count = 0usize;
    for entry in rows {
        batch[count] = entry;
        count += 1;
        if count == batch.len() {
            mycroft_simd::add_rows_i16(target, &batch, weights);
            count = 0;
        }
    }
    if count > 0 {
        mycroft_simd::add_rows_i16(target, &batch[..count], weights);
    }
}
