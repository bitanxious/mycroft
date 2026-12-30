use crate::coder::Coder;
use crate::network::{FEATURES, KINDS, OUTPUTS};
use crate::tables::{SIGN_SLOTS, TOKEN_SET_SLOTS, TOKEN_SETS, TOKEN_SLOTS};

const BANDS: usize = 9;
const SPAN: usize = 40;
const LONGEST_SIDE: usize = 64;
const FREQUENCIES: usize = 32;
const HIGHEST_LEVEL: usize = 15;
const EDGE_SLOPE: i32 = 6;
const LEAST_NOISE: i64 = 2_000;
const SIGN_SELECTOR: usize = 910;

const AROUND: [(isize, isize); 18] = [
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 0),
    (1, 1),
    (1, 2),
    (2, 0),
    (2, 1),
    (3, 0),
    (4, 0),
    (1, 3),
    (3, 1),
    (2, 2),
    (1, -1),
    (2, -1),
    (-1, 1),
    (-1, 2),
];
const LEVEL_SCALE: [i32; 16] = [0, 8, 13, 16, 19, 21, 22, 24, 25, 27, 28, 29, 30, 30, 31, 32];
const NEAR_BUCKET: [usize; 31] = [
    0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
];
const VERTICAL: [u8; 17] = [0, 1, 0, 1, 2, 0, 2, 1, 2, 3, 0, 3, 1, 3, 2, 3, 3];
const HORIZONTAL: [u8; 17] = [0, 0, 1, 1, 0, 2, 2, 2, 1, 3, 3, 0, 3, 1, 3, 2, 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Cell {
    energy: [u16; BANDS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edges {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub step: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlockStart {
    pub plane: usize,
    pub halved: (bool, bool),
    pub transform: usize,
    pub log_width: u8,
    pub log_height: u8,
    pub size_class: usize,
    pub mode: usize,
    pub step: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Axis {
    edge: [i32; LONGEST_SIDE],
    rest: [i64; FREQUENCIES],
    noise: [i64; FREQUENCIES],
    weight: [i32; FREQUENCIES],
    known: bool,
}

impl Default for Axis {
    fn default() -> Self {
        Self {
            edge: [0; LONGEST_SIDE],
            rest: [0; FREQUENCIES],
            noise: [0; FREQUENCIES],
            weight: [0; FREQUENCIES],
            known: false,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Block {
    pub(crate) token_slots: [usize; TOKEN_SETS],
    pub(crate) token_selectors: [usize; 2],
    pub(crate) token_base: usize,
    pub(crate) expects_token: bool,
    pub(crate) hints: [i32; OUTPUTS],
    place: (usize, usize),
    start: BlockStart,
    levels: Vec<u8>,
    previous: Previous,
    row_shift: u8,
    row_mask: usize,
    end: usize,
    kind: usize,
    step: i32,
    step_class: usize,
    around: Around,
    columns: Axis,
    rows: Axis,
    grain: [i32; 8],
    dequantizer: i64,
    features: [i8; FEATURES],
    seen: u32,
    sum: u32,
    average: i32,
}

#[derive(Debug, Clone)]
struct Previous {
    levels: Vec<u8>,
    transform: Option<usize>,
    place: (usize, usize),
    usable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Around {
    above: [i32; BANDS],
    left: [i32; BANDS],
    both: [i32; BANDS],
    luma: [i32; BANDS],
}

struct Target {
    column: usize,
    row: usize,
    at: usize,
    index: usize,
    band: usize,
    top_hint: usize,
    side_hint: usize,
}

struct FeatureList {
    values: [i8; FEATURES],
    count: usize,
}

impl FeatureList {
    #[inline]
    fn push(&mut self, value: i32) {
        if let Some(slot) = self.values.get_mut(self.count) {
            *slot = value.clamp(-64, 64) as i8;
        }
        self.count += 1;
    }
}

impl Default for Block {
    fn default() -> Self {
        Self {
            token_slots: [0; TOKEN_SETS],
            token_selectors: [0; 2],
            token_base: 0,
            expects_token: false,
            hints: [0; OUTPUTS],
            place: (0, 0),
            start: BlockStart::default(),
            levels: vec![0; SPAN * SPAN],
            previous: Previous {
                levels: vec![0; SPAN * SPAN],
                transform: None,
                place: (0, 0),
                usable: false,
            },
            row_shift: 0,
            row_mask: 0,
            end: 0,
            kind: 0,
            step: 0,
            step_class: 0,
            around: Around::default(),
            columns: Axis::default(),
            rows: Axis::default(),
            grain: [0; 8],
            dequantizer: 0,
            features: [0; FEATURES],
            seen: 0,
            sum: 0,
            average: 0,
        }
    }
}

impl Coder {
    pub fn observe(&mut self, edges: Edges, pixel: impl Fn(isize, isize) -> i32) {
        let block = &mut self.block;
        block.place = (edges.x, edges.y);
        block.columns.known = edges.y > 0;
        block.rows.known = edges.x > 0;
        block.grain = grain(&edges, &pixel);
        let edge = |near: i32, far: i32, predicted: i32| {
            16 * near + (near - far) * EDGE_SLOPE - 16 * predicted
        };
        for at in 0..edges.width {
            let i = at as isize;
            block.columns.edge[at] = if block.columns.known {
                edge(pixel(i, -1), pixel(i, -2), pixel(i, 0))
            } else {
                0
            };
        }
        for at in 0..edges.height {
            let i = at as isize;
            block.rows.edge[at] = if block.rows.known {
                edge(pixel(-1, i), pixel(-2, i), pixel(0, i))
            } else {
                0
            };
        }
    }

    pub fn open(&mut self, start: BlockStart) {
        let around = self.look_around(&start);
        let block = &mut self.block;
        let row_log = start.log_height.min(3);
        block.levels.fill(0);
        block.seen = 0;
        block.sum = 0;
        block.average = 0;
        block.row_shift = row_log + 2;
        block.row_mask = (4 << row_log) - 1;
        block.step = quarter_log(((start.step << scale_shift(start.size_class)) * 16) as u32);
        block.step_class = ((quarter_log(start.step as u32) - 14) / 3).clamp(0, 7) as usize;
        block.around = around;
        block.previous.usable = start.plane == 2
            && block.previous.transform == Some(start.transform)
            && block.previous.place == block.place;
        block.start = start;
        self.step_bucket = block.step_class / 2;
    }

    fn look_around(&self, start: &BlockStart) -> Around {
        let (width, height) = (1usize << start.log_width, 1usize << start.log_height);
        let ((x, y), plane) = (self.block.place, start.plane);
        let mut around = Around::default();
        for band in 0..BANDS {
            let energy = |plane, x, y| i32::from(self.cell(plane, x, y).energy[band]);
            let above = if y > 0 {
                (0..width).map(|i| energy(plane, x + i, y - 1)).sum::<i32>() / width as i32
            } else {
                0
            };
            let left = if x > 0 {
                (0..height)
                    .map(|i| energy(plane, x - 1, y + i))
                    .sum::<i32>()
                    / height as i32
            } else {
                0
            };
            around.above[band] = quarter_log(above as u32);
            around.left[band] = quarter_log(left as u32);
            around.both[band] = match (y > 0, x > 0) {
                (true, true) => quarter_log(i32::midpoint(above, left) as u32),
                (true, false) => around.above[band],
                _ => around.left[band],
            };
            if plane > 0 {
                let (across, down) = (usize::from(start.halved.0), usize::from(start.halved.1));
                let sum: i32 = (0..height)
                    .flat_map(|j| (0..width).map(move |i| (i, j)))
                    .map(|(i, j)| energy(0, (x + i) << across, (y + j) << down))
                    .sum();
                around.luma[band] = quarter_log((sum / (width * height) as i32) as u32);
            } else {
                around.luma[band] = quarter_log(0);
            }
        }
        around
    }

    #[inline]
    fn cell(&self, plane: usize, x: usize, y: usize) -> &Cell {
        let cells = &self.cells[plane];
        &cells[(y * self.stride + x).min(cells.len() - 1)]
    }

    pub fn close_empty(&mut self) {
        self.close(Cell::default(), true);
    }

    pub fn close_filled(&mut self, coefficient: impl Fn(usize) -> i32) {
        let start = &self.block.start;
        let shift = scale_shift(start.size_class);
        let (width, height) = (
            4usize << start.log_width.min(3),
            4usize << start.log_height.min(3),
        );
        let mut sums = [0u32; BANDS];
        let mut counts = [0u32; BANDS];
        for column in 0..width {
            for row in 0..height {
                if column + row > 0 {
                    let band = band(column, start.log_width) * 3 + band(row, start.log_height);
                    let size = coefficient(column * height + row).unsigned_abs();
                    sums[band] += (size << shift).min(1 << 16);
                    counts[band] += 1;
                }
            }
        }
        let energy =
            std::array::from_fn(|band| (sums[band] * 16 / counts[band].max(1)).min(65_535) as u16);
        self.close(Cell { energy }, false);
    }

    fn close(&mut self, cell: Cell, empty: bool) {
        let block = &mut self.block;
        block.expects_token = false;
        if block.start.plane == 1 {
            block.previous.transform = Some(block.start.transform);
            block.previous.place = block.place;
            if empty {
                block.previous.levels.fill(0);
            } else {
                block.previous.levels.copy_from_slice(&block.levels);
            }
        }
        let (x, y) = block.place;
        let right = (x + (1 << block.start.log_width)).min(self.stride);
        let cells = &mut self.cells[block.start.plane];
        for row in y..y + (1 << block.start.log_height) {
            let span = row * self.stride + x..row * self.stride + right;
            if let Some(line) = cells.get_mut(span) {
                line.fill(cell);
            }
        }
    }

    pub fn choose_kind(&mut self, kind: usize, dequantizer: i64) {
        let block = &mut self.block;
        let (log_width, log_height) = (
            usize::from(block.start.log_width),
            usize::from(block.start.log_height),
        );
        block.kind = kind;
        block.dequantizer = dequantizer << scale_shift(block.start.size_class);
        let across = HORIZONTAL[kind.min(16)];
        let down = VERTICAL[kind.min(16)];
        for (axis, kind, log_size) in [
            (&mut block.columns, across, log_width),
            (&mut block.rows, down, log_height),
        ] {
            for frequency in 0..(4usize << log_size).min(FREQUENCIES) {
                let basis = self.knowledge.basis(kind, log_size, frequency);
                axis.weight[frequency] = basis[0];
                let products = basis.iter().zip(&axis.edge);
                axis.rest[frequency] = products.map(|(&b, &e)| i64::from(b) * i64::from(e)).sum();
            }
        }
    }

    pub fn set_end(&mut self, end: usize) {
        self.block.end = end;
    }

    #[inline]
    pub fn aim(&mut self, position: usize, index: usize, base: usize) {
        let block = &mut self.block;
        let (column, row) = (position >> block.row_shift, position & block.row_mask);
        let start = &block.start;
        let target = Target {
            column,
            row,
            at: column * SPAN + row,
            index,
            band: band(column, start.log_width) * 3 + band(row, start.log_height),
            top_hint: block.edge_hint(&block.columns, column, &block.rows, row),
            side_hint: block.edge_hint(&block.rows, row, &block.columns, column),
        };
        block.choose_contexts(&target);
        block.collect_features(&target, base);
        let kinds: [u8; KINDS] = [
            block.start.transform.min(18) as u8,
            block.kind.min(16) as u8,
            block.start.mode.min(15) as u8,
            block.start.plane as u8,
            (column.min(7) * 8 + row.min(7)) as u8,
        ];
        block.hints = self.knowledge.network.run(&block.features, kinds);
        block.token_base = base;
        block.expects_token = true;
    }

    #[inline]
    pub fn store(&mut self, position: usize, level: usize) {
        let block = &mut self.block;
        let level = level.min(HIGHEST_LEVEL);
        block.seen += 1;
        block.sum += level as u32;
        block.average += (level as i32 * 256 - block.average) / 6;
        let at = (position >> block.row_shift) * SPAN + (position & block.row_mask);
        block.levels[at] = level as u8;
        block.expects_token = false;
    }

    pub fn open_signs(&mut self) {
        let block = &mut self.block;
        let width = (4usize << block.start.log_width).min(FREQUENCIES);
        let height = (4usize << block.start.log_height).min(FREQUENCIES);
        let noise = LEAST_NOISE + block.dequantizer * block.dequantizer;
        block.columns.noise.fill(noise);
        block.rows.noise.fill(noise);
        for column in 0..width {
            for row in 0..height {
                let level = i64::from(block.levels[column * SPAN + row]);
                if level > 0 {
                    let (top, side) = block.edge_effect(column, row, level);
                    block.columns.noise[column] += top * top;
                    block.rows.noise[row] += side * side;
                }
            }
        }
    }

    pub fn sign(&mut self, value: Option<bool>, position: usize, base: u32) -> bool {
        let block = &self.block;
        let (column, row) = (position >> block.row_shift, position & block.row_mask);
        let level = i64::from(block.levels[column * SPAN + row]);
        let (top, side) = block.edge_effect(column, row, level);
        let odds = block.columns.odds(column, top) + block.rows.odds(row, side);
        let guess = odds < 0;
        let certainty = quarter_log(odds.unsigned_abs().min(1 << 20) as u32).min(31) as usize;
        let chroma = usize::from(block.start.plane > 0);
        let diagonal = (column + row).min(7);
        let known = usize::from(block.columns.known) + 2 * usize::from(block.rows.known);
        let small = (level.min(4) as usize).saturating_sub(1);
        let slots = [
            SIGN_SLOTS
                + certainty
                    .wrapping_mul(4)
                    .wrapping_add(small)
                    .wrapping_mul(2)
                + chroma,
            SIGN_SLOTS + 512 + (certainty * 8 + diagonal) * 4 + known,
            SIGN_SLOTS + 2_048 + (certainty * 5 + block.start.size_class) * 17 + block.kind.min(16),
        ];
        let selectors = [
            SIGN_SELECTOR + certainty,
            SIGN_SELECTOR + diagonal * 2 + chroma,
        ];
        let probability = if guess { base } else { 65_536 - base };
        let bit = value.map(|value| value == guess);
        let sign = self.mix(bit, probability, &slots, selectors, None) == guess;
        self.block.columns.settle(column, top, sign);
        self.block.rows.settle(row, side, sign);
        sign
    }
}

impl Axis {
    fn odds(&self, frequency: usize, effect: i64) -> i64 {
        if !self.known {
            return 0;
        }
        let noise = (self.noise[frequency] - effect * effect).max(1);
        effect * (self.rest[frequency] >> 9) * 32 / noise
    }

    fn settle(&mut self, frequency: usize, effect: i64, negative: bool) {
        let signed = if negative { -effect } else { effect };
        self.rest[frequency] -= signed << 13;
        self.noise[frequency] -= effect * effect;
    }
}

impl Block {
    #[inline]
    fn edge_effect(&self, column: usize, row: usize, level: i64) -> (i64, i64) {
        let size = level * self.dequantizer;
        (
            (size * i64::from(self.rows.weight[row])) >> 12,
            (size * i64::from(self.columns.weight[column])) >> 12,
        )
    }

    #[inline]
    fn edge_hint(&self, along: &Axis, at: usize, across: &Axis, other: usize) -> usize {
        if !along.known {
            return 0;
        }
        let weight = i64::from(across.weight[other.min(31)].abs());
        let value = ((along.rest[at.min(31)].abs() >> 13) * weight) >> 12;
        let steps = (value * 32 / self.dequantizer.max(1)).min(1 << 16);
        quarter_log(steps as u32) as usize / 2
    }

    #[inline]
    fn choose_contexts(&mut self, target: &Target) {
        let &Target {
            column,
            row,
            at,
            index,
            band,
            ..
        } = target;
        let level =
            |across: usize, down: usize| usize::from(self.levels[at + across * SPAN + down]);
        let (right, below, corner) = (level(1, 0), level(0, 1), level(1, 1));
        let (right_two, below_two) = (level(2, 0), level(0, 2));
        let near = right + below;
        let wide = 2 * near
            + 2 * corner
            + right_two
            + below_two
            + level(2, 1)
            + level(1, 2)
            + usize::midpoint(level(3, 0), level(0, 3));
        let near = NEAR_BUCKET[near.min(30)];
        let wide = wide_bucket(wide);
        let relative = |value: i32| (value - self.step + 14).clamp(0, 31) as usize;
        let expected = relative(self.around.both[band]) / 2;
        let chroma = usize::from(self.start.plane > 0);
        let diagonal = column + row;
        let far = match diagonal {
            0..=2 => diagonal,
            3..=4 => 3,
            5..=8 => 4,
            _ => 5,
        };
        let reach = match diagonal {
            0 => 0,
            1..=2 => 1,
            3..=6 => 2,
            _ => 3,
        };
        let corner_place = column.min(3) * 4 + row.min(3);
        let near_half = near.min(6) / 2;
        let index_log = (usize::BITS - index.leading_zeros()).min(7) as usize;
        let end_log = (usize::BITS - self.end.leading_zeros()).min(10) as usize * 7 / 10;
        let size = self.start.size_class * 2 + chroma;
        let (top, side) = (target.top_hint.min(15), target.side_hint.min(15));
        let contexts: [usize; TOKEN_SETS] = [
            size * 64 + column.min(7) * 8 + row.min(7),
            (size * 6 + far) * 16 + wide,
            ((expected * 8 + near) * 2 + chroma) * 4 + reach,
            self.plane_context(target, near, near_half, &relative),
            ((index_log * 8 + end_log) * 8 + near) * 2 + chroma,
            ((self.step_class * 8 + diagonal.min(7)) * 8 + near) * 2 + chroma,
            (self.kind.min(15) * 16 + corner_place) * 4 + near_half,
            ((right.min(5) * 6 + below.min(5)) * 4 + corner.min(3)) * 5 + self.start.size_class,
            (expected * 16 + wide) * 3 + self.start.plane,
            (self.start.mode.min(15) * 16 + corner_place) * 4 + near_half,
            (((right + right_two).min(4) * 5 + (below + below_two).min(4)) * 8 + expected / 2) * 4
                + reach,
            ((top / 2 * 8 + side / 2) * 4 + near_half) * 4 + reach,
            (top.max(side) * 16 + wide) * 4 + reach,
        ];
        self.token_slots =
            std::array::from_fn(|set| TOKEN_SLOTS + set * TOKEN_SET_SLOTS + contexts[set] * 16);
        self.token_selectors = [192 + size * 16, 192 + (wide * 8 + expected / 2) * 3];
    }

    #[inline]
    fn plane_context(
        &self,
        target: &Target,
        near: usize,
        near_half: usize,
        relative: &impl Fn(i32) -> usize,
    ) -> usize {
        let around = &self.around;
        if self.start.plane == 0 {
            let above = relative(around.above[target.band]) / 4;
            let left = relative(around.left[target.band]) / 4;
            return (above * 8 + left) * 4 + near_half;
        }
        if !self.previous.usable {
            return 256 + relative(around.luma[target.band]) / 2 * 8 + near;
        }
        let at = target.at;
        let level = |at: usize| usize::from(self.previous.levels.get(at).copied().unwrap_or(0));
        let left = if at >= SPAN { level(at - SPAN) } else { 0 };
        let above = if target.row > 0 { level(at - 1) } else { 0 };
        let beside = level(at + 1) + level(at + SPAN) + left + above;
        512 + level(at).min(3) * 64 + beside.min(7) * 8 + near
    }

    #[inline]
    fn collect_features(&mut self, target: &Target, base: usize) {
        let &Target {
            column,
            row,
            at,
            index,
            band,
            ..
        } = target;
        let mut list = FeatureList {
            values: [0; FEATURES],
            count: 0,
        };
        let chroma = self.start.plane > 0;
        let scaled = |levels: &[u8], at: usize| {
            LEVEL_SCALE[usize::from(levels.get(at).copied().unwrap_or(0)) & HIGHEST_LEVEL]
        };
        for (across, down) in AROUND {
            let place = column
                .checked_add_signed(across)
                .zip(row.checked_add_signed(down));
            list.push(place.map_or(0, |(column, row)| scaled(&self.levels, column * SPAN + row)));
        }
        let around = &self.around;
        let step = self.step;
        for band in 0..BANDS {
            list.push(around.above[band] - step);
            list.push(around.left[band] - step);
            list.push(if chroma { around.luma[band] - step } else { 0 });
        }
        list.push(around.both[band] - step);
        list.push(around.above[band] - step);
        list.push(around.left[band] - step);
        list.push(if chroma { around.luma[band] - step } else { 0 });
        list.push(target.top_hint.min(20) as i32 * 2);
        list.push(target.side_hint.min(20) as i32 * 2);
        for offset in [0, 1, -1, SPAN as isize, -(SPAN as isize)] {
            let place = at
                .checked_add_signed(offset)
                .filter(|_| self.previous.usable);
            list.push(place.map_or(0, |at| scaled(&self.previous.levels, at)));
        }
        list.push(quarter_log(column as u32) * 2);
        list.push(quarter_log(row as u32) * 2);
        list.push(quarter_log((column + row) as u32) * 2);
        list.push(((column * 8) >> self.start.log_width) as i32);
        list.push(((row * 8) >> self.start.log_height) as i32);
        list.push(quarter_log(index as u32));
        list.push(quarter_log(self.end as u32));
        list.push((index * 32 / self.end.max(1)) as i32);
        list.push(step - 40);
        list.push(i32::from(self.start.log_width) * 8);
        list.push(i32::from(self.start.log_height) * 8);
        list.push(quarter_log(self.sum * 16 / self.seen.max(1)));
        list.push(self.average >> 4);
        list.push(base as i32 * 16);
        list.push(i32::from(self.previous.usable) * 16);
        for grain in self.grain {
            list.push(grain);
        }
        self.features = list.values;
    }
}

fn grain(edges: &Edges, pixel: &impl Fn(isize, isize) -> i32) -> [i32; 8] {
    let base = quarter_log(edges.step as u32 * 4);
    let mean = |count: usize, difference: &dyn Fn(isize) -> i32| {
        let sum: i32 = (0..count as isize).map(difference).sum();
        quarter_log((sum * 64 / count as i32) as u32) - base
    };
    let bend = |a: i32, b: i32, c: i32| (a - 2 * b + c).abs();
    let (width, height) = (edges.width, edges.height);
    let mut grain = [-64; 8];
    if edges.y > 0 {
        let top = |i| pixel(i, -1);
        grain[0] = mean(width - 1, &|i| (top(i) - top(i + 1)).abs());
        grain[1] = mean(width - 2, &|i| bend(top(i), top(i + 1), top(i + 2)));
        grain[2] = mean(width, &|i| (top(i) - pixel(i, -2)).abs());
    }
    if edges.x > 0 {
        let side = |i| pixel(-1, i);
        grain[3] = mean(height - 1, &|i| (side(i) - side(i + 1)).abs());
        grain[4] = mean(height - 2, &|i| bend(side(i), side(i + 1), side(i + 2)));
        grain[5] = mean(height, &|i| (side(i) - pixel(-2, i)).abs());
    }
    let (width, height) = (width as isize, height as isize);
    grain[6] = mean(16, &|i| {
        let (x, y) = (i * 5 % (width - 1), i * 7 % height);
        (pixel(x, y) - pixel(x + 1, y)).abs()
    });
    grain[7] = mean(16, &|i| {
        let (x, y) = (i * 5 % width, i * 7 % (height - 1));
        (pixel(x, y) - pixel(x, y + 1)).abs()
    });
    grain
}

#[inline]
fn scale_shift(size_class: usize) -> usize {
    size_class.saturating_sub(2)
}

#[inline]
fn quarter_log(value: u32) -> i32 {
    let value = value + 1;
    let exponent = value.ilog2();
    let fraction = if exponent >= 2 {
        value >> (exponent - 2) & 3
    } else {
        value << (2 - exponent) & 3
    };
    (exponent * 4 + fraction) as i32
}

#[inline]
fn band(position: usize, log_size: u8) -> usize {
    match (position * 8) >> (log_size + 2) {
        0 => 0,
        1..=2 => 1,
        _ => 2,
    }
}

#[inline]
fn wide_bucket(sum: usize) -> usize {
    match sum {
        0..=5 => sum,
        6..=7 => 6,
        8..=9 => 7,
        10..=12 => 8,
        13..=16 => 9,
        17..=21 => 10,
        22..=28 => 11,
        29..=38 => 12,
        39..=54 => 13,
        55..=80 => 14,
        _ => 15,
    }
}
