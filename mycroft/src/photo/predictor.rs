use crate::photo::jpeg::{Block, Component, ZIGZAG};

pub(super) const ROWS: usize = 7 * 64;
pub(super) const INNER: usize = 49;
pub(super) const COLUMN: usize = INNER + 7;
pub(super) const AVERAGE: usize = 63;
pub(super) const ORDER: [u8; 64] = {
    let mut order = [0; 64];
    let (mut at, mut found) = (0, 0);
    while at < 64 {
        if ZIGZAG[at] & 7 != 0 && ZIGZAG[at] >> 3 != 0 {
            order[found] = ZIGZAG[at];
            found += 1;
        }
        at += 1;
    }
    let mut step = 1;
    while step < 8 {
        order[INNER - 1 + step] = step as u8;
        order[COLUMN - 1 + step] = step as u8 * 8;
        step += 1;
    }
    order
};

const SELF_SCALE: i32 = 8;
const LARGEST_SUM: i32 = 8000;
const MOST_FACTS: usize = ROWS;

pub(super) type Row = [i16; 64];
pub(super) type Sums = [i32; 64];

pub(super) struct Weights {
    pub(super) spread: [Vec<Row>; 3],
    pub(super) mean: [Vec<Row>; 3],
}

pub(super) struct Predictor {
    pub(super) spread: Vec<Row>,
    pub(super) mean: Vec<Row>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Reach {
    pub(super) left: bool,
    pub(super) above: bool,
    pub(super) right: bool,
}

pub(super) struct Around<'a> {
    pub(super) blocks: [&'a Block; 6],
    pub(super) masks: [u64; 6],
    pub(super) reach: Reach,
    pub(super) across: Option<Across>,
}

pub(super) struct StripPlane<'a> {
    pub(super) across: usize,
    pub(super) down: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) blocks: &'a [Block],
}

pub(super) struct Across {
    pub(super) sibling: Block,
    pub(super) sizes: Block,
    pub(super) signed: Block,
    pub(super) last: bool,
}

struct Facts {
    entries: [(u16, i16); MOST_FACTS],
    count: usize,
}

impl Weights {
    pub(super) fn scale(&self, plane: usize, quants: [&[u16; 64]; 3]) -> Predictor {
        Predictor {
            spread: scale_rows(&self.spread[plane], quants),
            mean: scale_rows(&self.mean[plane], quants),
        }
    }
}

impl Reach {
    pub(super) const fn both(self) -> bool {
        self.left && self.above
    }

    pub(super) const fn index(self) -> usize {
        self.above as usize * 2 + self.left as usize
    }
}

impl Across {
    pub(super) fn new(done: &[Component], current: &Component, x: usize, y: usize) -> Option<Self> {
        let luma = done.first()?;
        let luma_plane = StripPlane {
            across: luma.across,
            down: luma.down,
            width: luma.stored.width,
            height: luma.stored.height,
            blocks: &luma.blocks,
        };
        let sibling_plane = done.get(1).map(|sibling| StripPlane {
            across: sibling.across,
            down: sibling.down,
            width: sibling.stored.width,
            height: sibling.stored.height,
            blocks: &sibling.blocks,
        });
        Some(Self::from_planes(
            &luma_plane,
            sibling_plane.as_ref(),
            current.across,
            current.down,
            x,
            y,
        ))
    }

    pub(super) fn from_planes(
        luma: &StripPlane<'_>,
        sibling: Option<&StripPlane<'_>>,
        cur_across: usize,
        cur_down: usize,
        x: usize,
        y: usize,
    ) -> Self {
        let mut across = Self {
            sibling: [0; 64],
            sizes: [0; 64],
            signed: [0; 64],
            last: false,
        };
        let wide = (luma.across / cur_across).max(1);
        let tall = (luma.down / cur_down).max(1);
        let (mut sizes, mut signed) = ([0i32; 64], [0i32; 64]);
        let mut found = 0;
        for row in y * tall..((y + 1) * tall).min(luma.height) {
            for column in x * wide..((x + 1) * wide).min(luma.width) {
                let block = &luma.blocks[row * luma.width + column];
                for at in 0..64 {
                    let value = i32::from(block[at]);
                    sizes[at] += value.abs();
                    signed[at] += value;
                }
                found += 1;
            }
        }
        let shift = match found {
            1 => 2,
            2 => 1,
            _ => 0,
        };
        let parts = (wide * tall) as i32;
        for at in 0..64 {
            across.sizes[at] = (sizes[at] << shift).min(LARGEST_SUM) as i16;
            across.signed[at] = (signed[at] * 4 / parts) as i16;
        }
        if let Some(sibling) = sibling {
            across.last = true;
            if x < sibling.width && y < sibling.height {
                across.sibling = sibling.blocks[y * sibling.width + x];
            }
        }
        across
    }
}

impl Predictor {
    pub(super) fn start(&self, around: &Around<'_>) -> (Sums, Sums) {
        let (mut sizes, mut values) = (Facts::new(), Facts::new());
        sizes.push(0, 1);
        for (source, block) in (1..).zip(&around.blocks[..4]) {
            values.push_average(source, block);
            gather(source, block, around.masks[source - 1], |at, value| {
                sizes.push(at, value.abs());
                values.push(at, value);
            });
        }
        if let Some(across) = &around.across {
            values.push_average(5, &across.sibling);
            gather(5, &across.sibling, mask(&across.sibling), |at, value| {
                sizes.push(at, value.abs());
                values.push(at, value);
            });
            gather(6, &across.sizes, mask(&across.sizes), |at, value| {
                sizes.push(at, value);
            });
        }
        for (source, gap) in (1..).zip(gaps(around)) {
            if gap != 0 {
                sizes.push(source * 64, gap);
            }
        }
        let (mut spread, mut mean) = ([1 << 8; 64], [0; 64]);
        sizes.apply(&mut spread, &self.spread);
        values.apply(&mut mean, &self.mean);
        (spread, mean)
    }
}

impl Facts {
    const fn new() -> Self {
        Self {
            entries: [(0, 0); MOST_FACTS],
            count: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, row: usize, value: i32) {
        self.entries[self.count] = (row as u16, value as i16);
        self.count += 1;
    }

    fn push_average(&mut self, source: usize, block: &Block) {
        if block[0] != 0 {
            self.push(source * 64, i32::from(block[0]));
        }
    }

    #[inline(always)]
    fn apply(&self, sums: &mut Sums, rows: &[Row]) {
        mycroft_simd::apply_facts_64(sums, &self.entries[..self.count], rows);
    }
}

#[inline(always)]
pub(super) fn mask(block: &Block) -> u64 {
    let mut mask = 0;
    for (row, values) in block.as_chunks::<8>().0.iter().enumerate() {
        let mut bits = 0u8;
        for (at, &value) in values.iter().enumerate() {
            bits |= u8::from(value != 0) << at;
        }
        mask |= u64::from(bits) << (row * 8);
    }
    mask
}

#[inline(always)]
pub(super) fn spread_out(sums: &mut Sums, row: &Row, value: i32) {
    mycroft_simd::spread_out_64(sums, row, value);
}

#[inline(always)]
pub(super) fn places(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let at = mask.trailing_zeros() as usize;
        mask &= mask.wrapping_sub(1);
        (at < 64).then_some(at)
    })
}

#[inline(always)]
fn gather(source: usize, block: &Block, mask: u64, mut push: impl FnMut(usize, i32)) {
    for at in places(mask & !1) {
        push(source * 64 + at, i32::from(block[at & 63]));
    }
}

fn gaps(around: &Around<'_>) -> [i32; 4] {
    let [above, left, corner, right, ..] = around.blocks.map(|block| i32::from(block[0]));
    let gap = |known: bool, one: i32, other: i32| if known { (one - other).abs() } else { 0 };
    let both = around.reach.both();
    [
        gap(both, above, left),
        gap(both, above, corner),
        gap(both, left, corner),
        gap(around.reach.right, above, right),
    ]
}

fn scale_rows(rows: &[Row], [own, sibling, luma]: [&[u16; 64]; 3]) -> Vec<Row> {
    let scale = |(place, row): (usize, &Row)| {
        let source = match place / 64 {
            5 => sibling,
            6 => luma,
            _ => own,
        };
        let source = i32::from(source[place % 64]);
        std::array::from_fn(|at| {
            let (weight, step) = (i32::from(row[at]), i32::from(own[at]));
            let scaled = if place == 0 {
                weight * SELF_SCALE / step
            } else {
                weight * source / (2 * step)
            };
            scaled.clamp(-32767, 32767) as i16
        })
    };
    rows.iter().enumerate().map(scale).collect()
}
