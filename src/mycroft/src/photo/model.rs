use std::ops::Range;

use std::cell::RefCell;

use crate::photo::coder::Coder;
use crate::photo::curves::{level, log2};
use crate::photo::jpeg::{Block, Component, Frame, MAX_COEFFICIENT};
use crate::photo::mixer::{Mixer, NODE_SLOTS, Place, STAGE_SLOTS, TREE_FROM, TREE_SLOTS};
use crate::photo::network::{Cue, Network, Setting, State, edge_cues};
use crate::photo::predictor::{
    AVERAGE, Across, Around, COLUMN, INNER, ORDER, Predictor, Reach, StripPlane, Sums, mask,
    spread_out,
};
use crate::photo::tables::Tables;

const EMPTY: Block = [0; 64];
const POINT: u32 = 12;
const MOST_ERROR: u32 = 1 << 20;
const SLOWEST: i32 = 64;
const TREE_NODES: usize = 1536;
const FAR_EDGE: [i32; 8] = extend_edge(7, 6);
const NEAR_EDGE: [i32; 8] = extend_edge(0, 1);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Edge {
    bottom: [i32; 8],
    right: [i32; 8],
    surprise: i32,
}

struct Plane<'a, K> {
    coder: &'a mut K,
    mixer: &'a mut Mixer,
    network: &'a Network,
    predictor: Predictor,
    state: State,
    setting: Setting,
    quant: [u16; 64],
    class: usize,
}

struct Work<'a> {
    source: Block,
    current: &'a mut Block,
    spread: Sums,
    mean: Sums,
    error: u32,
    expected: u32,
    surprise: usize,
}

struct Sides {
    gaps: [i32; 2],
    roughness: [i32; 2],
}

thread_local! {
    static SCRATCH_MIXER: RefCell<Option<Mixer>> = const { RefCell::new(None) };
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CompMeta {
    pub(super) across: usize,
    pub(super) down: usize,
    pub(super) width: usize,
    pub(super) quant: [u16; 64],
}

pub(super) fn code_strip<K: Coder>(
    tables: &Tables,
    coder: &mut K,
    meta: &[CompMeta],
    strips: &mut [&mut [Block]],
) -> Option<()> {
    SCRATCH_MIXER.with(|cell| {
        let mut slot = cell.borrow_mut();
        let mixer = match slot.as_mut() {
            Some(mixer) => {
                mixer.reset_from(&tables.mixer);
                mixer
            }
            None => slot.insert(tables.mixer.clone()),
        };
        for index in 0..meta.len() {
            let (done_slices, rest_slices) = strips.split_at_mut(index);
            let blocks = rest_slices.first_mut()?;
            let comp = meta[index];
            if comp.width == 0 || !blocks.len().is_multiple_of(comp.width) {
                return None;
            }
            let height = blocks.len() / comp.width;
            let luma_quant = meta.first().map_or(comp.quant, |m| m.quant);
            let sibling_quant = meta.get(1).map_or(comp.quant, |m| m.quant);
            let quants = [&comp.quant, &sibling_quant, &luma_quant];
            let network = if index == 0 {
                &tables.luma
            } else {
                &tables.chroma
            };
            let mut plane = Plane {
                coder: &mut *coder,
                mixer,
                network,
                predictor: tables.weights.scale(index, quants),
                state: network.state(),
                setting: Setting {
                    averages: [0; 64],
                    seen: 0,
                    step: comp.quant[0],
                },
                quant: comp.quant,
                class: usize::from(index != 0),
            };
            let luma_plane = done_slices.first().map(|slice| StripPlane {
                across: meta[0].across,
                down: meta[0].down,
                width: meta[0].width,
                height: slice.len() / meta[0].width.max(1),
                blocks: slice,
            });
            let sibling_plane = done_slices.get(1).map(|slice| StripPlane {
                across: meta[1].across,
                down: meta[1].down,
                width: meta[1].width,
                height: slice.len() / meta[1].width.max(1),
                blocks: slice,
            });
            plane.run_strip(
                blocks,
                comp,
                height,
                luma_plane.as_ref(),
                sibling_plane.as_ref(),
            )?;
        }
        Some(())
    })
}

pub(super) fn code_frame<K: Coder>(
    tables: &Tables,
    coder: &mut K,
    frame: &mut Frame,
) -> Option<()> {
    SCRATCH_MIXER.with(|cell| {
        let mut slot = cell.borrow_mut();
        let mixer = match slot.as_mut() {
            Some(mixer) => {
                mixer.reset_from(&tables.mixer);
                mixer
            }
            None => slot.insert(tables.mixer.clone()),
        };
        for index in 0..frame.components.len() {
            let (done, rest) = frame.components.split_at_mut(index);
            let component = rest.first_mut()?;
            let luma = done.first().map_or(component.quant, |known| known.quant);
            let sibling = done.get(1).map_or(component.quant, |known| known.quant);
            let quants = [&component.quant, &sibling, &luma];
            let network = if index == 0 {
                &tables.luma
            } else {
                &tables.chroma
            };
            let mut plane = Plane {
                coder: &mut *coder,
                mixer,
                network,
                predictor: tables.weights.scale(index, quants),
                state: network.state(),
                setting: Setting {
                    averages: [0; 64],
                    seen: 0,
                    step: component.quant[0],
                },
                quant: component.quant,
                class: usize::from(index != 0),
            };
            plane.run(component, done)?;
        }
        Some(())
    })
}

impl<K: Coder> Plane<'_, K> {
    fn run_strip(
        &mut self,
        blocks: &mut [Block],
        comp: CompMeta,
        height: usize,
        luma: Option<&StripPlane<'_>>,
        sibling: Option<&StripPlane<'_>>,
    ) -> Option<()> {
        let width = comp.width;
        let mut edges = vec![Edge::default(); width];
        let mut masks = Vec::with_capacity(width * height);
        for y in 0..height {
            let mut left = Edge::default();
            for x in 0..width {
                if K::DECODES && self.coder.exhausted() {
                    return None;
                }
                let across = luma
                    .map(|luma| Across::from_planes(luma, sibling, comp.across, comp.down, x, y));
                let (before, rest) = blocks.split_at_mut(y * width + x);
                let current = rest.first_mut()?;
                let around = look_around((before, &masks), width, (x, y), across);
                self.network.begin(&mut self.state, &around, &self.setting);
                left = self.block(current, &around, [&edges[x], &left])?;
                edges[x] = left;
                self.learn(current);
                masks.push(mask(current));
            }
        }
        Some(())
    }

    fn run(&mut self, component: &mut Component, done: &[Component]) -> Option<()> {
        let width = component.stored.width;
        let mut edges = vec![Edge::default(); width];
        let mut masks = Vec::with_capacity(component.stored.area());
        for y in 0..component.stored.height {
            let mut left = Edge::default();
            for x in 0..width {
                if K::DECODES && self.coder.exhausted() {
                    return None;
                }
                let across = Across::new(done, component, x, y);
                let (before, rest) = component.blocks.split_at_mut(y * width + x);
                let current = rest.first_mut()?;
                let around = look_around((before, &masks), width, (x, y), across);
                self.network.begin(&mut self.state, &around, &self.setting);
                left = self.block(current, &around, [&edges[x], &left])?;
                edges[x] = left;
                self.learn(current);
                masks.push(mask(current));
            }
        }
        Some(())
    }

    fn learn(&mut self, block: &Block) {
        let setting = &mut self.setting;
        setting.seen += 1;
        let rate = (setting.seen + 1).min(SLOWEST);
        for (average, &value) in setting.averages.iter_mut().zip(block) {
            let size = i32::from(value.unsigned_abs().min(255)) << 14;
            *average += (size - *average) / rate;
        }
    }

    #[inline(always)]
    fn block(
        &mut self,
        current: &mut Block,
        around: &Around<'_>,
        edges: [&Edge; 2],
    ) -> Option<Edge> {
        let (spread, mean) = self.predictor.start(around);
        let surprise = edges[0].surprise + edges[1].surprise;
        let surprise = if around.reach.both() {
            surprise
        } else {
            surprise * 2
        };
        let mut work = Work {
            source: *current,
            current,
            spread,
            mean,
            error: 0,
            expected: 0,
            surprise: ((surprise + 1024) >> 7).clamp(0, 15) as usize,
        };
        *work.current = EMPTY;
        self.band(&mut work, 0, 0..INNER)?;
        self.band(&mut work, 1, INNER..COLUMN)?;
        self.band(&mut work, 2, COLUMN..AVERAGE)?;
        let log = |sum: u32| log2((sum >> 6) as i32 + 32);
        let surprise = (log(work.error) - log(work.expected)).clamp(-512, 511);
        self.average(&mut work, around.reach, edges)?;
        let mut edge = Edge {
            surprise,
            ..Edge::default()
        };
        project(work.current, &self.quant, &FAR_EDGE, &mut edge);
        Some(edge)
    }

    #[inline(always)]
    fn band(&mut self, work: &mut Work<'_>, kind: usize, band: Range<usize>) -> Option<()> {
        let count = if K::DECODES {
            0
        } else {
            let places = ORDER[band.clone()].iter();
            places
                .filter(|&&at| work.source[usize::from(at)] != 0)
                .count()
        };
        let (bits, group, nodes) = match kind {
            0 => (6, 2 + self.class, self.class * 32),
            _ => (
                3,
                3 + self.class * 2 + kind,
                56 + self.class * 16 + kind * 8,
            ),
        };
        let tree = TREE_FROM + (self.class * 3 + kind) * TREE_SLOTS;
        let place = Place {
            stages: [tree, STAGE_SLOTS + tree, 2 * STAGE_SLOTS + tree],
            group,
            nodes: TREE_NODES + nodes,
        };
        let logits = &mut self.mixer.logits;
        self.network.count_logits(&self.state, kind, logits);
        let count = self.mixer.tree(self.coder, &place, bits, count);
        self.network.note_count(&mut self.state, kind, count)?;
        let mut remaining = count;
        for position in band.clone() {
            if remaining == 0 {
                break;
            }
            let left = band.end - position;
            let value = self.coefficient(work, position, (remaining, left))?;
            remaining -= usize::from(value != 0);
        }
        (remaining == 0).then_some(())
    }

    #[inline(always)]
    fn coefficient(
        &mut self,
        work: &mut Work<'_>,
        position: usize,
        (remaining, left): (usize, usize),
    ) -> Option<i16> {
        let at = usize::from(ORDER[position]);
        let spread = work.spread[at].max(0) as u32 * 2;
        let mean = work.mean[at].wrapping_mul(2);
        let size = level(spread >> 6, 1).min(19);
        let cue = Cue {
            mean: (mean >> 6).clamp(-32000, 32000),
            spread: (spread >> 6).min(32000) as i32,
            remaining,
            left,
            edges: [0; 4],
        };
        let logits = &mut self.mixer.logits;
        let mixture = self.network.guess(&mut self.state, position, &cue, logits);
        let flip = mean < 0;
        if !flip {
            logits[1] = -logits[1];
        }
        let edge = usize::from(position >= INNER);
        let place = Place {
            stages: self.stages(at, edge * 20 + size, edge * 16 + work.surprise),
            group: 8 + self.class * 60 + size * 3 + (remaining - 1).min(2),
            nodes: self.class * 512 + at * 8,
        };
        let orig = i32::from(work.source[at]);
        let value = self.mixer.value(self.coder, &place, mixture, flip, orig);
        if !K::DECODES && value != orig {
            return None;
        }
        let error = (value << POINT).wrapping_sub(mean).unsigned_abs() >> 4;
        work.error += error.min(MOST_ERROR);
        work.expected += (spread >> 4).min(MOST_ERROR);
        if value.abs() > MAX_COEFFICIENT {
            return None;
        }
        let found = value as i16;
        if found != 0 {
            work.current[at] = found;
            self.network.note_value(&mut self.state, position, found);
            spread_out(&mut work.spread, &self.predictor.spread[at], value.abs());
            spread_out(&mut work.mean, &self.predictor.mean[at], value);
        }
        Some(found)
    }

    #[inline(always)]
    const fn stages(&self, position: usize, size: usize, surprise: usize) -> [usize; 3] {
        [
            (self.class * 64 + position) * NODE_SLOTS,
            STAGE_SLOTS + (self.class * 60 + size) * NODE_SLOTS,
            2 * STAGE_SLOTS + (self.class * 48 + surprise) * NODE_SLOTS,
        ]
    }

    fn average(&mut self, work: &mut Work<'_>, reach: Reach, edges: [&Edge; 2]) -> Option<()> {
        let mean = work.mean[0].wrapping_mul(2);
        let whole = mean.wrapping_add(2048) >> POINT;
        let part = mean.wrapping_sub(whole << POINT);
        let spread = work.spread[0].max(0) as u32 * 2;
        let sides = self.sides(work.current, reach, edges, whole);
        let [above, left] = sides.gaps;
        let flip = if above.abs() > left.abs() {
            above < 0
        } else {
            left < 0
        };
        let cue = Cue {
            mean: i32::from((part >> 6) as i16),
            spread: (spread >> 6).min(32000) as i32,
            remaining: 1,
            left: 2,
            edges: edge_cues(sides.gaps, sides.roughness),
        };
        let logits = &mut self.mixer.logits;
        let mixture = self.network.guess(&mut self.state, AVERAGE, &cue, logits);
        if !flip {
            logits[1] = -logits[1];
        }
        let size = level(spread >> 9, 1).min(15);
        let place = Place {
            stages: self.stages(0, 40 + size, 32 + work.surprise),
            group: self.class,
            nodes: self.class * 512,
        };
        let orig = i32::from(work.source[0]) - whole;
        let coded = self.mixer.value(self.coder, &place, mixture, flip, orig);
        if !K::DECODES && coded != orig {
            return None;
        }
        let value = coded + whole;
        work.current[0] = value as i16;
        (value.abs() <= MAX_COEFFICIENT).then_some(())
    }

    fn sides(&self, block: &Block, reach: Reach, edges: [&Edge; 2], whole: i32) -> Sides {
        let mut near = Edge::default();
        project(block, &self.quant, &NEAR_EDGE, &mut near);
        let unit = i32::from(self.quant[0]) * NEAR_EDGE[0] / 8;
        let compare = |known: bool, other: &[i32; 8], own: &[i32; 8]| {
            if !known {
                return (0, 0);
            }
            let gap = other[0].wrapping_sub(own[0]) / unit - whole * 8;
            let differences = other[1..].iter().zip(&own[1..]);
            let rough: u32 = differences
                .map(|(other, own)| other.wrapping_sub(*own).unsigned_abs() >> 4)
                .sum();
            let rough = (rough / (unit as u32 / 8).max(1)).min(32000);
            (gap.clamp(-32000, 32000), rough as i32)
        };
        let above = compare(reach.above, &edges[0].bottom, &near.bottom);
        let left = compare(reach.left, &edges[1].right, &near.right);
        Sides {
            gaps: [above.0, left.0],
            roughness: [above.1, left.1],
        }
    }
}

fn look_around<'a>(
    (before, masks): (&'a [Block], &[u64]),
    width: usize,
    (x, y): (usize, usize),
    across: Option<Across>,
) -> Around<'a> {
    let reach = Reach {
        left: x > 0,
        above: y > 0,
        right: y > 0 && x + 1 < width,
    };
    let back = |known: bool, distance: usize| {
        let found = before.len().checked_sub(distance).filter(|_| known);
        found.map_or((&EMPTY, 0), |at| (&before[at], masks[at]))
    };
    let known = [
        back(reach.above, width),
        back(reach.left, 1),
        back(reach.both(), width + 1),
        back(reach.right, width - 1),
        back(y > 1, 2 * width),
        back(x > 1, 2),
    ];
    Around {
        blocks: known.map(|(block, _)| block),
        masks: known.map(|(_, mask)| mask),
        reach,
        across,
    }
}

#[inline(always)]
fn project(block: &Block, quant: &[u16; 64], basis: &[i32; 8], edge: &mut Edge) {
    let rows = block
        .as_chunks::<8>()
        .0
        .iter()
        .zip(quant.as_chunks::<8>().0);
    for (row, (values, steps)) in rows.enumerate() {
        for column in 0..8 {
            let value = i32::from(values[column]) * i32::from(steps[column]);
            let bottom = &mut edge.bottom[column];
            *bottom = bottom.wrapping_add(value.wrapping_mul(basis[row]));
            let right = &mut edge.right[row];
            *right = right.wrapping_add(value.wrapping_mul(basis[column]));
        }
    }
}

const fn wave(step: usize) -> i32 {
    let quarter = [8192, 8035, 7568, 6811, 5793, 4551, 3135, 1598, 0];
    match step % 32 {
        step @ 0..=8 => quarter[step],
        step @ 9..=16 => -quarter[16 - step],
        step @ 17..=24 => -quarter[step - 16],
        step => quarter[32 - step],
    }
}

const fn extend_edge(far: usize, near: usize) -> [i32; 8] {
    let mut edge = [(3 * 2896 - 2896) / 2; 8];
    let mut at = 1;
    while at < 8 {
        let outer = wave((2 * far + 1) * at) / 2;
        let inner = wave((2 * near + 1) * at) / 2;
        edge[at] = (3 * outer - inner) / 2;
        at += 1;
    }
    edge
}
