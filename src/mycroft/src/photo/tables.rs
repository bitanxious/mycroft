use std::io::Read;
use std::sync::{Arc, OnceLock};

use crate::photo::coder::{Coder, Decoder};
use crate::photo::curves::SQUASH;
use crate::photo::mixer::{GROUPS, INPUTS, Mixer, SLOTS, START_WEIGHTS};
use crate::photo::network::Network;
use crate::photo::predictor::{ROWS, Weights};

pub(super) const ZSTD_TABLES_MAGIC: [u8; 8] = *b"ENOPHT\0\x02";
const PRIORS: &[u8] = include_bytes!("../../tables/photo-priors-1.bin");
const NETWORKS: &[u8] = include_bytes!("../../tables/photo-network-1.bin");
const CONFIDENCE: [u32; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 250];
const EVEN: u32 = 1 << 15;
const FASTEST: i32 = 400;
const CELLS: usize = 4096;
const MAX_TABLE_BYTES: usize = 1 << 24;
const INITIAL_DECODE_CAP: usize = 1 << 20;

static BUILTIN_TABLES: OnceLock<Result<Arc<Tables>, TableError>> = OnceLock::new();

/// Errors returned when loading or decoding `photo-1`/`photo-2` model tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TableError {
    #[error("built-in table ends too early")]
    Truncated,
    #[error("built-in table is invalid: {0}")]
    Invalid(&'static str),
}

pub(super) struct Tables {
    pub(super) mixer: Mixer,
    pub(super) weights: Weights,
    pub(super) luma: Network,
    pub(super) chroma: Network,
}

pub(super) struct Cursor<'a> {
    bytes: &'a [u8],
}

struct Unpacker<'a> {
    decoder: Decoder<'a>,
    cells: Vec<(u16, u16)>,
}

impl Tables {
    pub(super) fn builtin() -> Result<Arc<Self>, TableError> {
        let loaded = BUILTIN_TABLES.get_or_init(|| Self::load().map(Arc::new));
        loaded.clone()
    }

    pub(super) fn load() -> Result<Self, TableError> {
        let priors = unpack(PRIORS)?;
        let networks = unpack(NETWORKS)?;
        Self::from_raw_parts(&priors, &networks)
    }

    pub(super) fn pack_zstd_builtin(level: i32) -> Result<Vec<u8>, TableError> {
        let priors = unpack(PRIORS)?;
        let networks = unpack(NETWORKS)?;
        let mut raw = Vec::with_capacity(8 + priors.len() + networks.len());
        raw.extend_from_slice(&(priors.len() as u32).to_le_bytes());
        raw.extend_from_slice(&priors);
        raw.extend_from_slice(&(networks.len() as u32).to_le_bytes());
        raw.extend_from_slice(&networks);
        let compressed =
            zstd::bulk::compress(&raw, level).map_err(|_| TableError::Invalid("zstd compress"))?;
        let mut out = Vec::with_capacity(ZSTD_TABLES_MAGIC.len() + 4 + compressed.len());
        out.extend_from_slice(&ZSTD_TABLES_MAGIC);
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&compressed);
        Ok(out)
    }

    pub(super) fn load_zstd(bytes: &[u8]) -> Result<Self, TableError> {
        let rest = bytes
            .strip_prefix(&ZSTD_TABLES_MAGIC)
            .ok_or(TableError::Invalid("zstd table magic"))?;
        let (len_bytes, body) = rest.split_first_chunk::<4>().ok_or(TableError::Truncated)?;
        let raw_len = u32::from_le_bytes(*len_bytes) as usize;
        if raw_len > MAX_TABLE_BYTES * 2 {
            return Err(TableError::Invalid("zstd table too large"));
        }
        let raw =
            decompress_zstd_bounded(body, raw_len).ok_or(TableError::Invalid("zstd table body"))?;
        if raw.len() != raw_len {
            return Err(TableError::Invalid("zstd table size"));
        }
        let mut cursor = Cursor { bytes: &raw };
        let priors_len = cursor.size()?;
        let priors = cursor.take(priors_len)?;
        let networks_len = cursor.size()?;
        let networks = cursor.take(networks_len)?;
        cursor.end()?;
        Self::from_raw_parts(priors, networks)
    }

    fn from_raw_parts(priors: &[u8], networks: &[u8]) -> Result<Self, TableError> {
        let mut cursor = Cursor { bytes: priors };
        let mixer = read_mixer(&mut cursor)?;
        let weights = Weights::read(&mut cursor)?;
        cursor.end()?;
        let mut cursor = Cursor { bytes: networks };
        let luma = Network::read(&mut cursor, false)?;
        let chroma = Network::read(&mut cursor, true)?;
        cursor.end()?;
        Ok(Self {
            mixer,
            weights,
            luma,
            chroma,
        })
    }
}

impl<'a> Cursor<'a> {
    pub(super) fn take(&mut self, count: usize) -> Result<&'a [u8], TableError> {
        let split = self.bytes.split_at_checked(count);
        let (taken, rest) = split.ok_or(TableError::Truncated)?;
        self.bytes = rest;
        Ok(taken)
    }

    pub(super) fn number(&mut self) -> Result<u32, TableError> {
        let (word, rest) = self
            .bytes
            .split_first_chunk()
            .ok_or(TableError::Truncated)?;
        self.bytes = rest;
        Ok(u32::from_le_bytes(*word))
    }

    pub(super) fn size(&mut self) -> Result<usize, TableError> {
        let size = self.number()? as usize;
        if size > MAX_TABLE_BYTES {
            return Err(TableError::Invalid("size"));
        }
        Ok(size)
    }

    pub(super) fn words(&mut self, count: usize) -> Result<Vec<i16>, TableError> {
        let bytes = self.take(count * 2)?.as_chunks().0;
        Ok(bytes.iter().map(|&word| i16::from_le_bytes(word)).collect())
    }

    fn end(&self) -> Result<(), TableError> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        Err(TableError::Invalid("trailing bytes"))
    }
}

impl Unpacker<'_> {
    fn bit(&mut self, at: usize) -> usize {
        let (chance, seen) = self.cells[at];
        let bit = self.decoder.code(u32::from(chance).clamp(32, 65504), false);
        let target = if bit { 65535 } else { 0 };
        let step = (target - i32::from(chance)) * 2 / (2 * i32::from(seen) + 3);
        self.cells[at] = (
            (i32::from(chance) + step) as u16,
            (seen + 1).min(FASTEST as u16),
        );
        usize::from(bit)
    }

    fn tree(&mut self, base: usize, bits: usize) -> usize {
        let grown = (0..bits).fold(1, |node, _| node << 1 | self.bit(base + node));
        grown - (1 << bits)
    }

    fn plain(&mut self, bits: usize) -> usize {
        (0..bits).fold(0, |value, _| {
            value << 1 | usize::from(self.decoder.code(EVEN, false))
        })
    }

    fn number(&mut self, last: &mut usize) -> i16 {
        let size = self.tree(*last * 32, 5);
        *last = size;
        let mut value = size.min(1);
        if size > 1 {
            let high = (size - 1).min(3);
            let low = size - 1 - high;
            let top = self.tree(1024 + size * 16, high);
            value = (1 << high | top) << low | self.plain(low);
        }
        let negative = size > 0 && self.plain(1) == 1;
        let value = value as i32;
        (if negative { -value } else { value }) as i16
    }

    fn slot(&mut self, last: &mut usize) -> u16 {
        let confidence = self.tree(*last * 16, 4);
        *last = confidence;
        let top = self.tree(256 + confidence / 2 * 128, 7);
        ((top << 5 | self.plain(5)) << 4 | confidence) as u16
    }

    fn segment(&mut self, kind: u8, size: usize, out: &mut Vec<u8>) {
        self.cells.fill((32768, 0));
        let mut last = 0;
        match kind {
            1 => out.extend((0..size).map(|_| self.tree(0, 8) as u8)),
            2 => out.extend((0..size / 2).flat_map(|_| self.number(&mut last).to_le_bytes())),
            3 => out.extend((0..size / 2).flat_map(|_| self.slot(&mut last).to_le_bytes())),
            _ => out.extend((0..size).map(|_| self.plain(8) as u8)),
        }
    }
}

fn unpack(packed: &[u8]) -> Result<Vec<u8>, TableError> {
    let mut cursor = Cursor { bytes: packed };
    let mut segments = Vec::new();
    for _ in 0..cursor.size()? {
        let kind = cursor.take(1)?[0];
        segments.push((kind, cursor.size()?));
    }
    let total: usize = segments.iter().map(|&(_, size)| size).sum();
    if total > MAX_TABLE_BYTES {
        return Err(TableError::Invalid("total size"));
    }
    let mut unpacker = Unpacker {
        decoder: Decoder::new(cursor.bytes),
        cells: vec![(0, 0); CELLS],
    };
    let mut out = Vec::with_capacity(total);
    for (kind, size) in segments {
        unpacker.segment(kind, size, &mut out);
    }
    Ok(out)
}

fn read_mixer(cursor: &mut Cursor<'_>) -> Result<Mixer, TableError> {
    let known = cursor.take(SLOTS / 8)?;
    let trained = cursor.take(GROUPS)?;
    let mut slots = Vec::with_capacity(SLOTS);
    for at in 0..SLOTS {
        slots.push(if known[at / 8] >> (at % 8) & 1 == 1 {
            let packed = cursor.words(1)?[0] as u16;
            let chance = u32::from(SQUASH[usize::from(packed >> 4)]);
            chance << 16 | CONFIDENCE[usize::from(packed & 15)]
        } else {
            1 << 31
        });
    }
    let mut weights = Vec::with_capacity(GROUPS);
    for &flag in trained {
        weights.push(if flag == 0 {
            START_WEIGHTS
        } else {
            let mut set = [0; INPUTS];
            for (to, from) in set.iter_mut().zip(cursor.words(INPUTS)?) {
                *to = i32::from(from) << 3;
            }
            set
        });
    }
    Ok(Mixer::new(slots, weights))
}

impl Weights {
    fn read(cursor: &mut Cursor<'_>) -> Result<Self, TableError> {
        let mut plane = || -> Result<Vec<[i16; 64]>, TableError> {
            Ok(cursor.words(ROWS * 64)?.as_chunks().0.to_vec())
        };
        Ok(Self {
            spread: [plane()?, plane()?, plane()?],
            mean: [plane()?, plane()?, plane()?],
        })
    }
}

fn decompress_zstd_bounded(body: &[u8], max_bytes: usize) -> Option<Vec<u8>> {
    let decoder = zstd::stream::read::Decoder::new(body).ok()?;
    let limit = u64::try_from(max_bytes).ok()?.checked_add(1)?;
    let mut limited = decoder.take(limit);
    let mut out = Vec::with_capacity(max_bytes.min(INITIAL_DECODE_CAP));
    limited.read_to_end(&mut out).ok()?;
    (out.len() <= max_bytes).then_some(out)
}
