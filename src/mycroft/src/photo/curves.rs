const CURVES: &[u8; CURVE_BYTES] = include_bytes!("../../tables/photo-curves.bin");
const CURVE_BYTES: usize = 4 * (SIGMOID_FROM + SIGMOID_STEPS + 256);
const SQUASH_FROM: usize = 4096;
const SIGMOID_FROM: usize = 8192;
const SIGMOID_STEPS: usize = 2561;
const POWER_FROM: usize = SIGMOID_FROM + SIGMOID_STEPS;

pub(super) static STRETCH: [i16; 4096] = {
    let mut table = [0; 4096];
    let mut at = 0;
    while at < 4096 {
        table[at] = entry(at) as i16;
        at += 1;
    }
    table
};

pub(super) static SQUASH: [u16; 4096] = {
    let mut table = [0; 4096];
    let mut at = 0;
    while at < 4096 {
        table[at] = entry(SQUASH_FROM + at) as u16;
        at += 1;
    }
    table
};

pub(super) static SIGMOID: [i64; SIGMOID_STEPS] = {
    let mut table = [0; SIGMOID_STEPS];
    let mut at = 0;
    while at < SIGMOID_STEPS {
        table[at] = entry(SIGMOID_FROM + at) as i64;
        at += 1;
    }
    table
};

static POWER: [i64; 256] = {
    let mut table = [0; 256];
    let mut at = 0;
    while at < 256 {
        table[at] = entry(POWER_FROM + at) as i64;
        at += 1;
    }
    table
};

static FRACTION: [u8; 256] = {
    let mut table = [0; 256];
    let mut at = 0;
    while at < 256 {
        table[at] = fraction(at as u64);
        at += 1;
    }
    table
};

const fn entry(at: usize) -> u32 {
    let from = at * 4;
    u32::from_le_bytes([
        CURVES[from],
        CURVES[from + 1],
        CURVES[from + 2],
        CURVES[from + 3],
    ])
}

const fn fraction(step: u64) -> u8 {
    let mut square = (256 + step) << 23;
    let mut bits = 0u16;
    let mut round = 0;
    while round < 9 {
        square = (square * square) >> 31;
        bits <<= 1;
        if square >> 32 != 0 {
            square >>= 1;
            bits |= 1;
        }
        round += 1;
    }
    ((bits + 1) >> 1) as u8
}

#[inline(always)]
pub(super) fn log2(value: i32) -> i32 {
    let value = value.max(1) as u32;
    let whole = value.ilog2();
    let part = (u64::from(value) << 8 >> whole) as usize & 255;
    (whole as i32) * 256 + i32::from(FRACTION[part])
}

#[inline(always)]
pub(super) fn power2(value: i32, bits: i32) -> i64 {
    let whole = (value >> 8) + bits;
    let part = POWER[(value & 255) as usize];
    match whole {
        16.. => part << (whole - 16),
        -15..=15 => part >> (16 - whole),
        _ => 0,
    }
}

#[inline(always)]
pub(super) fn signed_log(value: i32) -> i32 {
    let size = (log2(value.unsigned_abs().min(1 << 24) as i32 + 8) - 768) / 2;
    if value < 0 { -size } else { size }
}

#[inline(always)]
pub(super) fn level(value: u32, bits: u32) -> usize {
    let value = value | 1 << bits;
    let whole = value.ilog2() - bits;
    ((whole << bits) + (value >> whole & ((1 << bits) - 1))) as usize
}
