use crate::{Colour, MediaError};

const VERSION: u8 = 1;
const CHECKSUM_BYTES: usize = 2;

pub(crate) fn seal(colour: Colour, payload: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(payload.len() + 1 + CHECKSUM_BYTES);
    bytes.push(VERSION << 5 | (colour as u8) << 3);
    bytes.extend_from_slice(payload);
    let checksum = checksum(&bytes);
    bytes.extend(checksum);
    bytes
}

pub(crate) fn open(bytes: &[u8]) -> Result<(Colour, &[u8]), MediaError> {
    let (body, expected) = bytes
        .split_last_chunk::<CHECKSUM_BYTES>()
        .ok_or(MediaError::Damaged("too short"))?;
    if checksum(body) != *expected {
        return Err(MediaError::Damaged("checksum"));
    }
    let (&first, payload) = body.split_first().ok_or(MediaError::Damaged("too short"))?;
    if first >> 5 != VERSION {
        return Err(MediaError::UnknownVersion(first >> 5));
    }
    if first & 7 != 0 {
        return Err(MediaError::Damaged("reserved bits"));
    }
    match first >> 3 & 3 {
        0 => Ok((Colour::Opponent, payload)),
        1 => Ok((Colour::Video, payload)),
        _ => Err(MediaError::Damaged("colour format")),
    }
}

fn checksum(bytes: &[u8]) -> [u8; CHECKSUM_BYTES] {
    let mut sum = 0xffff_u16;
    for &byte in bytes {
        sum ^= u16::from(byte) << 8;
        for _ in 0..8 {
            sum = sum << 1 ^ if sum & 0x8000 == 0 { 0 } else { 0x1021 };
        }
    }
    sum.to_be_bytes()
}
