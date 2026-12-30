use crate::network::Network;

pub(crate) const CDF_SLOTS: usize = 16_384;
pub(crate) const TOKEN_SETS: usize = 13;
pub(crate) const TOKEN_SET_SLOTS: usize = 16_384;
pub(crate) const RECENT_SLOTS: usize = CDF_SLOTS * 5;
pub(crate) const TOKEN_SLOTS: usize = CDF_SLOTS * 6;
pub(crate) const HEADER_SLOTS: usize = TOKEN_SLOTS + TOKEN_SETS * TOKEN_SET_SLOTS;
pub(crate) const SIGN_SLOTS: usize = HEADER_SLOTS + 16_384;
const SLOTS: usize = SIGN_SLOTS + 8_192;

pub(crate) const INPUTS: usize = TOKEN_SETS + 3;
pub(crate) const SELECTORS: usize = 1_024;
const WEIGHTS: usize = 2 * SELECTORS * INPUTS;

const BASIS_VALUES: usize = 4 * 5 * 32 * 64;
const CURVE_VALUES: usize = 4_096;
const MOST_SIGHTINGS: u32 = 250;

static MIXER: &[u8] = include_bytes!("../tables/mixer.bin");
static NETWORK: &[u8] = include_bytes!("../tables/network.bin");
static FIXED: &[u8] = include_bytes!("../tables/fixed.bin");

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TableError {
    #[error("built-in {0} table has the wrong size")]
    Size(&'static str),
}

#[derive(Debug)]
pub struct Knowledge {
    pub(crate) slots: Vec<u32>,
    pub(crate) weights: Vec<i32>,
    pub(crate) network: Network,
    pub(crate) rates: [u32; 256],
    basis: Vec<i32>,
    stretch: Vec<i16>,
    squash: Vec<u16>,
}

impl Knowledge {
    pub fn load() -> Result<Self, TableError> {
        let mut mixer = words(MIXER);
        let slots: Vec<u32> = mixer.by_ref().take(SLOTS).map(u32::from_le_bytes).collect();
        let weights: Vec<i32> = mixer.map(i32::from_le_bytes).collect();
        if slots.len() != SLOTS || weights.len() != WEIGHTS {
            return Err(TableError::Size("mixer"));
        }
        let network = Network::parse(words(NETWORK).map(i32::from_le_bytes))
            .ok_or(TableError::Size("network"))?;
        if FIXED.len() != 2 * (BASIS_VALUES + 2 * CURVE_VALUES) {
            return Err(TableError::Size("fixed"));
        }
        let (basis, curves) = FIXED.split_at(2 * BASIS_VALUES);
        let (stretch, squash) = curves.split_at(2 * CURVE_VALUES);
        let rates =
            std::array::from_fn(|seen| 655_360 / (10 * MOST_SIGHTINGS.min(seen as u32) + 16));
        Ok(Self {
            slots,
            weights,
            network,
            rates,
            basis: pairs(basis)
                .map(|pair| i16::from_le_bytes(pair).into())
                .collect(),
            stretch: pairs(stretch).map(i16::from_le_bytes).collect(),
            squash: pairs(squash).map(u16::from_le_bytes).collect(),
        })
    }

    #[inline]
    pub(crate) fn stretch(&self, probability: u32) -> i32 {
        i32::from(self.stretch[(probability >> 4) as usize & (CURVE_VALUES - 1)])
    }

    #[inline]
    pub(crate) fn squash(&self, value: i32) -> u32 {
        let at = (value * 4 / 5 + 2_048).clamp(0, 4_094);
        u32::from(self.squash[at as usize])
    }

    #[inline]
    pub(crate) fn basis(&self, kind: u8, log_size: usize, frequency: usize) -> &[i32] {
        let row = (usize::from(kind) * 5 + log_size) * 32 + frequency;
        &self.basis[row * 64..][..4 << log_size]
    }
}

fn words(bytes: &'static [u8]) -> impl Iterator<Item = [u8; 4]> {
    bytes.as_chunks::<4>().0.iter().copied()
}

fn pairs(bytes: &'static [u8]) -> impl Iterator<Item = [u8; 2]> {
    bytes.as_chunks::<2>().0.iter().copied()
}
