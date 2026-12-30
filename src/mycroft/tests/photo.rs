#![allow(clippy::unwrap_used)]

use std::sync::LazyLock;

use mycroft::{Codec, CodecError, Codecs, PHOTO_1, Photo, Quality};

const MODELLED: [(&[u8], u32); 6] = [
    (include_bytes!("photos/portrait.jpg"), 0x2b61_12a0),
    (include_bytes!("photos/grey.jpg"), 0x4fad_e9fb),
    (include_bytes!("photos/progressive.jpg"), 0xf08d_f6bd),
    (include_bytes!("photos/restarts.jpg"), 0x06b2_cf88),
    (include_bytes!("photos/standard.jpg"), 0x724d_bf31),
    (include_bytes!("photos/wide.jpg"), 0x67fd_b103),
];
const ARITHMETIC: &[u8] = include_bytes!("photos/arithmetic.jpg");
const MAX_JPEG_BYTES: usize = 1 << 26;
const ROUNDS: usize = 450;

static PHOTO: LazyLock<Photo> = LazyLock::new(Photo::default);

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: usize) -> usize {
        usize::try_from(self.next() % limit as u64).unwrap()
    }

    fn byte(&mut self) -> u8 {
        self.next().to_le_bytes()[3]
    }

    fn damage(&mut self, bytes: &[u8], round: usize) -> Vec<u8> {
        let mut damaged = bytes.to_vec();
        let reach = if round.is_multiple_of(2) {
            40
        } else {
            bytes.len()
        };
        let at = self.below(reach.min(bytes.len()));
        match round % 5 {
            0 => damaged.truncate(at),
            1 => damaged[at] ^= 1 << self.below(8),
            2 => damaged[at] = self.byte(),
            3 => damaged.insert(at, self.byte()),
            _ => damaged[at..]
                .iter_mut()
                .for_each(|byte| *byte = self.byte()),
        }
        damaged
    }
}

fn round_trip(bytes: &[u8]) -> Vec<u8> {
    let packed = PHOTO.encode(bytes).unwrap();
    assert_eq!(PHOTO.decode(&packed, bytes.len()).unwrap(), bytes);
    packed
}

#[test]
fn packs_jpegs_smaller_and_restores_them() {
    for (jpeg, _) in MODELLED {
        let packed = round_trip(jpeg);
        assert!(!Photo::is_stored(&packed));
        assert!(packed.len() < jpeg.len());
    }
}

#[test]
fn packed_bytes_never_change() {
    let found = MODELLED.map(|(jpeg, _)| crc32c::crc32c(&PHOTO.encode(jpeg).unwrap()));
    assert_eq!(found, MODELLED.map(|(_, expected)| expected));
}

#[test]
fn stores_what_it_cannot_model() {
    let jpeg = MODELLED[0].0;
    let odd: [&[u8]; 5] = [&[], &[0xff], &[0xff, 0xd8], b"not a jpeg", ARITHMETIC];
    for odd in odd {
        assert!(Photo::is_stored(&round_trip(odd)));
    }
    for length in (0..jpeg.len()).step_by(97) {
        assert!(Photo::is_stored(&round_trip(&jpeg[..length])));
    }
}

#[test]
fn restores_damaged_jpegs_exactly() {
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    for (jpeg, _) in MODELLED {
        for round in 0..100 {
            round_trip(&random.damage(jpeg, round));
        }
    }
}

#[test]
fn never_returns_wrong_bytes_for_damaged_files() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for (jpeg, _) in MODELLED {
        let packed = PHOTO.encode(jpeg).unwrap();
        for round in 0..ROUNDS {
            let damaged = random.damage(&packed, round);
            if let Ok(restored) = PHOTO.decode(&damaged, jpeg.len()) {
                assert_eq!(restored, jpeg);
            }
        }
    }
}

#[test]
fn refuses_wrong_sizes() {
    let (jpeg, _) = MODELLED[0];
    let packed = PHOTO.encode(jpeg).unwrap();
    for size in [0, 1, jpeg.len() - 1, jpeg.len() + 1, MAX_JPEG_BYTES] {
        assert!(matches!(
            PHOTO.decode(&packed, size),
            Err(CodecError::Damaged(_))
        ));
    }
    let too_large = MAX_JPEG_BYTES + 1;
    assert_eq!(
        PHOTO.decode(&packed, too_large),
        Err(CodecError::TooLarge(too_large))
    );
}

#[test]
fn registered_photos_are_read_by_id() {
    let mut codecs = Codecs::default();
    mycroft::register_all(&mut codecs, Quality::new(55).unwrap()).unwrap();
    let jpeg = MODELLED[0].0;
    let packed = codecs.named("photo-1").unwrap().encode(jpeg).unwrap();
    assert_eq!(codecs.decode(PHOTO_1, &packed, jpeg.len()).unwrap(), jpeg);
}
