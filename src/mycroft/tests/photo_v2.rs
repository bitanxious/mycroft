#![allow(clippy::unwrap_used)]

use mycroft::{Codec, Codecs, PHOTO_1, PHOTO_2, Photo, Photo2, Quality, STILL_1};

const SAMPLES: [&[u8]; 6] = [
    include_bytes!("photos/portrait.jpg"),
    include_bytes!("photos/grey.jpg"),
    include_bytes!("photos/progressive.jpg"),
    include_bytes!("photos/restarts.jpg"),
    include_bytes!("photos/standard.jpg"),
    include_bytes!("photos/wide.jpg"),
];
const ARITHMETIC: &[u8] = include_bytes!("photos/arithmetic.jpg");

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: usize) -> usize {
        usize::try_from(self.next() % limit as u64).unwrap()
    }
}

#[test]
fn photo2_parallel_strips_and_zstd_tables_round_trip_bit_exact() {
    let zstd_tables = Photo2::export_zstd_tables(3).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let cache_path = dir.path().join("photo-2.zst");
    let photo_default = Photo2::new();
    let photo_zstd = Photo2::from_zstd_tables(&zstd_tables).unwrap();
    let photo_cached = Photo2::open_or_cache_zstd(&cache_path).unwrap();
    assert!(cache_path.exists());
    let photo_reloaded = Photo2::open_or_cache_zstd(&cache_path).unwrap();
    let photo_fine = Photo2::new().with_strip_mcu_rows(4);

    for jpeg in SAMPLES {
        let p1 = photo_default.encode(jpeg).unwrap();
        let p2 = photo_zstd.encode(jpeg).unwrap();
        let p3 = photo_cached.encode(jpeg).unwrap();
        let p4 = photo_reloaded.encode(jpeg).unwrap();
        assert!(!Photo2::is_stored(&p1));
        assert!(p1.len() < jpeg.len());
        assert_eq!(p1, p2);
        assert_eq!(p1, p3);
        assert_eq!(p1, p4);
        assert_eq!(photo_default.decode(&p1, jpeg.len()).unwrap(), jpeg);
        assert_eq!(photo_zstd.decode(&p2, jpeg.len()).unwrap(), jpeg);

        let fine = photo_fine.encode(jpeg).unwrap();
        assert!(!Photo2::is_stored(&fine));
        assert_eq!(photo_default.decode(&fine, jpeg.len()).unwrap(), jpeg);
    }

    for odd in [&[][..], &[0xff, 0xd8], b"not a jpeg", ARITHMETIC] {
        let packed = photo_default.encode(odd).unwrap();
        assert!(Photo2::is_stored(&packed));
        assert_eq!(photo_default.decode(&packed, odd.len()).unwrap(), odd);
    }

    let mut rng = Rng(0x7777);
    let sample = SAMPLES[0];
    let packed = photo_default.encode(sample).unwrap();
    for _ in 0..200 {
        let mut damaged = packed.clone();
        let at = rng.below(damaged.len());
        damaged[at] ^= 1 << rng.below(8);
        if rng.below(4) == 0 {
            damaged.truncate(at);
        }
        if let Ok(restored) = photo_default.decode(&damaged, sample.len()) {
            assert_eq!(restored, sample);
        }
    }
}

#[test]
fn registered_media_codecs_decode_by_id() {
    let mut codecs = Codecs::default();
    mycroft::register_all(&mut codecs, Quality::new(55).unwrap()).unwrap();
    let photo1 = codecs.named("photo-1").unwrap();
    assert_eq!(photo1.id(), PHOTO_1);
    let photo2 = codecs.named("photo-2").unwrap();
    assert_eq!(photo2.id(), PHOTO_2);
    let still1 = codecs.close_named("still-1").unwrap();
    assert_eq!(still1.id(), STILL_1);

    let jpeg = SAMPLES[0];
    let packed_photo = photo2.encode(jpeg).unwrap();
    assert_eq!(
        codecs.decode(PHOTO_2, &packed_photo, jpeg.len()).unwrap(),
        jpeg
    );
}

#[test]
fn rejects_empty_photo_and_strip_bombs() {
    let mut codecs = Codecs::default();
    mycroft::register_all(&mut codecs, Quality::new(55).unwrap()).unwrap();
    let photo1 = codecs.named("photo-1").unwrap();
    let photo2 = codecs.named("photo-2").unwrap();

    let empty_photo_bomb = [0, 0, 0, 0, 0, 100, 100];
    assert!(photo1.decode(&empty_photo_bomb, 65_536).is_err());
    let empty_strip_bomb = [0, 0, 0, 0, 2, 255, 0, 100, 100, 1, 0];
    assert!(photo2.decode(&empty_strip_bomb, 65_536).is_err());
}

fn build_baseline_grey_jpeg(width: u16, height: u16, quant: u8, dc_values: &[i16]) -> Vec<u8> {
    const DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const DC_CODES: [(u16, u8); 12] = [
        (0b00, 2),
        (0b010, 3),
        (0b011, 3),
        (0b100, 3),
        (0b101, 3),
        (0b110, 3),
        (0b1110, 4),
        (0b11110, 5),
        (0b11_1110, 6),
        (0b111_1110, 7),
        (0b1111_1110, 8),
        (0b1_1111_1110, 9),
    ];

    let mut out = vec![0xff, 0xd8];
    out.extend_from_slice(&[0xff, 0xdb, 0x00, 0x43, 0x00]);
    out.extend(std::iter::repeat_n(quant.max(1), 64));

    out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x0b, 0x08]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);

    let dc_len = u16::try_from(2 + 1 + 16 + DC_VALS.len()).unwrap();
    out.extend_from_slice(&[0xff, 0xc4]);
    out.extend_from_slice(&dc_len.to_be_bytes());
    out.push(0x00);
    out.extend_from_slice(&DC_BITS);
    out.extend_from_slice(&DC_VALS);

    out.extend_from_slice(&[0xff, 0xc4, 0x00, 0x14, 0x10]);
    out.push(1);
    out.extend(std::iter::repeat_n(0u8, 15));
    out.push(0x00);

    out.extend_from_slice(&[0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00]);

    let blocks_x = usize::from(width).div_ceil(8);
    let blocks_y = usize::from(height).div_ceil(8);
    let total_blocks = blocks_x * blocks_y;
    let mut bit_buf = 0u64;
    let mut bit_count = 0u8;
    let mut emit_bits = |code: u32, len: u8, dst: &mut Vec<u8>| {
        bit_buf = (bit_buf << len) | u64::from(code);
        bit_count += len;
        while bit_count >= 8 {
            bit_count -= 8;
            let byte = ((bit_buf >> bit_count) & 0xff) as u8;
            dst.push(byte);
            if byte == 0xff {
                dst.push(0x00);
            }
        }
    };

    let mut prev_dc = 0i32;
    for idx in 0..total_blocks {
        let dc = i32::from(dc_values[idx % dc_values.len()]);
        let diff = dc - prev_dc;
        prev_dc = dc;
        let abs = diff.unsigned_abs();
        let cat = if abs == 0 {
            0usize
        } else {
            (32 - abs.leading_zeros()) as usize
        };
        let (code, code_len) = DC_CODES[cat];
        emit_bits(u32::from(code), code_len, &mut out);
        if cat > 0 {
            let val = if diff >= 0 {
                diff.cast_unsigned()
            } else {
                ((1i32 << cat) - 1 + diff).cast_unsigned()
            };
            emit_bits(val, u8::try_from(cat).unwrap(), &mut out);
        }
        emit_bits(0, 1, &mut out);
    }
    if bit_count > 0 {
        let pad = 8 - bit_count;
        let byte = (((bit_buf << pad) | ((1u64 << pad) - 1)) & 0xff) as u8;
        out.push(byte);
        if byte == 0xff {
            out.push(0x00);
        }
    }
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

#[test]
fn photo_non_multiple_dimensions_boundary_pixels_and_strip_heights() {
    let photo1 = Photo::default();
    let photo2 = Photo2::new();

    for rows in [1u8, 2, 3, 4, 7, 16] {
        let p2 = Photo2::new().with_strip_mcu_rows(rows);
        for jpeg in SAMPLES {
            let packed = p2.encode(jpeg).unwrap();
            assert!(!Photo2::is_stored(&packed));
            assert_eq!(photo2.decode(&packed, jpeg.len()).unwrap(), jpeg);
        }
    }

    let boundary_dcs: [&[i16]; 5] = [
        &[-1024],
        &[-8],
        &[0],
        &[1016],
        &[-1024, 1016, -8, 0, 1016, -1024],
    ];
    for (w, h) in [(1u16, 1u16), (7, 9), (17, 19), (33, 13), (65, 51)] {
        for dcs in boundary_dcs {
            let jpeg = build_baseline_grey_jpeg(w, h, 1, dcs);
            let p1 = photo1.encode(&jpeg).unwrap();
            assert_eq!(photo1.decode(&p1, jpeg.len()).unwrap(), jpeg);
            for strip_rows in [1u8, 3, 16] {
                let p2 = Photo2::new().with_strip_mcu_rows(strip_rows);
                let packed = p2.encode(&jpeg).unwrap();
                assert_eq!(p2.decode(&packed, jpeg.len()).unwrap(), jpeg);
            }
        }
    }
}
