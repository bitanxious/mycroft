#![allow(clippy::unwrap_used)]

use mycroft::{Codecs, Image, MediaError, Quality, STILL_1, Still};

const OPPONENT: &[u8] = include_bytes!("samples/opponent.compact");
const VIDEO: &[u8] = include_bytes!("samples/video.compact");
const VIDEO_FULL: &[u8] = include_bytes!("samples/video-full.compact");
const KEPT: [(&[u8], u64); 3] = [
    (OPPONENT, 0x97ae_3d62_4bcf_a66a),
    (VIDEO, 0x3353_7363_0f8b_32b9),
    (VIDEO_FULL, 0x6be8_f94f_2765_d554),
];

fn still() -> Still {
    Still::load().unwrap()
}

fn fingerprint(image: &Image) -> u64 {
    let sizes = [image.width, image.height].map(|size| u8::try_from(size % 251).unwrap());
    let bytes = sizes.iter().chain(&image.rgb);
    bytes.fold(0xcbf2_9ce4_8422_2325, |sum, &byte| {
        (sum ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn sealed(mut body: Vec<u8>) -> Vec<u8> {
    let mut sum = 0xffff_u16;
    for &byte in &body {
        sum ^= u16::from(byte) << 8;
        for _ in 0..8 {
            sum = (sum << 1) ^ if sum & 0x8000 == 0 { 0 } else { 0x1021 };
        }
    }
    body.extend(sum.to_be_bytes());
    body
}

#[test]
fn kept_files_open_to_the_same_pixels() {
    let still = still();
    let found = KEPT.map(|(file, _)| fingerprint(&still.decode(file).unwrap()));
    assert_eq!(found, KEPT.map(|(_, pixels)| pixels));
}

#[test]
fn every_cut_is_refused() {
    let still = still();
    for length in 0..VIDEO.len() {
        assert!(still.decode(&VIDEO[..length]).is_err());
    }
}

#[test]
fn every_flipped_bit_is_refused() {
    let still = still();
    for at in 0..VIDEO.len() * 8 {
        let mut file = VIDEO.to_vec();
        file[at / 8] ^= 1 << (at % 8);
        assert!(still.decode(&file).is_err());
    }
}

#[test]
fn only_known_first_bytes_open() {
    let still = still();
    let body = &VIDEO[..VIDEO.len() - 2];
    for first in 0..=255 {
        let mut body = body.to_vec();
        body[0] = first;
        let result = still.decode(&sealed(body));
        match first {
            0x20 | 0x28 => assert!(result.is_ok()),
            0x21..=0x3f => assert!(matches!(result, Err(MediaError::Damaged(_)))),
            _ => assert_eq!(result, Err(MediaError::UnknownVersion(first >> 5))),
        }
    }
}

#[test]
fn damage_behind_a_valid_checksum_never_escapes() {
    let still = still();
    let mut noise = 88_172_645_463_325_252_u64;
    for (file, _) in KEPT {
        for _ in 0..100 {
            noise ^= noise << 13;
            noise ^= noise >> 7;
            noise ^= noise << 17;
            let mut body = file[..file.len() - 2].to_vec();
            let at = 1 + usize::try_from(noise % (body.len() as u64 - 1)).unwrap();
            body[at] ^= u8::try_from(1 + (noise >> 32) % 255).unwrap();
            let _ = still.decode(&sealed(body));
        }
    }
}

#[test]
fn still_codec_registers_under_stable_id_and_name() {
    let mut codecs = Codecs::default();
    mycroft::register(&mut codecs, Quality::new(55).unwrap()).unwrap();
    let codec = codecs.close_named("still-1").unwrap();
    assert_eq!(codec.id(), STILL_1);
    assert_eq!(codec.name(), "still-1");
    assert!(codecs.close_by_id(STILL_1).is_some());
}

mod writing {
    use mycroft::{Effort, Format, Image, Judge, MediaError, Quality, Settings, Still};

    use super::{KEPT, still};

    const FIRST: &[u8] = include_bytes!("samples/first.jpg");
    const SECOND: &[u8] = include_bytes!("samples/second.jpg");

    struct Difference;

    impl Judge for Difference {
        fn distances(&self, original: &Image, decoded: &Image) -> Vec<f64> {
            vec![difference(original, decoded)]
        }
    }

    fn difference(one: &Image, other: &Image) -> f64 {
        let pairs = one.rgb.iter().zip(&other.rgb);
        let sum: u32 = pairs.map(|(&a, &b)| u32::from(a.abs_diff(b))).sum();
        f64::from(sum) / f64::from(u32::try_from(one.rgb.len()).unwrap())
    }

    fn encoded(still: &Still, jpeg: &[u8], quality: u8, format: Format) -> Vec<u8> {
        let settings = Settings {
            format: Some(format),
            ..Quality::new(quality).unwrap().into()
        };
        still.encode(jpeg, settings).unwrap()
    }

    #[test]
    fn encoding_matches_the_kept_files() {
        let still = still();
        for (format, (file, _)) in Format::ALL.into_iter().zip(KEPT) {
            assert_eq!(encoded(&still, FIRST, 40, format), file);
        }
    }

    #[test]
    fn higher_quality_is_closer_and_larger() {
        let still = still();
        let reference = still
            .decode(&encoded(&still, SECOND, 99, Format::VideoFull))
            .unwrap();
        for format in Format::ALL {
            let [low, high] = [20, 80].map(|quality| encoded(&still, SECOND, quality, format));
            assert!(low.len() < high.len());
            let [low, high] = [low, high].map(|file| still.decode(&file).unwrap());
            assert!(difference(&reference, &high) < difference(&reference, &low));
        }
    }

    fn with_segment(jpeg: &[u8], marker: u8, content: &[u8]) -> Vec<u8> {
        let size = u16::try_from(content.len() + 2).unwrap();
        let mut file = vec![0xff, 0xd8, 0xff, marker];
        file.extend(size.to_be_bytes());
        file.extend(content);
        file.extend(&jpeg[2..]);
        file
    }

    #[test]
    fn flat_logos_default_to_full_video() {
        let still = still();
        let quality = Quality::new(40).unwrap();
        assert_eq!(still.encode(FIRST, quality).unwrap(), KEPT[2].0);
    }

    #[test]
    fn slow_effort_writes_another_file() {
        let still = still();
        let mut settings = Settings::from(Quality::new(40).unwrap());
        let standard = still.encode(FIRST, settings).unwrap();
        settings.effort = Effort::Slow;
        let slow = still.encode(FIRST, settings).unwrap();
        assert_ne!(standard, slow);
        assert!(still.decode(&slow).is_ok());
    }

    #[test]
    fn turned_pictures_are_stored_upright() {
        let still = still();
        let quality = Quality::new(90).unwrap();
        let exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x03\0\0\0";
        let turned = with_segment(FIRST, 0xe1, exif);
        let [plain, turned] = [FIRST, &turned]
            .map(|jpeg| still.decode(&still.encode(jpeg, quality).unwrap()).unwrap());
        let mut back = turned.clone();
        back.rgb.as_chunks_mut::<3>().0.reverse();
        assert!(difference(&plain, &back) < 3.0);
        assert!(difference(&plain, &turned) > 10.0);
    }

    #[test]
    fn unreadable_colour_profiles_are_refused() {
        let still = still();
        let quality = Quality::new(40).unwrap();
        for content in [
            &b"ICC_PROFILE\0\x01\x01not a profile"[..],
            b"ICC_PROFILE\0\x02\x01",
        ] {
            let jpeg = with_segment(FIRST, 0xe2, content);
            assert_eq!(still.encode(&jpeg, quality), Err(MediaError::Colours));
        }
    }

    #[test]
    fn a_judge_can_choose_the_format() {
        let still = still();
        assert!(still.choose_format(FIRST, &Difference).is_ok());
    }

    #[test]
    fn broken_jpegs_are_refused() {
        let still = still();
        let quality = Quality::new(40).unwrap();
        for jpeg in [&b""[..], b"not a picture", &FIRST[..FIRST.len() / 2]] {
            assert_eq!(still.encode(jpeg, quality), Err(MediaError::Source));
        }
    }
}
