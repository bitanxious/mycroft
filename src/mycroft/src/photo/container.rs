use crate::photo::jpeg::{CodeTables, Frame, Headers, TABLES_MARKER, ZIGZAG, split_segment};
use crate::photo::scan::{best_codes, read_scan, scan_length, write_scan};

const START: [u8; 2] = [0xff, 0xd8];
const END: [u8; 2] = [0xff, 0xd9];
const APPLICATION: [u8; 18] = [
    0xff, 0xe0, 0, 16, b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
];
const PROFILES: [&[u8]; 2] = [
    include_bytes!("../../tables/photo-profile-0.bin"),
    include_bytes!("../../tables/photo-profile-1.bin"),
];
const COLOUR_SCAN: &[u8] = &[0xff, 0xda, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0];
const GREY_SCAN: &[u8] = &[0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0];
const COLOUR_COMPONENTS: &[u8] = &[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1];
const GREY_COMPONENTS: &[u8] = &[1, 1, 0x11, 0];
const COLOUR_TABLES: &[u8] = &[0, 0x10, 1, 0x11];
const LUMA: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const CHROMA: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];
const LAYOUTS: u8 = 6;
const LAYOUT_BITS: u8 = 7;
const QUALITY_SHIFT: u8 = 3;
const GREY_BIT: u8 = 1 << 5;
const AVATAR_BIT: u8 = 1 << 6;
const AVATAR_SIDE: u16 = 160;
const USUAL_QUALITIES: [u8; 2] = [87, 93];
const LONGEST_NUMBER: usize = 5;
const MAX_SKELETON_PARTS: usize = 4_096;

pub(super) const STORED: u8 = 6;
const LISTED: u8 = 7;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Part {
    Bytes(Vec<u8>),
    Tables(Vec<u8>),
    Scan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Template {
    layout: u8,
    quality: u8,
    grey: bool,
    width: u16,
    height: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Skeleton {
    parts: Vec<Part>,
}

struct Shapes {
    codes: CodeTables,
    scan: Option<usize>,
}

impl Template {
    fn parts(self) -> Vec<Part> {
        let mut head = START.to_vec();
        let mut application = APPLICATION;
        if self.layout >= 3 {
            (application[11], application[13], application[15]) = (1, 72, 72);
        }
        head.extend(application);
        if let Some(profile) = self.profile() {
            head.extend_from_slice(profile);
        }
        head.extend(quantizer(self.quality, 0));
        if !self.grey {
            head.extend(quantizer(self.quality, 1));
        }
        let (components, scan, tables) = if self.grey {
            (GREY_COMPONENTS, GREY_SCAN, &COLOUR_TABLES[..2])
        } else {
            (COLOUR_COMPONENTS, COLOUR_SCAN, COLOUR_TABLES)
        };
        head.extend([0xff, 0xc0, 0, components.len() as u8 + 7, 8]);
        head.extend(self.height.to_be_bytes());
        head.extend(self.width.to_be_bytes());
        head.extend_from_slice(components);
        let mut parts = vec![Part::Bytes(head)];
        parts.extend(tables.iter().map(|&id| Part::Tables(vec![id])));
        parts.push(Part::Bytes(scan.to_vec()));
        parts.push(Part::Scan);
        parts.push(Part::Bytes(END.to_vec()));
        parts
    }

    fn profile(self) -> Option<&'static [u8]> {
        let index = usize::from(self.layout % 3).checked_sub(1)?;
        PROFILES.get(index).copied()
    }

    fn write(self) -> Vec<u8> {
        let usual = USUAL_QUALITIES
            .iter()
            .position(|&known| known == self.quality);
        let quality = usual.unwrap_or(USUAL_QUALITIES.len()) as u8;
        let avatar = self.width == AVATAR_SIDE && self.height == AVATAR_SIDE;
        let mut tag = self.layout | quality << QUALITY_SHIFT;
        tag |= if self.grey { GREY_BIT } else { 0 };
        tag |= if avatar { AVATAR_BIT } else { 0 };
        let mut out = vec![tag];
        if usual.is_none() {
            out.push(self.quality);
        }
        if !avatar {
            write_number(&mut out, usize::from(self.width));
            write_number(&mut out, usize::from(self.height));
        }
        out
    }

    fn read(tag: u8, bytes: &mut &[u8]) -> Option<Self> {
        let kind = usize::from(tag >> QUALITY_SHIFT & 3);
        let quality = match USUAL_QUALITIES.get(kind) {
            Some(&quality) => quality,
            None if kind == USUAL_QUALITIES.len() => take(bytes, 1)?[0],
            None => return None,
        };
        let mut side = || {
            if tag & AVATAR_BIT != 0 {
                return Some(AVATAR_SIDE);
            }
            u16::try_from(read_number(bytes)?).ok()
        };
        Some(Self {
            layout: tag & LAYOUT_BITS,
            quality,
            width: side()?,
            height: side()?,
            grey: tag & GREY_BIT != 0,
        })
    }
}

impl Skeleton {
    pub(super) fn split(jpeg: &[u8]) -> Option<(Self, Headers)> {
        let mut rest = jpeg.strip_prefix(&START)?;
        let mut headers = Headers::default();
        let mut pieces = vec![(&jpeg[..2], false)];
        while !rest.starts_with(&END) {
            let (segment, after) = split_segment(rest)?;
            pieces.push((segment, false));
            rest = after;
            if headers.read(segment)? {
                if headers.scans.len() == 1 {
                    headers.frame.allocate();
                }
                let (scan, after) = rest.split_at(scan_length(rest));
                let latest = headers.scans.last()?;
                read_scan(&mut headers.frame, latest, &headers.codes, scan)?;
                pieces.push((scan, true));
                rest = after;
            }
        }
        pieces.push((rest, false));
        let skeleton = Self::describe(&pieces, &headers)?;
        (skeleton.render(&headers, jpeg.len())? == jpeg).then_some((skeleton, headers))
    }

    fn describe(pieces: &[(&[u8], bool)], headers: &Headers) -> Option<Self> {
        let mut parts = Vec::with_capacity(pieces.len());
        let mut shapes = Shapes::new();
        let mut scans = 0;
        for &(piece, is_scan) in pieces {
            if is_scan {
                parts.push(Part::Scan);
                scans += 1;
            } else if let Some(ids) = shapes.matching(piece, headers, scans) {
                parts.push(Part::Tables(ids));
            } else if let Some(Part::Bytes(bytes)) = parts.last_mut() {
                bytes.extend_from_slice(piece);
            } else {
                parts.push(Part::Bytes(piece.to_vec()));
            }
        }
        (scans > 0).then_some(Self { parts })
    }

    pub(super) fn headers(&self) -> Option<Headers> {
        let mut headers = Headers::default();
        for part in &self.parts {
            if let Part::Bytes(bytes) = part {
                for segment in segments(bytes)? {
                    headers.read(segment)?;
                }
            }
        }
        let scans = self.parts.iter().filter(|&part| *part == Part::Scan);
        let matched = scans.count() == headers.scans.len() && !headers.scans.is_empty();
        matched.then_some(headers)
    }

    pub(super) fn render(&self, headers: &Headers, limit: usize) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(limit);
        let mut current = Headers::default();
        let mut shapes = Shapes::new();
        let mut scans = 0;
        for part in &self.parts {
            match part {
                Part::Bytes(bytes) => {
                    for segment in segments(bytes)? {
                        if segment[1] == TABLES_MARKER {
                            current.read(segment)?;
                        }
                    }
                    out.extend_from_slice(bytes);
                }
                Part::Tables(ids) => {
                    let segment = shapes.segment(ids, headers, scans)?;
                    current.read(&segment)?;
                    out.extend(segment);
                }
                Part::Scan => {
                    let scan = headers.scans.get(scans)?;
                    out.extend(write_scan(&headers.frame, scan, &current.codes)?);
                    scans += 1;
                }
            }
            if out.len() > limit {
                return None;
            }
        }
        Some(out)
    }

    pub(super) fn write(&self, frame: &Frame) -> Vec<u8> {
        if let Some(template) = self.template(frame) {
            return template.write();
        }
        let mut out = vec![LISTED];
        write_number(&mut out, self.parts.len());
        for part in &self.parts {
            let (bytes, kind) = match part {
                Part::Scan => {
                    out.push(0);
                    continue;
                }
                Part::Bytes(bytes) => (bytes, 0),
                Part::Tables(ids) => (ids, 1),
            };
            write_number(&mut out, bytes.len() * 2 + kind);
            out.extend_from_slice(bytes);
        }
        out
    }

    pub(super) fn read(bytes: &mut &[u8]) -> Option<Self> {
        let tag = take(bytes, 1)?[0];
        if tag & LAYOUT_BITS < LAYOUTS {
            let parts = Template::read(tag, bytes)?.parts();
            return (tag >> 7 == 0).then_some(Self { parts });
        }
        if tag != LISTED {
            return None;
        }
        let count = read_number(bytes)?;
        if count > MAX_SKELETON_PARTS {
            return None;
        }
        let mut parts = Vec::with_capacity(count.min(64));
        for _ in 0..count {
            let size = read_number(bytes)?;
            if size == 0 {
                parts.push(Part::Scan);
                continue;
            }
            let body = take(bytes, size / 2)?.to_vec();
            parts.push(if size % 2 == 1 {
                Part::Tables(body)
            } else {
                Part::Bytes(body)
            });
        }
        Some(Self { parts })
    }

    fn template(&self, frame: &Frame) -> Option<Template> {
        let candidates = (0..LAYOUTS).flat_map(|layout| {
            let qualities = USUAL_QUALITIES.into_iter().chain(1..=100);
            qualities.map(move |quality| (layout, quality))
        });
        let Some(Part::Bytes(head)) = self.parts.first() else {
            return None;
        };
        candidates
            .map(|(layout, quality)| Template {
                layout,
                quality,
                grey: frame.components.len() == 1,
                width: frame.width,
                height: frame.height,
            })
            .find(|template| {
                let from = START.len() + APPLICATION.len();
                let from = from + template.profile().map_or(0, <[u8]>::len);
                let steps = head.get(from..).unwrap_or_default();
                steps.starts_with(&quantizer(template.quality, 0)) && template.parts() == self.parts
            })
    }
}

impl Shapes {
    fn new() -> Self {
        Self {
            codes: CodeTables::default(),
            scan: None,
        }
    }

    fn segment(&mut self, ids: &[u8], headers: &Headers, scan: usize) -> Option<Vec<u8>> {
        if self.scan != Some(scan) {
            self.codes = best_codes(&headers.frame, headers.scans.get(scan)?);
            self.scan = Some(scan);
        }
        let mut body = Vec::new();
        for &id in ids {
            self.codes.get(id)?.write(id, &mut body);
        }
        let mut segment = vec![0xff, TABLES_MARKER];
        segment.extend(u16::try_from(body.len() + 2).ok()?.to_be_bytes());
        segment.extend(body);
        Some(segment)
    }

    fn matching(&mut self, piece: &[u8], headers: &Headers, scan: usize) -> Option<Vec<u8>> {
        let (&[_, marker, _, _], mut body) = piece.split_first_chunk()?;
        if marker != TABLES_MARKER {
            return None;
        }
        let mut ids = Vec::new();
        while let Some((&id, rest)) = body.split_first() {
            let (lengths, rest) = rest.split_at_checked(16)?;
            let symbols = lengths.iter().copied().map(usize::from).sum();
            body = rest.get(symbols..)?;
            ids.push(id);
        }
        (self.segment(&ids, headers, scan)? == piece).then_some(ids)
    }
}

pub(super) fn write_number(out: &mut Vec<u8>, mut value: usize) {
    while value > 127 {
        out.push(value as u8 | 128);
        value >>= 7;
    }
    out.push(value as u8);
}

pub(super) fn read_number(bytes: &mut &[u8]) -> Option<usize> {
    let mut value = 0;
    for place in 0..LONGEST_NUMBER {
        let byte = take(bytes, 1)?[0];
        value |= usize::from(byte & 127) << (7 * place);
        if byte < 128 {
            return Some(value);
        }
    }
    None
}

fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
    let (taken, rest) = bytes.split_at_checked(count)?;
    *bytes = rest;
    Some(taken)
}

fn segments(mut bytes: &[u8]) -> Option<Vec<&[u8]>> {
    let mut found = Vec::new();
    bytes = bytes.strip_prefix(&START).unwrap_or(bytes);
    while !bytes.is_empty() && !bytes.starts_with(&END) {
        let (segment, rest) = split_segment(bytes)?;
        found.push(segment);
        bytes = rest;
    }
    Some(found)
}

fn quantizer(quality: u8, table: u8) -> Vec<u8> {
    let quality = u32::from(quality.clamp(1, 100));
    let scale = if quality < 50 {
        5000 / quality
    } else {
        200 - 2 * quality
    };
    let base = if table == 0 { &LUMA } else { &CHROMA };
    let step = |&at: &u8| {
        let step = u32::from(base[usize::from(at)]) * scale + 50;
        (step / 100).clamp(1, 255) as u8
    };
    let mut segment = vec![0xff, 0xdb, 0, 67, table];
    segment.extend(ZIGZAG.iter().map(step));
    segment
}
