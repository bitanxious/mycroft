use crate::photo::huffman::Code;

pub(super) const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
pub(super) const MAX_COEFFICIENT: i32 = 2047;
pub(super) const TABLES_MARKER: u8 = 0xc4;

const MAX_BLOCKS: usize = 1 << 19;
const MAX_SCANS: usize = 128;
const MAX_POINT: u32 = 10;
const TABLE_SLOTS: usize = 4;

pub(super) type Block = [i16; 64];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Component {
    id: u8,
    quantizer: usize,
    pub(super) across: usize,
    pub(super) down: usize,
    pub(super) used: Grid,
    pub(super) stored: Grid,
    pub(super) quant: [u16; 64],
    pub(super) blocks: Vec<Block>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Grid {
    pub(super) width: usize,
    pub(super) height: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Frame {
    pub(super) width: u16,
    pub(super) height: u16,
    pub(super) components: Vec<Component>,
    pub(super) units: Grid,
    pub(super) progressive: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Channel {
    pub(super) component: usize,
    pub(super) average: usize,
    pub(super) detail: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Scan {
    pub(super) channels: Vec<Channel>,
    pub(super) first: usize,
    pub(super) last: usize,
    pub(super) refines: bool,
    pub(super) point: u32,
    pub(super) restart: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct CodeTables {
    pub(super) average: [Option<Code>; TABLE_SLOTS],
    pub(super) detail: [Option<Code>; TABLE_SLOTS],
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Headers {
    pub(super) frame: Frame,
    pub(super) codes: CodeTables,
    pub(super) scans: Vec<Scan>,
    quantizers: [Option<[u16; 64]>; TABLE_SLOTS],
    restart: usize,
}

impl Component {
    const fn new(id: u8, across: usize, down: usize, quantizer: usize) -> Self {
        Self {
            id,
            quantizer,
            across,
            down,
            used: Grid {
                width: 0,
                height: 0,
            },
            stored: Grid {
                width: 0,
                height: 0,
            },
            quant: [1; 64],
            blocks: Vec::new(),
        }
    }
}

impl Grid {
    pub(super) const fn area(self) -> usize {
        self.width * self.height
    }
}

impl Frame {
    pub(super) fn block_count(&self) -> usize {
        let stored = self.components.iter();
        stored.map(|component| component.stored.area()).sum()
    }

    pub(super) fn allocate(&mut self) {
        for component in &mut self.components {
            component.blocks = vec![[0; 64]; component.stored.area()];
        }
    }

    pub(super) fn scan_units(&self, scan: &Scan) -> Grid {
        match scan.channels.as_slice() {
            [channel] if self.components.len() > 1 => self.components[channel.component].used,
            _ => self.units,
        }
    }
}

impl CodeTables {
    pub(super) fn get(&self, id: u8) -> Option<&Code> {
        let table = match id >> 4 {
            0 => &self.average,
            1 => &self.detail,
            _ => return None,
        };
        table.get(usize::from(id & 15))?.as_ref()
    }

    fn set(&mut self, id: u8, code: Code) -> Option<()> {
        let table = match id >> 4 {
            0 => &mut self.average,
            1 => &mut self.detail,
            _ => return None,
        };
        *table.get_mut(usize::from(id & 15))? = Some(code);
        Some(())
    }
}

impl Headers {
    pub(super) fn read(&mut self, segment: &[u8]) -> Option<bool> {
        let (&[_, marker, _, _], body) = segment.split_first_chunk()?;
        match marker {
            0xdb => self.read_quantizers(body)?,
            TABLES_MARKER => self.read_codes(body)?,
            0xc0..=0xc2 => self.read_frame(body, marker == 0xc2)?,
            0xdd => self.restart = usize::from(u16::from_be_bytes(body.try_into().ok()?)),
            0xda => {
                let scan = self.read_scan(body)?;
                self.scans.push(scan);
                return (self.scans.len() <= MAX_SCANS).then_some(true);
            }
            0..=1 | 0xc3..=0xd9 | 0xff => return None,
            _ => {}
        }
        Some(false)
    }

    fn read_quantizers(&mut self, mut body: &[u8]) -> Option<()> {
        while let Some((&kind, rest)) = body.split_first() {
            let mut quant = [0; 64];
            if kind >> 4 == 0 {
                let (steps, rest) = rest.split_first_chunk::<64>()?;
                for (&at, &step) in ZIGZAG.iter().zip(steps) {
                    quant[usize::from(at)] = u16::from(step);
                }
                body = rest;
            } else {
                let (steps, rest) = rest.split_first_chunk::<128>()?;
                for (&at, &step) in ZIGZAG.iter().zip(steps.as_chunks().0) {
                    quant[usize::from(at)] = u16::from_be_bytes(step);
                }
                body = rest;
            }
            if quant.contains(&0) || !self.scans.is_empty() {
                return None;
            }
            *self.quantizers.get_mut(usize::from(kind & 15))? = Some(quant);
        }
        Some(())
    }

    fn read_codes(&mut self, mut body: &[u8]) -> Option<()> {
        while !body.is_empty() {
            let (id, code, rest) = Code::read(body)?;
            self.codes.set(id, code)?;
            body = rest;
        }
        Some(())
    }

    fn read_frame(&mut self, body: &[u8], progressive: bool) -> Option<()> {
        let (&[precision, high, low, wide, narrow, count], rest) = body.split_first_chunk()?;
        let frame = &mut self.frame;
        let known = precision == 8 && frame.components.is_empty() && matches!(count, 1 | 3);
        frame.progressive = progressive;
        frame.height = u16::from_be_bytes([high, low]);
        frame.width = u16::from_be_bytes([wide, narrow]);
        if !known || frame.width == 0 || frame.height == 0 || rest.len() != 3 * usize::from(count) {
            return None;
        }
        for &[id, sampling, quantizer] in rest.as_chunks().0 {
            let (across, down) = (usize::from(sampling >> 4), usize::from(sampling & 15));
            let allowed = (1..=2).contains(&across) && (1..=2).contains(&down);
            if !allowed || usize::from(quantizer) >= TABLE_SLOTS {
                return None;
            }
            let component = Component::new(id, across, down, usize::from(quantizer));
            frame.components.push(component);
        }
        Some(())
    }

    fn read_scan(&mut self, body: &[u8]) -> Option<Scan> {
        if self.scans.is_empty() {
            self.lay_out()?;
        }
        let (&count, rest) = body.split_first()?;
        let (pairs, rest) = rest.split_at_checked(2 * usize::from(count))?;
        let &[first, last, depth] = rest.first_chunk()?;
        let components = &self.frame.components;
        let mut channels: Vec<Channel> = Vec::with_capacity(components.len());
        for &[id, tables] in pairs.as_chunks().0 {
            let component = components.iter().position(|known| known.id == id)?;
            let (average, detail) = (usize::from(tables >> 4), usize::from(tables & 15));
            let repeated = channels.iter().any(|known| known.component == component);
            if repeated || average >= TABLE_SLOTS || detail >= TABLE_SLOTS {
                return None;
            }
            channels.push(Channel {
                component,
                average,
                detail,
            });
        }
        let scan = Scan {
            first: usize::from(first),
            last: usize::from(last),
            refines: depth >> 4 != 0,
            point: u32::from(depth & 15),
            restart: self.restart,
            channels,
        };
        let sized = rest.len() == 3 && !scan.channels.is_empty();
        (sized && self.allows(&scan, u32::from(depth >> 4))).then_some(scan)
    }

    fn allows(&self, scan: &Scan, before: u32) -> bool {
        if !self.frame.progressive {
            return scan.first == 0 && scan.last == 63 && !scan.refines && scan.point == 0;
        }
        let band = if scan.first == 0 {
            scan.last == 0
        } else {
            scan.first <= scan.last && scan.last < 64 && scan.channels.len() == 1
        };
        band && scan.point <= MAX_POINT && (!scan.refines || before == scan.point + 1)
    }

    fn lay_out(&mut self) -> Option<()> {
        let frame = &mut self.frame;
        if let [only] = frame.components.as_mut_slice() {
            (only.across, only.down) = (1, 1);
        }
        let across = frame.components.iter().map(|known| known.across).max()?;
        let down = frame.components.iter().map(|known| known.down).max()?;
        let (width, height) = (usize::from(frame.width), usize::from(frame.height));
        frame.units = Grid {
            width: width.div_ceil(8 * across),
            height: height.div_ceil(8 * down),
        };
        for component in &mut frame.components {
            component.used = Grid {
                width: (width * component.across).div_ceil(8 * across),
                height: (height * component.down).div_ceil(8 * down),
            };
            component.stored = Grid {
                width: frame.units.width * component.across,
                height: frame.units.height * component.down,
            };
            component.quant = self.quantizers[component.quantizer]?;
        }
        (frame.block_count() <= MAX_BLOCKS).then_some(())
    }
}

pub(super) fn split_segment(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let &[start, _, high, low] = bytes.first_chunk()?;
    let length = usize::from(u16::from_be_bytes([high, low]));
    if start != 0xff || length < 2 {
        return None;
    }
    bytes.split_at_checked(2 + length)
}
