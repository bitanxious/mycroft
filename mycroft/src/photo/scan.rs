use crate::photo::huffman::{Code, Lookup, Word};
use crate::photo::jpeg::{
    Block, Channel, CodeTables, Component, Frame, MAX_COEFFICIENT, Scan, ZIGZAG,
};

const LONG_RUN: u8 = 0xf0;
const LONGEST_END_RUN: u32 = 0x7fff;
const MOST_CORRECTIONS: usize = 937;
const MAX_AVERAGE_BITS: u32 = 11;
const MAX_DETAIL_BITS: u32 = 10;

struct Bits<'a> {
    bytes: &'a [u8],
    held: u64,
    count: u32,
}

struct Reader<'a> {
    bits: Bits<'a>,
    scan: &'a Scan,
    progressive: bool,
    average: [Option<Lookup>; 4],
    detail: [Option<Lookup>; 4],
    last: [i32; 3],
    end_run: u32,
}

trait Sink {
    fn average(&mut self, table: usize, size: u32, value: u32);

    fn detail(&mut self, table: usize, symbol: u8, value: u32);

    fn raw(&mut self, value: u32, count: u32);

    fn restart(&mut self, index: usize);
}

struct Counter {
    average: [[u32; 256]; 4],
    detail: [[u32; 256]; 4],
}

struct Writer {
    out: Vec<u8>,
    held: u64,
    count: u32,
    average: [[Option<Word>; 256]; 4],
    detail: [[Option<Word>; 256]; 4],
    failed: bool,
}

struct Emitter<'a, S> {
    sink: &'a mut S,
    scan: &'a Scan,
    progressive: bool,
    last: [i32; 3],
    end_run: u32,
    corrections: Vec<u8>,
}

impl Bits<'_> {
    fn fill(&mut self) {
        while self.count <= 48 {
            let byte = match *self.bytes {
                [0xff, 0, ..] => self.skip(2, 0xff),
                [byte, ..] if byte != 0xff => self.skip(1, byte),
                _ => 0,
            };
            self.held |= u64::from(byte) << (56 - self.count);
            self.count += 8;
        }
    }

    fn skip(&mut self, count: usize, byte: u8) -> u8 {
        self.bytes = &self.bytes[count..];
        byte
    }

    fn take(&mut self, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        self.fill();
        let value = self.held >> (64 - count);
        self.held <<= count;
        self.count -= count;
        value as u32
    }

    fn symbol(&mut self, lookup: &Lookup) -> Option<u8> {
        self.fill();
        let (length, symbol) = lookup.find((self.held >> 48) as u16)?;
        self.held <<= length;
        self.count -= length;
        Some(symbol)
    }

    fn signed(&mut self, count: u32) -> i32 {
        let value = self.take(count) as i32;
        if count > 0 && value < 1 << (count - 1) {
            return value - (1 << count) + 1;
        }
        value
    }

    fn restart(&mut self) -> Option<()> {
        (self.held, self.count) = (0, 0);
        let at = find_marker(self.bytes)?;
        if !(0xd0..=0xd7).contains(self.bytes.get(at + 1)?) {
            return None;
        }
        self.bytes = &self.bytes[at + 2..];
        Some(())
    }
}

impl Reader<'_> {
    fn restart(&mut self) -> Option<()> {
        self.last = [0; 3];
        self.end_run = 0;
        self.bits.restart()
    }

    #[inline]
    fn block(&mut self, block: &mut Block, channel: Channel) -> Option<()> {
        if self.scan.first == 0 {
            self.average(block, channel)?;
            if self.scan.last == 0 {
                return Some(());
            }
        }
        if self.scan.refines {
            self.refine(block, channel.detail)
        } else {
            self.detail(block, channel.detail)
        }
    }

    fn average(&mut self, block: &mut Block, channel: Channel) -> Option<()> {
        let point = self.scan.point;
        if self.scan.refines {
            block[0] |= (self.bits.take(1) << point) as i16;
            return Some(());
        }
        let lookup = self.average[channel.average].as_ref()?;
        let size = u32::from(self.bits.symbol(lookup)?);
        if size > MAX_AVERAGE_BITS {
            return None;
        }
        let last = &mut self.last[channel.component];
        *last += self.bits.signed(size);
        block[0] = (*last << point) as i16;
        (last.abs() <= MAX_COEFFICIENT >> point).then_some(())
    }

    fn detail(&mut self, block: &mut Block, table: usize) -> Option<()> {
        if self.end_run > 0 {
            self.end_run -= 1;
            return Some(());
        }
        let lookup = self.detail[table].as_ref()?;
        let mut at = self.scan.first.max(1);
        while at <= self.scan.last {
            let symbol = self.bits.symbol(lookup)?;
            let (run, size) = (symbol >> 4, u32::from(symbol & 15));
            if size == 0 && run != 15 {
                self.end_run = self.bits.take(u32::from(run)) + (1 << run) - 1;
                return (run == 0 || self.progressive).then_some(());
            }
            at += usize::from(run);
            if size > 0 {
                let value = self.bits.signed(size.min(MAX_DETAIL_BITS)) << self.scan.point;
                let bad = at > self.scan.last || size > MAX_DETAIL_BITS;
                if bad || value.abs() > MAX_COEFFICIENT {
                    return None;
                }
                block[usize::from(ZIGZAG[at])] = value as i16;
            }
            at += 1;
        }
        Some(())
    }

    fn refine(&mut self, block: &mut Block, table: usize) -> Option<()> {
        let step = 1i16 << self.scan.point;
        let mut at = self.scan.first.max(1);
        while self.end_run == 0 && at <= self.scan.last {
            let symbol = self.bits.symbol(self.detail[table].as_ref()?)?;
            let (run, size) = (symbol >> 4, symbol & 15);
            let mut value = 0;
            if size == 0 && run != 15 {
                self.end_run = self.bits.take(u32::from(run)) + (1 << run);
                break;
            }
            if size == 1 {
                value = if self.bits.take(1) == 1 { step } else { -step };
            } else if size > 1 {
                return None;
            }
            at = self.refine_run(block, at, run, value);
        }
        if self.end_run > 0 {
            for &place in &ZIGZAG[at..=self.scan.last] {
                self.correct(&mut block[usize::from(place)], step);
            }
            self.end_run -= 1;
        }
        Some(())
    }

    fn refine_run(&mut self, block: &mut Block, from: usize, mut run: u8, value: i16) -> usize {
        for at in from..=self.scan.last {
            let place = &mut block[usize::from(ZIGZAG[at])];
            if *place != 0 {
                self.correct(place, 1 << self.scan.point);
            } else if run == 0 {
                *place = value;
                return at + 1;
            } else {
                run -= 1;
            }
        }
        self.scan.last + 1
    }

    fn correct(&mut self, place: &mut i16, step: i16) {
        if *place != 0 && self.bits.take(1) == 1 && *place & step == 0 {
            *place = place.wrapping_add(if *place > 0 { step } else { -step });
        }
    }
}

impl Sink for Counter {
    #[inline(always)]
    fn average(&mut self, table: usize, size: u32, _: u32) {
        self.average[table & 3][size as usize & 255] += 1;
    }

    #[inline(always)]
    fn detail(&mut self, table: usize, symbol: u8, _: u32) {
        self.detail[table & 3][usize::from(symbol)] += 1;
    }

    fn raw(&mut self, _: u32, _: u32) {}

    fn restart(&mut self, _: usize) {}
}

impl Writer {
    #[inline(always)]
    fn put(&mut self, word: Option<Word>, value: u32, size: u32) {
        let Some(word) = word else {
            self.failed = true;
            return;
        };
        let size = size & 15;
        self.push(
            u64::from(word.bits) << size | u64::from(value),
            word.length + size,
        );
    }

    #[inline(always)]
    fn push(&mut self, bits: u64, count: u32) {
        self.held = self.held << count | bits;
        self.count += count;
        if self.count >= 32 {
            self.count -= 32;
            let word = (self.held >> self.count) as u32;
            if word & word << 1 & word << 2 & word << 3 & 0x8080_8080 == 0 {
                self.out.extend_from_slice(&word.to_be_bytes());
            } else {
                for byte in word.to_be_bytes() {
                    self.byte(byte);
                }
            }
        }
    }

    fn byte(&mut self, byte: u8) {
        self.out.push(byte);
        if byte == 0xff {
            self.out.push(0);
        }
    }

    fn flush(&mut self) {
        let spare = self.count.next_multiple_of(8) - self.count;
        self.held = self.held << spare | ((1 << spare) - 1);
        self.count += spare;
        while self.count > 0 {
            self.count -= 8;
            self.byte((self.held >> self.count) as u8);
        }
    }
}

impl Sink for Writer {
    #[inline(always)]
    fn average(&mut self, table: usize, size: u32, value: u32) {
        self.put(self.average[table & 3][size as usize & 255], value, size);
    }

    #[inline(always)]
    fn detail(&mut self, table: usize, symbol: u8, value: u32) {
        self.put(
            self.detail[table & 3][usize::from(symbol)],
            value,
            u32::from(symbol),
        );
    }

    fn raw(&mut self, value: u32, count: u32) {
        self.push(u64::from(value & ((1 << count) - 1)), count);
    }

    fn restart(&mut self, index: usize) {
        self.flush();
        self.out.extend([0xff, 0xd0 + (index & 7) as u8]);
    }
}

impl<S: Sink> Emitter<'_, S> {
    fn end(&mut self, table: usize) {
        if self.end_run > 0 {
            let size = self.end_run.ilog2();
            self.sink.detail(table, (size << 4) as u8, 0);
            self.sink.raw(self.end_run, size);
            self.end_run = 0;
            let mut corrections = std::mem::take(&mut self.corrections);
            self.send(&mut corrections);
            self.corrections = corrections;
        }
    }

    #[inline]
    fn block(&mut self, block: &Block, channel: Channel) {
        if self.scan.first == 0 {
            let value = i32::from(block[0] >> self.scan.point);
            if self.scan.refines {
                self.sink.raw(value as u32 & 1, 1);
            } else {
                let last = &mut self.last[channel.component];
                let (size, bits) = magnitude(value - *last);
                *last = value;
                self.sink.average(channel.average, size, bits);
            }
        }
        if self.scan.last == 0 {
            return;
        }
        if !self.progressive {
            self.plain(block, channel.detail);
        } else if self.scan.refines {
            self.refine(block, channel.detail);
        } else {
            self.detail(block, channel.detail);
        }
    }

    #[inline]
    fn plain(&mut self, block: &Block, table: usize) {
        let mut mask = 0u64;
        for (at, &place) in ZIGZAG.iter().enumerate().skip(1) {
            mask |= u64::from(block[usize::from(place)] != 0) << at;
        }
        let mut before = 0;
        while mask != 0 {
            let at = mask.trailing_zeros();
            mask &= mask - 1;
            let mut run = at - before - 1;
            while run > 15 {
                self.sink.detail(table, LONG_RUN, 0);
                run -= 16;
            }
            let value = block[usize::from(ZIGZAG[at as usize])];
            let (size, bits) = magnitude(i32::from(value));
            self.sink.detail(table, (run << 4 | size) as u8, bits);
            before = at;
        }
        if before != 63 {
            self.sink.detail(table, 0, 0);
        }
    }

    fn detail(&mut self, block: &Block, table: usize) {
        let mut run = 0;
        for at in self.scan.first..=self.scan.last {
            let value = i32::from(block[usize::from(ZIGZAG[at])]);
            let size = value.abs() >> self.scan.point;
            if size == 0 {
                run += 1;
                continue;
            }
            self.end(table);
            while run > 15 {
                self.sink.detail(table, LONG_RUN, 0);
                run -= 16;
            }
            let (size, bits) = magnitude(if value < 0 { -size } else { size });
            self.sink.detail(table, (run << 4 | size) as u8, bits);
            run = 0;
        }
        if run > 0 {
            self.extend_end(table);
        }
    }

    fn refine(&mut self, block: &Block, table: usize) {
        let point = self.scan.point;
        let size_at = |at: usize| i32::from(block[usize::from(ZIGZAG[at])]).abs() >> point;
        let band = self.scan.first..=self.scan.last;
        let newest = band.clone().rev().find(|&at| size_at(at) == 1);
        let mut fresh = Vec::new();
        let mut run = 0;
        for at in band {
            let size = size_at(at);
            if size == 0 {
                run += 1;
                continue;
            }
            while run > 15 && Some(at) <= newest {
                self.end(table);
                self.sink.detail(table, LONG_RUN, 0);
                run -= 16;
                self.send(&mut fresh);
            }
            if size > 1 {
                fresh.push((size & 1) as u8);
                continue;
            }
            self.end(table);
            let positive = u32::from(block[usize::from(ZIGZAG[at])] > 0);
            self.sink.detail(table, (run << 4 | 1) as u8, positive);
            self.send(&mut fresh);
            run = 0;
        }
        if run > 0 || !fresh.is_empty() {
            self.corrections.append(&mut fresh);
            self.extend_end(table);
        }
    }

    fn send(&mut self, fresh: &mut Vec<u8>) {
        for bit in fresh.drain(..) {
            self.sink.raw(u32::from(bit), 1);
        }
    }

    fn extend_end(&mut self, table: usize) {
        self.end_run += 1;
        if self.end_run == LONGEST_END_RUN || self.corrections.len() > MOST_CORRECTIONS {
            self.end(table);
        }
    }
}

pub(super) fn find_marker(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(2)
        .position(|pair| pair[0] == 0xff && pair[1] != 0)
}

pub(super) fn scan_length(bytes: &[u8]) -> usize {
    let mut at = 0;
    while let Some(next) = find_marker(&bytes[at..]) {
        at += next;
        if !(0xd0..=0xd7).contains(&bytes[at + 1]) {
            return at;
        }
        at += 2;
    }
    bytes.len()
}

pub(super) fn read_scan(
    frame: &mut Frame,
    scan: &Scan,
    codes: &CodeTables,
    bytes: &[u8],
) -> Option<()> {
    let mut reader = Reader {
        bits: Bits {
            bytes,
            held: 0,
            count: 0,
        },
        scan,
        progressive: frame.progressive,
        average: lookups(&codes.average)?,
        detail: lookups(&codes.detail)?,
        last: [0; 3],
        end_run: 0,
    };
    let units = frame.scan_units(scan);
    let single = scan.channels.len() == 1;
    for unit in 0..units.area() {
        if is_restart(scan, unit) {
            reader.restart()?;
        }
        for &channel in &scan.channels {
            let component = &mut frame.components[channel.component];
            for at in unit_blocks(component, single, units.width, unit) {
                reader.block(&mut component.blocks[at], channel)?;
            }
        }
    }
    Some(())
}

pub(super) fn write_scan(frame: &Frame, scan: &Scan, codes: &CodeTables) -> Option<Vec<u8>> {
    let mut writer = Writer {
        out: Vec::new(),
        held: 0,
        count: 0,
        average: words(&codes.average),
        detail: words(&codes.detail),
        failed: false,
    };
    emit(frame, scan, &mut writer);
    writer.flush();
    (!writer.failed).then_some(writer.out)
}

pub(super) fn best_codes(frame: &Frame, scan: &Scan) -> CodeTables {
    let mut counter = Counter {
        average: [[0; 256]; 4],
        detail: [[0; 256]; 4],
    };
    emit(frame, scan, &mut counter);
    CodeTables {
        average: counter.average.each_ref().map(Code::best),
        detail: counter.detail.each_ref().map(Code::best),
    }
}

fn emit<S: Sink>(frame: &Frame, scan: &Scan, sink: &mut S) {
    let mut emitter = Emitter {
        sink,
        scan,
        progressive: frame.progressive,
        last: [0; 3],
        end_run: 0,
        corrections: Vec::new(),
    };
    let units = frame.scan_units(scan);
    let single = scan.channels.len() == 1;
    let table = scan.channels.first().map_or(0, |channel| channel.detail);
    for unit in 0..units.area() {
        if is_restart(scan, unit) {
            emitter.end(table);
            emitter.sink.restart(unit / scan.restart - 1);
            emitter.last = [0; 3];
        }
        for &channel in &scan.channels {
            let component = &frame.components[channel.component];
            for at in unit_blocks(component, single, units.width, unit) {
                emitter.block(&component.blocks[at], channel);
            }
        }
    }
    emitter.end(table);
}

const fn is_restart(scan: &Scan, unit: usize) -> bool {
    scan.restart != 0 && unit != 0 && unit.is_multiple_of(scan.restart)
}

#[inline(always)]
fn unit_blocks(
    component: &Component,
    single: bool,
    width: usize,
    unit: usize,
) -> impl Iterator<Item = usize> + use<> {
    let (across, down) = if single {
        (1, 1)
    } else {
        (component.across, component.down)
    };
    let stride = component.stored.width;
    let first = unit / width * down * stride + unit % width * across;
    (0..down).flat_map(move |row| (0..across).map(move |column| first + row * stride + column))
}

#[inline(always)]
fn magnitude(value: i32) -> (u32, u32) {
    let size = 32 - value.unsigned_abs().leading_zeros();
    let bits = if value < 0 {
        value + (1 << size) - 1
    } else {
        value
    };
    (size, bits as u32)
}

fn lookups(codes: &[Option<Code>; 4]) -> Option<[Option<Lookup>; 4]> {
    let mut lookups = [const { None }; 4];
    for (lookup, code) in lookups.iter_mut().zip(codes) {
        if let Some(code) = code {
            *lookup = Some(Lookup::new(code)?);
        }
    }
    Some(lookups)
}

fn words(codes: &[Option<Code>; 4]) -> [[Option<Word>; 256]; 4] {
    codes
        .each_ref()
        .map(|code| code.as_ref().map_or([None; 256], Code::words))
}
