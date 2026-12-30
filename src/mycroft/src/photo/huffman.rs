use std::iter::repeat_n;

const LONGEST: usize = 16;
const SYMBOLS: usize = 256;
const RESERVED: usize = SYMBOLS;
const NEVER: i64 = 1_000_000_000;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Code {
    lengths: [u8; LONGEST],
    symbols: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Word {
    pub(super) bits: u32,
    pub(super) length: u32,
}

pub(super) struct Lookup {
    entries: Vec<(u8, u8)>,
}

struct Merge {
    counts: [i64; SYMBOLS + 1],
    sizes: [usize; SYMBOLS + 1],
    next: [Option<usize>; SYMBOLS + 1],
}

impl Code {
    pub(super) fn read(body: &[u8]) -> Option<(u8, Self, &[u8])> {
        let (&id, rest) = body.split_first()?;
        let (&lengths, rest) = rest.split_first_chunk::<LONGEST>()?;
        let count: usize = lengths.iter().copied().map(usize::from).sum();
        let kraft: u32 = lengths
            .iter()
            .enumerate()
            .map(|(i, &c)| u32::from(c) << (LONGEST - 1 - i))
            .sum();
        if count > SYMBOLS || kraft > (1u32 << LONGEST) {
            return None;
        }
        let (symbols, rest) = rest.split_at_checked(count)?;
        let symbols = symbols.to_vec();
        Some((id, Self { lengths, symbols }, rest))
    }

    pub(super) fn write(&self, id: u8, out: &mut Vec<u8>) {
        out.push(id);
        out.extend_from_slice(&self.lengths);
        out.extend_from_slice(&self.symbols);
    }

    pub(super) fn best(counts: &[u32; SYMBOLS]) -> Option<Self> {
        if counts.iter().all(|&count| count == 0) {
            return None;
        }
        let sizes = Merge::new(counts).run();
        let mut code = Self {
            lengths: limit_lengths(&sizes)?,
            symbols: Vec::with_capacity(SYMBOLS),
        };
        for size in 1..=SYMBOLS + 1 {
            let same = (0..=u8::MAX).filter(|&symbol| sizes[usize::from(symbol)] == size);
            code.symbols.extend(same);
        }
        Some(code)
    }

    pub(super) fn words(&self) -> [Option<Word>; SYMBOLS] {
        let mut words = [None; SYMBOLS];
        for (symbol, word) in self.assign() {
            words[usize::from(symbol)] = Some(word);
        }
        words
    }

    fn assign(&self) -> impl Iterator<Item = (u8, Word)> {
        let lengths = (1..).zip(&self.lengths);
        let sizes = lengths.flat_map(|(length, &count)| repeat_n(length, usize::from(count)));
        let mut bits = 0u32;
        let mut before = 1;
        self.symbols
            .iter()
            .zip(sizes)
            .map(move |(&symbol, length)| {
                bits <<= length - before;
                before = length;
                let word = Word { bits, length };
                bits += 1;
                (symbol, word)
            })
    }
}

impl Lookup {
    pub(super) fn new(code: &Code) -> Option<Self> {
        let mut entries = vec![(0, 0); 1 << LONGEST];
        for (symbol, word) in code.assign() {
            let spare = LONGEST as u32 - word.length;
            let from = (word.bits as usize) << spare;
            let range = entries.get_mut(from..from + (1 << spare))?;
            range.fill((word.length as u8, symbol));
        }
        Some(Self { entries })
    }

    pub(super) fn find(&self, window: u16) -> Option<(u32, u8)> {
        let (length, symbol) = self.entries[usize::from(window)];
        (length != 0).then_some((u32::from(length), symbol))
    }
}

impl Merge {
    fn new(counts: &[u32; SYMBOLS]) -> Self {
        let mut merge = Self {
            counts: [0; SYMBOLS + 1],
            sizes: [0; SYMBOLS + 1],
            next: [None; SYMBOLS + 1],
        };
        for (to, &from) in merge.counts.iter_mut().zip(counts) {
            *to = i64::from(from);
        }
        merge.counts[RESERVED] = 1;
        merge
    }

    fn run(mut self) -> [usize; SYMBOLS + 1] {
        let mut live: Vec<usize> = (0..=RESERVED).filter(|&at| self.counts[at] != 0).collect();
        while let Some(first) = self.rarest(&live, None)
            && let Some(second) = self.rarest(&live, Some(first))
        {
            self.counts[first] += self.counts[second];
            live.retain(|&at| at != second);
            let end = self.deepen(first);
            self.next[end] = Some(second);
            self.deepen(second);
        }
        self.sizes
    }

    fn rarest(&self, live: &[usize], skip: Option<usize>) -> Option<usize> {
        let mut found = None;
        let mut least = NEVER;
        for &at in live {
            if self.counts[at] <= least && Some(at) != skip {
                least = self.counts[at];
                found = Some(at);
            }
        }
        found
    }

    fn deepen(&mut self, mut at: usize) -> usize {
        self.sizes[at] += 1;
        while let Some(next) = self.next[at] {
            at = next;
            self.sizes[at] += 1;
        }
        at
    }
}

fn limit_lengths(sizes: &[usize; SYMBOLS + 1]) -> Option<[u8; LONGEST]> {
    let mut totals = [0usize; SYMBOLS + 2];
    for &size in sizes.iter().filter(|&&size| size != 0) {
        totals[size] += 1;
    }
    for length in (LONGEST + 1..totals.len()).rev() {
        while totals[length] > 0 {
            let shorter = totals[..length - 1].iter().rposition(|&total| total > 0)?;
            totals[length] = totals[length].checked_sub(2)?;
            totals[length - 1] += 1;
            totals[shorter + 1] += 2;
            totals[shorter] -= 1;
        }
    }
    let longest = totals.iter().rposition(|&total| total > 0)?;
    totals[longest] -= 1;
    let mut lengths = [0; LONGEST];
    for (to, &from) in lengths.iter_mut().zip(&totals[1..]) {
        *to = u8::try_from(from).ok()?;
    }
    Some(lengths)
}
