pub(crate) const FEATURES: usize = 80;
pub(crate) const KINDS: usize = 5;
pub(crate) const OUTPUTS: usize = 15;

const FIRST: usize = 192;
const SECOND: usize = 48;
const KIND_ROWS: [usize; KINDS] = [19, 17, 16, 3, 64];

#[derive(Debug)]
pub(crate) struct Network {
    features: Vec<[i16; FIRST]>,
    kinds: [Vec<[i16; FIRST]>; KINDS],
    first_bias: [i32; FIRST],
    second: Vec<[i16; FIRST]>,
    second_bias: [i32; SECOND],
    output: Vec<[i16; SECOND]>,
    output_bias: [i32; OUTPUTS],
}

impl Network {
    pub(crate) fn parse(mut values: impl Iterator<Item = i32>) -> Option<Self> {
        let values = &mut values;
        let features = rows(values, FEATURES)?;
        let mut kinds: [Vec<[i16; FIRST]>; KINDS] = Default::default();
        for (table, count) in kinds.iter_mut().zip(KIND_ROWS) {
            *table = rows(values, count)?;
        }
        Some(Self {
            features,
            kinds,
            first_bias: line(values)?,
            second: rows(values, SECOND)?,
            second_bias: line(values)?,
            output: rows(values, OUTPUTS)?,
            output_bias: line(values)?,
        })
    }

    pub(crate) fn run(&self, features: &[i8; FEATURES], kinds: [u8; KINDS]) -> [i32; OUTPUTS] {
        let mut sums = self.first_bias;
        for (row, &feature) in self.features.iter().zip(features) {
            if feature != 0 {
                for (sum, &weight) in sums.iter_mut().zip(row) {
                    *sum += i32::from(weight) * i32::from(feature);
                }
            }
        }
        for (table, kind) in self.kinds.iter().zip(kinds) {
            for (sum, &weight) in sums.iter_mut().zip(&table[usize::from(kind)]) {
                *sum += i32::from(weight) << 4;
            }
        }
        let first = sums.map(|sum| (sum >> 8).clamp(0, 2_047) as i16);
        let second = layer(&self.second, &first, self.second_bias);
        let second = second.map(|sum| sum.clamp(0, 2_047) as i16);
        layer(&self.output, &second, self.output_bias).map(|sum| sum.clamp(-2_800, 2_800))
    }
}

fn layer<const IN: usize, const OUT: usize>(
    rows: &[[i16; IN]],
    input: &[i16; IN],
    bias: [i32; OUT],
) -> [i32; OUT] {
    let mut output = bias;
    for (sum, row) in output.iter_mut().zip(rows) {
        let products = row.iter().zip(input);
        let total: i32 = products.map(|(&w, &v)| i32::from(w) * i32::from(v)).sum();
        *sum = (total + *sum) >> 10;
    }
    output
}

fn rows<const N: usize>(
    values: &mut impl Iterator<Item = i32>,
    count: usize,
) -> Option<Vec<[i16; N]>> {
    (0..count)
        .map(|_| line(values).map(|row: [i32; N]| row.map(|value| value as i16)))
        .collect()
}

fn line<const N: usize>(values: &mut impl Iterator<Item = i32>) -> Option<[i32; N]> {
    let mut row = [0; N];
    for value in &mut row {
        *value = values.next()?;
    }
    Some(row)
}
