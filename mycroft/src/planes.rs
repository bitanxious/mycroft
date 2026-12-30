use still::{Chroma, HIGHEST_SAMPLE, Planes};

use crate::Image;

const RED: f32 = 0.299;
const BLUE: f32 = 0.114;
const TOP: f32 = 1_023.0;
const MIDDLE: f32 = 512.0;

const CONES: [[f64; 3]; 3] = [
    [0.30, 0.622, 0.078],
    [0.23, 0.692, 0.078],
    [
        0.243_422_689_245_478_2,
        0.204_767_444_244_968_2,
        0.551_809_866_509_553_6,
    ],
];
const CONE_BIAS: f64 = 0.003_793_073_255_275_449_3;
const LUMA_SCALE: f64 = 1.0 / 0.8453;
const RED_GREEN_SCALE: f64 = 14.0;
const BLUE_SCALE: f64 = 1.7;
const TIE_BREAK: f64 = 1e-6;

pub(crate) fn video(image: &Image, chroma: Chroma) -> Planes {
    let green = 1.0 - RED - BLUE;
    let pixels = image.rgb.as_chunks::<3>().0.iter().map(|rgb| {
        let [r, g, b] = rgb.map(|value| f32::from(value) / 255.0);
        let y = RED * r + green * g + BLUE * b;
        [
            y,
            (b - y) / (2.0 * (1.0 - BLUE)),
            (r - y) / (2.0 * (1.0 - RED)),
        ]
    });
    let [luma, blue, red] = separate(pixels, image.rgb.len() / 3);
    let sample = |value: f32| (value * TOP + MIDDLE + 0.5).floor().clamp(0.0, TOP) as u16;
    let reduce = |plane: Vec<f32>| -> Vec<u16> {
        match chroma {
            Chroma::Full => plane.into_iter().map(sample).collect(),
            Chroma::Halved => squares(image, &plane)
                .map(|square| {
                    let values = square.into_iter().flatten().flatten();
                    let (sum, count) =
                        values.fold((0.0, 0.0), |(sum, count), value| (sum + value, count + 1.0));
                    sample(sum / count)
                })
                .collect(),
        }
    };
    let luma = luma
        .into_iter()
        .map(|value| (value * TOP + 0.5).floor().clamp(0.0, TOP) as u16);
    Planes {
        width: image.width,
        height: image.height,
        chroma,
        samples: [luma.collect(), reduce(blue), reduce(red)],
    }
}

fn opponent_planes(image: &Image) -> [Vec<f64>; 3] {
    let light: [f64; 256] = std::array::from_fn(|value| {
        let value = value as f64 / 255.0;
        if value <= 0.04045 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    });
    let rest = CONE_BIAS.cbrt();
    let pixels = image.rgb.as_chunks::<3>().0.iter().map(|rgb| {
        let [r, g, b] = rgb.map(|value| light[usize::from(value)]);
        let [long, medium, short] =
            CONES.map(|row| (row[0] * r + row[1] * g + row[2] * b + CONE_BIAS).cbrt() - rest);
        let luma = f64::midpoint(long, medium);
        [
            luma * LUMA_SCALE,
            (long - medium) / 2.0 * RED_GREEN_SCALE + 0.5,
            (short - luma) * BLUE_SCALE + 0.5,
        ]
    });
    separate(pixels, image.rgb.len() / 3)
}

pub(crate) fn opponent(image: &Image) -> Planes {
    let [luma, red_green, blue] = opponent_planes(image);
    let top = f64::from(HIGHEST_SAMPLE);
    let sample = |value: f64| (value * top + TIE_BREAK).round().clamp(0.0, top) as u16;
    let halve = |plane: Vec<f64>| -> Vec<u16> {
        squares(image, &plane)
            .map(|square| sample(mean(square)))
            .collect()
    };
    Planes {
        width: image.width,
        height: image.height,
        chroma: Chroma::Halved,
        samples: [
            luma.into_iter().map(sample).collect(),
            halve(red_green),
            halve(blue),
        ],
    }
}

pub(crate) fn lost_colour(image: &Image) -> f64 {
    let [_, red_green, blue] = opponent_planes(image);
    let mut losses = Vec::with_capacity(red_green.len());
    for (first, second) in squares(image, &red_green).zip(squares(image, &blue)) {
        let means = [mean(first), mean(second)];
        let pairs = first
            .into_iter()
            .flatten()
            .zip(second.into_iter().flatten());
        losses.extend(pairs.filter_map(|(first, second)| {
            Some((first? - means[0]).abs() + (second? - means[1]).abs())
        }));
    }
    let rank = losses.len() * 99 / 100;
    *losses.select_nth_unstable_by(rank, f64::total_cmp).1
}

fn mean([[first, right], [below, corner]]: [[Option<f64>; 2]; 2]) -> f64 {
    let first = first.unwrap_or_default();
    let right = right.unwrap_or(first);
    let below_value = below.unwrap_or(first);
    let corner = corner.or(below).unwrap_or(right);
    (first + below_value + right + corner) / 4.0
}

fn separate<T>(pixels: impl Iterator<Item = [T; 3]>, count: usize) -> [Vec<T>; 3] {
    let mut planes = std::array::from_fn(|_| Vec::with_capacity(count));
    for pixel in pixels {
        for (plane, value) in planes.iter_mut().zip(pixel) {
            plane.push(value);
        }
    }
    planes
}

fn squares<'a, T: Copy>(
    image: &'a Image,
    plane: &'a [T],
) -> impl Iterator<Item = [[Option<T>; 2]; 2]> + 'a {
    let (width, height) = (image.width, image.height);
    let at = move |x: usize, y: usize| (x < width && y < height).then(|| plane[y * width + x]);
    (0..height).step_by(2).flat_map(move |y| {
        (0..width)
            .step_by(2)
            .map(move |x| [[at(x, y), at(x + 1, y)], [at(x, y + 1), at(x + 1, y + 1)]])
    })
}
