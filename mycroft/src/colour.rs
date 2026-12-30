use rav1d::src::packed::Picture;

const LINEAR_TO_RGB: [[i64; 3]; 3] = [
    [722_965, -646_640, -10_789],
    [-213_264, 289_589, -10_789],
    [-239_786, 177_794, 127_528],
];
const CUBE_BIAS: i64 = 163_530;
const LINEAR_OFFSET: i64 = 63_637;

static BRIGHTNESS_STEPS: [i64; 255] = [
    2546, 7639, 12731, 17823, 22916, 28008, 33100, 38193, 43285, 48377, 53491, 58876, 64564, 70561,
    76870, 83497, 90446, 97721, 105327, 113267, 121545, 130167, 139134, 148452, 158125, 168155,
    178547, 189304, 200431, 211929, 223804, 236057, 248694, 261716, 275128, 288932, 303133, 317732,
    332733, 348140, 363955, 380181, 396821, 413879, 431357, 449258, 467586, 486342, 505529, 525152,
    545211, 565711, 586653, 608041, 629876, 652163, 674902, 698098, 721752, 745867, 770446, 795491,
    821005, 846989, 873447, 900381, 927793, 955687, 984063, 1012925, 1042274, 1072114, 1102446,
    1133273, 1164597, 1196421, 1228746, 1261575, 1294909, 1328752, 1363106, 1397972, 1433353,
    1469251, 1505667, 1542605, 1580066, 1618053, 1656567, 1695611, 1735186, 1775295, 1815939,
    1857121, 1898843, 1941107, 1983914, 2027267, 2071167, 2115618, 2160619, 2206175, 2252285,
    2298953, 2346181, 2393969, 2442321, 2491237, 2540720, 2590772, 2641395, 2692589, 2744358,
    2796703, 2849626, 2903128, 2957212, 3011879, 3067131, 3122970, 3179397, 3236415, 3294024,
    3352228, 3411027, 3470423, 3530418, 3591014, 3652213, 3714015, 3776424, 3839439, 3903064,
    3967300, 4032148, 4097611, 4163689, 4230385, 4297699, 4365635, 4434193, 4503374, 4573182,
    4643616, 4714680, 4786373, 4858699, 4931658, 5005252, 5079483, 5154353, 5229862, 5306012,
    5382805, 5460243, 5538327, 5617058, 5696438, 5776469, 5857152, 5938488, 6020480, 6103128,
    6186434, 6270400, 6355027, 6440316, 6526270, 6612889, 6700175, 6788129, 6876753, 6966048,
    7056016, 7146659, 7237977, 7329972, 7422645, 7515998, 7610033, 7704750, 7800152, 7896239,
    7993013, 8090476, 8188628, 8287471, 8387007, 8487236, 8588161, 8689783, 8792102, 8895121,
    8998841, 9103263, 9208388, 9314218, 9420754, 9527997, 9635949, 9744612, 9853986, 9964072,
    10074873, 10186389, 10298622, 10411573, 10525243, 10639634, 10754747, 10870583, 10987144,
    11104431, 11222444, 11341186, 11460658, 11580861, 11701795, 11823464, 11945867, 12069006,
    12192883, 12317497, 12442852, 12568948, 12695786, 12823368, 12951694, 13080766, 13210586,
    13341154, 13472472, 13604541, 13737361, 13870936, 14005264, 14140349, 14276191, 14412790,
    14550150, 14688269, 14827151, 14966796, 15107205, 15248379, 15390320, 15533028, 15676506,
    15820753, 15965772, 16111564, 16258129, 16405469, 16553585, 16702478,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OpponentScale {
    luma: i64,
    red_green: i64,
    blue: i64,
}

const RED_GREEN_OFFSET: i64 = 37_449;
const BLUE_OFFSET: i64 = 308_405;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VideoScale {
    luma: i64,
    red_from_cr: i64,
    green_from_cb: i64,
    green_from_cr: i64,
    blue_from_cb: i64,
}

fn opponent_scale(bits: u8) -> OpponentScale {
    let (luma, red_green, blue) = match bits {
        8 => (3_476, 4_700, 38_702),
        10 => (866, 1_171, 9_647),
        _ => (216, 293, 2_410),
    };
    OpponentScale {
        luma,
        red_green,
        blue,
    }
}

fn video_scale(bits: u8) -> VideoScale {
    let [
        luma,
        red_from_cr,
        green_from_cb,
        green_from_cr,
        blue_from_cb,
    ] = match bits {
        8 => [65_536, 91_881, -22_553, -46_802, 116_130],
        10 => [65_344, 91_612, -22_487, -46_664, 115_789],
        _ => [65_296, 91_545, -22_471, -46_630, 115_704],
    };
    VideoScale {
        luma,
        red_from_cr,
        green_from_cb,
        green_from_cr,
        blue_from_cb,
    }
}

pub(crate) fn rgb_from_video(picture: &Picture) -> Vec<u8> {
    let extra_bits = picture.bits.saturating_sub(8);
    let middle = 128 << (extra_bits + 4);
    let shift = 20 + extra_bits;
    let round = 1i64 << (shift - 1);
    let scale = video_scale(picture.bits);
    let mut rgb = Vec::with_capacity(picture.planes[0].len() * 3);
    let chroma = full_size(picture, 1).into_iter().zip(full_size(picture, 2));
    for (&luma, (cb, cr)) in picture.planes[0].iter().zip(chroma) {
        let luma = i64::from(luma) * 16 * scale.luma + round;
        let (cb, cr) = (i64::from(cb - middle), i64::from(cr - middle));
        let red = luma + scale.red_from_cr * cr;
        let green = luma + scale.green_from_cb * cb + scale.green_from_cr * cr;
        let blue = luma + scale.blue_from_cb * cb;
        rgb.extend([red, green, blue].map(|value| (value >> shift).clamp(0, 255) as u8));
    }
    rgb
}

pub(crate) fn rgb_from_opponent(picture: &Picture) -> Vec<u8> {
    let scale = opponent_scale(picture.bits);
    let mut rgb = Vec::with_capacity(picture.planes[0].len() * 3);
    let chroma = full_size(picture, 1).into_iter().zip(full_size(picture, 2));
    for (&luma, (red_green, blue)) in picture.planes[0].iter().zip(chroma) {
        let luma = i64::from(luma) * scale.luma;
        let red_green = (i64::from(red_green) * scale.red_green >> 8) - RED_GREEN_OFFSET;
        let blue = (i64::from(blue) * scale.blue >> 8) - BLUE_OFFSET + luma;
        let linear = [luma + red_green, luma - red_green, blue].map(cube);
        rgb.extend(LINEAR_TO_RGB.map(|row| {
            let products = row.iter().zip(linear);
            let light = products.map(|(&weight, value)| weight * value).sum::<i64>() >> 16;
            BRIGHTNESS_STEPS.partition_point(|&step| step <= light) as u8
        }));
    }
    rgb
}

fn cube(value: i64) -> i64 {
    let value = value + CUBE_BIAS;
    ((value * value >> 20) * value >> 16) - LINEAR_OFFSET
}

fn full_size(picture: &Picture, plane: usize) -> Vec<i32> {
    let samples = &picture.planes[plane];
    if picture.halved == (true, true) {
        widen(samples, picture.width, picture.height)
    } else {
        samples
            .iter()
            .map(|&sample| i32::from(sample) * 16)
            .collect()
    }
}

fn widen(samples: &[u16], width: usize, height: usize) -> Vec<i32> {
    let (half_width, half_height) = (width.div_ceil(2), height.div_ceil(2));
    let mut rows = Vec::with_capacity(width * half_height);
    for line in samples.chunks_exact(half_width.max(1)) {
        rows.extend((0..width).map(|x| {
            let (near, far) = neighbours(x, half_width);
            3 * i32::from(line[near]) + i32::from(line[far])
        }));
    }
    let mut wide = Vec::with_capacity(width * height);
    for y in 0..height {
        let (near, far) = neighbours(y, half_height);
        let (near, far) = (
            &rows[near * width..][..width],
            &rows[far * width..][..width],
        );
        wide.extend(near.iter().zip(far).map(|(&near, &far)| 3 * near + far));
    }
    wide
}

fn neighbours(position: usize, count: usize) -> (usize, usize) {
    let near = position / 2;
    if position.is_multiple_of(2) {
        (near, near.saturating_sub(1))
    } else {
        (near, (near + 1).min(count.saturating_sub(1)))
    }
}
