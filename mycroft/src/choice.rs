use crate::Image;

const GRID: usize = 64;
const LEAST_STEP: f64 = 1e-9;

pub trait Judge {
    fn distances(&self, original: &Image, decoded: &Image) -> Vec<f64>;
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Trial {
    pub(crate) bytes: usize,
    pub(crate) distances: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    closeness: f64,
    log_bytes: f64,
}

pub(crate) fn relative_size(base: &[Trial], other: &[Trial]) -> f64 {
    let measures = base.first().map_or(0, |trial| trial.distances.len());
    let total: f64 = (0..measures)
        .filter_map(|measure| {
            let base = curve(base, measure);
            let other = curve(other, measure);
            mean_gap(&base, &other)
        })
        .sum();
    total / measures.max(1) as f64
}

fn curve(trials: &[Trial], measure: usize) -> Vec<Point> {
    let mut points: Vec<Point> = trials
        .iter()
        .filter_map(|trial| {
            let distance = *trial.distances.get(measure)?;
            Some(Point {
                closeness: -distance,
                log_bytes: (trial.bytes as f64).ln(),
            })
        })
        .collect();
    points.sort_by(|a, b| {
        let size = a.log_bytes.total_cmp(&b.log_bytes);
        size.then(a.closeness.total_cmp(&b.closeness))
    });
    let mut best = f64::NEG_INFINITY;
    points.retain(|point| {
        let better = point.closeness > best + LEAST_STEP;
        if better {
            best = point.closeness;
        }
        better
    });
    points
}

fn mean_gap(base: &[Point], other: &[Point]) -> Option<f64> {
    if base.len() < 2 || other.len() < 2 {
        return None;
    }
    let low = base.first()?.closeness.max(other.first()?.closeness);
    let high = base.last()?.closeness.min(other.last()?.closeness);
    if high <= low {
        return None;
    }
    let gaps = (0..GRID).map(|step| {
        let at = low + (high - low) * step as f64 / (GRID - 1) as f64;
        size_at(other, at) - size_at(base, at)
    });
    Some(gaps.sum::<f64>() / GRID as f64)
}

fn size_at(curve: &[Point], closeness: f64) -> f64 {
    let after = curve.partition_point(|point| point.closeness < closeness);
    match (
        after.checked_sub(1).and_then(|at| curve.get(at)),
        curve.get(after),
    ) {
        (Some(low), Some(high)) => {
            let share = (closeness - low.closeness) / (high.closeness - low.closeness);
            low.log_bytes + share * (high.log_bytes - low.log_bytes)
        }
        (Some(end), None) | (None, Some(end)) => end.log_bytes,
        (None, None) => 0.0,
    }
}
