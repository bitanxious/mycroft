#![allow(
    clippy::cast_possible_truncation,
    clippy::inline_always,
    clippy::needless_range_loop
)]

/// Accumulate weighted `i8` rows for each active `live` index into `out`.
#[inline(always)]
pub fn add_live_i8(out: &mut [i32], active: &[u8], live: &[u16], weights: &[i8]) {
    let width = out.len();
    if width == 0 || live.is_empty() {
        return;
    }
    let max_row = active.len().min(weights.len() / width);
    if !live.iter().all(|&p| usize::from(p) < max_row) {
        scalar::add_live_i8(out, active, live, weights);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::add_live_i8(out, active, live, weights) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::add_live_i8(out, active, live, weights) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::add_live_i8(out, active, live, weights);
}

/// Quantize `hidden` activations into `active` bytes and record non-zero indices in `live`.
#[inline(always)]
pub fn refresh_active_live(hidden: &[i32], active: &mut [u8], live: &mut Vec<u16>) {
    let len = hidden.len().min(active.len());
    live.clear();
    if len == 0 {
        return;
    }
    if live.capacity() < len {
        live.reserve(len);
    }
    let hidden = &hidden[..len];
    let active = &mut active[..len];
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::refresh_active_live(hidden, active, live) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::refresh_active_live(hidden, active, live) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::refresh_active_live_from(hidden, active, live, 0);
}

/// Add `((a[i] * scale_a + b[i] * scale_b) << shift)` into `sums[i]`.
#[inline(always)]
pub fn add_weighted_pair_shifted_i16(
    sums: &mut [i32],
    a: &[i16],
    scale_a: i32,
    b: &[i16],
    scale_b: i32,
    shift: u32,
) {
    let len = sums.len().min(a.len()).min(b.len());
    if len == 0 {
        return;
    }
    let shift = shift & 31;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe {
            neon::add_weighted_pair_shifted_i16(
                &mut sums[..len],
                &a[..len],
                scale_a,
                &b[..len],
                scale_b,
                shift,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                avx2::add_weighted_pair_shifted_i16(
                    &mut sums[..len],
                    &a[..len],
                    scale_a,
                    &b[..len],
                    scale_b,
                    shift,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::add_weighted_pair_shifted_i16(
        &mut sums[..len],
        &a[..len],
        scale_a,
        &b[..len],
        scale_b,
        shift,
    );
}

/// Add `(row[i] << shift)` into `sums[i]`.
#[inline(always)]
pub fn add_shifted_i16_slices(sums: &mut [i32], row: &[i16], shift: u32) {
    let len = sums.len().min(row.len());
    if len == 0 {
        return;
    }
    let shift = shift & 31;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::add_shifted_i16_slices(&mut sums[..len], &row[..len], shift) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::add_shifted_i16_slices(&mut sums[..len], &row[..len], shift) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::add_shifted_i16_slices(&mut sums[..len], &row[..len], shift);
}

/// Compute `out[i] = (out[i] << shift) + (common[i] << common_shift) + history[i]`.
#[inline(always)]
pub fn combine_common_history(
    out: &mut [i32],
    common: &[i16],
    history: &[i32],
    shift: u32,
    common_shift: u32,
) {
    let len = out.len().min(common.len()).min(history.len());
    if len == 0 {
        return;
    }
    let shift = shift & 31;
    let common_shift = common_shift & 31;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe {
            neon::combine_common_history(
                &mut out[..len],
                &common[..len],
                &history[..len],
                shift,
                common_shift,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                avx2::combine_common_history(
                    &mut out[..len],
                    &common[..len],
                    &history[..len],
                    shift,
                    common_shift,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::combine_common_history(
        &mut out[..len],
        &common[..len],
        &history[..len],
        shift,
        common_shift,
    );
}

/// Accumulate scaled `i16` rows from `weights` into `out`.
#[inline(always)]
pub fn add_rows_i16(out: &mut [i32], entries: &[(usize, i16)], weights: &[i16]) {
    let width = out.len();
    if width == 0 || entries.is_empty() {
        return;
    }
    let all_in_bounds = entries.iter().all(|&(offset, _)| {
        offset
            .checked_add(width)
            .is_some_and(|end| end <= weights.len())
    });
    if !all_in_bounds {
        scalar::add_rows_i16(out, entries, weights);
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::add_rows_i16(out, entries, weights) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::add_rows_i16(out, entries, weights) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::add_rows_i16(out, entries, weights);
}

/// Wrapping element-wise addition of `steps` into `sums`.
#[inline(always)]
pub fn add_i32_slices(sums: &mut [i32], steps: &[i32]) {
    let len = sums.len().min(steps.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::add_i32_slices(&mut sums[..len], &steps[..len]) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::add_i32_slices(&mut sums[..len], &steps[..len]) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::add_i32_slices(&mut sums[..len], &steps[..len]);
}

/// Saturating element-wise addition of `steps` into `sums`.
#[inline(always)]
pub fn sat_add_i16_slices(sums: &mut [i16], steps: &[i16]) {
    let len = sums.len().min(steps.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::sat_add_i16_slices(&mut sums[..len], &steps[..len]) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::sat_add_i16_slices(&mut sums[..len], &steps[..len]) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::sat_add_i16_slices(&mut sums[..len], &steps[..len]);
}

/// Accumulate `weights[i] * scale` into a 64-element `sums` array.
#[inline(always)]
pub fn spread_out_64(sums: &mut [i32; 64], weights: &[i16; 64], scale: i32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::spread_out_64(sums, weights, scale) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::spread_out_64(sums, weights, scale) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::spread_out_64(sums, weights, scale);
}

/// Accumulate indexed 64-element `i16` predictor rows scaled by `entries` into `sums`.
#[inline(always)]
pub fn apply_facts_64(sums: &mut [i32; 64], entries: &[(u16, i16)], rows: &[[i16; 64]]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::apply_facts_64(sums, entries, rows) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::apply_facts_64(sums, entries, rows) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::apply_facts_64(sums, entries, rows);
}

mod scalar {
    #[inline(always)]
    pub(super) fn add_live_i8(out: &mut [i32], active: &[u8], live: &[u16], weights: &[i8]) {
        let width = out.len();
        if width == 0 {
            return;
        }
        add_live_i8_cols(out, active, live, weights, width, 0);
    }

    #[inline(always)]
    pub(super) fn add_live_i8_cols(
        out: &mut [i32],
        active: &[u8],
        live: &[u16],
        weights: &[i8],
        width: usize,
        col_start: usize,
    ) {
        let max_row = active.len().min(weights.len() / width);
        for &place in live {
            let p = usize::from(place);
            if p >= max_row {
                continue;
            }
            let val = i32::from(active[p]);
            let base = p * width;
            for col in col_start..width {
                out[col] = out[col].wrapping_add(i32::from(weights[base + col]).wrapping_mul(val));
            }
        }
    }

    #[inline(always)]
    pub(super) fn refresh_active_live_from(
        hidden: &[i32],
        active: &mut [u8],
        live: &mut Vec<u16>,
        base_idx: usize,
    ) {
        let len = hidden.len().min(active.len());
        for i in 0..len {
            let val = (hidden[i].wrapping_add(1 << 13) >> 14)
                .clamp(0, 255)
                .cast_unsigned() as u8;
            active[i] = val;
            if val != 0 {
                live.push((base_idx + i) as u16);
            }
        }
    }

    #[inline(always)]
    pub(super) fn add_weighted_pair_shifted_i16(
        sums: &mut [i32],
        a: &[i16],
        scale_a: i32,
        b: &[i16],
        scale_b: i32,
        shift: u32,
    ) {
        let shift = shift & 31;
        for i in 0..sums.len() {
            let step = i32::from(a[i])
                .wrapping_mul(scale_a)
                .wrapping_add(i32::from(b[i]).wrapping_mul(scale_b));
            sums[i] = sums[i].wrapping_add(step.wrapping_shl(shift));
        }
    }

    #[inline(always)]
    pub(super) fn add_shifted_i16_slices(sums: &mut [i32], row: &[i16], shift: u32) {
        let shift = shift & 31;
        for (sum, &step) in sums.iter_mut().zip(row) {
            *sum = sum.wrapping_add(i32::from(step).wrapping_shl(shift));
        }
    }

    #[inline(always)]
    pub(super) fn combine_common_history(
        out: &mut [i32],
        common: &[i16],
        history: &[i32],
        shift: u32,
        common_shift: u32,
    ) {
        let shift = shift & 31;
        let common_shift = common_shift & 31;
        for i in 0..out.len() {
            let c = i32::from(common[i]).wrapping_shl(common_shift);
            out[i] = out[i]
                .wrapping_shl(shift)
                .wrapping_add(c)
                .wrapping_add(history[i]);
        }
    }

    #[inline(always)]
    pub(super) fn add_rows_i16(out: &mut [i32], entries: &[(usize, i16)], weights: &[i16]) {
        let width = out.len();
        add_rows_i16_cols(out, entries, weights, width, 0);
    }

    #[inline(always)]
    pub(super) fn add_rows_i16_cols(
        out: &mut [i32],
        entries: &[(usize, i16)],
        weights: &[i16],
        width: usize,
        col_start: usize,
    ) {
        for &(offset, value) in entries {
            if offset
                .checked_add(width)
                .is_none_or(|end| end > weights.len())
            {
                continue;
            }
            let scale = i32::from(value);
            for col in col_start..width {
                out[col] =
                    out[col].wrapping_add(i32::from(weights[offset + col]).wrapping_mul(scale));
            }
        }
    }

    #[inline(always)]
    pub(super) fn add_i32_slices(sums: &mut [i32], steps: &[i32]) {
        for (sum, &step) in sums.iter_mut().zip(steps) {
            *sum = sum.wrapping_add(step);
        }
    }

    #[inline(always)]
    pub(super) fn sat_add_i16_slices(sums: &mut [i16], steps: &[i16]) {
        for (sum, &step) in sums.iter_mut().zip(steps) {
            *sum = sum.saturating_add(step);
        }
    }

    #[inline(always)]
    pub(super) fn spread_out_64(sums: &mut [i32; 64], weights: &[i16; 64], scale: i32) {
        for i in 0..64 {
            sums[i] = sums[i].wrapping_add(i32::from(weights[i]).wrapping_mul(scale));
        }
    }

    #[inline(always)]
    pub(super) fn apply_facts_64(sums: &mut [i32; 64], entries: &[(u16, i16)], rows: &[[i16; 64]]) {
        for &(row_idx, value) in entries {
            if let Some(row) = rows.get(usize::from(row_idx)) {
                let scale = i32::from(value);
                for i in 0..64 {
                    sums[i] = sums[i].wrapping_add(i32::from(row[i]).wrapping_mul(scale));
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use core::arch::aarch64::{
        vaddq_s32, vaddv_u8, vaddw_high_s16, vaddw_s16, vandq_u8, vdup_n_s16, vdupq_n_s16,
        vdupq_n_s32, vget_high_u8, vget_low_s8, vget_low_s16, vget_low_u8, vld1q_s8, vld1q_s16,
        vld1q_s32, vld1q_u8, vmlal_high_s16, vmlal_s16, vmlaq_s16, vmlaq_s32, vmovl_high_s8,
        vmovl_high_s16, vmovl_s8, vmovl_s16, vmulq_s16, vmulq_s32, vqaddq_s16, vqmovn_high_u16,
        vqmovn_u16, vqmovun_high_s32, vqmovun_s32, vshlq_s32, vshrq_n_s32, vst1q_s16, vst1q_s32,
        vst1q_u8, vtstq_u8,
    };

    use super::scalar;

    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_live_i8(out: &mut [i32], active: &[u8], live: &[u16], weights: &[i8]) {
        let width = out.len();
        let mut part = 0;
        while part + 16 <= width {
            unsafe {
                let mut a0 = vld1q_s32(out.as_ptr().add(part));
                let mut a1 = vld1q_s32(out.as_ptr().add(part + 4));
                let mut a2 = vld1q_s32(out.as_ptr().add(part + 8));
                let mut a3 = vld1q_s32(out.as_ptr().add(part + 12));
                let chunks = live.chunks_exact(4);
                let rem = chunks.remainder();
                for group in chunks {
                    let p0 = usize::from(group[0]);
                    let p1 = usize::from(group[1]);
                    let p2 = usize::from(group[2]);
                    let p3 = usize::from(group[3]);
                    let v0 = vdupq_n_s16(i16::from(*active.get_unchecked(p0)));
                    let v1 = vdupq_n_s16(i16::from(*active.get_unchecked(p1)));
                    let v2 = vdupq_n_s16(i16::from(*active.get_unchecked(p2)));
                    let v3 = vdupq_n_s16(i16::from(*active.get_unchecked(p3)));
                    let w0 = vld1q_s8(weights.as_ptr().add(p0 * width + part));
                    let w1 = vld1q_s8(weights.as_ptr().add(p1 * width + part));
                    let w2 = vld1q_s8(weights.as_ptr().add(p2 * width + part));
                    let w3 = vld1q_s8(weights.as_ptr().add(p3 * width + part));
                    let mut acc_lo = vmulq_s16(vmovl_s8(vget_low_s8(w0)), v0);
                    let mut acc_hi = vmulq_s16(vmovl_high_s8(w0), v0);
                    acc_lo = vmlaq_s16(acc_lo, vmovl_s8(vget_low_s8(w1)), v1);
                    acc_hi = vmlaq_s16(acc_hi, vmovl_high_s8(w1), v1);
                    acc_lo = vmlaq_s16(acc_lo, vmovl_s8(vget_low_s8(w2)), v2);
                    acc_hi = vmlaq_s16(acc_hi, vmovl_high_s8(w2), v2);
                    acc_lo = vmlaq_s16(acc_lo, vmovl_s8(vget_low_s8(w3)), v3);
                    acc_hi = vmlaq_s16(acc_hi, vmovl_high_s8(w3), v3);
                    a0 = vaddw_s16(a0, vget_low_s16(acc_lo));
                    a1 = vaddw_high_s16(a1, acc_lo);
                    a2 = vaddw_s16(a2, vget_low_s16(acc_hi));
                    a3 = vaddw_high_s16(a3, acc_hi);
                }
                if !rem.is_empty() {
                    let mut acc_lo = vdupq_n_s16(0);
                    let mut acc_hi = vdupq_n_s16(0);
                    for &place in rem {
                        let p = usize::from(place);
                        let v = vdupq_n_s16(i16::from(*active.get_unchecked(p)));
                        let w = vld1q_s8(weights.as_ptr().add(p * width + part));
                        acc_lo = vmlaq_s16(acc_lo, vmovl_s8(vget_low_s8(w)), v);
                        acc_hi = vmlaq_s16(acc_hi, vmovl_high_s8(w), v);
                    }
                    a0 = vaddw_s16(a0, vget_low_s16(acc_lo));
                    a1 = vaddw_high_s16(a1, acc_lo);
                    a2 = vaddw_s16(a2, vget_low_s16(acc_hi));
                    a3 = vaddw_high_s16(a3, acc_hi);
                }
                vst1q_s32(out.as_mut_ptr().add(part), a0);
                vst1q_s32(out.as_mut_ptr().add(part + 4), a1);
                vst1q_s32(out.as_mut_ptr().add(part + 8), a2);
                vst1q_s32(out.as_mut_ptr().add(part + 12), a3);
            }
            part += 16;
        }
        if part < width {
            scalar::add_live_i8_cols(out, active, live, weights, width, part);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn refresh_active_live(
        hidden: &[i32],
        active: &mut [u8],
        live: &mut Vec<u16>,
    ) {
        let len = hidden.len();
        let bias = vdupq_n_s32(1 << 13);
        let bit_weights = unsafe { vld1q_u8(BIT_WEIGHTS.as_ptr()) };
        let mut i = 0;
        while i + 16 <= len {
            unsafe {
                let s0 = vshrq_n_s32::<14>(vaddq_s32(vld1q_s32(hidden.as_ptr().add(i)), bias));
                let s1 = vshrq_n_s32::<14>(vaddq_s32(vld1q_s32(hidden.as_ptr().add(i + 4)), bias));
                let s2 = vshrq_n_s32::<14>(vaddq_s32(vld1q_s32(hidden.as_ptr().add(i + 8)), bias));
                let s3 = vshrq_n_s32::<14>(vaddq_s32(vld1q_s32(hidden.as_ptr().add(i + 12)), bias));
                let u01 = vqmovun_high_s32(vqmovun_s32(s0), s1);
                let u23 = vqmovun_high_s32(vqmovun_s32(s2), s3);
                let bytes = vqmovn_high_u16(vqmovn_u16(u01), u23);
                vst1q_u8(active.as_mut_ptr().add(i), bytes);
                let nz = vtstq_u8(bytes, bytes);
                let masked = vandq_u8(nz, bit_weights);
                let lo_mask = vaddv_u8(vget_low_u8(masked));
                let hi_mask = vaddv_u8(vget_high_u8(masked));
                let mut mask = u32::from(lo_mask) | (u32::from(hi_mask) << 8);
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    live.push((i + bit) as u16);
                    mask &= mask - 1;
                }
            }
            i += 16;
        }
        if i < len {
            scalar::refresh_active_live_from(&hidden[i..], &mut active[i..], live, i);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_weighted_pair_shifted_i16(
        sums: &mut [i32],
        a: &[i16],
        scale_a: i32,
        b: &[i16],
        scale_b: i32,
        shift: u32,
    ) {
        let len = sums.len();
        let va = vdupq_n_s32(scale_a);
        let vb = vdupq_n_s32(scale_b);
        let vshift = vdupq_n_s32(shift.cast_signed());
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let wa = vld1q_s16(a.as_ptr().add(i));
                let wb = vld1q_s16(b.as_ptr().add(i));
                let s0 = vmlaq_s32(
                    vmulq_s32(vmovl_s16(vget_low_s16(wa)), va),
                    vmovl_s16(vget_low_s16(wb)),
                    vb,
                );
                let s1 = vmlaq_s32(vmulq_s32(vmovl_high_s16(wa), va), vmovl_high_s16(wb), vb);
                let o0 = vaddq_s32(vld1q_s32(sums.as_ptr().add(i)), vshlq_s32(s0, vshift));
                let o1 = vaddq_s32(vld1q_s32(sums.as_ptr().add(i + 4)), vshlq_s32(s1, vshift));
                vst1q_s32(sums.as_mut_ptr().add(i), o0);
                vst1q_s32(sums.as_mut_ptr().add(i + 4), o1);
            }
            i += 8;
        }
        if i < len {
            scalar::add_weighted_pair_shifted_i16(
                &mut sums[i..],
                &a[i..],
                scale_a,
                &b[i..],
                scale_b,
                shift,
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_shifted_i16_slices(sums: &mut [i32], row: &[i16], shift: u32) {
        let len = sums.len();
        let vshift = vdupq_n_s32(shift.cast_signed());
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let w = vld1q_s16(row.as_ptr().add(i));
                let lo = vshlq_s32(vmovl_s16(vget_low_s16(w)), vshift);
                let hi = vshlq_s32(vmovl_high_s16(w), vshift);
                let o0 = vaddq_s32(vld1q_s32(sums.as_ptr().add(i)), lo);
                let o1 = vaddq_s32(vld1q_s32(sums.as_ptr().add(i + 4)), hi);
                vst1q_s32(sums.as_mut_ptr().add(i), o0);
                vst1q_s32(sums.as_mut_ptr().add(i + 4), o1);
            }
            i += 8;
        }
        if i < len {
            scalar::add_shifted_i16_slices(&mut sums[i..], &row[i..], shift);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn combine_common_history(
        out: &mut [i32],
        common: &[i16],
        history: &[i32],
        shift: u32,
        common_shift: u32,
    ) {
        let len = out.len();
        let vshift = vdupq_n_s32(shift.cast_signed());
        let common_sh = vdupq_n_s32(common_shift.cast_signed());
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let o0 = vshlq_s32(vld1q_s32(out.as_ptr().add(i)), vshift);
                let o1 = vshlq_s32(vld1q_s32(out.as_ptr().add(i + 4)), vshift);
                let c = vld1q_s16(common.as_ptr().add(i));
                let c0 = vshlq_s32(vmovl_s16(vget_low_s16(c)), common_sh);
                let c1 = vshlq_s32(vmovl_high_s16(c), common_sh);
                let h0 = vld1q_s32(history.as_ptr().add(i));
                let h1 = vld1q_s32(history.as_ptr().add(i + 4));
                vst1q_s32(out.as_mut_ptr().add(i), vaddq_s32(vaddq_s32(o0, c0), h0));
                vst1q_s32(
                    out.as_mut_ptr().add(i + 4),
                    vaddq_s32(vaddq_s32(o1, c1), h1),
                );
            }
            i += 8;
        }
        if i < len {
            scalar::combine_common_history(
                &mut out[i..],
                &common[i..],
                &history[i..],
                shift,
                common_shift,
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_rows_i16(out: &mut [i32], entries: &[(usize, i16)], weights: &[i16]) {
        let width = out.len();
        let mut part = 0;
        while part + 16 <= width {
            unsafe {
                let mut a0 = vld1q_s32(out.as_ptr().add(part));
                let mut a1 = vld1q_s32(out.as_ptr().add(part + 4));
                let mut a2 = vld1q_s32(out.as_ptr().add(part + 8));
                let mut a3 = vld1q_s32(out.as_ptr().add(part + 12));
                for &(offset, value) in entries {
                    let vd = vdup_n_s16(value);
                    let vq = vdupq_n_s16(value);
                    let w0 = vld1q_s16(weights.as_ptr().add(offset + part));
                    let w1 = vld1q_s16(weights.as_ptr().add(offset + part + 8));
                    a0 = vmlal_s16(a0, vget_low_s16(w0), vd);
                    a1 = vmlal_high_s16(a1, w0, vq);
                    a2 = vmlal_s16(a2, vget_low_s16(w1), vd);
                    a3 = vmlal_high_s16(a3, w1, vq);
                }
                vst1q_s32(out.as_mut_ptr().add(part), a0);
                vst1q_s32(out.as_mut_ptr().add(part + 4), a1);
                vst1q_s32(out.as_mut_ptr().add(part + 8), a2);
                vst1q_s32(out.as_mut_ptr().add(part + 12), a3);
            }
            part += 16;
        }
        if part + 8 <= width {
            unsafe {
                let mut a0 = vld1q_s32(out.as_ptr().add(part));
                let mut a1 = vld1q_s32(out.as_ptr().add(part + 4));
                for &(offset, value) in entries {
                    let vd = vdup_n_s16(value);
                    let vq = vdupq_n_s16(value);
                    let w0 = vld1q_s16(weights.as_ptr().add(offset + part));
                    a0 = vmlal_s16(a0, vget_low_s16(w0), vd);
                    a1 = vmlal_high_s16(a1, w0, vq);
                }
                vst1q_s32(out.as_mut_ptr().add(part), a0);
                vst1q_s32(out.as_mut_ptr().add(part + 4), a1);
            }
            part += 8;
        }
        if part < width {
            scalar::add_rows_i16_cols(out, entries, weights, width, part);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_i32_slices(sums: &mut [i32], steps: &[i32]) {
        let len = sums.len();
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let a0 = vld1q_s32(sums.as_ptr().add(i));
                let a1 = vld1q_s32(sums.as_ptr().add(i + 4));
                let b0 = vld1q_s32(steps.as_ptr().add(i));
                let b1 = vld1q_s32(steps.as_ptr().add(i + 4));
                vst1q_s32(sums.as_mut_ptr().add(i), vaddq_s32(a0, b0));
                vst1q_s32(sums.as_mut_ptr().add(i + 4), vaddq_s32(a1, b1));
            }
            i += 8;
        }
        if i < len {
            scalar::add_i32_slices(&mut sums[i..], &steps[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sat_add_i16_slices(sums: &mut [i16], steps: &[i16]) {
        let len = sums.len();
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let a = vld1q_s16(sums.as_ptr().add(i));
                let b = vld1q_s16(steps.as_ptr().add(i));
                vst1q_s16(sums.as_mut_ptr().add(i), vqaddq_s16(a, b));
            }
            i += 8;
        }
        if i < len {
            scalar::sat_add_i16_slices(&mut sums[i..], &steps[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn spread_out_64(sums: &mut [i32; 64], weights: &[i16; 64], scale: i32) {
        let v_scale = vdupq_n_s32(scale);
        let mut i = 0;
        while i < 64 {
            unsafe {
                let w = vld1q_s16(weights.as_ptr().add(i));
                let lo = vmlaq_s32(
                    vld1q_s32(sums.as_ptr().add(i)),
                    vmovl_s16(vget_low_s16(w)),
                    v_scale,
                );
                let hi = vmlaq_s32(
                    vld1q_s32(sums.as_ptr().add(i + 4)),
                    vmovl_high_s16(w),
                    v_scale,
                );
                vst1q_s32(sums.as_mut_ptr().add(i), lo);
                vst1q_s32(sums.as_mut_ptr().add(i + 4), hi);
            }
            i += 8;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn apply_facts_64(
        sums: &mut [i32; 64],
        entries: &[(u16, i16)],
        rows: &[[i16; 64]],
    ) {
        let mut part = 0;
        while part < 64 {
            unsafe {
                let mut a0 = vld1q_s32(sums.as_ptr().add(part));
                let mut a1 = vld1q_s32(sums.as_ptr().add(part + 4));
                let mut a2 = vld1q_s32(sums.as_ptr().add(part + 8));
                let mut a3 = vld1q_s32(sums.as_ptr().add(part + 12));
                for &(row_idx, value) in entries {
                    if let Some(row) = rows.get(usize::from(row_idx)) {
                        let vd = vdup_n_s16(value);
                        let vq = vdupq_n_s16(value);
                        let w0 = vld1q_s16(row.as_ptr().add(part));
                        let w1 = vld1q_s16(row.as_ptr().add(part + 8));
                        a0 = vmlal_s16(a0, vget_low_s16(w0), vd);
                        a1 = vmlal_high_s16(a1, w0, vq);
                        a2 = vmlal_s16(a2, vget_low_s16(w1), vd);
                        a3 = vmlal_high_s16(a3, w1, vq);
                    }
                }
                vst1q_s32(sums.as_mut_ptr().add(part), a0);
                vst1q_s32(sums.as_mut_ptr().add(part + 4), a1);
                vst1q_s32(sums.as_mut_ptr().add(part + 8), a2);
                vst1q_s32(sums.as_mut_ptr().add(part + 12), a3);
            }
            part += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::cast_ptr_alignment)]
mod avx2 {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_cmpeq_epi8, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_movemask_epi8,
        _mm_packus_epi16, _mm_setzero_si128, _mm_storeu_si128, _mm256_add_epi16, _mm256_add_epi32,
        _mm256_adds_epi16, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_cvtepi16_epi32,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_mullo_epi16, _mm256_mullo_epi32,
        _mm256_packs_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_setzero_si256, _mm256_sll_epi32, _mm256_srai_epi32, _mm256_storeu_si256,
    };

    use super::scalar;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_live_i8(out: &mut [i32], active: &[u8], live: &[u16], weights: &[i8]) {
        let width = out.len();
        let mut part = 0;
        while part + 16 <= width {
            unsafe {
                let mut a0 = _mm256_loadu_si256(out.as_ptr().add(part).cast::<__m256i>());
                let mut a1 = _mm256_loadu_si256(out.as_ptr().add(part + 8).cast::<__m256i>());
                let chunks = live.chunks_exact(4);
                let rem = chunks.remainder();
                for group in chunks {
                    let p0 = usize::from(group[0]);
                    let p1 = usize::from(group[1]);
                    let p2 = usize::from(group[2]);
                    let p3 = usize::from(group[3]);
                    let v0 = _mm256_set1_epi16(i16::from(*active.get_unchecked(p0)));
                    let v1 = _mm256_set1_epi16(i16::from(*active.get_unchecked(p1)));
                    let v2 = _mm256_set1_epi16(i16::from(*active.get_unchecked(p2)));
                    let v3 = _mm256_set1_epi16(i16::from(*active.get_unchecked(p3)));
                    let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        weights.as_ptr().add(p0 * width + part).cast::<__m128i>(),
                    ));
                    let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        weights.as_ptr().add(p1 * width + part).cast::<__m128i>(),
                    ));
                    let w2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        weights.as_ptr().add(p2 * width + part).cast::<__m128i>(),
                    ));
                    let w3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        weights.as_ptr().add(p3 * width + part).cast::<__m128i>(),
                    ));
                    let s01 =
                        _mm256_add_epi16(_mm256_mullo_epi16(w0, v0), _mm256_mullo_epi16(w1, v1));
                    let s23 =
                        _mm256_add_epi16(_mm256_mullo_epi16(w2, v2), _mm256_mullo_epi16(w3, v3));
                    let acc = _mm256_add_epi16(s01, s23);
                    let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc));
                    let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc));
                    a0 = _mm256_add_epi32(a0, lo);
                    a1 = _mm256_add_epi32(a1, hi);
                }
                if !rem.is_empty() {
                    let mut acc = _mm256_setzero_si256();
                    for &place in rem {
                        let p = usize::from(place);
                        let v = _mm256_set1_epi16(i16::from(*active.get_unchecked(p)));
                        let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                            weights.as_ptr().add(p * width + part).cast::<__m128i>(),
                        ));
                        acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(w, v));
                    }
                    let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc));
                    let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc));
                    a0 = _mm256_add_epi32(a0, lo);
                    a1 = _mm256_add_epi32(a1, hi);
                }
                _mm256_storeu_si256(out.as_mut_ptr().add(part).cast::<__m256i>(), a0);
                _mm256_storeu_si256(out.as_mut_ptr().add(part + 8).cast::<__m256i>(), a1);
            }
            part += 16;
        }
        if part < width {
            scalar::add_live_i8_cols(out, active, live, weights, width, part);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn refresh_active_live(
        hidden: &[i32],
        active: &mut [u8],
        live: &mut Vec<u16>,
    ) {
        let len = hidden.len();
        let bias = _mm256_set1_epi32(1 << 13);
        let zero128 = _mm_setzero_si128();
        let mut i = 0;
        while i + 16 <= len {
            unsafe {
                let x0 = _mm256_loadu_si256(hidden.as_ptr().add(i).cast::<__m256i>());
                let x1 = _mm256_loadu_si256(hidden.as_ptr().add(i + 8).cast::<__m256i>());
                let s0 = _mm256_srai_epi32::<14>(_mm256_add_epi32(x0, bias));
                let s1 = _mm256_srai_epi32::<14>(_mm256_add_epi32(x1, bias));
                let p16 = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(s0, s1));
                let bytes = _mm_packus_epi16(
                    _mm256_castsi256_si128(p16),
                    _mm256_extracti128_si256::<1>(p16),
                );
                _mm_storeu_si128(active.as_mut_ptr().add(i).cast::<__m128i>(), bytes);
                let eq_zero = _mm_cmpeq_epi8(bytes, zero128);
                let mut mask = (!_mm_movemask_epi8(eq_zero)).cast_unsigned() & 0xffff;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    live.push((i + bit) as u16);
                    mask &= mask - 1;
                }
            }
            i += 16;
        }
        if i < len {
            scalar::refresh_active_live_from(&hidden[i..], &mut active[i..], live, i);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_weighted_pair_shifted_i16(
        sums: &mut [i32],
        a: &[i16],
        scale_a: i32,
        b: &[i16],
        scale_b: i32,
        shift: u32,
    ) {
        let len = sums.len();
        let va = _mm256_set1_epi32(scale_a);
        let vb = _mm256_set1_epi32(scale_b);
        let vshift = _mm_cvtsi32_si128(shift.cast_signed());
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let wa =
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>()));
                let wb =
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>()));
                let step = _mm256_add_epi32(_mm256_mullo_epi32(wa, va), _mm256_mullo_epi32(wb, vb));
                let shifted = _mm256_sll_epi32(step, vshift);
                let acc = _mm256_loadu_si256(sums.as_ptr().add(i).cast::<__m256i>());
                _mm256_storeu_si256(
                    sums.as_mut_ptr().add(i).cast::<__m256i>(),
                    _mm256_add_epi32(acc, shifted),
                );
            }
            i += 8;
        }
        if i < len {
            scalar::add_weighted_pair_shifted_i16(
                &mut sums[i..],
                &a[i..],
                scale_a,
                &b[i..],
                scale_b,
                shift,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_shifted_i16_slices(sums: &mut [i32], row: &[i16], shift: u32) {
        let len = sums.len();
        let vshift = _mm_cvtsi32_si128(shift.cast_signed());
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let w =
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(row.as_ptr().add(i).cast::<__m128i>()));
                let shifted = _mm256_sll_epi32(w, vshift);
                let acc = _mm256_loadu_si256(sums.as_ptr().add(i).cast::<__m256i>());
                _mm256_storeu_si256(
                    sums.as_mut_ptr().add(i).cast::<__m256i>(),
                    _mm256_add_epi32(acc, shifted),
                );
            }
            i += 8;
        }
        if i < len {
            scalar::add_shifted_i16_slices(&mut sums[i..], &row[i..], shift);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn combine_common_history(
        out: &mut [i32],
        common: &[i16],
        history: &[i32],
        shift: u32,
        common_shift: u32,
    ) {
        let len = out.len();
        let vshift = _mm_cvtsi32_si128(shift.cast_signed());
        let common_sh = _mm_cvtsi32_si128(common_shift.cast_signed());
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let o = _mm256_sll_epi32(
                    _mm256_loadu_si256(out.as_ptr().add(i).cast::<__m256i>()),
                    vshift,
                );
                let c = _mm256_sll_epi32(
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(
                        common.as_ptr().add(i).cast::<__m128i>(),
                    )),
                    common_sh,
                );
                let h = _mm256_loadu_si256(history.as_ptr().add(i).cast::<__m256i>());
                _mm256_storeu_si256(
                    out.as_mut_ptr().add(i).cast::<__m256i>(),
                    _mm256_add_epi32(_mm256_add_epi32(o, c), h),
                );
            }
            i += 8;
        }
        if i < len {
            scalar::combine_common_history(
                &mut out[i..],
                &common[i..],
                &history[i..],
                shift,
                common_shift,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_rows_i16(out: &mut [i32], entries: &[(usize, i16)], weights: &[i16]) {
        let width = out.len();
        let mut part = 0;
        while part + 16 <= width {
            unsafe {
                let mut a0 = _mm256_loadu_si256(out.as_ptr().add(part).cast::<__m256i>());
                let mut a1 = _mm256_loadu_si256(out.as_ptr().add(part + 8).cast::<__m256i>());
                for &(offset, value) in entries {
                    let v = _mm256_set1_epi32(i32::from(value));
                    let w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                        weights.as_ptr().add(offset + part).cast::<__m128i>(),
                    ));
                    let w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                        weights.as_ptr().add(offset + part + 8).cast::<__m128i>(),
                    ));
                    a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(w0, v));
                    a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(w1, v));
                }
                _mm256_storeu_si256(out.as_mut_ptr().add(part).cast::<__m256i>(), a0);
                _mm256_storeu_si256(out.as_mut_ptr().add(part + 8).cast::<__m256i>(), a1);
            }
            part += 16;
        }
        if part + 8 <= width {
            unsafe {
                let mut a0 = _mm256_loadu_si256(out.as_ptr().add(part).cast::<__m256i>());
                for &(offset, value) in entries {
                    let v = _mm256_set1_epi32(i32::from(value));
                    let w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                        weights.as_ptr().add(offset + part).cast::<__m128i>(),
                    ));
                    a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(w0, v));
                }
                _mm256_storeu_si256(out.as_mut_ptr().add(part).cast::<__m256i>(), a0);
            }
            part += 8;
        }
        if part < width {
            scalar::add_rows_i16_cols(out, entries, weights, width, part);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_i32_slices(sums: &mut [i32], steps: &[i32]) {
        let len = sums.len();
        let mut i = 0;
        while i + 8 <= len {
            unsafe {
                let a = _mm256_loadu_si256(sums.as_ptr().add(i).cast::<__m256i>());
                let b = _mm256_loadu_si256(steps.as_ptr().add(i).cast::<__m256i>());
                _mm256_storeu_si256(
                    sums.as_mut_ptr().add(i).cast::<__m256i>(),
                    _mm256_add_epi32(a, b),
                );
            }
            i += 8;
        }
        if i < len {
            scalar::add_i32_slices(&mut sums[i..], &steps[i..]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sat_add_i16_slices(sums: &mut [i16], steps: &[i16]) {
        let len = sums.len();
        let mut i = 0;
        while i + 16 <= len {
            unsafe {
                let a = _mm256_loadu_si256(sums.as_ptr().add(i).cast::<__m256i>());
                let b = _mm256_loadu_si256(steps.as_ptr().add(i).cast::<__m256i>());
                _mm256_storeu_si256(
                    sums.as_mut_ptr().add(i).cast::<__m256i>(),
                    _mm256_adds_epi16(a, b),
                );
            }
            i += 16;
        }
        if i < len {
            scalar::sat_add_i16_slices(&mut sums[i..], &steps[i..]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn spread_out_64(sums: &mut [i32; 64], weights: &[i16; 64], scale: i32) {
        let v_scale = _mm256_set1_epi32(scale);
        let mut i = 0;
        while i < 64 {
            unsafe {
                let w = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                    weights.as_ptr().add(i).cast::<__m128i>(),
                ));
                let acc = _mm256_loadu_si256(sums.as_ptr().add(i).cast::<__m256i>());
                let next = _mm256_add_epi32(acc, _mm256_mullo_epi32(w, v_scale));
                _mm256_storeu_si256(sums.as_mut_ptr().add(i).cast::<__m256i>(), next);
            }
            i += 8;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn apply_facts_64(
        sums: &mut [i32; 64],
        entries: &[(u16, i16)],
        rows: &[[i16; 64]],
    ) {
        let mut part = 0;
        while part < 64 {
            unsafe {
                let mut a0 = _mm256_loadu_si256(sums.as_ptr().add(part).cast::<__m256i>());
                let mut a1 = _mm256_loadu_si256(sums.as_ptr().add(part + 8).cast::<__m256i>());
                for &(row_idx, value) in entries {
                    if let Some(row) = rows.get(usize::from(row_idx)) {
                        let v_val = _mm256_set1_epi32(i32::from(value));
                        let w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                            row.as_ptr().add(part).cast::<__m128i>(),
                        ));
                        let w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                            row.as_ptr().add(part + 8).cast::<__m128i>(),
                        ));
                        a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(w0, v_val));
                        a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(w1, v_val));
                    }
                }
                _mm256_storeu_si256(sums.as_mut_ptr().add(part).cast::<__m256i>(), a0);
                _mm256_storeu_si256(sums.as_mut_ptr().add(part + 8).cast::<__m256i>(), a1);
            }
            part += 16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn i8_clamped32(&mut self) -> i8 {
            ((self.next() % 65) as i8) - 32
        }

        fn i16(&mut self) -> i16 {
            self.next() as i16
        }

        fn i32(&mut self) -> i32 {
            self.next() as i32
        }
    }

    #[test]
    fn differential_add_live_i8_matches_scalar_bit_exact() {
        let mut rng = Rng(0x99aa_bbcc_ddee_ff01);
        for width in [0, 1, 7, 8, 15, 16, 24, 32, 48, 64, 128, 256] {
            let rows = 64usize;
            let weights: Vec<i8> = (0..rows * width).map(|_| rng.i8_clamped32()).collect();
            let mut active: Vec<u8> = (0..rows).map(|_| (rng.next() & 0xff) as u8).collect();
            for (idx, val) in [0u8, 1, 127, 128, 255].into_iter().enumerate() {
                active[idx] = val;
            }
            for live_count in [0usize, 1, 2, 3, 4, 5, 7, 8, 19, 64] {
                let live: Vec<u16> = (0..live_count).map(|k| ((k * 7) % rows) as u16).collect();
                let init: Vec<i32> = (0..width).map(|_| rng.i32()).collect();
                let mut got = init.clone();
                let mut want = init;
                add_live_i8(&mut got, &active, &live, &weights);
                scalar::add_live_i8(&mut want, &active, &live, &weights);
                assert_eq!(got, want);
            }
            if width > 0 {
                let oob_live = [0u16, 63, 64, 500];
                let mut got = vec![10i32; width];
                let mut want = got.clone();
                add_live_i8(&mut got, &active, &oob_live, &weights);
                scalar::add_live_i8(&mut want, &active, &oob_live, &weights);
                assert_eq!(got, want);
            }
        }

        let boundary_weights = vec![32i8; 4 * 32];
        let boundary_active = [255u8; 4];
        let mut got = vec![0i32; 32];
        let mut want = vec![0i32; 32];
        add_live_i8(&mut got, &boundary_active, &[0, 1, 2, 3], &boundary_weights);
        scalar::add_live_i8(
            &mut want,
            &boundary_active,
            &[0, 1, 2, 3],
            &boundary_weights,
        );
        assert_eq!(got, want);
        assert_eq!(got[0], 4 * 255 * 32);

        let neg_weights = vec![-32i8; 4 * 32];
        let mut got_neg = vec![0i32; 32];
        let mut want_neg = vec![0i32; 32];
        add_live_i8(&mut got_neg, &boundary_active, &[0, 1, 2, 3], &neg_weights);
        scalar::add_live_i8(&mut want_neg, &boundary_active, &[0, 1, 2, 3], &neg_weights);
        assert_eq!(got_neg, want_neg);
        assert_eq!(got_neg[0], -4 * 255 * 32);
    }

    #[test]
    fn differential_refresh_active_live_matches_scalar_bit_exact() {
        let mut rng = Rng(0x4242_1337_abcd_ef01);
        let edges = [
            i32::MIN,
            i32::MIN + 1,
            -1 << 20,
            -8193,
            -8192,
            -1,
            0,
            1,
            8191,
            8192,
            8193,
            127 << 14,
            128 << 14,
            255 << 14,
            256 << 14,
            i32::MAX - 8193,
            i32::MAX - 8192,
            i32::MAX - 8191,
            i32::MAX - 1,
            i32::MAX,
        ];
        for len in [0, 1, 7, 8, 15, 16, 17, 31, 32, 48, 64, 128, 256, 513] {
            let mut hidden: Vec<i32> = (0..len)
                .map(|i| {
                    if i < edges.len() {
                        edges[i]
                    } else if rng.next().is_multiple_of(3) {
                        0
                    } else if rng.next().is_multiple_of(2) {
                        ((rng.next() % (300 << 14)) as i32) - (20 << 14)
                    } else {
                        rng.i32()
                    }
                })
                .collect();
            for _ in 0..4 {
                let mut got_active = vec![0xaa; len];
                let mut want_active = vec![0xaa; len];
                let mut got_live = vec![999u16; 5];
                let mut want_live = Vec::new();
                refresh_active_live(&hidden, &mut got_active, &mut got_live);
                scalar::refresh_active_live_from(&hidden, &mut want_active, &mut want_live, 0);
                assert_eq!(got_active, want_active);
                assert_eq!(got_live, want_live);
                for v in &mut hidden {
                    *v = v.wrapping_neg();
                }
            }
        }
    }

    #[test]
    fn differential_shifted_and_combine_kernels_match_scalar_bit_exact() {
        let mut rng = Rng(0x7654_3210_fedc_ba98);
        for len in [0, 1, 7, 8, 15, 16, 32, 48, 64, 128, 256] {
            let a: Vec<i16> = (0..len).map(|_| rng.i16()).collect();
            let b: Vec<i16> = (0..len).map(|_| rng.i16()).collect();
            let hist: Vec<i32> = (0..len).map(|_| rng.i32()).collect();
            let init: Vec<i32> = (0..len).map(|_| rng.i32()).collect();

            for shift in [0u32, 1, 4, 8, 11, 12, 20, 31] {
                let scale_a = rng.i32();
                let scale_b = rng.i32();
                let mut got = init.clone();
                let mut want = init.clone();
                add_weighted_pair_shifted_i16(&mut got, &a, scale_a, &b, scale_b, shift);
                scalar::add_weighted_pair_shifted_i16(&mut want, &a, scale_a, &b, scale_b, shift);
                assert_eq!(got, want);

                let mut got_s = init.clone();
                let mut want_s = init.clone();
                add_shifted_i16_slices(&mut got_s, &a, shift);
                scalar::add_shifted_i16_slices(&mut want_s, &a, shift);
                assert_eq!(got_s, want_s);

                let mut got_c = init.clone();
                let mut want_c = init.clone();
                combine_common_history(&mut got_c, &a, &hist, shift, 11);
                scalar::combine_common_history(&mut want_c, &a, &hist, shift, 11);
                assert_eq!(got_c, want_c);
            }
        }
    }

    #[test]
    fn differential_add_rows_i16_matches_scalar_bit_exact() {
        let mut rng = Rng(0x1122_3344_5566_7788);
        for width in [0, 1, 7, 8, 15, 16, 24, 32, 48, 64, 128, 256] {
            let weights: Vec<i16> = (0..40 * width.max(1)).map(|_| rng.i16()).collect();
            let entries: Vec<(usize, i16)> = (0..35)
                .map(|k| ((k % 32) * width, rng.i16()))
                .chain([(0, i16::MIN), (width, i16::MAX)])
                .collect();
            let init: Vec<i32> = (0..width).map(|_| rng.i32()).collect();
            let mut got = init.clone();
            let mut want = init;
            add_rows_i16(&mut got, &entries, &weights);
            scalar::add_rows_i16(&mut want, &entries, &weights);
            assert_eq!(got, want);

            if width > 0 {
                let oob = [(0, 12i16), (weights.len(), 7), (usize::MAX, 3)];
                let mut got_oob = vec![5i32; width];
                let mut want_oob = got_oob.clone();
                add_rows_i16(&mut got_oob, &oob, &weights);
                scalar::add_rows_i16(&mut want_oob, &oob, &weights);
                assert_eq!(got_oob, want_oob);
            }
        }
    }

    #[test]
    fn differential_add_and_sat_add_match_scalar_bit_exact() {
        let mut rng = Rng(0x1357_2468_ace0_bdf1);
        for len in [0, 1, 7, 8, 15, 16, 24, 32, 64, 128] {
            let mut got32: Vec<i32> = (0..len).map(|_| rng.i32()).collect();
            let mut want32 = got32.clone();
            let steps32: Vec<i32> = (0..len).map(|_| rng.i32()).collect();
            add_i32_slices(&mut got32, &steps32);
            scalar::add_i32_slices(&mut want32, &steps32);
            assert_eq!(got32, want32);

            let mut got16: Vec<i16> = (0..len).map(|_| rng.i16()).collect();
            let mut want16 = got16.clone();
            let steps16: Vec<i16> = (0..len).map(|_| rng.i16()).collect();
            sat_add_i16_slices(&mut got16, &steps16);
            scalar::sat_add_i16_slices(&mut want16, &steps16);
            assert_eq!(got16, want16);
        }
    }

    #[test]
    fn differential_spread_out_and_apply_facts_match_scalar_bit_exact() {
        let mut rng = Rng(0xfeed_face_cafe_babe);
        let rows: Vec<[i16; 64]> = (0..448)
            .map(|_| std::array::from_fn(|_| rng.i16()))
            .collect();
        for _ in 0..32 {
            let mut got: [i32; 64] = std::array::from_fn(|_| rng.i32());
            let mut want = got;
            let weights: [i16; 64] = std::array::from_fn(|_| rng.i16());
            let scale = rng.i32();
            spread_out_64(&mut got, &weights, scale);
            scalar::spread_out_64(&mut want, &weights, scale);
            assert_eq!(got, want);

            let entries: Vec<(u16, i16)> = (0..120)
                .map(|_| ((rng.next() % 448) as u16, rng.i16()))
                .collect();
            apply_facts_64(&mut got, &entries, &rows);
            scalar::apply_facts_64(&mut want, &entries, &rows);
            assert_eq!(got, want);
        }
    }
}
