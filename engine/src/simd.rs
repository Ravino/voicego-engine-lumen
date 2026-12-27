//! Small SIMD kernels with runtime dispatch: AVX2 -> SSE2 -> scalar on
//! x86_64, NEON -> scalar on aarch64.  Used by WSOLA search, energy and
//! overlap-add normalization.

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

#[inline]
pub fn dot_i16_scalar(a: &[i16], b: &[i16]) -> i64 {
    let n = a.len().min(b.len());
    let mut s = 0i64;
    for i in 0..n {
        s += a[i] as i64 * b[i] as i64;
    }
    s
}

#[inline]
pub fn energy_f32_scalar(a: &[f32]) -> f32 {
    dot_f32_scalar(a, a)
}

#[inline]
pub fn axpy_scalar(dst: &mut [f32], src: &[f32], w: &[f32]) {
    let n = dst.len().min(src.len()).min(w.len());
    for i in 0..n {
        dst[i] += src[i] * w[i];
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
            i += 8;
        }
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        let mut s: f32 = tmp.iter().sum();
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn dot_f32_sse2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = _mm_setzero_ps();
        let mut i = 0usize;
        while i + 4 <= n {
            let va = _mm_loadu_ps(a.as_ptr().add(i));
            let vb = _mm_loadu_ps(b.as_ptr().add(i));
            acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
            i += 4;
        }
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), acc);
        let mut s: f32 = tmp.iter().sum();
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i16_avx2(a: &[i16], b: &[i16]) -> i64 {
        let n = a.len().min(b.len());
        let mut acc = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 16 <= n {
            let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
            let prod = _mm256_madd_epi16(va, vb); // 8 x i32 pair sums
            acc = _mm256_add_epi32(acc, prod);
            i += 16;
        }
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        let mut s: i64 = tmp.iter().map(|&x| x as i64).sum();
        while i < n {
            s += a[i] as i64 * b[i] as i64;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn dot_i16_sse2(a: &[i16], b: &[i16]) -> i64 {
        let n = a.len().min(b.len());
        let mut acc = _mm_setzero_si128();
        let mut i = 0usize;
        while i + 8 <= n {
            let va = _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
            let vb = _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i);
            let prod = _mm_madd_epi16(va, vb);
            acc = _mm_add_epi32(acc, prod);
            i += 8;
        }
        let mut tmp = [0i32; 4];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, acc);
        let mut s: i64 = tmp.iter().map(|&x| x as i64).sum();
        while i < n {
            s += a[i] as i64 * b[i] as i64;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], w: &[f32]) {
        let n = dst.len().min(src.len()).min(w.len());
        let mut i = 0usize;
        while i + 8 <= n {
            let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
            let vs = _mm256_loadu_ps(src.as_ptr().add(i));
            let vw = _mm256_loadu_ps(w.as_ptr().add(i));
            let r = _mm256_add_ps(vd, _mm256_mul_ps(vs, vw));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), r);
            i += 8;
        }
        while i < n {
            dst[i] += src[i] * w[i];
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn axpy_sse2(dst: &mut [f32], src: &[f32], w: &[f32]) {
        let n = dst.len().min(src.len()).min(w.len());
        let mut i = 0usize;
        while i + 4 <= n {
            let vd = _mm_loadu_ps(dst.as_ptr().add(i));
            let vs = _mm_loadu_ps(src.as_ptr().add(i));
            let vw = _mm_loadu_ps(w.as_ptr().add(i));
            let r = _mm_add_ps(vd, _mm_mul_ps(vs, vw));
            _mm_storeu_ps(dst.as_mut_ptr().add(i), r);
            i += 4;
        }
        while i < n {
            dst[i] += src[i] * w[i];
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            acc = vfmaq_f32(acc, va, vb);
            i += 4;
        }
        let mut s = vaddvq_f32(acc);
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_i16_neon(a: &[i16], b: &[i16]) -> i64 {
        let n = a.len().min(b.len());
        let mut acc = vdupq_n_s64(0);
        let mut i = 0usize;
        while i + 4 <= n {
            let va = vld1_s16(a.as_ptr().add(i));
            let vb = vld1_s16(b.as_ptr().add(i));
            let prod = vmull_s16(va, vb);
            // Pairwise add-long the four i32 products into two i64 lanes so
            // accumulation matches the scalar i64 loop without overflow.
            acc = vaddq_s64(acc, vpaddlq_s32(prod));
            i += 4;
        }
        let mut s: i64 = vaddvq_s64(acc);
        while i < n {
            s += a[i] as i64 * b[i] as i64;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_neon(dst: &mut [f32], src: &[f32], w: &[f32]) {
        let n = dst.len().min(src.len()).min(w.len());
        let mut i = 0usize;
        while i + 4 <= n {
            let vd = vld1q_f32(dst.as_ptr().add(i));
            let vs = vld1q_f32(src.as_ptr().add(i));
            let vw = vld1q_f32(w.as_ptr().add(i));
            let r = vfmaq_f32(vd, vs, vw);
            vst1q_f32(dst.as_mut_ptr().add(i), r);
            i += 4;
        }
        while i < n {
            dst[i] += src[i] * w[i];
            i += 1;
        }
    }
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { x86::dot_f32_avx2(a, b) };
        }
        if is_x86_feature_detected!("sse2") {
            return unsafe { x86::dot_f32_sse2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { arm::dot_f32_neon(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

pub fn dot_i16(a: &[i16], b: &[i16]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { x86::dot_i16_avx2(a, b) };
        }
        if is_x86_feature_detected!("sse2") {
            return unsafe { x86::dot_i16_sse2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { arm::dot_i16_neon(a, b) };
        }
    }
    dot_i16_scalar(a, b)
}

pub fn axpy(dst: &mut [f32], src: &[f32], w: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { x86::axpy_avx2(dst, src, w) };
            return;
        }
        if is_x86_feature_detected!("sse2") {
            unsafe { x86::axpy_sse2(dst, src, w) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { arm::axpy_neon(dst, src, w) };
            return;
        }
    }
    axpy_scalar(dst, src, w)
}

pub fn energy_f32(a: &[f32]) -> f32 {
    dot_f32(a, a)
}

pub fn backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return "avx2";
        }
        if is_x86_feature_detected!("sse2") {
            return "sse2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "neon";
        }
    }
    "scalar"
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simd_matches_scalar() {
        let n = 1037;
        let a: Vec<f32> = (0..n)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let b: Vec<f32> = (0..n)
            .map(|i| ((i * 53) % 97) as f32 / 40.0 - 1.2)
            .collect();
        let d = dot_f32(&a, &b);
        let ds = dot_f32_scalar(&a, &b);
        assert!((d - ds).abs() < 1e-2 * ds.abs().max(1.0), "{d} vs {ds}");
        let ai: Vec<i16> = a.iter().map(|&x| (x * 1000.0) as i16).collect();
        let bi: Vec<i16> = b.iter().map(|&x| (x * 1000.0) as i16).collect();
        assert_eq!(dot_i16(&ai, &bi), dot_i16_scalar(&ai, &bi));
        let mut dst = vec![1.0f32; n];
        let mut dst2 = dst.clone();
        let w: Vec<f32> = a.iter().map(|&x| x.abs()).collect();
        axpy(&mut dst, &b, &w);
        axpy_scalar(&mut dst2, &b, &w);
        let err = dst
            .iter()
            .zip(dst2.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-3, "axpy err {err}");
    }
}
