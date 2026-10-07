//! Mask filter kernels: fused gather passes driven by an f64 mask
//! (non-zero = keep) or a bool mask (true = keep).

use rayon::prelude::*;

/// Fast parallel unrolled filtering by f64 mask (non-zero = keep)
#[inline]
pub fn fast_filter_f64_mask(src: &[f64], mask: &[f64]) -> Vec<f64> {
    let n = src.len();
    if n >= 250_000 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (n + num_threads - 1) / num_threads;
        let chunks: Vec<Vec<f64>> = src.par_chunks(chunk_size)
            .zip(mask.par_chunks(chunk_size))
            .map(|(sc, mc)| {
                let len = sc.len();
                let mut out: Vec<f64> = Vec::with_capacity(len);
                let mut count = 0;
                let ptr: *mut f64 = out.as_mut_ptr();
                unsafe {
                    for i in 0..len {
                        if *mc.get_unchecked(i) != 0.0 {
                            *ptr.add(count) = *sc.get_unchecked(i);
                            count += 1;
                        }
                    }
                    out.set_len(count);
                }
                out
            })
            .collect();
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut res = Vec::with_capacity(total);
        for mut c in chunks {
            res.append(&mut c);
        }
        res
    } else {
        let mut out: Vec<f64> = Vec::with_capacity(n);
        let mut count = 0;
        let ptr: *mut f64 = out.as_mut_ptr();
        unsafe {
            for i in 0..n {
                if *mask.get_unchecked(i) != 0.0 {
                    *ptr.add(count) = *src.get_unchecked(i);
                    count += 1;
                }
            }
            out.set_len(count);
        }
        out
    }
}

/// Fast parallel unrolled filtering by boolean mask (true = keep)
#[inline]
pub fn fast_filter_bool_mask(src: &[f64], mask: &[bool]) -> Vec<f64> {
    let n = src.len();
    if n >= 250_000 {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (n + num_threads - 1) / num_threads;
        let chunks: Vec<Vec<f64>> = src.par_chunks(chunk_size)
            .zip(mask.par_chunks(chunk_size))
            .map(|(sc, mc)| {
                let len = sc.len();
                let mut out: Vec<f64> = Vec::with_capacity(len);
                let mut count = 0;
                let ptr: *mut f64 = out.as_mut_ptr();
                unsafe {
                    for i in 0..len {
                        if *mc.get_unchecked(i) {
                            *ptr.add(count) = *sc.get_unchecked(i);
                            count += 1;
                        }
                    }
                    out.set_len(count);
                }
                out
            })
            .collect();
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut res = Vec::with_capacity(total);
        for mut c in chunks {
            res.append(&mut c);
        }
        res
    } else {
        let mut out: Vec<f64> = Vec::with_capacity(n);
        let mut count = 0;
        let ptr: *mut f64 = out.as_mut_ptr();
        unsafe {
            for i in 0..n {
                if *mask.get_unchecked(i) {
                    *ptr.add(count) = *src.get_unchecked(i);
                    count += 1;
                }
            }
            out.set_len(count);
        }
        out
    }
}
