//! Student's t tail probability and quantile.
//!
//! statrs loses digits in the CDF for large degrees of freedom, and its inverse
//! hangs or returns wrong values there and in the far tails.

use statrs::distribution::{ContinuousCDF, Normal};

/// Above this the normal distribution plus its expansion in 1/v is used for the
/// centre, where the continued fraction is ill-conditioned (1 - x is tiny).
const EXPANSION_LIMIT: f64 = 1e5;
/// Above this the expansion is used everywhere.
const NORMAL_LIMIT: f64 = 1e10;

/// ln B(a, 1/2)
fn ln_beta_half(a: f64) -> f64 {
    let ln_sqrt_pi = 0.5 * std::f64::consts::PI.ln();
    if a > 100.0 {
        // Asymptotic ln Γ(a+1/2) - ln Γ(a): subtracting two large lgammas loses digits.
        ln_sqrt_pi - (0.5 * a.ln() - 1.0 / (8.0 * a) + 1.0 / (192.0 * a * a * a))
    } else {
        libm::lgamma(a) + ln_sqrt_pi - libm::lgamma(a + 0.5)
    }
}

/// Continued fraction for the incomplete beta function (modified Lentz).
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let guard = |v: f64| if v.abs() < TINY { TINY } else { v };
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 / guard(1.0 - qab * x / qap);
    let mut h = d;
    for i in 1..=100_000 {
        let m = i as f64;
        let m2 = 2.0 * m;
        let terms = [
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ];
        let mut del = 1.0;
        for aa in terms {
            d = 1.0 / guard(1.0 + aa * d);
            c = guard(1.0 + aa / c);
            del = d * c;
            h *= del;
        }
        if (del - 1.0).abs() <= 3e-16 {
            break;
        }
    }
    h
}

/// Normal tail with the first two correction terms in 1/v.
fn expanded_tail(t: f64, v: f64) -> f64 {
    let normal = 0.5 * libm::erfc(t / std::f64::consts::SQRT_2);
    let density = (-0.5 * t * t).exp() / (2.0 * std::f64::consts::PI).sqrt();
    if density == 0.0 {
        return normal;
    }
    let t2 = t * t;
    let first = (t2 + 1.0) / (4.0 * v);
    let second = (((3.0 * t2 - 7.0) * t2 - 5.0) * t2 - 3.0) / (96.0 * v * v);
    normal + density * t * (first + second)
}

/// P(T > t) for t >= 0 and `v` degrees of freedom.
fn tail(t: f64, v: f64) -> f64 {
    if t == 0.0 {
        return 0.5;
    }
    if t.is_infinite() {
        return 0.0;
    }
    if v > NORMAL_LIMIT || (v > EXPANSION_LIMIT && t < 10.0) {
        return expanded_tail(t, v);
    }
    // x = v / (v + t²) and y = 1 - x, both computed without cancellation.
    let r = t / v.sqrt();
    let r2 = r * r;
    let (ln_x, ln_y) = if r2.is_infinite() {
        (v.ln() - 2.0 * t.ln(), 0.0)
    } else if r2 > 0.0 {
        (-r2.ln_1p(), -(1.0 / r2).ln_1p())
    } else {
        (0.0, 2.0 * r.ln())
    };
    let (x, y) = (ln_x.exp(), ln_y.exp());
    let (a, b) = (0.5 * v, 0.5);
    let front = (a * ln_x + b * ln_y - ln_beta_half(a)).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        0.5 * front * beta_cf(a, b, x) / a
    } else {
        0.5 * (1.0 - front * beta_cf(b, a, y) / b)
    }
}

/// CDF of the standard t distribution.
pub(crate) fn cdf(t: f64, v: f64) -> f64 {
    if t.is_nan() {
        return f64::NAN;
    }
    if v.is_infinite() {
        return 0.5 * libm::erfc(-t / std::f64::consts::SQRT_2);
    }
    if t > 0.0 {
        1.0 - tail(t, v)
    } else {
        tail(-t, v)
    }
}

/// The `t >= 0` with P(T > t) = p, for 0 < p <= 0.5.
fn upper_quantile(p: f64, v: f64) -> f64 {
    if p == 0.5 {
        return 0.0;
    }
    if v > NORMAL_LIMIT {
        let x = -Normal::standard().inverse_cdf(p);
        return if v.is_infinite() { x } else { x + (x * x * x + x) / (4.0 * v) };
    }
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    while tail(hi, v) > p {
        lo = hi;
        hi *= 2.0;
        if hi.is_infinite() {
            return hi;
        }
    }
    // Bisect to adjacent floats; geometric steps while the bracket spans magnitudes.
    for _ in 0..2000 {
        let mid = if lo > 0.0 && hi > 2.0 * lo {
            lo.sqrt() * hi.sqrt()
        } else {
            lo + 0.5 * (hi - lo)
        };
        if mid <= lo || mid >= hi {
            break;
        }
        if tail(mid, v) > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Quantile of the standard t distribution for q in [0, 1].
pub(crate) fn quantile(q: f64, v: f64) -> f64 {
    if q.is_nan() {
        f64::NAN
    } else if q == 0.0 {
        f64::NEG_INFINITY
    } else if q == 1.0 {
        f64::INFINITY
    } else if q < 0.5 {
        -upper_quantile(q, v)
    } else {
        upper_quantile(1.0 - q, v)
    }
}
