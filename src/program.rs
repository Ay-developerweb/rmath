//! Evaluator for the expressions recorded by `rmath.scalar.compile`.
//!
//! A program is a list of instructions. Instruction `i` writes register `i` and
//! may only read earlier registers. Registers hold one chunk of values, so the
//! whole expression runs in Rust with a small, fixed amount of scratch memory.

use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::vector::core::VectorStorage;
use crate::vector::{simd_trig, Vector};

const CHUNK: usize = 1024;
const PARALLEL_FROM: usize = 16 * CHUNK;

#[derive(Clone, Copy)]
enum Unary {
    Copy, Neg, Abs, Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Tanh, Asinh, Acosh, Atanh,
    Exp, Exp2, Expm1, Ln, Log2, Log10, Log1p, Sqrt, Cbrt, Floor, Ceil, Round, Trunc, Fract, Signum, Not,
}

#[derive(Clone, Copy)]
enum Binary {
    Add, Sub, Mul, Div, FloorDiv, Mod, Pow, Atan2, Hypot, ClampLow, ClampHigh,
    Lt, Le, Gt, Ge, Eq, Ne, And, Or,
}

enum Instruction {
    Input(usize),
    Const(f64),
    Unary(Unary, usize),
    Binary(Binary, usize, usize),
    /// Condition, value if it is non-zero, value otherwise.
    Select(usize, usize, usize),
}

fn unary_from(name: &str) -> Option<Unary> {
    use Unary::*;
    Some(match name {
        "copy" => Copy, "neg" => Neg, "abs" => Abs, "sin" => Sin, "cos" => Cos, "tan" => Tan,
        "asin" => Asin, "acos" => Acos, "atan" => Atan, "sinh" => Sinh, "cosh" => Cosh,
        "tanh" => Tanh, "asinh" => Asinh, "acosh" => Acosh, "atanh" => Atanh, "exp" => Exp,
        "exp2" => Exp2, "expm1" => Expm1, "ln" => Ln, "log2" => Log2, "log10" => Log10,
        "log1p" => Log1p, "sqrt" => Sqrt, "cbrt" => Cbrt, "floor" => Floor, "ceil" => Ceil,
        "round" => Round, "trunc" => Trunc, "fract" => Fract, "signum" => Signum, "not" => Not,
        _ => return None,
    })
}

fn binary_from(name: &str) -> Option<Binary> {
    use Binary::*;
    Some(match name {
        "add" => Add, "sub" => Sub, "mul" => Mul, "div" => Div, "floordiv" => FloorDiv,
        "mod" => Mod, "pow" => Pow, "atan2" => Atan2, "hypot" => Hypot,
        "clamp_low" => ClampLow, "clamp_high" => ClampHigh,
        "lt" => Lt, "le" => Le, "gt" => Gt, "ge" => Ge, "eq" => Eq, "ne" => Ne,
        "and" => And, "or" => Or,
        _ => return None,
    })
}

fn parse(program: Vec<(String, usize, usize, usize, f64)>, inputs: usize) -> PyResult<Vec<Instruction>> {
    let bad = || PyValueError::new_err("invalid compiled program");
    let mut out = Vec::with_capacity(program.len());
    for (i, (name, a, b, c, value)) in program.into_iter().enumerate() {
        out.push(match name.as_str() {
            "input" if a < inputs => Instruction::Input(a),
            "const" => Instruction::Const(value),
            "select" if a < i && b < i && c < i => Instruction::Select(a, b, c),
            other => {
                if let Some(op) = unary_from(other).filter(|_| a < i) {
                    Instruction::Unary(op, a)
                } else if let Some(op) = binary_from(other).filter(|_| a < i && b < i) {
                    Instruction::Binary(op, a, b)
                } else {
                    return Err(bad());
                }
            }
        });
    }
    if out.is_empty() {
        return Err(bad());
    }
    Ok(out)
}

#[inline]
fn map1(out: &mut [f64], a: &[f64], f: impl Fn(f64) -> f64) {
    for (o, &x) in out.iter_mut().zip(a) {
        *o = f(x);
    }
}

#[inline]
fn map2(out: &mut [f64], a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = f(x, y);
    }
}

/// Conditions are stored as 1.0 (true) and 0.0 (false).
#[inline]
fn truth(value: bool) -> f64 {
    if value { 1.0 } else { 0.0 }
}

fn unary(op: Unary, out: &mut [f64], a: &[f64]) {
    use Unary::*;
    match op {
        Copy => out.copy_from_slice(&a[..out.len()]),
        Neg => map1(out, a, |x| -x),
        Abs => map1(out, a, f64::abs),
        // The same vectorised kernels that the `Vector` methods use.
        Sin => simd_trig::sin_batch(&a[..out.len()], out),
        Cos => simd_trig::cos_batch(&a[..out.len()], out),
        Tan => map1(out, a, f64::tan),
        Asin => map1(out, a, f64::asin),
        Acos => map1(out, a, f64::acos),
        Atan => map1(out, a, f64::atan),
        Sinh => map1(out, a, f64::sinh),
        Cosh => map1(out, a, f64::cosh),
        Tanh => simd_trig::tanh_batch(&a[..out.len()], out),
        Asinh => map1(out, a, f64::asinh),
        Acosh => map1(out, a, f64::acosh),
        Atanh => map1(out, a, f64::atanh),
        Exp => simd_trig::exp_batch(&a[..out.len()], out),
        Exp2 => map1(out, a, f64::exp2),
        Expm1 => map1(out, a, f64::exp_m1),
        Ln => simd_trig::log_batch(&a[..out.len()], out),
        Log2 => map1(out, a, f64::log2),
        Log10 => map1(out, a, f64::log10),
        Log1p => map1(out, a, f64::ln_1p),
        Sqrt => map1(out, a, f64::sqrt),
        Cbrt => map1(out, a, f64::cbrt),
        Floor => map1(out, a, f64::floor),
        Ceil => map1(out, a, f64::ceil),
        Round => map1(out, a, f64::round),
        Trunc => map1(out, a, f64::trunc),
        Fract => map1(out, a, f64::fract),
        Signum => map1(out, a, f64::signum),
        Not => map1(out, a, |x| truth(x == 0.0)),
    }
}

/// Python's `%`: the result takes the sign of the divisor.
#[inline]
fn python_mod(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r }
}

/// Python's `//`. `(a / b).floor()` is off by one for cases such as `2.0 // 0.1`.
#[inline]
fn python_floordiv(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return a / b;
    }
    let r = a % b;
    let mut quotient = (a - r) / b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) {
        quotient -= 1.0;
    }
    let floored = quotient.floor();
    if quotient - floored > 0.5 { floored + 1.0 } else { floored }
}

fn binary(op: Binary, out: &mut [f64], a: &[f64], b: &[f64]) {
    use Binary::*;
    match op {
        Add => map2(out, a, b, |x, y| x + y),
        Sub => map2(out, a, b, |x, y| x - y),
        Mul => map2(out, a, b, |x, y| x * y),
        Div => map2(out, a, b, |x, y| x / y),
        FloorDiv => map2(out, a, b, python_floordiv),
        Mod => map2(out, a, b, python_mod),
        Pow => map2(out, a, b, f64::powf),
        Atan2 => map2(out, a, b, f64::atan2),
        Hypot => map2(out, a, b, f64::hypot),
        // NumPy's clip rules: NaN stays NaN, and a NaN bound gives NaN.
        ClampLow => map2(out, a, b, |x, low| if low.is_nan() || x < low { low } else { x }),
        ClampHigh => map2(out, a, b, |x, high| if high.is_nan() || x > high { high } else { x }),
        // Comparisons with NaN are false, except `!=`.
        Lt => map2(out, a, b, |x, y| truth(x < y)),
        Le => map2(out, a, b, |x, y| truth(x <= y)),
        Gt => map2(out, a, b, |x, y| truth(x > y)),
        Ge => map2(out, a, b, |x, y| truth(x >= y)),
        Eq => map2(out, a, b, |x, y| truth(x == y)),
        Ne => map2(out, a, b, |x, y| truth(x != y)),
        And => map2(out, a, b, |x, y| truth(x != 0.0 && y != 0.0)),
        Or => map2(out, a, b, |x, y| truth(x != 0.0 || y != 0.0)),
    }
}

fn run_chunk(
    program: &[Instruction],
    inputs: &[Vector],
    start: usize,
    registers: &mut [Vec<f64>],
    result: &mut [f64],
) {
    let len = result.len();
    for (i, instruction) in program.iter().enumerate() {
        let (done, rest) = registers.split_at_mut(i);
        let out = &mut rest[0][..len];
        match *instruction {
            Instruction::Input(n) => inputs[n].with_slice(|s| out.copy_from_slice(&s[start..start + len])),
            Instruction::Const(value) => out.fill(value),
            Instruction::Unary(op, a) => unary(op, out, &done[a][..len]),
            Instruction::Binary(op, a, b) => binary(op, out, &done[a][..len], &done[b][..len]),
            Instruction::Select(c, a, b) => {
                let branches = done[a][..len].iter().zip(&done[b][..len]);
                for ((o, &condition), (&x, &y)) in out.iter_mut().zip(&done[c][..len]).zip(branches) {
                    *o = if condition != 0.0 { x } else { y };
                }
            }
        }
    }
    result.copy_from_slice(&registers[program.len() - 1][..len]);
}

#[pyfunction]
pub(crate) fn _eval_program(
    py: Python<'_>,
    program: Vec<(String, usize, usize, usize, f64)>,
    inputs: Vec<PyRef<'_, Vector>>,
    length: usize,
) -> PyResult<Vector> {
    let program = parse(program, inputs.len())?;
    crate::alloc::check_fits::<f64>(length)?;
    let mut data = Vec::with_capacity(inputs.len());
    for input in &inputs {
        if input.len_internal() != length {
            return Err(PyValueError::new_err("all inputs must have the same length"));
        }
        if length > crate::vector::core::SAFE_ALLOC_LIMIT {
            return Err(PyMemoryError::new_err(format!("cannot allocate {} elements", length)));
        }
        // Stored vectors are shared, not copied. Lazy ones are materialised once.
        data.push(match input.storage {
            VectorStorage::Heap(_) | VectorStorage::Inline(..) => (**input).clone(),
            _ => input.with_slice(|s| Vector::new(s.to_vec())),
        });
    }
    let result = py.allow_threads(move || {
        let registers = || vec![vec![0.0_f64; CHUNK]; program.len()];
        let mut result = vec![0.0_f64; length];
        if length >= PARALLEL_FROM {
            result.par_chunks_mut(CHUNK).enumerate().for_each_init(registers, |regs, (c, out)| {
                run_chunk(&program, &data, c * CHUNK, regs, out)
            });
        } else {
            let mut regs = registers();
            for (c, out) in result.chunks_mut(CHUNK).enumerate() {
                run_chunk(&program, &data, c * CHUNK, &mut regs, out);
            }
        }
        result
    });
    Ok(Vector::new(result))
}
