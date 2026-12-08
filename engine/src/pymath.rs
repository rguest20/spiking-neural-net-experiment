//! Floating point helpers that reproduce CPython semantics exactly.

/// `max(a, b)`: keep the first argument unless the second is strictly greater.
#[inline]
pub fn pmax(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// `min(a, b)`: keep the first argument unless the second is strictly smaller.
#[inline]
pub fn pmin(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `float ** int` and `float ** float` both call the C library `pow`.
#[inline]
pub fn ppow(base: f64, exponent: f64) -> f64 {
    base.powf(exponent)
}

/// CPython 3.12+ `sum()` of floats, which uses Neumaier compensated summation.
pub struct PySum {
    total: f64,
    compensation: f64,
}

impl PySum {
    pub fn new() -> Self {
        PySum { total: 0.0, compensation: 0.0 }
    }

    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.total + x;
        if self.total.abs() >= x.abs() {
            self.compensation += (self.total - t) + x;
        } else {
            self.compensation += (x - t) + self.total;
        }
        self.total = t;
    }

    pub fn value(&self) -> f64 {
        if self.compensation != 0.0 && self.compensation.is_finite() {
            self.total + self.compensation
        } else {
            self.total
        }
    }
}

pub fn psum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    let mut sum = PySum::new();
    for value in values {
        sum.add(value);
    }
    sum.value()
}

/// `math.isclose(a, b, abs_tol=abs_tol)` with the default relative tolerance.
pub fn isclose(a: f64, b: f64, abs_tol: f64) -> bool {
    if a == b {
        return true;
    }
    if a.is_infinite() || b.is_infinite() {
        return false;
    }
    let rel_tol = 1e-9;
    let diff = (b - a).abs();
    diff <= (rel_tol * b).abs() || diff <= (rel_tol * a).abs() || diff <= abs_tol
}
