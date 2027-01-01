//! Adaptive, allocation-free sign computation for arbitrary expressions.
//!
//! This module is mostly internal. The public API is:
//! - [`apfp_signum!`](crate::apfp_signum) macro for computing the sign of an expression
//! - [`square`] function for use within the macro
//!
//! # Example
//! ```rust
//! use apfp::{apfp_signum, square, Coord};
//!
//! let a = Coord::new(0.0, 0.0);
//! let b = Coord::new(1.0, 0.0);
//! let c = Coord::new(0.0, 1.0);
//!
//! // Compute sign of orient2d determinant
//! let sign = apfp_signum!((a.x - c.x) * (b.y - c.y) - (a.y - c.y) * (b.x - c.x));
//! assert_eq!(sign, 1);
//!
//! // Compute sign of squared distance comparison
//! let dist = apfp_signum!(
//!     (square(a.x - c.x) + square(a.y - c.y))
//!         - (square(b.x - c.x) + square(b.y - c.y))
//! );
//! assert!(dist != 0);
//! ```

use crate::expansion::{fast_two_sum, two_product, two_sum};

const U: f64 = 0.5 * f64::EPSILON;

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct Scalar(pub f64);

#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

// Error analysis shared by the fast and double-double stages
//
// Both stages compute an approximation `v` of the exact value `x` of every
// subexpression. Alongside it, the fast stage computes a magnitude `m` with
// `|v| <= m` and `|v - x| <= n * u * m` to first order, where `n` is
// `OperationCount::OPERATION_COUNT`:
//
// - Leaf: `v` is exact, so `m = |v|` and `n = 0`.
// - Sum or difference of two leaves: one rounding of `v`, so `m = |v|`, `n = 1`.
// - Other sums and differences: the operand errors add up and the rounding is at
//   most `u * (ma + mb)`, so `m = ma + mb` and `n = 1 + max(na, nb)`.
// - Product: `|va * vb - xa * xb|` is at most `(na + nb) * u * ma * mb`, so
//   `m = ma * mb` and `n = 1 + na + nb`. Using `|va * vb|` for `m` would be
//   wrong: cancellation can make `va` tiny, or zero, while its error is not.
//
// Second-order terms, and the rounding of `m` and of the bound itself, are
// covered by one extra unit of `u` as long as `4 * n^2 * u <= 1`, which holds
// for `n` up to 2^25.
//
// None of this holds if an intermediate result overflows or underflows.

/// Factor to multiply the magnitude by to bound the error of the fast stage.
#[doc(hidden)]
#[inline(always)]
pub const fn fast_error_factor(op_count: usize) -> f64 {
    gamma_from_ops(op_count + 1)
}

/// Factor to multiply the magnitude by to bound the error of the double-double stage.
///
/// To first order, `dd_add` adds an error of at most `3 * u^2 * (|a| + |b|)`, and
/// none when both operands are plain `f64` values. `dd_mul` adds at most
/// `8 * u^2 * |a * b|`. Magnitudes and operation counts are those of the fast
/// stage, with `8 * u^2` taking the place of `u`.
#[doc(hidden)]
#[inline(always)]
pub const fn dd_error_factor(op_count: usize) -> f64 {
    8.0 * U * fast_error_factor(op_count)
}

#[doc(hidden)]
#[inline(always)]
pub const fn gamma_from_ops(op_count: usize) -> f64 {
    if op_count == 0 {
        return 0.0;
    }
    let u = 0.5 * f64::EPSILON;
    let n = op_count as f64;
    (n * u) / (1.0 - n * u)
}

#[doc(hidden)]
#[inline(always)]
pub fn dd_from(value: f64) -> Dd {
    Dd { hi: value, lo: 0.0 }
}

#[doc(hidden)]
#[inline(always)]
pub fn dd_neg(value: Dd) -> Dd {
    Dd {
        hi: -value.hi,
        lo: -value.lo,
    }
}

#[doc(hidden)]
#[inline(always)]
pub fn dd_add(lhs: Dd, rhs: Dd) -> Dd {
    let (sum, err) = two_sum(lhs.hi, rhs.hi);
    let t = lhs.lo + rhs.lo;
    let (sum2, err2) = two_sum(sum, t);
    let lo = err + err2;
    let (hi, lo2) = two_sum(sum2, lo);
    Dd { hi, lo: lo2 }
}

#[doc(hidden)]
#[inline(always)]
pub fn dd_sub(lhs: Dd, rhs: Dd) -> Dd {
    dd_add(lhs, dd_neg(rhs))
}

#[doc(hidden)]
#[inline(always)]
pub fn dd_mul(lhs: Dd, rhs: Dd) -> Dd {
    let (prod, err) = two_product(lhs.hi, rhs.hi);
    let t = lhs.hi * rhs.lo + lhs.lo * rhs.hi;
    let (sum, err2) = two_sum(prod, t);
    let lo = err + err2 + lhs.lo * rhs.lo;
    let (hi, lo2) = two_sum(sum, lo);
    Dd { hi, lo: lo2 }
}

#[doc(hidden)]
#[inline(always)]
pub fn dd_square(value: Dd) -> Dd {
    dd_mul(value, value)
}

/// Sign of `value`, or `None` if an error of up to `errbound` could change it.
#[doc(hidden)]
#[inline(always)]
pub fn dd_signum(value: Dd, errbound: f64) -> Option<i32> {
    let bound = value.lo.abs() + errbound;
    if value.hi > bound {
        Some(1)
    } else if value.hi < -bound {
        Some(-1)
    } else {
        None
    }
}

#[doc(hidden)]
pub struct Negate<T>(pub T);
#[doc(hidden)]
pub struct Square<T>(pub T);
#[doc(hidden)]
pub struct Sum<A, B>(pub A, pub B);
#[doc(hidden)]
pub struct Product<A, B>(pub A, pub B);
#[doc(hidden)]
pub struct Diff<A, B>(pub A, pub B);

/// Wraps a value for use in the `apfp_signum!` macro to compute its square.
///
/// # Example
/// ```rust
/// use apfp::{apfp_signum, square};
///
/// let x = 3.0_f64;
/// let y = 2.0_f64;
/// // Compute sign of x^2 - y^2
/// let sign = apfp_signum!(square(x) - square(y));
/// assert_eq!(sign, 1); // 9 - 4 = 5 > 0
/// ```
#[inline(always)]
pub fn square<T>(value: T) -> Square<T> {
    Square(value)
}

macro_rules! impl_ops {
    ($ty:ident) => {
        impl<A> std::ops::Add<A> for $ty {
            type Output = Sum<Self, A>;

            fn add(self, rhs: A) -> Self::Output {
                Sum(self, rhs)
            }
        }

        impl<A> std::ops::Sub<A> for $ty {
            type Output = Diff<Self, A>;

            fn sub(self, rhs: A) -> Self::Output {
                Diff(self, rhs)
            }
        }

        impl<A> std::ops::Mul<A> for $ty {
            type Output = Product<Self, A>;

            fn mul(self, rhs: A) -> Self::Output {
                Product(self, rhs)
            }
        }

        impl std::ops::Neg for $ty {
            type Output = Negate<Self>;

            fn neg(self) -> Self::Output {
                Negate(self)
            }
        }
    };
    ($ty:ident [ $($gen:ident),* ]) => {
        impl<$($gen,)* C> std::ops::Add<C> for $ty<$($gen),*> {
            type Output = Sum<Self, C>;

            fn add(self, rhs: C) -> Self::Output {
                Sum(self, rhs)
            }
        }

        impl<$($gen,)* C> std::ops::Sub<C> for $ty<$($gen),*> {
            type Output = Diff<Self, C>;

            fn sub(self, rhs: C) -> Self::Output {
                Diff(self, rhs)
            }
        }

        impl<$($gen,)* C> std::ops::Mul<C> for $ty<$($gen),*> {
            type Output = Product<Self, C>;

            fn mul(self, rhs: C) -> Self::Output {
                Product(self, rhs)
            }
        }

        impl<$($gen,)*> std::ops::Neg for $ty<$($gen),*> {
            type Output = Negate<Self>;

            fn neg(self) -> Self::Output {
                Negate(self)
            }
        }
    };
}

impl_ops!(Scalar);
impl_ops!(Negate[T]);
impl_ops!(Square[T]);
impl_ops!(Sum[A, B]);
impl_ops!(Product[A, B]);
impl_ops!(Diff[A, B]);

#[doc(hidden)]
pub trait Eval {
    fn eval(&self) -> f64;
}

#[doc(hidden)]
pub trait EvalBounded {
    fn eval_bounded(&self) -> (f64, f64);
}

/// Number of roundings that can accumulate in the value of an expression.
///
/// This is the `n` of the error analysis at the top of this module. Terms of a
/// sum are bounded separately, so a sum counts only its worst operand.
#[doc(hidden)]
pub trait OperationCount {
    const OPERATION_COUNT: usize;
}

#[doc(hidden)]
pub trait Signum {
    const MAX_LEN: usize;
    const STACK_LEN: usize;

    fn eval_exact<'a>(&self, buffer: &'a mut [f64]) -> &'a [f64];

    fn signum(&self, buffer: &mut [f64]) -> i32 {
        let expansion = self.eval_exact(buffer);
        expansion_signum(expansion)
    }
}

#[doc(hidden)]
#[inline(always)]
pub fn signum_adaptive<T: EvalBounded + OperationCount + Signum>(
    expr: T,
    buffer: &mut [f64],
) -> i32 {
    let (value, errbound) = expr.eval_bounded();
    if value > errbound {
        return 1;
    }
    if value < -errbound {
        return -1;
    }
    expr.signum(buffer)
}

#[doc(hidden)]
#[inline(always)]
pub fn signum_exact<T: Signum>(expr: T, buffer: &mut [f64]) -> i32 {
    expr.signum(buffer)
}

impl Eval for Scalar {
    fn eval(&self) -> f64 {
        self.0
    }
}

impl EvalBounded for Scalar {
    fn eval_bounded(&self) -> (f64, f64) {
        (self.0, 0.0)
    }
}

impl OperationCount for Scalar {
    const OPERATION_COUNT: usize = 0;
}

impl Signum for Scalar {
    const MAX_LEN: usize = 1;
    const STACK_LEN: usize = 1;

    fn eval_exact<'a>(&self, buffer: &'a mut [f64]) -> &'a [f64] {
        buffer[0] = self.0;
        &buffer[..1]
    }
}

impl<T: Eval> Eval for Negate<T> {
    fn eval(&self) -> f64 {
        -self.0.eval()
    }
}

impl<T: EvalBounded> EvalBounded for Negate<T> {
    fn eval_bounded(&self) -> (f64, f64) {
        let (value, err) = self.0.eval_bounded();
        (-value, err)
    }
}

impl<T: OperationCount> OperationCount for Negate<T> {
    const OPERATION_COUNT: usize = T::OPERATION_COUNT;
}

impl<T: Signum> Signum for Negate<T> {
    const MAX_LEN: usize = T::MAX_LEN;
    const STACK_LEN: usize = T::STACK_LEN + T::MAX_LEN;

    fn eval_exact<'a>(&self, buffer: &'a mut [f64]) -> &'a [f64] {
        let (input, output) = buffer.split_at_mut(T::STACK_LEN);
        let inner = self.0.eval_exact(input);
        for (dst, &val) in output.iter_mut().zip(inner.iter()) {
            *dst = -val;
        }
        &output[..inner.len()]
    }

    fn signum(&self, buffer: &mut [f64]) -> i32 {
        -self.0.signum(buffer)
    }
}

impl<T: Eval> Eval for Square<T> {
    fn eval(&self) -> f64 {
        let value = self.0.eval();
        value * value
    }
}

impl<T: EvalBounded> EvalBounded for Square<T> {
    fn eval_bounded(&self) -> (f64, f64) {
        let (value, err) = self.0.eval_bounded();
        let value_sq = value * value;
        let errbound = 2.0 * value.abs() * err + err * err + U * value_sq.abs();
        (value_sq, errbound)
    }
}

impl<T: OperationCount> OperationCount for Square<T> {
    const OPERATION_COUNT: usize = 1 + 2 * T::OPERATION_COUNT;
}

impl<T: Signum> Signum for Square<T> {
    const MAX_LEN: usize = 2 * T::MAX_LEN * T::MAX_LEN;
    const STACK_LEN: usize =
        T::STACK_LEN + T::STACK_LEN + Self::MAX_LEN + (2 * T::MAX_LEN + Self::MAX_LEN);

    fn eval_exact<'a>(&self, buffer: &'a mut [f64]) -> &'a [f64] {
        let (left_buf, rest) = buffer.split_at_mut(T::STACK_LEN);
        let (right_buf, rest) = rest.split_at_mut(T::STACK_LEN);
        let (result_buf, scratch) = rest.split_at_mut(Self::MAX_LEN);
        let left_exp = self.0.eval_exact(left_buf);
        let right_exp = self.0.eval_exact(right_buf);
        let result_len = expansion_product_stack_with_scratch(
            left_exp,
            right_exp,
            result_buf,
            scratch,
            T::MAX_LEN,
        );
        &result_buf[..result_len]
    }
}

impl<A: Eval, B: Eval> Eval for Sum<A, B> {
    fn eval(&self) -> f64 {
        self.0.eval() + self.1.eval()
    }
}

impl<A: EvalBounded, B: EvalBounded> EvalBounded for Sum<A, B> {
    fn eval_bounded(&self) -> (f64, f64) {
        let (left, left_err) = self.0.eval_bounded();
        let (right, right_err) = self.1.eval_bounded();
        let value = left + right;
        let errbound = left_err + right_err + U * (left.abs() + right.abs());
        (value, errbound)
    }
}

impl<A: OperationCount, B: OperationCount> OperationCount for Sum<A, B> {
    const OPERATION_COUNT: usize = 1 + max(A::OPERATION_COUNT, B::OPERATION_COUNT);
}

impl<A: Signum, B: Signum> Signum for Sum<A, B> {
    const MAX_LEN: usize = A::MAX_LEN + B::MAX_LEN;
    const STACK_LEN: usize = A::STACK_LEN + B::STACK_LEN + Self::MAX_LEN;

    fn eval_exact<'a>(&self, buffer: &'a mut [f64]) -> &'a [f64] {
        let (left_buf, rest) = buffer.split_at_mut(A::STACK_LEN);
        let (right_buf, rest) = rest.split_at_mut(B::STACK_LEN);
        let (result_buf, _) = rest.split_at_mut(Self::MAX_LEN);
        let left_exp = self.0.eval_exact(left_buf);
        let right_exp = self.1.eval_exact(right_buf);
        let result_len = expansion_sum_stack(left_exp, right_exp, result_buf);
        &result_buf[..result_len]
    }
}

impl<A: Eval, B: Eval> Eval for Diff<A, B> {
    fn eval(&self) -> f64 {
        self.0.eval() - self.1.eval()
    }
}

impl<A: EvalBounded, B: EvalBounded> EvalBounded for Diff<A, B> {
    fn eval_bounded(&self) -> (f64, f64) {
        let (left, left_err) = self.0.eval_bounded();
        let (right, right_err) = self.1.eval_bounded();
        let value = left - right;
        let errbound = left_err + right_err + U * (left.abs() + right.abs());
        (value, errbound)
    }
}

impl<A: OperationCount, B: OperationCount> OperationCount for Diff<A, B> {
    const OPERATION_COUNT: usize = 1 + max(A::OPERATION_COUNT, B::OPERATION_COUNT);
}

impl<A: Signum, B: Signum> Signum for Diff<A, B> {
    const MAX_LEN: usize = A::MAX_LEN + B::MAX_LEN;
    const STACK_LEN: usize = A::STACK_LEN + B::STACK_LEN + B::MAX_LEN + Self::MAX_LEN;

    fn eval_exact<'a>(&self, buffer: &'a mut [f64]) -> &'a [f64] {
        let (left_buf, rest) = buffer.split_at_mut(A::STACK_LEN);
        let (right_buf, rest) = rest.split_at_mut(B::STACK_LEN);
        let (temp_buf, rest) = rest.split_at_mut(B::MAX_LEN);
        let (result_buf, _) = rest.split_at_mut(Self::MAX_LEN);
        let left_exp = self.0.eval_exact(left_buf);
        let right_exp = self.1.eval_exact(right_buf);
        for (i, &val) in right_exp.iter().enumerate() {
            temp_buf[i] = -val;
        }
        let neg_right = &temp_buf[..right_exp.len()];
        let result_len = expansion_sum_stack(left_exp, neg_right, result_buf);
        &result_buf[..result_len]
    }
}

impl<A: Eval, B: Eval> Eval for Product<A, B> {
    fn eval(&self) -> f64 {
        self.0.eval() * self.1.eval()
    }
}

impl<A: EvalBounded, B: EvalBounded> EvalBounded for Product<A, B> {
    fn eval_bounded(&self) -> (f64, f64) {
        let (left, left_err) = self.0.eval_bounded();
        let (right, right_err) = self.1.eval_bounded();
        let value = left * right;
        let errbound = left_err * right.abs()
            + right_err * left.abs()
            + left_err * right_err
            + U * value.abs();
        (value, errbound)
    }
}

impl<A: OperationCount, B: OperationCount> OperationCount for Product<A, B> {
    const OPERATION_COUNT: usize = 1 + A::OPERATION_COUNT + B::OPERATION_COUNT;
}

impl<A: Signum, B: Signum> Signum for Product<A, B> {
    const MAX_LEN: usize = 2 * A::MAX_LEN * B::MAX_LEN;
    const STACK_LEN: usize =
        A::STACK_LEN + B::STACK_LEN + Self::MAX_LEN + (2 * A::MAX_LEN + Self::MAX_LEN);

    fn eval_exact<'a>(&self, buffer: &'a mut [f64]) -> &'a [f64] {
        let (left_buf, rest) = buffer.split_at_mut(A::STACK_LEN);
        let (right_buf, rest) = rest.split_at_mut(B::STACK_LEN);
        let (result_buf, scratch) = rest.split_at_mut(Self::MAX_LEN);
        let left_exp = self.0.eval_exact(left_buf);
        let right_exp = self.1.eval_exact(right_buf);
        let result_len = expansion_product_stack_with_scratch(
            left_exp,
            right_exp,
            result_buf,
            scratch,
            A::MAX_LEN,
        );
        &result_buf[..result_len]
    }

    fn signum(&self, buffer: &mut [f64]) -> i32 {
        let (left_buf, rest) = buffer.split_at_mut(A::STACK_LEN);
        let (right_buf, _) = rest.split_at_mut(B::STACK_LEN);
        let left_sign = self.0.signum(left_buf);
        let right_sign = self.1.signum(right_buf);
        left_sign * right_sign
    }
}

#[inline(always)]
fn expansion_sum_stack(lhs: &[f64], rhs: &[f64], output: &mut [f64]) -> usize {
    if lhs.is_empty() {
        output[..rhs.len()].copy_from_slice(rhs);
        return rhs.len();
    } else if rhs.is_empty() {
        output[..lhs.len()].copy_from_slice(lhs);
        return lhs.len();
    }
    if lhs.len() == 1 && rhs.len() == 1 {
        let (sum, err) = two_sum(lhs[0], rhs[0]);
        if err != 0.0 {
            output[0] = err;
            output[1] = sum;
            return 2;
        }
        output[0] = sum;
        return 1;
    }

    let mut enow = lhs[0];
    let mut fnow = rhs[0];
    let mut eindex = 0usize;
    let mut findex = 0usize;
    let mut hindex = 0usize;

    let mut q = if (fnow > enow) == (fnow > -enow) {
        eindex += 1;
        enow
    } else {
        findex += 1;
        fnow
    };

    if eindex < lhs.len() && findex < rhs.len() {
        enow = lhs[eindex];
        fnow = rhs[findex];
        let (qnew, hh) = if (fnow > enow) == (fnow > -enow) {
            eindex += 1;
            fast_two_sum(enow, q)
        } else {
            findex += 1;
            fast_two_sum(fnow, q)
        };
        q = qnew;
        if hh != 0.0 {
            output[hindex] = hh;
            hindex += 1;
        }

        while eindex < lhs.len() && findex < rhs.len() {
            enow = lhs[eindex];
            fnow = rhs[findex];
            let (qnew, hh) = if (fnow > enow) == (fnow > -enow) {
                eindex += 1;
                two_sum(q, enow)
            } else {
                findex += 1;
                two_sum(q, fnow)
            };
            q = qnew;
            if hh != 0.0 {
                output[hindex] = hh;
                hindex += 1;
            }
        }
    }

    while eindex < lhs.len() {
        enow = lhs[eindex];
        let (qnew, hh) = two_sum(q, enow);
        q = qnew;
        eindex += 1;
        if hh != 0.0 {
            output[hindex] = hh;
            hindex += 1;
        }
    }

    while findex < rhs.len() {
        fnow = rhs[findex];
        let (qnew, hh) = two_sum(q, fnow);
        q = qnew;
        findex += 1;
        if hh != 0.0 {
            output[hindex] = hh;
            hindex += 1;
        }
    }

    if q != 0.0 || hindex == 0 {
        output[hindex] = q;
        hindex += 1;
    }

    hindex
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_finish {
    ($ty:ty,) => {
        $ty
    };
    ($ty:ty, $($rest:tt)+) => {
        compile_error!(
            "unsupported expression; use literals, identifiers, field access, +, -, *, unary -, or square(x)"
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_call {
    (($callback:ident), $ty:ty, $($rest:tt)*) => {
        $callback!($ty, $($rest)*)
    };
    (($callback:ident, $($args:tt)+), $ty:ty, $($rest:tt)*) => {
        $callback!($($args)+, $ty, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_expr {
    ($($tokens:tt)+) => {
        $crate::_apfp_type_add!((_apfp_type_finish); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_add {
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_type_mul!((_apfp_type_add_tail, $cb); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_add_tail {
    ($cb:tt, $left:ty, + $($rest:tt)+) => {
        $crate::_apfp_type_mul!((_apfp_type_add_fold, $cb, $left, +); $($rest)+)
    };
    ($cb:tt, $left:ty, - $($rest:tt)+) => {
        $crate::_apfp_type_mul!((_apfp_type_add_fold, $cb, $left, -); $($rest)+)
    };
    ($cb:tt, $left:ty, $($rest:tt)*) => {
        $crate::_apfp_type_call!($cb, $left, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_add_fold {
    ($cb:tt, $left:ty, +, $right:ty, $($rest:tt)*) => {
        $crate::_apfp_type_add_tail!(
            $cb,
            $crate::analysis::adaptive_signum::Sum<$left, $right>,
            $($rest)*
        )
    };
    ($cb:tt, $left:ty, -, $right:ty, $($rest:tt)*) => {
        $crate::_apfp_type_add_tail!(
            $cb,
            $crate::analysis::adaptive_signum::Diff<$left, $right>,
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_mul {
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_type_unary!((_apfp_type_mul_tail, $cb); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_mul_tail {
    ($cb:tt, $left:ty, * $($rest:tt)+) => {
        $crate::_apfp_type_unary!((_apfp_type_mul_fold, $cb, $left); $($rest)+)
    };
    ($cb:tt, $left:ty, $($rest:tt)*) => {
        $crate::_apfp_type_call!($cb, $left, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_mul_fold {
    ($cb:tt, $left:ty, $right:ty, $($rest:tt)*) => {
        $crate::_apfp_type_mul_tail!(
            $cb,
            $crate::analysis::adaptive_signum::Product<$left, $right>,
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_unary {
    ($cb:tt; - $($rest:tt)+) => {
        $crate::_apfp_type_unary!((_apfp_type_unary_neg, $cb); $($rest)+)
    };
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_type_atom!($cb; $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_unary_neg {
    ($cb:tt, $ty:ty, $($rest:tt)*) => {
        $crate::_apfp_type_call!(
            $cb,
            $crate::analysis::adaptive_signum::Negate<$ty>,
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_type_atom {
    ($cb:tt; square ( $($inner:tt)+ ) $($rest:tt)*) => {
        $crate::_apfp_type_call!(
            $cb,
            $crate::analysis::adaptive_signum::Square<
                $crate::_apfp_type_expr!($($inner)+)
            >,
            $($rest)*
        )
    };
    ($cb:tt; ( $($inner:tt)+ ) $($rest:tt)*) => {
        $crate::_apfp_type_call!(
            $cb,
            $crate::_apfp_type_expr!($($inner)+),
            $($rest)*
        )
    };
    ($cb:tt; $base:ident . $field:ident $( . $tail:ident )* $($rest:tt)*) => {
        $crate::_apfp_type_call!(
            $cb,
            $crate::analysis::adaptive_signum::Scalar,
            $($rest)*
        )
    };
    ($cb:tt; $lit:literal $($rest:tt)*) => {
        $crate::_apfp_type_call!(
            $cb,
            $crate::analysis::adaptive_signum::Scalar,
            $($rest)*
        )
    };
    ($cb:tt; $ident:ident ( $($inner:tt)* ) $($rest:tt)*) => {
        compile_error!("unsupported function call; only square(x) is supported")
    };
    ($cb:tt; $ident:ident $($rest:tt)*) => {
        $crate::_apfp_type_call!(
            $cb,
            $crate::analysis::adaptive_signum::Scalar,
            $($rest)*
        )
    };
}

// The `_apfp_fast_*` macros expand to a `(value, magnitude, is_leaf)` tuple. See
// the error analysis at the top of this module.
#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_finish {
    ($expr:expr,) => {
        $expr
    };
    ($expr:expr, $($rest:tt)+) => {
        compile_error!(
            "unsupported expression; use literals, identifiers, field access, +, -, *, unary -, or square(x)"
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_call {
    (($callback:ident), $expr:expr, $($rest:tt)*) => {
        $callback!($expr, $($rest)*)
    };
    (($callback:ident, $($args:tt)+), $expr:expr, $($rest:tt)*) => {
        $callback!($($args)+, $expr, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_expr {
    ($($tokens:tt)+) => {
        $crate::_apfp_fast_add!((_apfp_fast_finish); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_add {
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_fast_mul!((_apfp_fast_add_tail, $cb); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_add_tail {
    ($cb:tt, $left:expr, + $($rest:tt)+) => {
        $crate::_apfp_fast_mul!((_apfp_fast_add_fold, $cb, $left, +); $($rest)+)
    };
    ($cb:tt, $left:expr, - $($rest:tt)+) => {
        $crate::_apfp_fast_mul!((_apfp_fast_add_fold, $cb, $left, -); $($rest)+)
    };
    ($cb:tt, $left:expr, $($rest:tt)*) => {
        $crate::_apfp_fast_call!($cb, $left, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_add_fold {
    ($cb:tt, $left:expr, +, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_fast_add_tail!(
            $cb,
            {
                let (left_value, left_abs, left_leaf) = $left;
                let (right_value, right_abs, right_leaf) = $right;
                let value = left_value + right_value;
                let abs = if left_leaf && right_leaf {
                    value.abs()
                } else {
                    left_abs + right_abs
                };
                (value, abs, false)
            },
            $($rest)*
        )
    };
    ($cb:tt, $left:expr, -, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_fast_add_tail!(
            $cb,
            {
                let (left_value, left_abs, left_leaf) = $left;
                let (right_value, right_abs, right_leaf) = $right;
                let value = left_value - right_value;
                let abs = if left_leaf && right_leaf {
                    value.abs()
                } else {
                    left_abs + right_abs
                };
                (value, abs, false)
            },
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_mul {
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_fast_unary!((_apfp_fast_mul_tail, $cb); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_mul_tail {
    ($cb:tt, $left:expr, * $($rest:tt)+) => {
        $crate::_apfp_fast_unary!((_apfp_fast_mul_fold, $cb, $left); $($rest)+)
    };
    ($cb:tt, $left:expr, $($rest:tt)*) => {
        $crate::_apfp_fast_call!($cb, $left, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_mul_fold {
    ($cb:tt, $left:expr, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_fast_mul_tail!(
            $cb,
            {
                let (left_value, left_abs, _) = $left;
                let (right_value, right_abs, _) = $right;
                (left_value * right_value, left_abs * right_abs, false)
            },
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_unary {
    ($cb:tt; - $($rest:tt)+) => {
        $crate::_apfp_fast_unary!((_apfp_fast_unary_neg, $cb); $($rest)+)
    };
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_fast_atom!($cb; $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_unary_neg {
    ($cb:tt, $expr:expr, $($rest:tt)*) => {
        $crate::_apfp_fast_call!(
            $cb,
            {
                let (value, abs, leaf) = $expr;
                (-value, abs, leaf)
            },
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_fast_atom {
    ($cb:tt; square ( $($inner:tt)+ ) $($rest:tt)*) => {
        $crate::_apfp_fast_call!(
            $cb,
            {
                let (value, abs, _) = $crate::_apfp_fast_expr!($($inner)+);
                (value * value, abs * abs, false)
            },
            $($rest)*
        )
    };
    ($cb:tt; ( $($inner:tt)+ ) $($rest:tt)*) => {
        $crate::_apfp_fast_call!(
            $cb,
            $crate::_apfp_fast_expr!($($inner)+),
            $($rest)*
        )
    };
    ($cb:tt; $base:ident . $field:ident $( . $tail:ident )* $($rest:tt)*) => {
        $crate::_apfp_fast_call!(
            $cb,
            {
                let value = ($base.$field $(.$tail)*) as f64;
                let abs = value.abs();
                (value, abs, true)
            },
            $($rest)*
        )
    };
    ($cb:tt; $lit:literal $($rest:tt)*) => {
        $crate::_apfp_fast_call!(
            $cb,
            {
                let value = ($lit) as f64;
                let abs = value.abs();
                (value, abs, true)
            },
            $($rest)*
        )
    };
    ($cb:tt; $ident:ident ( $($inner:tt)* ) $($rest:tt)*) => {
        compile_error!("unsupported function call; only square(x) is supported")
    };
    ($cb:tt; $ident:ident $($rest:tt)*) => {
        $crate::_apfp_fast_call!(
            $cb,
            {
                let value = ($ident) as f64;
                let abs = value.abs();
                (value, abs, true)
            },
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_finish {
    ($expr:expr,) => {
        $expr
    };
    ($expr:expr, $($rest:tt)+) => {
        compile_error!(
            "unsupported expression; use literals, identifiers, field access, +, -, *, unary -, or square(x)"
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_call {
    (($callback:ident), $expr:expr, $($rest:tt)*) => {
        $callback!($expr, $($rest)*)
    };
    (($callback:ident, $($args:tt)+), $expr:expr, $($rest:tt)*) => {
        $callback!($($args)+, $expr, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_expr {
    ($($tokens:tt)+) => {
        $crate::_apfp_dd_add!((_apfp_dd_finish); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_add {
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_dd_mul!((_apfp_dd_add_tail, $cb); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_add_tail {
    ($cb:tt, $left:expr, + $($rest:tt)+) => {
        $crate::_apfp_dd_mul!((_apfp_dd_add_fold, $cb, $left, +); $($rest)+)
    };
    ($cb:tt, $left:expr, - $($rest:tt)+) => {
        $crate::_apfp_dd_mul!((_apfp_dd_add_fold, $cb, $left, -); $($rest)+)
    };
    ($cb:tt, $left:expr, $($rest:tt)*) => {
        $crate::_apfp_dd_call!($cb, $left, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_add_fold {
    ($cb:tt, $left:expr, +, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_dd_add_tail!(
            $cb,
            $crate::analysis::adaptive_signum::dd_add($left, $right),
            $($rest)*
        )
    };
    ($cb:tt, $left:expr, -, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_dd_add_tail!(
            $cb,
            $crate::analysis::adaptive_signum::dd_sub($left, $right),
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_mul {
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_dd_unary!((_apfp_dd_mul_tail, $cb); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_mul_tail {
    ($cb:tt, $left:expr, * $($rest:tt)+) => {
        $crate::_apfp_dd_unary!((_apfp_dd_mul_fold, $cb, $left); $($rest)+)
    };
    ($cb:tt, $left:expr, $($rest:tt)*) => {
        $crate::_apfp_dd_call!($cb, $left, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_mul_fold {
    ($cb:tt, $left:expr, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_dd_mul_tail!(
            $cb,
            $crate::analysis::adaptive_signum::dd_mul($left, $right),
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_unary {
    ($cb:tt; - $($rest:tt)+) => {
        $crate::_apfp_dd_unary!((_apfp_dd_unary_neg, $cb); $($rest)+)
    };
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_dd_atom!($cb; $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_unary_neg {
    ($cb:tt, $expr:expr, $($rest:tt)*) => {
        $crate::_apfp_dd_call!(
            $cb,
            $crate::analysis::adaptive_signum::dd_neg($expr),
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_dd_atom {
    ($cb:tt; square ( $($inner:tt)+ ) $($rest:tt)*) => {
        $crate::_apfp_dd_call!(
            $cb,
            $crate::analysis::adaptive_signum::dd_square(
                $crate::_apfp_dd_expr!($($inner)+)
            ),
            $($rest)*
        )
    };
    ($cb:tt; ( $($inner:tt)+ ) $($rest:tt)*) => {
        $crate::_apfp_dd_call!(
            $cb,
            $crate::_apfp_dd_expr!($($inner)+),
            $($rest)*
        )
    };
    ($cb:tt; $base:ident . $field:ident $( . $tail:ident )* $($rest:tt)*) => {
        $crate::_apfp_dd_call!(
            $cb,
            $crate::analysis::adaptive_signum::dd_from(
                ($base.$field $(.$tail)*) as f64
            ),
            $($rest)*
        )
    };
    ($cb:tt; $lit:literal $($rest:tt)*) => {
        $crate::_apfp_dd_call!(
            $cb,
            $crate::analysis::adaptive_signum::dd_from(($lit) as f64),
            $($rest)*
        )
    };
    ($cb:tt; $ident:ident ( $($inner:tt)* ) $($rest:tt)*) => {
        compile_error!("unsupported function call; only square(x) is supported")
    };
    ($cb:tt; $ident:ident $($rest:tt)*) => {
        $crate::_apfp_dd_call!(
            $cb,
            $crate::analysis::adaptive_signum::dd_from(($ident) as f64),
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_finish {
    ($expr:expr,) => {
        $expr
    };
    ($expr:expr, $($rest:tt)+) => {
        compile_error!(
            "unsupported expression; use literals, identifiers, field access, +, -, *, unary -, or square(x)"
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_call {
    (($callback:ident), $expr:expr, $($rest:tt)*) => {
        $callback!($expr, $($rest)*)
    };
    (($callback:ident, $($args:tt)+), $expr:expr, $($rest:tt)*) => {
        $callback!($($args)+, $expr, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_expr {
    ($($tokens:tt)+) => {
        $crate::_apfp_ast_add!((_apfp_ast_finish); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_add {
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_ast_mul!((_apfp_ast_add_tail, $cb); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_add_tail {
    ($cb:tt, $left:expr, + $($rest:tt)+) => {
        $crate::_apfp_ast_mul!((_apfp_ast_add_fold, $cb, $left, +); $($rest)+)
    };
    ($cb:tt, $left:expr, - $($rest:tt)+) => {
        $crate::_apfp_ast_mul!((_apfp_ast_add_fold, $cb, $left, -); $($rest)+)
    };
    ($cb:tt, $left:expr, $($rest:tt)*) => {
        $crate::_apfp_ast_call!($cb, $left, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_add_fold {
    ($cb:tt, $left:expr, +, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_ast_add_tail!(
            $cb,
            ($left) + ($right),
            $($rest)*
        )
    };
    ($cb:tt, $left:expr, -, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_ast_add_tail!(
            $cb,
            ($left) - ($right),
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_mul {
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_ast_unary!((_apfp_ast_mul_tail, $cb); $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_mul_tail {
    ($cb:tt, $left:expr, * $($rest:tt)+) => {
        $crate::_apfp_ast_unary!((_apfp_ast_mul_fold, $cb, $left); $($rest)+)
    };
    ($cb:tt, $left:expr, $($rest:tt)*) => {
        $crate::_apfp_ast_call!($cb, $left, $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_mul_fold {
    ($cb:tt, $left:expr, $right:expr, $($rest:tt)*) => {
        $crate::_apfp_ast_mul_tail!(
            $cb,
            ($left) * ($right),
            $($rest)*
        )
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_unary {
    ($cb:tt; - $($rest:tt)+) => {
        $crate::_apfp_ast_unary!((_apfp_ast_unary_neg, $cb); $($rest)+)
    };
    ($cb:tt; $($tokens:tt)+) => {
        $crate::_apfp_ast_atom!($cb; $($tokens)+)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_unary_neg {
    ($cb:tt, $expr:expr, $($rest:tt)*) => {
        $crate::_apfp_ast_call!($cb, -($expr), $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! _apfp_ast_atom {
    ($cb:tt; square ( $($inner:tt)+ ) $($rest:tt)*) => {
        $crate::_apfp_ast_call!(
            $cb,
            $crate::analysis::adaptive_signum::square(
                $crate::_apfp_ast_expr!($($inner)+)
            ),
            $($rest)*
        )
    };
    ($cb:tt; ( $($inner:tt)+ ) $($rest:tt)*) => {
        $crate::_apfp_ast_call!(
            $cb,
            $crate::_apfp_ast_expr!($($inner)+),
            $($rest)*
        )
    };
    ($cb:tt; $base:ident . $field:ident $( . $tail:ident )* $($rest:tt)*) => {
        $crate::_apfp_ast_call!(
            $cb,
            {
                let value = ($base.$field $(.$tail)*) as f64;
                $crate::analysis::adaptive_signum::Scalar(value)
            },
            $($rest)*
        )
    };
    ($cb:tt; $lit:literal $($rest:tt)*) => {
        $crate::_apfp_ast_call!(
            $cb,
            {
                let value = ($lit) as f64;
                $crate::analysis::adaptive_signum::Scalar(value)
            },
            $($rest)*
        )
    };
    ($cb:tt; $ident:ident ( $($inner:tt)* ) $($rest:tt)*) => {
        compile_error!("unsupported function call; only square(x) is supported")
    };
    ($cb:tt; $ident:ident $($rest:tt)*) => {
        $crate::_apfp_ast_call!(
            $cb,
            {
                let value = ($ident) as f64;
                $crate::analysis::adaptive_signum::Scalar(value)
            },
            $($rest)*
        )
    };
}

/// Computes the exact sign of an arithmetic expression.
///
/// Returns `1` if the expression is positive, `-1` if negative, and `0` if exactly zero.
///
/// The macro uses a three-stage adaptive algorithm:
/// 1. **Fast path**: Evaluate in `f64` with error bounds. If the result is clearly
///    positive or negative, return immediately.
/// 2. **Double-double path**: If the fast path is inconclusive, use double-double
///    arithmetic (~32 digits of precision) to determine the sign.
/// 3. **Exact path**: If still inconclusive, fall back to exact expansion arithmetic.
///
/// # Supported Operations
/// - Addition (`+`), subtraction (`-`), multiplication (`*`)
/// - Unary negation (`-x`)
/// - [`square(x)`](crate::square) for computing `x * x`
/// - Parentheses for grouping
/// - Literals, variables, and field access (`point.x`)
///
/// # Overflow and Underflow
/// The sign is only exact if no intermediate value overflows or underflows.
/// This includes the rounding errors of products, which are about 2^106 times
/// smaller than the products themselves. Infinities and NaN are not supported.
///
/// # Example
/// ```rust
/// use apfp::{apfp_signum, square};
///
/// // Simple comparison
/// let x = 1.0_f64;
/// let y = 2.0_f64;
/// assert_eq!(apfp_signum!(x - y), -1);
///
/// // With squares
/// assert_eq!(apfp_signum!(square(3.0) - square(2.0)), 1); // 9 - 4 = 5 > 0
///
/// // Complex expression
/// let a = 1e16_f64;
/// let b = 1.0_f64;
/// // This would lose precision with naive f64 arithmetic
/// let sign = apfp_signum!((a + b) - a - b);
/// assert_eq!(sign, 0);
/// ```
#[macro_export]
macro_rules! apfp_signum {
    ($($tokens:tt)+) => {{
        #[allow(unused_imports)]
        use $crate::{
            _apfp_ast_add, _apfp_ast_add_fold, _apfp_ast_add_tail, _apfp_ast_atom,
            _apfp_ast_call, _apfp_ast_expr, _apfp_ast_finish, _apfp_ast_mul,
            _apfp_ast_mul_fold, _apfp_ast_mul_tail, _apfp_ast_unary,
            _apfp_ast_unary_neg, _apfp_dd_add, _apfp_dd_add_fold, _apfp_dd_add_tail,
            _apfp_dd_atom, _apfp_dd_call, _apfp_dd_expr, _apfp_dd_finish, _apfp_dd_mul,
            _apfp_dd_mul_fold, _apfp_dd_mul_tail, _apfp_dd_unary, _apfp_dd_unary_neg,
            _apfp_fast_add, _apfp_fast_add_fold, _apfp_fast_add_tail, _apfp_fast_atom,
            _apfp_fast_call, _apfp_fast_expr, _apfp_fast_finish, _apfp_fast_mul,
            _apfp_fast_mul_fold, _apfp_fast_mul_tail, _apfp_fast_unary,
            _apfp_fast_unary_neg, _apfp_type_add, _apfp_type_add_fold, _apfp_type_add_tail,
            _apfp_type_atom, _apfp_type_call, _apfp_type_expr, _apfp_type_finish,
            _apfp_type_mul, _apfp_type_mul_fold, _apfp_type_mul_tail, _apfp_type_unary,
            _apfp_type_unary_neg,
        };
        use $crate::analysis::adaptive_signum as _apfp;
        type ExprType = $crate::_apfp_type_expr!($($tokens)+);
        let (_apfp_value, _apfp_abs, _) = $crate::_apfp_fast_expr!($($tokens)+);
        const _APFP_OPS: usize = <ExprType as _apfp::OperationCount>::OPERATION_COUNT;
        let _apfp_err = _apfp::fast_error_factor(_APFP_OPS) * _apfp_abs;
        if _apfp_value > _apfp_err {
            1
        } else if _apfp_value < -_apfp_err {
            -1
        } else {
            // The exact stage needs a big stack buffer so keep it in its own
            #[cold]
            #[inline(never)]
            fn _apfp_slow<F: FnOnce(f64) -> i32>(abs: f64, f: F) -> i32 {
                f(abs)
            }
            // Passing the magnitude by value keeps it in a register. Capturing it
            // would force a stack frame onto the fast path.
            _apfp_slow(_apfp_abs, |_apfp_abs| {
                let _apfp_dd_err = _apfp::dd_error_factor(_APFP_OPS) * _apfp_abs;
                let _apfp_dd_value = $crate::_apfp_dd_expr!($($tokens)+);
                if let Some(sign) = _apfp::dd_signum(_apfp_dd_value, _apfp_dd_err) {
                    sign
                } else {
                    let expr: ExprType = $crate::_apfp_ast_expr!($($tokens)+);
                    let mut buffer = core::mem::MaybeUninit::<
                        [f64; <ExprType as _apfp::Signum>::STACK_LEN],
                    >::uninit();
                    let buffer = unsafe { &mut *buffer.as_mut_ptr() };
                    _apfp::signum_exact(expr, buffer)
                }
            })
        }
    }};
}

#[inline(always)]
fn scale_expansion_stack(expansion: &[f64], scalar: f64, output: &mut [f64]) -> usize {
    if expansion.is_empty() || output.is_empty() {
        return 0;
    }

    let mut h_len = 0;
    let (product1, product0) = two_product(expansion[0], scalar);
    if product0 != 0.0 && h_len < output.len() {
        output[h_len] = product0;
        h_len += 1;
    }
    let mut q = product1;

    for &component in &expansion[1..] {
        if h_len >= output.len() {
            break;
        }

        let (product1, product0) = two_product(component, scalar);
        let (sum, err3) = two_sum(q, product0);
        if err3 != 0.0 && h_len < output.len() {
            output[h_len] = err3;
            h_len += 1;
        }
        let (new_q, err4) = fast_two_sum(product1, sum);
        if err4 != 0.0 && h_len < output.len() {
            output[h_len] = err4;
            h_len += 1;
        }
        q = new_q;
    }

    if (q != 0.0 || h_len == 0) && h_len < output.len() {
        output[h_len] = q;
        h_len += 1;
    }

    h_len
}

#[inline(always)]
fn expansion_product_stack_with_scratch(
    lhs: &[f64],
    rhs: &[f64],
    output: &mut [f64],
    scratch: &mut [f64],
    lhs_max_len: usize,
) -> usize {
    let lhs_len = lhs.len();
    let rhs_len = rhs.len();
    if lhs_len == 0 || rhs_len == 0 || output.is_empty() {
        return 0;
    }

    if lhs_len == 1 && rhs_len == 1 {
        let (p1, p0) = two_product(lhs[0], rhs[0]);
        if p0 != 0.0 {
            output[0] = p0;
            output[1] = p1;
            return 2;
        }
        output[0] = p1;
        return 1;
    }

    if lhs_len == 1 {
        return scale_expansion_stack(rhs, lhs[0], output);
    }

    if rhs_len == 1 {
        return scale_expansion_stack(lhs, rhs[0], output);
    }

    let max_needed = lhs_len.saturating_mul(rhs_len);
    debug_assert!(
        output.len() >= max_needed,
        "output buffer too small for expansion product"
    );

    let scaled_cap = lhs_max_len * 2;
    let sum_cap = output.len();
    let (scaled_buf, rest) = scratch.split_at_mut(scaled_cap);
    let (sum_buf, _) = rest.split_at_mut(sum_cap);
    let mut result_len = 0usize;

    for &component in rhs {
        let scaled_len = scale_expansion_stack(lhs, component, scaled_buf);
        if scaled_len == 0 {
            continue;
        }

        let temp_len =
            expansion_sum_stack(&output[..result_len], &scaled_buf[..scaled_len], sum_buf);
        output[..temp_len].copy_from_slice(&sum_buf[..temp_len]);
        result_len = temp_len.min(output.len());
    }

    result_len
}

#[inline(always)]
fn expansion_signum(expansion: &[f64]) -> i32 {
    let mut i = expansion.len();
    while i > 0 {
        let val = expansion[i - 1];
        if val > 0.0 {
            return 1;
        }
        if val < 0.0 {
            return -1;
        }
        i -= 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_eval_exact_matches_expansion_product() {
        let a = 1.0e16;
        let b = 1.0;
        let diff = Diff(Scalar(a), Scalar(b));
        let square = Square(Diff(Scalar(a), Scalar(b)));

        let mut square_buf = [0.0_f64; <Square<Diff<Scalar, Scalar>> as Signum>::STACK_LEN];
        let square_exp = square.eval_exact(&mut square_buf);

        let mut diff_buf = [0.0_f64; <Diff<Scalar, Scalar> as Signum>::STACK_LEN];
        let diff_exp = diff.eval_exact(&mut diff_buf);

        let mut expected = [0.0_f64; <Square<Diff<Scalar, Scalar>> as Signum>::MAX_LEN];
        let mut scratch = [0.0_f64;
            2 * <Diff<Scalar, Scalar> as Signum>::MAX_LEN
                + <Square<Diff<Scalar, Scalar>> as Signum>::MAX_LEN];
        let expected_len = expansion_product_stack_with_scratch(
            diff_exp,
            diff_exp,
            &mut expected,
            &mut scratch,
            <Diff<Scalar, Scalar> as Signum>::MAX_LEN,
        );

        assert_eq!(square_exp, &expected[..expected_len]);
    }
}
