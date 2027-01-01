//! Checks every stage of `apfp_signum!` against exact rational arithmetic.

use apfp::analysis::adaptive_signum::{Diff, Scalar, Signum, Square, Sum, signum_exact};
use apfp::geometry::f64::{
    Coord, Orientation, cmp_dist, incircle, orient2d, orient2d_normal, orient2d_vec,
};
use apfp::{apfp_signum, square};
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use std::cmp::Ordering;

const CASES: usize = 20_000;

#[test]
fn sign_is_zero_when_both_sides_are_equal() {
    let sign = apfp_signum!((1.0 + 0.1) * 3.0 - (1.0 * 3.0 + 0.1 * 3.0));
    assert_eq!(sign, 0);
}

#[test]
fn sign_is_correct_when_double_double_loses_a_small_term() {
    let sign = apfp_signum!(1e60 + 1e30 + 1.0 - 1e60 - 1e30 - 0.5);
    assert_eq!(sign, 1);
}

#[test]
fn sign_is_correct_when_a_rounded_sum_is_multiplied() {
    let sign = apfp_signum!((1e16 + 1.0 - 1e16) * 1.0 - 0.5);
    assert_eq!(sign, 1);
}

#[test]
fn sign_is_correct_when_a_rounded_sum_is_squared() {
    let sign = apfp_signum!(square(1e16 + 1.0 - 1e16) - 0.5);
    assert_eq!(sign, 1);
}

#[test]
fn sign_is_correct_when_a_rounded_sum_is_negated() {
    let sign = apfp_signum!(0.5 + -(1e16 + 1.0 - 1e16) * 1.0);
    assert_eq!(sign, -1);
}

/// Squaring doubles the relative error, so squaring twice quadruples it. Every
/// addition here rounds down to 1, which makes the error as large as possible.
#[test]
fn sign_is_correct_when_a_rounded_sum_is_squared_twice() {
    let u = 0.5 * f64::EPSILON;
    let b = 0.99 * u;
    let c = 1.0 + 30.0 * u;
    let sign = apfp_signum!(square(square(1.0 + b + b + b + b + b + b + b + b)) - c);
    assert_eq!(sign, 1);
}

/// The fast stage used to lose the error of the inner differences.
#[test]
fn incircle_with_cancelling_inner_terms() {
    check_incircle([
        524288.0,
        -26388279066625.0,
        -4.76837158203125e-7,
        -7.105427357601002e-15,
        -0.9999999962747097,
        2.000000001396984,
        -1.4411518807585587e18,
        -0.0625,
    ]);
}

/// Exactly cocircular, but double-double arithmetic leaves a nonzero residue.
#[test]
fn incircle_with_double_double_residue() {
    check_incircle([
        9.517445705010658,
        10.055183435611033,
        8.923017001424194,
        10.51289077142691,
        8.465309665608316,
        9.918462067840446,
        9.05973836919478,
        9.460754732024569,
    ]);
}

#[test]
fn predicates_match_rational_for_wide_exponents() {
    let mut rng = Rng::new(1);
    for _ in 0..CASES {
        check_predicates(std::array::from_fn(|_| rng.wide()));
    }
}

#[test]
fn predicates_match_rational_for_near_cocircular_points() {
    let mut rng = Rng::new(2);
    for _ in 0..CASES {
        let p = rng.near_cocircular();
        check_predicates(p);
    }
}

#[test]
fn predicates_match_rational_for_near_collinear_points() {
    let mut rng = Rng::new(3);
    for _ in 0..CASES {
        let mut p: [f64; 8] = std::array::from_fn(|_| rng.unit() * 20.0 - 10.0);
        let t = rng.unit() * 3.0 - 1.0;
        p[4] = rng.nudge(p[0] + t * (p[2] - p[0]));
        p[5] = rng.nudge(p[1] + t * (p[3] - p[1]));
        check_predicates(p);
    }
}

#[test]
fn sums_match_rational() {
    let mut rng = Rng::new(4);
    for _ in 0..CASES {
        let [a, b, c, d]: [f64; 4] = std::array::from_fn(|_| rng.wide());
        let sign = apfp_signum!(a + b + c - a - b - d);
        assert_eq!(sign, sign_of(&(q(c) - q(d))), "{:?}", [a, b, c, d]);
    }
}

#[test]
fn equal_expressions_have_sign_zero() {
    let mut rng = Rng::new(5);
    for _ in 0..CASES {
        let [a, b, c, d]: [f64; 4] = std::array::from_fn(|_| rng.wide());
        let sign = apfp_signum!((a + b) * (c - d) - (a * c - a * d + b * c - b * d));
        assert_eq!(sign, 0, "{:?}", [a, b, c, d]);
    }
}

#[test]
fn nested_products_match_rational() {
    let mut rng = Rng::new(6);
    for _ in 0..CASES {
        let [a, b, c, d]: [f64; 4] = std::array::from_fn(|_| rng.wide());
        let sign = apfp_signum!(square(a + b - c) * d - (a - c + d) * (b + d) * c);
        let (ea, eb, ec, ed) = (q(a), q(b), q(c), q(d));
        let sq = sqr(&ea + &eb - &ec);
        let exact = sq * &ed - (&ea - &ec + &ed) * (&eb + &ed) * &ec;
        assert_eq!(sign, sign_of(&exact), "{:?}", [a, b, c, d]);
    }
}

/// Runs the exact stage directly, since the earlier stages settle most inputs.
#[test]
fn exact_stage_matches_rational() {
    type Triple = Sum<Sum<Scalar, Scalar>, Scalar>;
    type Expr = Diff<Triple, Diff<Square<Scalar>, Sum<Scalar, Scalar>>>;
    let mut rng = Rng::new(7);
    for _ in 0..CASES {
        let [a, b, c, d, e, f]: [f64; 6] = std::array::from_fn(|_| rng.wide());
        let expr: Expr = Diff(
            Sum(Sum(Scalar(a), Scalar(b)), Scalar(c)),
            Diff(square(Scalar(d)), Sum(Scalar(e), Scalar(f))),
        );
        let mut buffer = [0.0; <Expr as Signum>::STACK_LEN];
        let exact = q(a) + q(b) + q(c) - (sqr(q(d)) - q(e) - q(f));
        assert_eq!(
            signum_exact(expr, &mut buffer),
            sign_of(&exact),
            "{:?}",
            [a, b, c, d, e, f]
        );
    }
}

fn q(value: f64) -> BigRational {
    BigRational::from_float(value).expect("finite input")
}

fn sqr(value: BigRational) -> BigRational {
    &value * &value
}

fn sign_of(value: &BigRational) -> i32 {
    if value.is_zero() {
        0
    } else if value.is_positive() {
        1
    } else {
        -1
    }
}

fn orientation_sign(orientation: Orientation) -> i32 {
    match orientation {
        Orientation::CounterClockwise => 1,
        Orientation::Clockwise => -1,
        Orientation::CoLinear => 0,
    }
}

/// Reads `p` as four points `a`, `b`, `c` and `d` and checks every f64 predicate.
fn check_predicates(p: [f64; 8]) {
    check_incircle(p);

    let [ax, ay, bx, by, cx, cy, ..] = p.map(q);
    let a = Coord::new(p[0], p[1]);
    let b = Coord::new(p[2], p[3]);
    let c = Coord::new(p[4], p[5]);
    let (acx, acy) = (&ax - &cx, &ay - &cy);
    let (bcx, bcy) = (&bx - &cx, &by - &cy);

    let sign = orientation_sign(orient2d(&a, &b, &c));
    assert_eq!(
        sign,
        sign_of(&(&acx * &bcy - &acy * &bcx)),
        "orient2d {p:?}"
    );

    let sign = orientation_sign(orient2d_vec(&a, &b, &c));
    assert_eq!(
        sign,
        sign_of(&(&acx * &by - &acy * &bx)),
        "orient2d_vec {p:?}"
    );

    let sign = orientation_sign(orient2d_normal(&a, &b, &c));
    assert_eq!(
        sign,
        sign_of(&(&acx * &bx + &acy * &by)),
        "orient2d_normal {p:?}"
    );

    let sign = match cmp_dist(&c, &a, &b) {
        Ordering::Greater => 1,
        Ordering::Less => -1,
        Ordering::Equal => 0,
    };
    let exact = sqr(acx) + sqr(acy) - sqr(bcx) - sqr(bcy);
    assert_eq!(sign, sign_of(&exact), "cmp_dist {p:?}");
}

fn check_incircle(p: [f64; 8]) {
    let sign = orientation_sign(incircle(
        &Coord::new(p[0], p[1]),
        &Coord::new(p[2], p[3]),
        &Coord::new(p[4], p[5]),
        &Coord::new(p[6], p[7]),
    ));
    let [ax, ay, bx, by, cx, cy, dx, dy] = p.map(q);
    let row = |x: BigRational, y: BigRational| {
        let (x, y) = (x - &dx, y - &dy);
        let norm = &x * &x + &y * &y;
        (x, y, norm)
    };
    let (a, b, c) = (row(ax, ay), row(bx, by), row(cx, cy));
    let det = &a.0 * (&b.1 * &c.2 - &c.1 * &b.2)
        + &a.1 * (&c.0 * &b.2 - &b.0 * &c.2)
        + &a.2 * (&b.0 * &c.1 - &c.0 * &b.1);
    assert_eq!(sign, sign_of(&det), "incircle {p:?}");
}

/// Xorshift generator, so failures reproduce.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Moves `value` by at most three units in the last place.
    fn nudge(&mut self, value: f64) -> f64 {
        if value == 0.0 {
            return value;
        }
        f64::from_bits(value.to_bits() + self.below(7) - 3)
    }

    /// Small multiple of a power of two between 2^-60 and 2^60, sometimes offset
    /// by a small integer. Sums of these often cancel or need many digits.
    fn wide(&mut self) -> f64 {
        let mantissa = self.below(17) as f64 - 8.0;
        let scaled = mantissa * 2f64.powi(self.below(121) as i32 - 60);
        if self.below(2) == 0 {
            scaled + self.below(9) as f64 - 4.0
        } else {
            scaled
        }
    }

    /// Four points of a rotated square away from the origin, slightly nudged.
    fn near_cocircular(&mut self) -> [f64; 8] {
        let (cx, cy) = (self.unit() * 10.0, self.unit() * 10.0);
        let (x, y) = (self.unit(), self.unit());
        [
            cx + x,
            cy + y,
            cx - y,
            cy + x,
            cx - x,
            cy - y,
            cx + y,
            cy - x,
        ]
        .map(|value| self.nudge(value))
    }
}
