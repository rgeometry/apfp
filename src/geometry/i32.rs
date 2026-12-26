//! Geometric predicates for i32 coordinates.
//!
//! These predicates are exact and will never overflow, regardless of
//! input values. They use appropriately-sized arithmetic internally.

pub use super::Orientation;
use crate::int_signum;
use std::cmp::Ordering;

/// 2D coordinate with i32 components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Coord {
    pub x: i32,
    pub y: i32,
}

impl Coord {
    pub fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

impl From<(i32, i32)> for Coord {
    fn from(value: (i32, i32)) -> Self {
        Coord::new(value.0, value.1)
    }
}

/// Compute orientation of point c relative to line ab.
///
/// Returns CounterClockwise if c is to the left of ab,
/// Clockwise if to the right, CoLinear if collinear.
///
/// Computed exactly in i128. Each coordinate is an i32, from -2^31 to 2^31 - 1,
/// so a difference p - q is at most 2^31 - 1 - (-2^31) = 2^32 - 1 and as small
/// as -(2^32 - 1), which fits in i64. Multiplying two differences is less than
/// 2^64 in size, and subtracting one product from the other is less than 2^65,
/// which fits in i128.
#[inline]
pub fn orient2d(a: &Coord, b: &Coord, c: &Coord) -> Orientation {
    let diff = |p: i32, q: i32| i128::from(i64::from(p) - i64::from(q));
    let det = diff(a.x, c.x) * diff(b.y, c.y) - diff(a.y, c.y) * diff(b.x, c.x);
    match det.signum() {
        1 => Orientation::CounterClockwise,
        -1 => Orientation::Clockwise,
        0 => Orientation::CoLinear,
        _ => unreachable!(),
    }
}

/// Compute orientation of point `p` relative to a line through `a` in direction `v`.
///
/// This is equivalent to `orient2d(a, a + v, p)` but avoids overflow
/// that would occur from computing `a + v`.
///
/// Returns CounterClockwise if p is to the left of the directed line,
/// Clockwise if to the right, CoLinear if collinear.
#[inline]
pub fn orient2d_vec(a: &Coord, v: &Coord, p: &Coord) -> Orientation {
    let sign = int_signum!((a.x - p.x) * v.y - (a.y - p.y) * v.x);
    match sign {
        1 => Orientation::CounterClockwise,
        -1 => Orientation::Clockwise,
        0 => Orientation::CoLinear,
        _ => unreachable!(),
    }
}

/// Compute orientation of point `p` relative to a line through `a` with normal `n`.
///
/// The line is defined by a point `a` and a normal vector `n` (perpendicular to the line).
/// This is equivalent to `orient2d_vec(a, (-n.y, n.x), p)` but expressed directly in
/// terms of the normal vector.
///
/// Returns CounterClockwise if p is on the side the normal points away from,
/// Clockwise if on the side the normal points to, CoLinear if on the line.
#[inline]
pub fn orient2d_normal(a: &Coord, n: &Coord, p: &Coord) -> Orientation {
    let sign = int_signum!((a.x - p.x) * n.x + (a.y - p.y) * n.y);
    match sign {
        1 => Orientation::CounterClockwise,
        -1 => Orientation::Clockwise,
        0 => Orientation::CoLinear,
        _ => unreachable!(),
    }
}

/// Compare squared distances from origin to p and q.
///
/// Returns Greater if dist(origin,p) > dist(origin,q), etc.
#[inline]
pub fn cmp_dist(origin: &Coord, p: &Coord, q: &Coord) -> Ordering {
    let sign = int_signum!(
        (square(p.x - origin.x) + square(p.y - origin.y))
            - (square(q.x - origin.x) + square(q.y - origin.y))
    );
    match sign {
        1 => Ordering::Greater,
        -1 => Ordering::Less,
        0 => Ordering::Equal,
        _ => unreachable!(),
    }
}

/// Compute whether point d lies inside the circumcircle of triangle abc.
///
/// Returns CounterClockwise if inside, Clockwise if outside, CoLinear if on the circle.
///
/// Note: This assumes the triangle abc is counter-clockwise. If clockwise,
/// the results are reversed.
#[inline]
pub fn incircle(a: &Coord, b: &Coord, c: &Coord, d: &Coord) -> Orientation {
    let sign = int_signum!(
        (a.x - d.x)
            * ((b.y - d.y) * (square(c.x - d.x) + square(c.y - d.y))
                - (c.y - d.y) * (square(b.x - d.x) + square(b.y - d.y)))
            + (a.y - d.y)
                * ((c.x - d.x) * (square(b.x - d.x) + square(b.y - d.y))
                    - (b.x - d.x) * (square(c.x - d.x) + square(c.y - d.y)))
            + (square(a.x - d.x) + square(a.y - d.y))
                * ((b.x - d.x) * (c.y - d.y) - (c.x - d.x) * (b.y - d.y))
    );

    match sign {
        1 => Orientation::CounterClockwise,
        -1 => Orientation::Clockwise,
        0 => Orientation::CoLinear,
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orient2d_ccw() {
        let a = Coord::new(0, 0);
        let b = Coord::new(1, 0);
        let c = Coord::new(0, 1);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CounterClockwise);
    }

    #[test]
    fn orient2d_cw() {
        let a = Coord::new(0, 0);
        let b = Coord::new(0, 1);
        let c = Coord::new(1, 0);
        assert_eq!(orient2d(&a, &b, &c), Orientation::Clockwise);
    }

    #[test]
    fn orient2d_collinear() {
        let a = Coord::new(0, 0);
        let b = Coord::new(1, 1);
        let c = Coord::new(2, 2);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CoLinear);
    }

    #[test]
    fn orient2d_large_values() {
        // Test with values that would overflow i32 * i32
        let big = i32::MAX / 2;
        let a = Coord::new(0, 0);
        let b = Coord::new(big, 0);
        let c = Coord::new(0, big);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CounterClockwise);
    }

    #[test]
    fn cmp_dist_equal() {
        let origin = Coord::new(0, 0);
        let p = Coord::new(3, 4); // dist = 5
        let q = Coord::new(5, 0); // dist = 5
        assert_eq!(cmp_dist(&origin, &p, &q), Ordering::Equal);
    }

    #[test]
    fn cmp_dist_greater() {
        let origin = Coord::new(0, 0);
        let p = Coord::new(4, 4);
        let q = Coord::new(3, 4);
        assert_eq!(cmp_dist(&origin, &p, &q), Ordering::Greater);
    }

    #[test]
    fn orient2d_vec_ccw() {
        let a = Coord::new(0, 0);
        let v = Coord::new(1, 0);
        let p = Coord::new(0, 1);
        assert_eq!(orient2d_vec(&a, &v, &p), Orientation::CounterClockwise);
    }

    #[test]
    fn orient2d_vec_cw() {
        let a = Coord::new(0, 0);
        let v = Coord::new(1, 0);
        let p = Coord::new(0, -1);
        assert_eq!(orient2d_vec(&a, &v, &p), Orientation::Clockwise);
    }

    #[test]
    fn orient2d_vec_collinear() {
        let a = Coord::new(0, 0);
        let v = Coord::new(1, 1);
        let p = Coord::new(2, 2);
        assert_eq!(orient2d_vec(&a, &v, &p), Orientation::CoLinear);
    }

    #[test]
    fn orient2d_normal_positive() {
        let a = Coord::new(0, 0);
        let n = Coord::new(0, 1);
        let p = Coord::new(0, -1);
        assert_eq!(orient2d_normal(&a, &n, &p), Orientation::CounterClockwise);
    }

    #[test]
    fn orient2d_normal_negative() {
        let a = Coord::new(0, 0);
        let n = Coord::new(0, 1);
        let p = Coord::new(0, 1);
        assert_eq!(orient2d_normal(&a, &n, &p), Orientation::Clockwise);
    }

    #[test]
    fn orient2d_normal_on_line() {
        let a = Coord::new(0, 0);
        let n = Coord::new(0, 1);
        let p = Coord::new(5, 0);
        assert_eq!(orient2d_normal(&a, &n, &p), Orientation::CoLinear);
    }

    #[test]
    fn incircle_inside() {
        let a = Coord::new(0, 0);
        let b = Coord::new(10, 0);
        let c = Coord::new(0, 10);
        let d = Coord::new(3, 3);
        assert_eq!(incircle(&a, &b, &c, &d), Orientation::CounterClockwise);
    }

    #[test]
    fn incircle_outside() {
        let a = Coord::new(0, 0);
        let b = Coord::new(10, 0);
        let c = Coord::new(0, 10);
        let d = Coord::new(100, 100);
        assert_eq!(incircle(&a, &b, &c, &d), Orientation::Clockwise);
    }

    #[test]
    fn incircle_on_circle() {
        let a = Coord::new(0, 0);
        let b = Coord::new(10, 0);
        let c = Coord::new(0, 10);
        let d = Coord::new(10, 10);
        assert_eq!(incircle(&a, &b, &c, &d), Orientation::CoLinear);
    }

    #[test]
    fn orient2d_largest_values() {
        let a = Coord::new(i32::MIN, i32::MAX);
        let b = Coord::new(i32::MAX, i32::MIN);
        let c = Coord::new(i32::MAX, i32::MAX);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CounterClockwise);
        assert_eq!(orient2d(&b, &a, &c), Orientation::Clockwise);
    }

    #[test]
    fn orient2d_sub_overflow() {
        // a.x - c.x = MIN - MAX overflows i32
        let a = Coord::new(i32::MIN, i32::MAX);
        let b = Coord::new(i32::MAX, 0);
        let c = Coord::new(i32::MAX, i32::MAX);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CounterClockwise);
    }

    #[test]
    fn orient2d_collinear_extremes() {
        let a = Coord::new(i32::MIN, i32::MIN);
        let b = Coord::new(0, 0);
        let c = Coord::new(i32::MAX, i32::MAX);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CoLinear);
    }

    quickcheck::quickcheck! {
        // i128 and BigInt should always be the same
        fn orient2d_matches_bigint(a: (i32, i32), b: (i32, i32), c: (i32, i32)) -> bool {
            let [a, b, c] = [a, b, c].map(|(x, y)| Coord::new(x, y));
            let expected = match int_signum!((a.x - c.x) * (b.y - c.y) - (a.y - c.y) * (b.x - c.x)) {
                1 => Orientation::CounterClockwise,
                -1 => Orientation::Clockwise,
                _ => Orientation::CoLinear,
            };
            orient2d(&a, &b, &c) == expected
        }
    }
}
