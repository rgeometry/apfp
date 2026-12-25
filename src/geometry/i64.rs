//! Geometric predicates for i64 coordinates.
//!
//! These predicates are exact and will never overflow, regardless of
//! input values. They use appropriately-sized arithmetic internally.

pub use super::Orientation;
use crate::int_signum;
use std::cmp::Ordering;

/// 2D coordinate with i64 components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Coord {
    pub x: i64,
    pub y: i64,
}

impl Coord {
    pub fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }
}

impl From<(i64, i64)> for Coord {
    fn from(value: (i64, i64)) -> Self {
        Coord::new(value.0, value.1)
    }
}

/// Exact orient2d in i128, returns none if the difference overflows i64.
///
/// If p - q fits in i64 then it is at most 2^63 - 1 and as small as -2^63.
/// Multiplying two differences is at most 2^126 or as small as -2^126 + 2^63.
/// Subtracting one product from the other is then at most 2^127 - 2^63
/// and as small as -2^127 + 2^63, which fits in i128 (-2^127 to 2^127 - 1).
#[inline]
fn orient2d_small(a: &Coord, b: &Coord, c: &Coord) -> Option<i32> {
    // p - q needs to fit in i64, if it does change to i128
    let diff = |p: i64, q: i64| p.checked_sub(q).map(i128::from);
    let det = diff(a.x, c.x)? * diff(b.y, c.y)? - diff(a.y, c.y)? * diff(b.x, c.x)?;
    Some(det.signum() as i32)
}

/// Compute orientation of point c relative to line ab exactly.
#[inline]
fn orient2d_exact(a: &Coord, b: &Coord, c: &Coord) -> i32 {
    int_signum!((a.x - c.x) * (b.y - c.y) - (a.y - c.y) * (b.x - c.x))
}

/// Compute orientation of point c relative to line ab.
///
/// Returns CounterClockwise if c is to the left of ab,
/// Clockwise if to the right, CoLinear if collinear.
#[inline]
pub fn orient2d(a: &Coord, b: &Coord, c: &Coord) -> Orientation {
    let sign = orient2d_small(a, b, c).unwrap_or_else(|| orient2d_exact(a, b, c));
    match sign {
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

/// Fast exact incircle for small coordinates, returns a sign or none if inputs are too big
///
/// Only runs if input coordinate distances are less than 2^30 then squared distances
/// are less than 2^61, so the products in the cross product are less than 2^122 and
/// their sum is less than 2^124 and cannot overflow 2^127.
#[inline]
fn incircle_small(a: &Coord, b: &Coord, c: &Coord, d: &Coord) -> Option<i32> {
    const LIMIT: u64 = 1 << 30;
    // makes sure p - q fits in i64, and then check to see if the difference
    // is smaller than limit, otherwise returns none
    let diff = |p: i64, q: i64| {
        p.checked_sub(q)
            .filter(|v| v.unsigned_abs() < LIMIT)
            .map(i128::from)
    };

    let (adx, ady) = (diff(a.x, d.x)?, diff(a.y, d.y)?);
    let (bdx, bdy) = (diff(b.x, d.x)?, diff(b.y, d.y)?);
    let (cdx, cdy) = (diff(c.x, d.x)?, diff(c.y, d.y)?);

    // squared distances from d
    let ad2 = adx * adx + ady * ady;
    let bd2 = bdx * bdx + bdy * bdy;
    let cd2 = cdx * cdx + cdy * cdy;

    let det = ad2 * (bdx * cdy - cdx * bdy)
        + bd2 * (cdx * ady - adx * cdy)
        + cd2 * (adx * bdy - bdx * ady);
    Some(det.signum() as i32)
}

/// Compute whether point d lies inside the circumcircle of triangle abc exactly.
#[inline]
fn incircle_exact(a: &Coord, b: &Coord, c: &Coord, d: &Coord) -> i32 {
    int_signum!(
        (a.x - d.x)
            * ((b.y - d.y) * (square(c.x - d.x) + square(c.y - d.y))
                - (c.y - d.y) * (square(b.x - d.x) + square(b.y - d.y)))
            + (a.y - d.y)
                * ((c.x - d.x) * (square(b.x - d.x) + square(b.y - d.y))
                    - (b.x - d.x) * (square(c.x - d.x) + square(c.y - d.y)))
            + (square(a.x - d.x) + square(a.y - d.y))
                * ((b.x - d.x) * (c.y - d.y) - (c.x - d.x) * (b.y - d.y))
    )
}

/// Compute whether point d lies inside the circumcircle of triangle abc.
///
/// Returns CounterClockwise if inside, Clockwise if outside, CoLinear if on the circle.
///
/// Note: This assumes the triangle abc is counter-clockwise. If clockwise,
/// the results are reversed.
#[inline]
pub fn incircle(a: &Coord, b: &Coord, c: &Coord, d: &Coord) -> Orientation {
    let sign = incircle_small(a, b, c, d).unwrap_or_else(|| incircle_exact(a, b, c, d));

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
        // Test with values that would overflow i64 * i64
        let big = i64::MAX / 4;
        let a = Coord::new(0, 0);
        let b = Coord::new(big, 0);
        let c = Coord::new(0, big);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CounterClockwise);
    }

    #[test]
    fn orient2d_vec_large() {
        let big = i64::MAX / 4;
        let a = Coord::new(0, 0);
        let v = Coord::new(big, 0);
        let p = Coord::new(0, big);
        assert_eq!(orient2d_vec(&a, &v, &p), Orientation::CounterClockwise);
    }

    #[test]
    fn orient2d_normal_large() {
        let big = i64::MAX / 4;
        let a = Coord::new(0, 0);
        let n = Coord::new(big, big);
        let p = Coord::new(-1, -1);
        assert_eq!(orient2d_normal(&a, &n, &p), Orientation::CounterClockwise);
    }

    #[test]
    fn cmp_dist_equal() {
        let origin = Coord::new(0, 0);
        let p = Coord::new(3, 4);
        let q = Coord::new(5, 0);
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
    fn incircle_large_values() {
        // too far apart for the i128 shortcut, so this takes the exact path
        let big = i64::MAX / 4;
        let a = Coord::new(0, 0);
        let b = Coord::new(big, 0);
        let c = Coord::new(0, big);
        let d = Coord::new(1, 1);
        assert_eq!(incircle(&a, &b, &c, &d), Orientation::CounterClockwise);
    }

    #[test]
    fn incircle_min_value() {
        let a = Coord::new(i64::MIN, 0);
        let b = Coord::new(0, -1);
        let c = Coord::new(1, 0);
        let d = Coord::new(0, 0);
        assert!(incircle_small(&a, &b, &c, &d).is_none());
    }

    #[test]
    fn incircle_small_sub_overflow() {
        // a.x - d.x overflows i64, plain subtraction would wrap to -1.
        let a = Coord::new(i64::MAX, 0);
        let b = Coord::new(i64::MIN + 1, 0);
        let c = Coord::new(i64::MIN, 1);
        let d = Coord::new(i64::MIN, 0);
        assert_eq!(incircle_small(&a, &b, &c, &d), None);
    }

    quickcheck::quickcheck! {
        fn incircle_small_matches_exact(
            a: (i32, i32),
            b: (i32, i32),
            c: (i32, i32),
            d: (i32, i32)
        ) -> bool {
            let [a, b, c, d] = [a, b, c, d].map(|(x, y)| Coord::new((x >> 2) as i64, (y >> 2) as i64));
            incircle_small(&a, &b, &c, &d) == Some(incircle_exact(&a, &b, &c, &d))
        }
    }

    #[test]
    fn orient2d_small_largest_values() {
        // a.x - c.x and b.y - c.y are both i64::MIN, so their product is 2^126,
        // and the other product is i64::MAX * i64::MIN: the biggest det possible
        // that fits in orient2d_small
        let c = Coord::new(0, 0);
        let a = Coord::new(i64::MIN, i64::MAX);
        let b = Coord::new(i64::MIN, i64::MIN);
        assert_eq!(orient2d_small(&a, &b, &c), Some(orient2d_exact(&a, &b, &c)));
        assert_eq!(orient2d_small(&a, &b, &c), Some(1));
    }

    #[test]
    fn orient2d_small_sub_overflow() {
        // a.x - c.x overflows i64, so the fast path should return none
        let a = Coord::new(i64::MAX, 0);
        let b = Coord::new(0, 1);
        let c = Coord::new(-1, 0);
        assert_eq!(orient2d_small(&a, &b, &c), None);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CounterClockwise);
    }

    quickcheck::quickcheck! {
        // Fast and exact should always be the same
        fn orient2d_small_matches_exact(a: (i64, i64), b: (i64, i64), c: (i64, i64)) -> bool {
            let [a, b, c] = [a, b, c].map(|(x, y)| Coord::new(x, y));
            match orient2d_small(&a, &b, &c) {
                Some(sign) => sign == orient2d_exact(&a, &b, &c),
                None => true,
            }
        }
    }
}
