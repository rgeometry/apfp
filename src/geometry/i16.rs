//! Geometric predicates for i16 coordinates.
//!
//! These predicates are exact and will never overflow, regardless of
//! input values. They use appropriately-sized arithmetic internally.

pub use super::Orientation;
use std::cmp::Ordering;

/// 2D coordinate with i16 components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Coord {
    pub x: i16,
    pub y: i16,
}

impl Coord {
    pub fn new(x: i16, y: i16) -> Self {
        Self { x, y }
    }
}

impl From<(i16, i16)> for Coord {
    fn from(value: (i16, i16)) -> Self {
        Coord::new(value.0, value.1)
    }
}

/// Compute orientation of point c relative to line ab.
///
/// Returns CounterClockwise if c is to the left of ab,
/// Clockwise if to the right, CoLinear if collinear.
#[inline]
pub fn orient2d(a: &Coord, b: &Coord, c: &Coord) -> Orientation {
    // a difference is less than 2^16, so the result is less than 2^33
    let diff = |p: i16, q: i16| i64::from(p) - i64::from(q);
    let det = diff(a.x, c.x) * diff(b.y, c.y) - diff(a.y, c.y) * diff(b.x, c.x);
    let sign = det.signum() as i32;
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
    // |a - p| < 2^16 and |v| <= 2^15, so |det| < 2^32, which fits in i64
    let diff = |p: i16, q: i16| i64::from(p) - i64::from(q);
    let det = diff(a.x, p.x) * i64::from(v.y) - diff(a.y, p.y) * i64::from(v.x);
    let sign = det.signum() as i32;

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
    // |a - p| < 2^16 and |n| <= 2^15, so |det| < 2^32, which fits in i64
    let diff = |p: i16, q: i16| i64::from(p) - i64::from(q);
    let det = diff(a.x, p.x) * i64::from(n.x) + diff(a.y, p.y) * i64::from(n.y);
    let sign = det.signum() as i32;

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
    // each difference is less than 2^16 in magnitude, so a squared distance is less than 2^33
    let diff = |p: i16, q: i16| i64::from(p) - i64::from(q);
    let square = |v: i64| v * v;

    let det = (square(diff(p.x, origin.x)) + square(diff(p.y, origin.y)))
        - (square(diff(q.x, origin.x)) + square(diff(q.y, origin.y)));

    let sign = det.signum() as i32;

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
    // each difference is less than 2^16, so the result is less than 2^68
    let diff = |p: i16, q: i16| i128::from(p) - i128::from(q);
    let square = |v: i128| v * v;

    let (adx, ady) = (diff(a.x, d.x), diff(a.y, d.y));
    let (bdx, bdy) = (diff(b.x, d.x), diff(b.y, d.y));
    let (cdx, cdy) = (diff(c.x, d.x), diff(c.y, d.y));

    let det = adx * (bdy * (square(cdx) + square(cdy)) - cdy * (square(bdx) + square(bdy)))
        + ady * (cdx * (square(bdx) + square(bdy)) - bdx * (square(cdx) + square(cdy)))
        + (square(adx) + square(ady)) * (bdx * cdy - cdx * bdy);
    let sign = det.signum() as i32;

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
        let b = Coord::new(100, 0);
        let c = Coord::new(50, 100);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CounterClockwise);
    }

    #[test]
    fn orient2d_cw() {
        let a = Coord::new(0, 0);
        let b = Coord::new(50, 100);
        let c = Coord::new(100, 0);
        assert_eq!(orient2d(&a, &b, &c), Orientation::Clockwise);
    }

    #[test]
    fn orient2d_collinear() {
        let a = Coord::new(0, 0);
        let b = Coord::new(100, 100);
        let c = Coord::new(200, 200);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CoLinear);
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
        let b = Coord::new(100, 0);
        let c = Coord::new(0, 100);
        let d = Coord::new(30, 30);
        assert_eq!(incircle(&a, &b, &c, &d), Orientation::CounterClockwise);
    }

    #[test]
    fn incircle_outside() {
        let a = Coord::new(0, 0);
        let b = Coord::new(100, 0);
        let c = Coord::new(0, 100);
        let d = Coord::new(1000, 1000);
        assert_eq!(incircle(&a, &b, &c, &d), Orientation::Clockwise);
    }

    #[test]
    fn incircle_on_circle() {
        let a = Coord::new(0, 0);
        let b = Coord::new(100, 0);
        let c = Coord::new(0, 100);
        let d = Coord::new(100, 100);
        assert_eq!(incircle(&a, &b, &c, &d), Orientation::CoLinear);
    }

    #[test]
    fn extreme_values() {
        // Really big values
        let (min, max) = (i16::MIN, i16::MAX);
        let a = Coord::new(min, min);
        let b = Coord::new(max, min);
        let c = Coord::new(max, max);
        let d = Coord::new(min, max);
        assert_eq!(orient2d(&a, &b, &c), Orientation::CounterClockwise);
        assert_eq!(incircle(&a, &b, &c, &d), Orientation::CoLinear);
        assert_eq!(
            incircle(&a, &b, &c, &Coord::new(0, 0)),
            Orientation::CounterClockwise
        );
    }

    #[test]
    fn extreme_values_vec_normal_dist() {
        let (min, max) = (i16::MIN, i16::MAX);
        let a = Coord::new(min, min);
        let p = Coord::new(max, max);
        let v = Coord::new(max, min);
        let n = Coord::new(min, min);
        assert_eq!(orient2d_vec(&a, &v, &p), Orientation::CounterClockwise);
        assert_eq!(orient2d_normal(&a, &n, &p), Orientation::CounterClockwise);
        assert_eq!(
            cmp_dist(&a, &p, &Coord::new(max, max - 1)),
            Ordering::Greater
        );
    }
}
