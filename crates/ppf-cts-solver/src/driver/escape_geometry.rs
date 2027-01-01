//! Host-side separation certificates for pairs of convex point sets.

type Vec3 = [f64; 3];
const MAX_ITERATIONS: usize = 24;

pub(super) struct Separation {
    /// Positive values certify at least this much separation, in metres.
    /// Negative values are directional estimates, not penetration depths.
    pub(super) gap: f64,
    /// Direction of the measured projection from the first hull to the second.
    pub(super) axis: Vec3,
}

pub(super) fn measure(a: &[[f32; 3]], b: &[[f32; 3]]) -> Option<Separation> {
    let (min_a, max_a) = bounds(a)?;
    let (min_b, max_b) = bounds(b)?;
    let delta = std::array::from_fn(|i| 0.5 * ((min_b[i] - min_a[i]) + (max_b[i] - max_a[i])));
    // Shift the projections so their arithmetic error depends on the extent of
    // the pair, independent of its translation in world space.
    let origin = min_a;
    let scale = (0..3)
        .map(|i| max_a[i].max(max_b[i]) - min_a[i].min(min_b[i]))
        .fold(0.0, f64::max);
    // Each shifted coordinate is bounded by scale. This margin covers the
    // rounded coordinate differences, dot products, and final subtraction.
    let margin = 64.0 * f64::EPSILON * scale;
    let mut axis = direction(delta).unwrap_or([1.0, 0.0, 0.0]);
    let mut best = Separation {
        gap: f64::NEG_INFINITY,
        axis,
    };

    // These inexpensive directions also give a useful signed measurement when
    // GJK reaches an overlap and has no nonzero closest-point direction.
    for i in 0..3 {
        let mut coordinate_axis = [0.0; 3];
        let gap = if delta[i] < 0.0 {
            coordinate_axis[i] = -1.0;
            min_a[i] - max_b[i]
        } else {
            coordinate_axis[i] = 1.0;
            min_b[i] - max_a[i]
        };
        keep_best(&mut best, coordinate_axis, gap - margin);
    }

    let mut simplex = [[0.0; 3]; 4];
    let mut count = 0;
    let mut upper = f64::INFINITY;
    for _ in 0..MAX_ITERATIONS {
        let (point, gap) = support(a, b, origin, axis);
        keep_best(&mut best, axis, gap - margin);
        if (best.gap > 0.0 && upper <= best.gap + 4.0 * margin) || simplex[..count].contains(&point)
        {
            break;
        }
        simplex[count] = point;
        count += 1;
        let closest = reduce_simplex(&mut simplex, &mut count);
        upper = dot(closest, closest).sqrt();
        if upper <= margin {
            break;
        }
        axis = direction(closest)?;
    }
    Some(best)
}

fn keep_best(best: &mut Separation, axis: Vec3, gap: f64) {
    if gap > best.gap {
        *best = Separation { gap, axis };
    }
}

fn bounds(vertices: &[[f32; 3]]) -> Option<(Vec3, Vec3)> {
    let mut min = vertices.first()?.map(f64::from);
    let mut max = min;
    for p in vertices {
        for i in 0..3 {
            if !p[i].is_finite() {
                return None;
            }
            min[i] = min[i].min(f64::from(p[i]));
            max[i] = max[i].max(f64::from(p[i]));
        }
    }
    Some((min, max))
}

fn support(a: &[[f32; 3]], b: &[[f32; 3]], origin: Vec3, axis: Vec3) -> (Vec3, f64) {
    let mut max_a = f64::NEG_INFINITY;
    let mut min_b = f64::INFINITY;
    let mut point_a = a[0];
    let mut point_b = b[0];
    for &p in a {
        let projection = dot(sub(p.map(f64::from), origin), axis);
        if projection > max_a {
            max_a = projection;
            point_a = p;
        }
    }
    for &p in b {
        let projection = dot(sub(p.map(f64::from), origin), axis);
        if projection < min_b {
            min_b = projection;
            point_b = p;
        }
    }
    (
        sub(point_b.map(f64::from), point_a.map(f64::from)),
        min_b - max_a,
    )
}

fn direction(v: Vec3) -> Option<Vec3> {
    let length = dot(v, v).sqrt();
    // Keep the rounded direction within the unit ball so its projection
    // cannot overstate the Euclidean distance.
    (length > 0.0).then(|| scale(v, (1.0 - 8.0 * f64::EPSILON) / length))
}

fn reduce_simplex(simplex: &mut [Vec3; 4], count: &mut usize) -> Vec3 {
    // Check the orthogonal projection onto every face, edge, and vertex.
    // A degenerate affine span is covered by its lower-dimensional subsets.
    let mut best = simplex[0];
    let mut best_sq = dot(best, best);
    let mut active = 1;
    for mask in 2..(1 << *count) {
        let mut points = [[0.0; 3]; 4];
        let mut len = 0;
        for (i, &p) in simplex[..*count].iter().enumerate() {
            if mask & (1 << i) != 0 {
                points[len] = p;
                len += 1;
            }
        }
        if let Some(p) = closest_in_face(points, len) {
            let squared = dot(p, p);
            if squared < best_sq {
                best = p;
                best_sq = squared;
                active = mask;
            }
        }
    }
    let mut reduced = 0;
    for i in 0..*count {
        if active & (1 << i) != 0 {
            simplex[reduced] = simplex[i];
            reduced += 1;
        }
    }
    *count = reduced;
    best
}

fn closest_in_face(points: [Vec3; 4], len: usize) -> Option<Vec3> {
    let [a, b, c, d] = points;
    if len == 1 {
        return Some(a);
    }
    let u = sub(b, a);
    let to_origin = scale(a, -1.0);
    if len == 2 {
        let t = dot(to_origin, u) / dot(u, u);
        return (0.0..=1.0).contains(&t).then(|| add(a, scale(u, t)));
    }
    let v = sub(c, a);
    let normal = cross(u, v);
    if len == 3 {
        let normal_sq = dot(normal, normal);
        let t = dot(cross(to_origin, v), normal) / normal_sq;
        let s = dot(cross(u, to_origin), normal) / normal_sq;
        return (t >= 0.0 && s >= 0.0 && t + s <= 1.0)
            .then(|| add(a, add(scale(u, t), scale(v, s))));
    }
    let w = sub(d, a);
    let volume = dot(normal, w);
    let t = dot(cross(to_origin, v), w) / volume;
    let s = dot(cross(u, to_origin), w) / volume;
    let r = dot(normal, to_origin) / volume;
    (t >= 0.0 && s >= 0.0 && r >= 0.0 && t + s + r <= 1.0).then_some([0.0; 3])
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}

fn scale(v: Vec3, factor: f64) -> Vec3 {
    v.map(|x| x * factor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_non_axis_aligned_gap_between_thin_hulls() {
        let a = [[-2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [2.0, 2.0, 0.001]];
        let b = [
            [-1.125, -0.875, 0.0],
            [2.875, 3.125, 0.0],
            [2.875, 3.125, 0.001],
        ];
        let separation = measure(&a, &b).unwrap();
        let expected = 0.25 / 2.0_f64.sqrt();
        assert!(separation.gap > expected - 1e-10 && separation.gap <= expected);
        assert!(separation.axis[0] < -0.7 && separation.axis[1] > 0.7);
        let reversed = measure(&b, &a).unwrap();
        assert!((reversed.gap - separation.gap).abs() < 1e-10);
        assert!(dot(reversed.axis, separation.axis) < -0.999);
    }

    #[test]
    fn touching_intersecting_and_contained_hulls_are_not_separated() {
        let a = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ];
        assert!(measure(&a, &[[0.5, 0.5, 0.5]]).unwrap().gap < 0.0);
        assert!(measure(&a, &[[0.5, 0.5, 1.0]]).unwrap().gap <= 0.0);
        assert!(
            measure(&a, &[[0.5, 0.5, -1.0], [0.5, 0.5, 2.0]])
                .unwrap()
                .gap
                <= 0.0
        );
    }

    #[test]
    fn measures_point_distance_and_close_parallel_planes() {
        let point_pair = measure(&[[0.0; 3]], &[[1.0, 2.0, 2.0]]).unwrap();
        assert!(point_pair.gap <= 3.0 && point_pair.gap > 3.0 - 1e-10);
        let plane = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let gap = 1e-9_f32;
        let layer = plane.map(|[x, y, _]| [x, y, gap]);
        let separation = measure(&plane, &layer).unwrap();
        assert!(separation.gap > f64::from(gap) * 0.9999);
        assert!(separation.gap <= f64::from(gap));
    }

    #[test]
    fn rejects_invalid_input_and_measures_coincident_points() {
        assert!(measure(&[], &[[0.0; 3]]).is_none());
        assert!(measure(&[[f32::NAN, 0.0, 0.0]], &[[0.0; 3]]).is_none());
        assert!(measure(&[[0.0; 3]], &[[0.0, f32::INFINITY, 0.0]]).is_none());
        assert_eq!(measure(&[[0.0; 3]], &[[0.0; 3]]).unwrap().gap, 0.0);
    }

    #[test]
    fn large_world_coordinates_do_not_hide_a_diagonal_gap() {
        let offset = 1_048_576.0_f32;
        let a = [
            [offset, offset, offset],
            [offset + 4.0, offset + 4.0, offset],
        ];
        let b = [
            [offset + 1.0, offset + 1.25, offset],
            [offset + 5.0, offset + 5.25, offset],
        ];
        let gap = measure(&a, &b).unwrap().gap;
        let expected = 0.25 / 2.0_f64.sqrt();
        assert!(gap > expected - 1e-10 && gap <= expected);
    }
}
