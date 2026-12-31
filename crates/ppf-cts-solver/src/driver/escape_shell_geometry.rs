//! Local, accepted-pose geometry for restoring the original shell side.

use super::escape_geometry;

type Vec3 = [f64; 3];
pub(super) type Triangle = [[f32; 3]; 3];

#[derive(Clone, Copy, Debug)]
pub(super) struct OriginalSide {
    sign: f64,
    pub(super) hand_weights: Vec3,
    pub(super) shell_weights: Vec3,
    pub(super) initial_distance_m: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RecoveryTarget {
    pub(super) outward: Vec3,
    pub(super) shell_weights: Vec3,
    pub(super) target: Vec3,
    pub(super) correction_m: f64,
}

/// Lower bound on the distance between point, segment, or triangle primitives.
pub(super) fn primitive_distance(a: &[[f32; 3]], b: &[[f32; 3]]) -> Option<f64> {
    if a.len() > 3 || b.len() > 3 {
        return None;
    }
    Some(escape_geometry::measure(a, b)?.gap.max(0.0))
}

/// A strictly separating direction at capture, suitable for transport in a
/// rigid body's frame when its primitive has no material face normal.
pub(super) fn capture_direction(a: &[[f32; 3]], b: &[[f32; 3]], thickness_m: f64) -> Option<Vec3> {
    if !nonnegative(thickness_m) || a.len() > 3 || b.len() > 3 {
        return None;
    }
    let separation = escape_geometry::measure(a, b)?;
    (separation.gap > thickness_m).then_some(separation.axis)
}

/// Signed, conservative projected gap from the current anchor toward the
/// original side. The caller transports `outward` if its anchor rotates.
pub(super) fn oriented_clearance(a: &[[f32; 3]], b: &[[f32; 3]], outward: Vec3) -> Option<f64> {
    let origin = as_f64(*a.first()?);
    b.first()?;
    let axis = unit(outward)?;
    let mut scale_m: f64 = 0.0;
    let mut extent = |point: [f32; 3]| {
        if !point.iter().all(|value| value.is_finite()) {
            return None;
        }
        let relative = sub(as_f64(point), origin);
        for coordinate in relative {
            scale_m = scale_m.max(coordinate.abs());
        }
        Some(dot(relative, axis))
    };
    let mut high = f64::NEG_INFINITY;
    let mut low = f64::INFINITY;
    for &point in a {
        high = high.max(extent(point)?);
    }
    for &point in b {
        low = low.min(extent(point)?);
    }
    // Covers subtraction from the shared origin, projection and subtraction
    // of extrema. The rounded direction lies within the unit ball.
    Some(low - high - 64.0 * f64::EPSILON * scale_m)
}

/// Capture from the separated, accepted pose preceding temporary penetration.
/// The hand face's stable vertex order can point to either side at capture.
pub(super) fn capture(hand: &Triangle, shell: &Triangle, thickness_m: f64) -> Option<OriginalSide> {
    if !nonnegative(thickness_m) {
        return None;
    }
    let normal = face_normal(hand)?;
    let positive = oriented_clearance(hand, shell, normal)?;
    let negative = oriented_clearance(hand, shell, scale(normal, -1.0))?;
    let (sign, side_gap) = if positive >= negative {
        (1.0, positive)
    } else {
        (-1.0, negative)
    };
    if side_gap <= thickness_m {
        return None;
    }
    let witness = closest_witness(hand, shell);
    Some(OriginalSide {
        sign,
        hand_weights: witness.hand,
        shell_weights: witness.shell,
        initial_distance_m: witness.squared.sqrt(),
    })
}

/// Target at a fixed material witness on the shell. The caller may convert
/// the bounded correction to force and distribute it by the shell weights.
pub(super) fn recovery_target(
    side: &OriginalSide,
    hand: &Triangle,
    shell: &Triangle,
    thickness_m: f64,
    cap_m: f64,
) -> Option<RecoveryTarget> {
    if !nonnegative(thickness_m) || !nonnegative(cap_m) {
        return None;
    }
    let outward = scale(face_normal(hand)?, side.sign);
    let gap = oriented_clearance(hand, shell, outward)?;
    let correction_m = (thickness_m - gap).clamp(0.0, cap_m);
    let point = weighted_point(shell, side.shell_weights);
    Some(RecoveryTarget {
        outward,
        shell_weights: side.shell_weights,
        target: add(point, scale(outward, correction_m)),
        correction_m,
    })
}

/// Strictly positive clearance in the original half-space and from every
/// supplied hand triangle. Include all triangles within the thickness of the
/// shell patch in `nearby_hand`, using conservative AABBs if filtering.
pub(super) fn certify_release(
    side: &OriginalSide,
    anchor_hand: &Triangle,
    shell_patch: &[Triangle],
    nearby_hand: &[Triangle],
    thickness_m: f64,
) -> Option<f64> {
    if !nonnegative(thickness_m) || shell_patch.is_empty() {
        return None;
    }
    let outward = scale(face_normal(anchor_hand)?, side.sign);
    let mut margin_m = f64::INFINITY;
    for shell in shell_patch {
        let on_side = oriented_clearance(anchor_hand, shell, outward)? - thickness_m;
        if on_side <= 0.0 {
            return None;
        }
        margin_m = margin_m.min(on_side);
        for hand in nearby_hand {
            let gap = primitive_distance(hand, shell)? - thickness_m;
            if gap <= 0.0 {
                return None;
            }
            margin_m = margin_m.min(gap);
        }
    }
    Some(margin_m)
}

fn nonnegative(value: f64) -> bool {
    value >= 0.0 && value.is_finite()
}

fn face_normal(triangle: &Triangle) -> Option<Vec3> {
    let [a, b, c] = triangle.map(as_f64);
    let u = sub(b, a);
    let v = sub(c, a);
    let w = sub(c, b);
    let normal = cross(u, v);
    let longest_sq = dot(u, u).max(dot(v, v)).max(dot(w, w));
    // Reject degenerate/sliver anchor faces whose material orientation cannot
    // be determined reliably. The generic distance test still handles them.
    if dot(normal, normal).sqrt() <= 1e-12 * longest_sq {
        return None;
    }
    unit(normal)
}

fn unit(vector: Vec3) -> Option<Vec3> {
    let length = dot(vector, vector).sqrt();
    (length.is_finite() && length > 0.0).then(|| scale(vector, (1.0 - 8.0 * f64::EPSILON) / length))
}

struct Witness {
    hand: Vec3,
    shell: Vec3,
    squared: f64,
}

fn closest_witness(hand: &Triangle, shell: &Triangle) -> Witness {
    let origin = as_f64(hand[0]);
    let hand = hand.map(|point| sub(as_f64(point), origin));
    let shell = shell.map(|point| sub(as_f64(point), origin));
    let mut best = Witness {
        hand: [1.0, 0.0, 0.0],
        shell: [1.0, 0.0, 0.0],
        squared: f64::INFINITY,
    };
    let mut offer = |a: Vec3, b: Vec3| {
        let delta = sub(combine(hand, a), combine(shell, b));
        let squared = dot(delta, delta);
        if squared < best.squared {
            best = Witness {
                hand: a,
                shell: b,
                squared,
            };
        }
    };
    for i in 0..3 {
        if let Some(shell_weights) = face_projection(hand[i], shell) {
            offer(vertex(i), shell_weights);
        }
        if let Some(hand_weights) = face_projection(shell[i], hand) {
            offer(hand_weights, vertex(i));
        }
        let next_i = (i + 1) % 3;
        for j in 0..3 {
            let next_j = (j + 1) % 3;
            visit_segment_pairs(hand[i], hand[next_i], shell[j], shell[next_j], |t, s| {
                offer(edge(i, next_i, t), edge(j, next_j, s));
            });
        }
    }
    best
}

fn face_projection(point: Vec3, [a, b, c]: [Vec3; 3]) -> Option<Vec3> {
    let u = sub(b, a);
    let v = sub(c, a);
    let delta = sub(point, a);
    let normal = cross(u, v);
    let squared = dot(normal, normal);
    let t = dot(cross(delta, v), normal) / squared;
    let s = dot(cross(u, delta), normal) / squared;
    (t >= 0.0 && s >= 0.0 && t + s <= 1.0).then_some([1.0 - (t + s), t, s])
}

fn visit_segment_pairs(a: Vec3, b: Vec3, c: Vec3, d: Vec3, mut offer: impl FnMut(f64, f64)) {
    let u = sub(b, a);
    let v = sub(d, c);
    let delta = sub(c, a);
    let uu = dot(u, u);
    let vv = dot(v, v);
    let uv = dot(u, v);
    let du = dot(delta, u);
    let dv = dot(delta, v);
    if vv > 0.0 {
        offer(0.0, (-dv / vv).clamp(0.0, 1.0));
        offer(1.0, ((uv - dv) / vv).clamp(0.0, 1.0));
    }
    if uu > 0.0 {
        offer((du / uu).clamp(0.0, 1.0), 0.0);
        offer(((du + uv) / uu).clamp(0.0, 1.0), 1.0);
    }
    let normal = cross(u, v);
    let determinant = dot(normal, normal);
    let t = dot(cross(delta, v), normal) / determinant;
    let s = dot(cross(delta, u), normal) / determinant;
    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&s) {
        offer(t, s);
    }
    if uu == 0.0 && vv == 0.0 {
        offer(0.0, 0.0);
    }
}

fn vertex(i: usize) -> Vec3 {
    let mut weights = [0.0; 3];
    weights[i] = 1.0;
    weights
}

fn edge(i: usize, j: usize, t: f64) -> Vec3 {
    let mut weights = [0.0; 3];
    weights[i] = 1.0 - t;
    weights[j] = t;
    weights
}

fn weighted_point(triangle: &Triangle, weights: Vec3) -> Vec3 {
    combine(triangle.map(as_f64), weights)
}

fn combine(points: [Vec3; 3], weights: Vec3) -> Vec3 {
    add(
        add(scale(points[0], weights[0]), scale(points[1], weights[1])),
        scale(points[2], weights[2]),
    )
}

fn as_f64(point: [f32; 3]) -> Vec3 {
    point.map(f64::from)
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}

fn scale(v: Vec3, factor: f64) -> Vec3 {
    v.map(|x| x * factor)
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

#[cfg(test)]
mod tests {
    use super::*;

    const HAND: Triangle = [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]];

    fn shell(z: f32) -> Triangle {
        [[-0.5, -0.5, z], [0.5, -0.5, z], [0.0, 0.5, z]]
    }

    #[test]
    fn refuses_wrong_side_even_after_unsigned_separation() {
        let side = capture(&HAND, &shell(0.2), 0.1).unwrap();
        assert!((side.initial_distance_m - 0.2).abs() < 1e-7);
        assert!(primitive_distance(&HAND, &shell(-1.0)).unwrap() > 0.9);
        assert!(certify_release(&side, &HAND, &[shell(-1.0)], &[], 0.1).is_none());
        let gap = certify_release(&side, &HAND, &[shell(0.2)], &[HAND], 0.1).unwrap();
        assert!(gap > 0.099 && gap < 0.101);
    }

    #[test]
    fn tracks_winding_and_follows_rigid_hand_rotation() {
        let reverse = [HAND[0], HAND[2], HAND[1]];
        let start = shell(0.2);
        for hand in [HAND, reverse] {
            let side = capture(&hand, &start, 0.1).unwrap();
            let rotate = |[x, y, z]: [f32; 3]| [x + 3.0, -z - 2.0, y + 1.0];
            let current_hand = hand.map(rotate);
            let current_shell = shell(-0.2).map(rotate);
            assert!(certify_release(&side, &current_hand, &[current_shell], &[], 0.1).is_none());
            assert!(
                certify_release(&side, &current_hand, &[start.map(rotate)], &[], 0.1).is_some()
            );
            let target = recovery_target(&side, &current_hand, &current_shell, 0.1, 0.04).unwrap();
            assert_eq!(target.correction_m, 0.04);
            assert!(target.outward[1] < -0.999);
            let witness = weighted_point(&current_shell, target.shell_weights);
            assert!((target.target[1] - witness[1] + 0.04).abs() < 1e-10);
            assert!((side.hand_weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        }
    }

    #[test]
    fn requires_thickness_neighbour_clearance_and_whole_deforming_patch() {
        let side = capture(&HAND, &shell(0.2), 0.01).unwrap();
        let blocked = [[-1.0, 0.0, 0.2], [1.0, 0.0, 0.2], [1.0, 1.0, 0.2]];
        assert!(certify_release(&side, &HAND, &[shell(0.2)], &[blocked], 0.01).is_none());
        let close = shell(0.205);
        assert!(certify_release(&side, &HAND, &[shell(0.2)], &[close], 0.01).is_none());
        let mut folded = shell(0.2);
        folded[2][2] = -0.02;
        assert!(certify_release(&side, &HAND, &[shell(0.2), folded], &[], 0.01).is_none());
        assert!(capture(&HAND, &folded, 0.0).is_none());
        assert!(capture(&[HAND[0]; 3], &shell(0.2), 0.0).is_none());
    }

    #[test]
    fn primitive_certificates_cover_pp_pe_ee_pf() {
        let point = [[0.0, 0.0, 0.5]];
        let origin = [[0.0, 0.0, 0.0]];
        let edge = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let cross_at_z = |z| [[0.0, -1.0, z], [0.0, 1.0, z]];
        let separated_edge = cross_at_z(0.5);
        for (a, b) in [
            (&origin[..], &point[..]),
            (&edge[..], &point[..]),
            (&edge[..], &separated_edge[..]),
            (&HAND[..], &point[..]),
        ] {
            let gap = primitive_distance(a, b).unwrap();
            assert!(gap > 0.4999 && gap <= 0.5);
            let outward = capture_direction(a, b, 0.4).unwrap();
            assert!(oriented_clearance(a, b, outward).unwrap() > 0.49);
        }
        assert_eq!(primitive_distance(&edge, &cross_at_z(0.0)), Some(0.0));
        assert!(capture_direction(&edge, &cross_at_z(0.0), 0.0).is_none());
        assert!(primitive_distance(&[], &point).is_none());
        assert!(oriented_clearance(&edge, &point, [0.0; 3]).is_none());
    }

    #[test]
    fn nearest_witness_can_be_edge_edge_interior() {
        let hand = [[-2.0, -0.2, 0.0], [2.0, -0.2, 0.0], [-2.0, 0.2, 0.0]];
        let shell = [[-0.2, -2.0, 0.5], [-0.2, 2.0, 0.5], [0.2, -2.0, 0.5]];
        let side = capture(&hand, &shell, 0.01).unwrap();
        assert!((side.initial_distance_m - 0.5).abs() < 1e-12);
        assert_eq!(
            side.hand_weights
                .iter()
                .filter(|&&weight| weight > 0.0)
                .count(),
            2
        );
        assert_eq!(
            side.shell_weights
                .iter()
                .filter(|&&weight| weight > 0.0)
                .count(),
            2
        );
        let hand_point = weighted_point(&hand, side.hand_weights);
        let shell_point = weighted_point(&shell, side.shell_weights);
        assert!((shell_point[0] - hand_point[0]).abs() < 1e-12);
        assert!((shell_point[1] - hand_point[1]).abs() < 1e-12);
    }
}
