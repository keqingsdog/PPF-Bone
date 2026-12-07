//! Bound the tangent update's relative PDRD shape inflation before CCD acceptance.
use super::scene::{Fatal, FatalResult};

/// Maximum relative inflation per Newton iteration. For a small rotation
/// by angle a, the tangent move inflates the body by approximately a²/2.
const INFLATION_TOLERANCE: f64 = 1e-3;

/// Shrink the line-search fraction using the largest body rotation. The
/// returned fraction is a prefix of the collision-checked Newton direction;
/// the caller still certifies the actual rounded positions for that prefix.
pub(super) fn bound_rotation(dtheta: &[f32], rescale: f32, fraction: f32) -> FatalResult<f32> {
    let mut largest: f64 = 0.0;
    for turn in dtheta.chunks_exact(3) {
        let [x, y, z] = [turn[0], turn[1], turn[2]].map(f64::from);
        let length = (x * x + y * y + z * z).sqrt();
        if !length.is_finite() {
            return Err(Fatal::invariant(
                "nonfinite PDRD rotation during line search",
            ));
        }
        largest = largest.max(length);
    }
    let allowed = (2.0 * INFLATION_TOLERANCE).sqrt();
    let scaled = largest * f64::from(rescale);
    if scaled * f64::from(fraction) <= allowed {
        return Ok(fraction);
    }
    let limit = allowed / scaled;
    let rounded = limit as f32;
    // Never round up beyond the geometric ceiling in the device f32 input.
    Ok(if f64::from(rounded) > limit {
        rounded.next_down()
    } else {
        rounded
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rotation_within_the_tolerance_keeps_the_line_search_fraction() {
        let dtheta = [0.0, 0.01, 0.0, 0.002, 0.0, 0.0];
        assert_eq!(bound_rotation(&dtheta, 1.0, 1.0).unwrap(), 1.0);
        assert_eq!(bound_rotation(&dtheta, 1.0, 0.3).unwrap(), 0.3);
        assert_eq!(bound_rotation(&[0.0; 6], 1.0, 0.7).unwrap(), 0.7);
    }

    #[test]
    fn largest_body_cuts_to_the_limit_without_undoing_ccd() {
        let dtheta = [0.05, 0.0, 0.0, 0.0, 0.0, 0.2];
        for (rescale, fraction) in [(1.0, 1.0), (0.5, 0.9), (1.0, 0.4)] {
            let cut = bound_rotation(&dtheta, rescale, fraction).unwrap();
            assert!(cut < fraction);
            let angle = f64::from(dtheta[5]) * f64::from(rescale) * f64::from(cut);
            let inflation = 0.5 * angle * angle;
            assert!(inflation <= INFLATION_TOLERANCE);
            assert!((inflation / INFLATION_TOLERANCE - 1.0).abs() < 1e-6);
        }
        assert_eq!(bound_rotation(&dtheta, 1.0, 0.1).unwrap(), 0.1);
    }

    #[test]
    fn huge_turns_have_a_safe_prefix_and_nonfinite_turns_are_refused() {
        assert!(bound_rotation(&[f32::MAX; 3], 1.0, 1.0).unwrap() < f32::EPSILON);
        assert!(bound_rotation(&[f32::NAN, 0.0, 0.0], 1.0, 1.0).is_err());
    }
}
