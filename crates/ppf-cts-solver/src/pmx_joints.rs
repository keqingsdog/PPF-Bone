//! Independent PMX joint graph. Row ordering has no skeletal parent semantics.
use std::collections::HashSet;

use serde::Deserialize;

use crate::{
    joint::{self, JointError, LocalFrame, ValidatedJointInput},
    joint_d6_hard_wire::{Axis, AxisMap},
    soft_joint_gpu::{FemEndpointGpu, FemJointGpu, PmxJointGpu, FEM_PDRD},
};

pub const FEATURE: &str = "pmx_joints_v1";
pub const FILE: &str = "bin/pmx_joints_v1.json";
const KIND: &str = "ppf.pmx_joints";
pub const LINEAR_LIMIT_WEIGHT: f64 = 200_000.0;
pub const ANGULAR_LIMIT_WEIGHT: f64 = 2_000.0;

// Bullet-style soft lock for PMX mode 2. MMD has no hard-lock axis type:
// zero-width limits are finite-stiffness constraints. Scaling by the reduced
// endpoint mass/inertia keeps the natural frequency body-size independent
// instead of turning the fixed hard limit weight into a rigid weld.
pub const SOFT_LOCK_LINEAR_OMEGA_RAD_PER_S: f64 = 800.0;
pub const SOFT_LOCK_ANGULAR_OMEGA_RAD_PER_S: f64 = 220.0;
pub const SOFT_LOCK_DAMPING_RATIO: f64 = 0.1;
// Only used when sealed PDRD mass/inertia data is unavailable (legacy/corrupt
// inputs). Keeps mode 2 finite and loadable without reintroducing a hard weld.
pub const SOFT_LOCK_FALLBACK_LINEAR_WEIGHT: f64 = 500.0;
pub const SOFT_LOCK_FALLBACK_ANGULAR_WEIGHT: f64 = 0.05;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    version: u32,
    kind: String,
    scene_uuid: String,
    joints: Vec<Joint>,
    #[serde(default)]
    limit_penalty_policy_v1: Option<LimitPolicy>,
}

#[derive(Debug, Clone, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitPolicy {
    pub version: u32,
    pub omega_dt: f64,
    pub reference_dt_seconds: f64,
}

fn validate_policy(policy: &LimitPolicy, dt: f64, scale: f64) -> Result<(), JointError> {
    if policy.version != 1 || !policy.omega_dt.is_finite() || !(0.01..=1024.0).contains(&policy.omega_dt)
        || !policy.reference_dt_seconds.is_finite() || !(1e-6..=1.0).contains(&policy.reference_dt_seconds)
        || !dt.is_finite() || (policy.reference_dt_seconds - dt).abs() > 1e-6 * dt.abs()
        || scale != 1.0 {
        return Err(bad("limit_penalty_policy_v1", "version 1 requires omega_dt in [0.01,1024], reference_dt_seconds in [1e-6,1], matching nominal dt, and world_scaling=1"));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Joint {
    joint_uuid: String,
    body_a_uuid: String,
    body_b_uuid: String,
    frame_a: LocalFrame,
    frame_b: LocalFrame,
    translation: AxisMap,
    rotation: AxisMap,
    #[serde(rename = "linear_spring_N_per_m")]
    linear_spring: [f64; 3],
    #[serde(rename = "angular_spring_Nm_per_rad")]
    angular_spring: [f64; 3],
    #[serde(default, rename = "linear_damping_Ns_per_m")]
    linear_damping: [f64; 3],
    #[serde(default, rename = "angular_damping_Nms_per_rad")]
    angular_damping: [f64; 3],
}

fn bad(field: &str, detail: &str) -> JointError {
    joint::err("pmx-joints", "PMX_JOINT_INVALID", field, None, None, detail)
}

fn narrow(value: f64) -> Result<f32, JointError> {
    crate::soft_joint::float(value)
        .map_err(|_| bad("number", "finite representable f32 required"))
}

fn canonical(id: &str) -> bool {
    joint::canonical_uuid(id).as_deref() == Some(id)
}

fn parse_damping(linear: [f64; 3], angular: [f64; 3]) -> Result<[f32; 6], JointError> {
    let mut out = [0.0f32; 6];
    for (i, value) in linear.into_iter().chain(angular).enumerate() {
        let field = if i < 3 {
            "linear_damping_Ns_per_m"
        } else {
            "angular_damping_Nms_per_rad"
        };
        if !value.is_finite() || value < 0.0 {
            return Err(bad(field, "nonnegative finite damping coefficient required"));
        }
        out[i] = if value == 0.0 { 0.0f32 } else { narrow(value)? };
    }
    Ok(out)
}

fn soft_lock_response(a: Option<(f64, f64)>, anchor_a: bool,
                      b: Option<(f64, f64)>, anchor_b: bool) -> ([f64; 2], [f64; 6]) {
    let mut weights = [SOFT_LOCK_FALLBACK_LINEAR_WEIGHT, SOFT_LOCK_FALLBACK_ANGULAR_WEIGHT];
    let mut damping = [0.0f64; 6];
    if anchor_a && anchor_b {
        // Both endpoints are prescribed anchors; relative motion is already
        // removed by the root projection. Keep finite inert weights.
        return ([LINEAR_LIMIT_WEIGHT, ANGULAR_LIMIT_WEIGHT], damping);
    }
    if let (Some((ma, ia)), Some((mb, ib))) = (a, b) {
        // Static/Kinematic roots are prescribed and carry placeholder mass and
        // inertia; only truly mobile endpoints enter the reduced mobility.
        let inv_m = (if anchor_a { 0.0 } else { 1.0 / ma })
            + (if anchor_b { 0.0 } else { 1.0 / mb });
        let inv_i = (if anchor_a { 0.0 } else { 1.0 / ia })
            + (if anchor_b { 0.0 } else { 1.0 / ib });
        if inv_m.is_finite() && inv_m > 0.0 && inv_i.is_finite() && inv_i > 0.0 {
            let m_eff = 1.0 / inv_m;
            let i_eff = 1.0 / inv_i;
            let linear = (m_eff * SOFT_LOCK_LINEAR_OMEGA_RAD_PER_S.powi(2)).min(LINEAR_LIMIT_WEIGHT);
            let angular = (i_eff * SOFT_LOCK_ANGULAR_OMEGA_RAD_PER_S.powi(2)).min(ANGULAR_LIMIT_WEIGHT);
            if linear.is_finite() && angular.is_finite() && linear > 0.0 && angular > 0.0 {
                weights = [linear, angular];
                let linear_d = 2.0 * SOFT_LOCK_DAMPING_RATIO * SOFT_LOCK_LINEAR_OMEGA_RAD_PER_S * m_eff;
                let angular_d = 2.0 * SOFT_LOCK_DAMPING_RATIO * SOFT_LOCK_ANGULAR_OMEGA_RAD_PER_S * i_eff;
                damping = [linear_d, linear_d, linear_d, angular_d, angular_d, angular_d];
            }
        }
    }
    (weights, damping)
}

pub fn prepare(input: &ValidatedJointInput, scale: f64) -> Result<Vec<FemJointGpu>, JointError> {
    if input.contains(FILE) != input.requires_feature(FEATURE)? {
        return Err(bad("required_features", "PMX sidecar and feature must appear together"));
    }
    if !input.contains(FILE) {
        return Ok(Vec::new());
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(bad("world_scaling", "positive finite scale required"));
    }
    let bytes = input.bytes(FILE)?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err(bad("payload", "16 MiB limit exceeded"));
    }
    let strict: joint::StrictValue = serde_json::from_slice(bytes)
        .map_err(|e| bad("payload", &e.to_string()))?;
    if strict.0.get("limit_penalty_policy_v1").is_some_and(serde_json::Value::is_null) {
        return Err(bad("limit_penalty_policy_v1", "null is not a policy"));
    }
    let payload: Payload = serde_json::from_value(strict.0)
        .map_err(|e| bad("payload", &e.to_string()))?;
    if payload.version != 1 || payload.kind != KIND || payload.scene_uuid != input.records().scene_uuid
        || payload.joints.is_empty() || payload.joints.len() > 65536 {
        return Err(bad("identity", "expected a nonempty bounded PMX graph for the sealed scene"));
    }
    let bind = |id: &str, frame: &LocalFrame| -> Result<(FemEndpointGpu, [f32; 4]), JointError> {
        let runtime = input.records().bodies.get(id)
            .filter(|_| canonical(id))
            .ok_or_else(|| bad("body_uuid", "endpoint must resolve to a sealed PDRD body"))?;
        let norm = frame.quaternion_wxyz.iter().map(|q| q * q).sum::<f64>().sqrt();
        if !norm.is_finite() || (norm - 1.0).abs() > 1e-8 {
            return Err(bad("quaternion_wxyz", "finite unit frame quaternion required"));
        }
        let mut endpoint = FemEndpointGpu {
            kind: FEM_PDRD, id: *runtime, vertices: [0; 4], dm_inv: [0.; 9],
            anchor_bary: [0.; 4], center_bary: [0.; 4],
            rest_rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            local_anchor: [0.; 3],
        };
        for (out, value) in endpoint.local_anchor.iter_mut().zip(frame.translation_m) {
            *out = narrow(value * scale)?;
        }
        Ok((endpoint, frame.quaternion_wxyz.map(|q| q as f32)))
    };
    // Static and Kinematic roots are prescribed anchors, not simulated bodies.
    // Their pdrd_body mass/inertia rows are placeholder values and must not
    // weaken the child-side limit stiffness through a parallel inverse-mass term.
    let anchor_roots: HashSet<u32> = crate::soft_joint::anchor_root_indices(input).into_iter().collect();
    let conditioning = if let Some(policy) = &payload.limit_penalty_policy_v1 {
        let params: toml::Value = toml::from_str(std::str::from_utf8(input.bytes("param.toml")?).map_err(|e| bad("param.toml", &e.to_string()))?).map_err(|e| bad("param.toml", &e.to_string()))?;
        let dt = params.get("param").and_then(|p| p.get("dt")).and_then(toml::Value::as_float).ok_or_else(|| bad("dt", "nominal dt required"))?;
        let actual_scale = params.get("param").and_then(|p| p.get("world_scaling")).and_then(toml::Value::as_float).ok_or_else(|| bad("world_scaling", "world scaling required"))?;
        validate_policy(policy, dt, actual_scale)?;
        Some((policy, conditioning_data(input, actual_scale, &anchor_roots).ok_or_else(|| bad("limit_penalty_policy_v1", "sealed mass or inertia unavailable"))?))
    } else {
        // Soft-lock stiffness is mass/inertia scaled even for legacy sidecars
        // without limit_penalty_policy_v1; absence of policy must not turn
        // mode 2 back into a fixed hard penalty.
        None
    };
    let soft_conditioning = if conditioning.is_some() { None } else { conditioning_data(input, scale, &anchor_roots) };
    let mut ids: HashSet<_> = input.records().joints.iter().map(|j| j.wire.joint_uuid.as_str()).collect();
    let mut records = Vec::with_capacity(payload.joints.len());
    for row in &payload.joints {
        if !canonical(&row.joint_uuid) || !ids.insert(&row.joint_uuid) || row.body_a_uuid == row.body_b_uuid {
            return Err(bad("joint_uuid", "unique joint identity and distinct endpoints required"));
        }
        let (a, frame_a) = bind(&row.body_a_uuid, &row.frame_a)?;
        let (b, frame_b) = bind(&row.body_b_uuid, &row.frame_b)?;
        let mut pmx = PmxJointGpu {
            enabled: 1, frame_a, frame_b,
            limit_weight: [narrow(LINEAR_LIMIT_WEIGHT)?, narrow(ANGULAR_LIMIT_WEIGHT)?],
            damping: parse_damping(row.linear_damping, row.angular_damping)?,
            ..Default::default()
        };
        let anchor_a = anchor_roots.contains(&a.id);
        let anchor_b = anchor_roots.contains(&b.id);
        if let Some((policy, ref bodies)) = conditioning {
            let (ma, ia) = bodies.get(a.id as usize).and_then(|v| *v).ok_or_else(|| bad("limit_penalty_policy_v1", "invalid endpoint mass or inertia"))?;
            let (mb, ib) = bodies.get(b.id as usize).and_then(|v| *v).ok_or_else(|| bad("limit_penalty_policy_v1", "invalid endpoint mass or inertia"))?;
            let weights = capped_limit_weights(policy, ma, ia, anchor_a, mb, ib, anchor_b);
            pmx.limit_weight = [narrow(weights[0])?, narrow(weights[1])?];
        }
        let soft_bodies = conditioning.as_ref().map(|(_, bodies)| bodies).or(soft_conditioning.as_ref());
        let endpoint = |id: usize| soft_bodies.and_then(|bodies| bodies.get(id)).and_then(|value| *value);
        let (soft_weights, soft_damping) = soft_lock_response(endpoint(a.id as usize), anchor_a, endpoint(b.id as usize), anchor_b);
        pmx.soft_lock_weight = [narrow(soft_weights[0])?, narrow(soft_weights[1])?];
        let springs = row.linear_spring.into_iter().chain(row.angular_spring);
        for (i, (axis, spring)) in row.translation.ordered().into_iter()
            .chain(row.rotation.ordered()).zip(springs).enumerate() {
            let bound_scale = if i < 3 { scale } else { 1.0 };
            if spring < 0.0 {
                return Err(bad("spring", "nonnegative coefficient required"));
            }
            // World scaling changes lengths. Force/torque parameters remain
            // the authored SI values, as for other scene joint records.
            pmx.springs[i] = narrow(spring)?;
            let (mode, lower, upper) = match *axis {
                Axis::Free => (0, 0.0, 0.0),
                Axis::Locked { value } => (2, value, value),
                Axis::Limited { lower, upper } => (1, lower, upper),
            };
            pmx.modes[i] = mode;
            pmx.lower[i] = narrow(lower * bound_scale)?;
            pmx.upper[i] = narrow(upper * bound_scale)?;
            if mode == 1 && pmx.lower[i] >= pmx.upper[i] {
                return Err(bad("translation/rotation", "limited interval must remain ordered in f32"));
            }
            if i >= 3 && (lower.abs() > f64::from(std::f32::consts::PI) || upper.abs() > f64::from(std::f32::consts::PI)) {
                return Err(bad("rotation", "Euler bounds outside [-pi, pi]"));
            }
            if mode == 2 {
                // Soft-lock damping is added only on locked axes; authored
                // damping on limited/free axes and mode 1 stiffness are untouched.
                pmx.damping[i] = narrow(f64::from(pmx.damping[i]) + soft_damping[i])?;
            }
        }
        let mut record = crate::cross_links::inert_row(a, b);
        record.pmx = pmx;
        records.push(record);
    }
    Ok(records)
}

/// Limit stiffness conditioned by the actually mobile endpoint inverse mass
/// and inertia. A Static/Kinematic root contributes zero inverse mass: it is
/// prescribed, so only the free endpoint's mobility enters the denominator.
fn capped_limit_weights(policy: &LimitPolicy, ma: f64, ia: f64, anchor_a: bool,
                        mb: f64, ib: f64, anchor_b: bool) -> [f64; 2] {
    let factor = (policy.omega_dt / policy.reference_dt_seconds).powi(2);
    let conditioned = |mobility_a: f64, mobility_b: f64, cap: f64| {
        let denom = mobility_a + mobility_b;
        if denom == 0.0 { cap } else { cap.min(factor / denom) }
    };
    let inv_mass_a = if anchor_a { 0.0 } else { 1.0 / ma };
    let inv_mass_b = if anchor_b { 0.0 } else { 1.0 / mb };
    let inv_inertia_a = if anchor_a { 0.0 } else { 1.0 / ia };
    let inv_inertia_b = if anchor_b { 0.0 } else { 1.0 / ib };
    [
        conditioned(inv_mass_a, inv_mass_b, LINEAR_LIMIT_WEIGHT),
        conditioned(inv_inertia_a, inv_inertia_b, ANGULAR_LIMIT_WEIGHT),
    ]
}

fn conditioning_data(input: &ValidatedJointInput, scale: f64, anchors: &HashSet<u32>) -> Option<Vec<Option<(f64, f64)>>> {
    let read = |name: &str| -> Option<Vec<f32>> {
        let bytes = input.bytes(name).ok()?;
        if bytes.len() % 4 != 0 { return None; }
        Some(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let rows = read("bin/pdrd_body.bin")?;
    let points = read("bin/pdrd_rest_centered.bin")?;
    if rows.len() % 23 != 0 || points.len() % 3 != 0 { return None; }
    let mut bodies = Vec::with_capacity(rows.len() / 23);
    for (index, row) in rows.chunks_exact(23).enumerate() {
        // Anchored endpoints never consult these values when conditioning;
        // static roots may legitimately carry zero/placeholder inertia rows.
        if anchors.contains(&(index as u32)) { bodies.push(Some((1.0, 1.0))); continue; }
        let entry = (|| {
            let start = row[0] as usize; let count = row[1] as usize; let unit_mass = f64::from(row[15]);
            if row[0] != start as f32 || row[1] != count as f32 || count == 0 || !unit_mass.is_finite() || unit_mass <= 0.0 { return None; }
            let end = start.checked_add(count)?.checked_mul(3)?;
            let slice = points.get(start.checked_mul(3)?..end)?;
            let mut inertia = nalgebra::Matrix3::<f64>::zeros();
            for p in slice.chunks_exact(3) {
                let r = nalgebra::Vector3::new(f64::from(p[0]) / scale, f64::from(p[1]) / scale, f64::from(p[2]) / scale);
                if !r.iter().all(|v| v.is_finite()) { return None; }
                inertia += (nalgebra::Matrix3::identity() * r.dot(&r) - r * r.transpose()) * unit_mass;
            }
            let max_i = inertia.symmetric_eigen().eigenvalues.max();
            let mass = unit_mass * count as f64;
            if !mass.is_finite() || !max_i.is_finite() || max_i <= 0.0 { return None; }
            Some((mass, max_i))
        })();
        bodies.push(entry);
    }
    Some(bodies)
}

pub fn policy(input: &ValidatedJointInput) -> Result<Option<LimitPolicy>, JointError> {
    if !input.contains(FILE) { return Ok(None); }
    let strict: joint::StrictValue = serde_json::from_slice(input.bytes(FILE)?).map_err(|e| bad("payload", &e.to_string()))?;
    let payload: Payload = serde_json::from_value(strict.0).map_err(|e| bad("payload", &e.to_string()))?;
    Ok(payload.limit_penalty_policy_v1)
}
#[cfg(test)]
mod soft_lock_tests {
    use super::*;

    #[test]
    fn soft_lock_scales_stiffness_and_damping_with_reduced_inertia() {
        let (weights, damping) = soft_lock_response(Some((0.5, 0.002)), false, Some((0.5, 0.002)), false);
        let m_eff = 0.25;
        let i_eff = 0.001;
        assert!((weights[0] - m_eff * SOFT_LOCK_LINEAR_OMEGA_RAD_PER_S.powi(2)).abs() < 1e-9);
        assert!((weights[1] - i_eff * SOFT_LOCK_ANGULAR_OMEGA_RAD_PER_S.powi(2)).abs() < 1e-9);
        assert!(weights[0] > 0.0 && weights[0] < LINEAR_LIMIT_WEIGHT);
        assert!(weights[1] > 0.0 && weights[1] < ANGULAR_LIMIT_WEIGHT);
        let expected_linear_d = 2.0 * SOFT_LOCK_DAMPING_RATIO * SOFT_LOCK_LINEAR_OMEGA_RAD_PER_S * m_eff;
        let expected_angular_d = 2.0 * SOFT_LOCK_DAMPING_RATIO * SOFT_LOCK_ANGULAR_OMEGA_RAD_PER_S * i_eff;
        for value in &damping[..3] { assert!((value - expected_linear_d).abs() < 1e-12); }
        for value in &damping[3..] { assert!((value - expected_angular_d).abs() < 1e-12); }
    }

    #[test]
    fn anchored_root_does_not_weaken_child_limit_stiffness() {
        // Values from the reported kinematic-parent scene: the prescribed root
        // row carries placeholder mass/inertia, while the free child is mobile.
        let p = LimitPolicy { version: 1, omega_dt: 32.0, reference_dt_seconds: 0.01 };
        let ma = 1.3571091006525648e-7;
        let ia = 8.779460488633385e-12;
        let mb = 0.003137629188131541;
        let ib = 1.3611619720683713e-6;
        let mobile = capped_limit_weights(&p, ma, ia, false, mb, ib, false);
        assert!((mobile[0] - 1.3896196142785298).abs() < 1e-9);
        assert!((mobile[1] - 8.990109554380048e-5).abs() < 1e-12);
        let anchored = capped_limit_weights(&p, ma, ia, true, mb, ib, false);
        let factor = (32.0f64 / 0.01).powi(2);
        assert!((anchored[0] - 32_129.322_886_466_98).abs() < 1e-6);
        assert!((anchored[1] - factor * ib).abs() < 1e-9);
        assert!(anchored[0] > mobile[0] * 10_000.0);
        assert!(anchored[1] > mobile[1] * 100_000.0);
        let both_fixed = capped_limit_weights(&p, ma, ia, true, mb, ib, true);
        assert_eq!(both_fixed, [LINEAR_LIMIT_WEIGHT, ANGULAR_LIMIT_WEIGHT]);
    }

    #[test]
    fn soft_lock_uses_free_endpoint_mobility_for_anchored_root() {
        let ma = 1.3571091006525648e-7;
        let ia = 8.779460488633385e-12;
        let mb = 0.003137629188131541;
        let ib = 1.3611619720683713e-6;
        let (w, d) = soft_lock_response(Some((ma, ia)), true, Some((mb, ib)), false);
        assert!((w[0] - mb * SOFT_LOCK_LINEAR_OMEGA_RAD_PER_S.powi(2)).abs() < 1e-9);
        assert!((w[1] - ib * SOFT_LOCK_ANGULAR_OMEGA_RAD_PER_S.powi(2)).abs() < 1e-12);
        let ld = 2.0 * SOFT_LOCK_DAMPING_RATIO * SOFT_LOCK_LINEAR_OMEGA_RAD_PER_S * mb;
        let ad = 2.0 * SOFT_LOCK_DAMPING_RATIO * SOFT_LOCK_ANGULAR_OMEGA_RAD_PER_S * ib;
        for v in &d[..3] { assert!((v - ld).abs() < 1e-12); }
        for v in &d[3..] { assert!((v - ad).abs() < 1e-12); }
    }

    #[test]
    fn soft_lock_missing_or_invalid_conditioning_uses_bounded_fallback() {
        let (weights, damping) = soft_lock_response(None, false, Some((1.0, 0.1)), false);
        assert_eq!(weights, [SOFT_LOCK_FALLBACK_LINEAR_WEIGHT, SOFT_LOCK_FALLBACK_ANGULAR_WEIGHT]);
        assert_eq!(damping, [0.0; 6]);
        assert!(weights[0].is_finite() && weights[1].is_finite());
        assert!(weights[0] < LINEAR_LIMIT_WEIGHT && weights[1] < ANGULAR_LIMIT_WEIGHT);
    }
}

#[cfg(test)]
mod limit_policy_tests {
    use super::*;
    #[test]
    fn policy_bounds_and_nominal_dt_are_checked() {
        let mut p = LimitPolicy { version: 1, omega_dt: 32.0, reference_dt_seconds: 0.01 };
        assert!(validate_policy(&p, 0.01, 1.0).is_ok());
        assert!(validate_policy(&p, 0.02, 1.0).is_err());
        assert!(validate_policy(&p, 0.01, 2.0).is_err());
        p.omega_dt = f64::NAN;
        assert!(validate_policy(&p, 0.01, 1.0).is_err());
        p.omega_dt = 1025.0;
        assert!(validate_policy(&p, 0.01, 1.0).is_err());
    }
    #[test]
    fn policy_schema_rejects_unknown_and_duplicate_fields() {
        let good = r#"{"version":1,"omega_dt":32.0,"reference_dt_seconds":0.01}"#;
        assert!(serde_json::from_str::<LimitPolicy>(good).is_ok());
        assert!(serde_json::from_str::<LimitPolicy>(r#"{"version":1,"version":1,"omega_dt":32,"reference_dt_seconds":0.01}"#).is_err());
        assert!(serde_json::from_str::<LimitPolicy>(r#"{"version":1,"omega_dt":32,"reference_dt_seconds":0.01,"extra":0}"#).is_err());
    }
}
#[cfg(test)]
mod damping_tests {
    use super::*;

    fn base_joint_json(extra: &str) -> String {
        format!(
            concat!(
                r#"{{"joint_uuid":"11111111-1111-1111-1111-111111111111","#,
                r#""body_a_uuid":"22222222-2222-2222-2222-222222222222","#,
                r#""body_b_uuid":"33333333-3333-3333-3333-333333333333","#,
                r#""frame_a":{{"translation_m":[0,0,0],"quaternion_wxyz":[1,0,0,0]}},"#,
                r#""frame_b":{{"translation_m":[0,0,0],"quaternion_wxyz":[1,0,0,0]}},"#,
                r#""translation":{{"x":{{"mode":"free"}},"y":{{"mode":"free"}},"z":{{"mode":"free"}}}},"#,
                r#""rotation":{{"x":{{"mode":"free"}},"y":{{"mode":"free"}},"z":{{"mode":"free"}}}},"#,
                r#""linear_spring_N_per_m":[0,0,0],"#,
                r#""angular_spring_Nm_per_rad":[0,0,0]{}}}"#
            ),
            extra
        )
    }

    #[test]
    fn legacy_json_without_damping_defaults_to_zero() {
        let joint: Joint = serde_json::from_str(&base_joint_json("")).unwrap();
        assert_eq!(joint.linear_damping, [0.0; 3]);
        assert_eq!(joint.angular_damping, [0.0; 3]);
        assert_eq!(parse_damping(joint.linear_damping, joint.angular_damping).unwrap(), [0.0f32; 6]);
    }

    #[test]
    fn valid_nonnegative_damping_parses_to_f32() {
        let joint: Joint = serde_json::from_str(&base_joint_json(
            r#","linear_damping_Ns_per_m":[0.0,12.5,30],"angular_damping_Nms_per_rad":[0.25,0,1.5]"#,
        ))
        .unwrap();
        assert_eq!(joint.linear_damping, [0.0, 12.5, 30.0]);
        assert_eq!(joint.angular_damping, [0.25, 0.0, 1.5]);
        assert_eq!(
            parse_damping(joint.linear_damping, joint.angular_damping).unwrap(),
            [0.0f32, 12.5f32, 30.0f32, 0.25f32, 0.0f32, 1.5f32]
        );
    }

    #[test]
    fn negative_nan_inf_damping_are_rejected() {
        assert!(parse_damping([-0.1, 0.0, 0.0], [0.0; 3]).is_err());
        assert!(parse_damping([0.0; 3], [0.0, -1e-6, 0.0]).is_err());
        assert!(parse_damping([f64::NAN, 0.0, 0.0], [0.0; 3]).is_err());
        assert!(parse_damping([0.0; 3], [0.0, 0.0, f64::INFINITY]).is_err());
        assert!(parse_damping([f64::NEG_INFINITY, 0.0, 0.0], [0.0; 3]).is_err());
        assert!(serde_json::from_str::<Joint>(&base_joint_json(
            r#","linear_damping_Ns_per_m":[0,0,0],"angular_damping_Nms_per_rad":[0,0,0],"extra":1"#,
        ))
        .is_err());
    }
}
