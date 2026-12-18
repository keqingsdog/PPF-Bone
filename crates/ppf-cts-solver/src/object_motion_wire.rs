//! Optional, per-session object drives. A launch request must agree with its input file.
use serde::Deserialize;
use serde::de::DeserializeOwned;
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectMotionKey {
    pub time_s: f64,
    pub location_m: [f64; 3],
    pub euler_rad: [f64; 3],
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectReferenceKey {
    pub time_s: f64,
    pub origin_world_m: [f64; 3],
    pub rotation_world_wxyz: [f64; 4],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MixedStaticAnchors {
    /// Solver IDs of the common points. Not additional per-vertex pins.
    pub vertex_ids: Vec<u32>,
    /// Ordinary hard pins on the same authored Static carrier.
    pub follower_ids: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectMotionBody {
    #[serde(default)]
    pub mixed_static_anchors: Option<MixedStaticAnchors>,
    pub runtime_body_index: u32,
    #[serde(default)]
    pub reference_body_index: Option<u32>,
    pub reference_fem_body_uuid: Option<String>,
    pub reference_body_rotation_world_wxyz: Option<[f64; 4]>,
    #[serde(default)]
    pub reference_frames: Vec<ObjectReferenceKey>,
    pub euler_order: String,
    pub location_mask: [bool; 3],
    pub rotation_mask: [bool; 3],
    pub reference_origin_world_m: [f64; 3],
    pub reference_rotation_world_wxyz: [f64; 4],
    pub keys: Vec<ObjectMotionKey>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectForceBody {
    pub runtime_body_index: u32,
    #[serde(default)]
    pub reference_body_index: Option<u32>,
    pub reference_fem_body_uuid: Option<String>,
    #[serde(default)]
    pub reference_frames: Vec<ObjectReferenceKey>,
    pub space: String,
    pub force_n: [f64; 3],
    pub torque_nm: [f64; 3],
    pub start_time_s: f64,
    pub end_time_s: f64,
    #[serde(default)]
    pub wrench_curves: Option<ObjectWrenchCurves>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectSpringBody {
    pub runtime_body_index: u32,
    pub reference_body_index: Option<u32>,
    pub reference_fem_body_uuid: Option<String>,
    pub reference_body_rotation_world_wxyz: Option<[f64; 4]>,
    #[serde(default)]
    pub reference_frames: Vec<ObjectReferenceKey>,
    pub axis_space: String,
    pub euler_order: String,
    pub location_mask: [bool; 3],
    pub rotation_mask: [bool; 3],
    pub reference_origin_world_m: [f64; 3],
    pub reference_rotation_world_wxyz: [f64; 4],
    pub keys: Vec<ObjectMotionKey>,
    pub linear_stiffness_n_m: f64,
    pub linear_damping_ns_m: f64,
    pub angular_stiffness_nm_rad: f64,
    pub angular_damping_nms_rad: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectWrenchCurves {
    // Rows of the Blender-authored basis to the initial native basis.
    pub basis_to_native: [[f64; 3]; 3],
    pub force_n: [Option<Vec<ObjectWrenchSample>>; 3],
    pub torque_nm: [Option<Vec<ObjectWrenchSample>>; 3],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectWrenchSample {
    pub time_s: f64,
    pub value: f64,
    pub left_limit: Option<f64>,
}

impl ObjectWrenchSample {
    pub fn incoming(&self) -> f64 {
        self.left_limit.unwrap_or(self.value)
    }
}

impl ObjectWrenchCurves {
    fn valid(&self) -> bool {
        let basis = nalgebra::Matrix3::<f64>::from_fn(|i, j| self.basis_to_native[i][j]);
        if !basis.iter().all(|v| v.is_finite())
            || (basis.determinant() - 1.0).abs() > 1e-5
            || (basis.transpose() * basis - nalgebra::Matrix3::identity()).norm() > 1e-5
        {
            return false;
        }
        let axes = self.force_n.iter().chain(&self.torque_nm);
        axes.clone().any(Option::is_some)
            && axes.flatten().all(|samples| {
                !samples.is_empty()
                    && samples.windows(2).all(|w| {
                        w[0].time_s < w[1].time_s && (w[1].time_s - w[0].time_s).is_finite()
                    })
                    && samples.iter().all(|s| {
                        s.time_s.is_finite() && s.value.is_finite() && s.incoming().is_finite()
                    })
            })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document<B> {
    version: u32,
    kind: String,
    bodies: Vec<B>,
}

fn read<B: DeserializeOwned>(root: &Path, name: &str, required: bool) -> Result<Vec<B>, String> {
    let path = root.join("bin").join(format!("pdrd_object_{name}_v1.json"));
    if !path.try_exists().map_err(|e| e.to_string())? && !required {
        return Ok(Vec::new());
    }
    if !required {
        return Err(format!(
            "unexpected {name} drive data; rebuild this session"
        ));
    }
    let file = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc: Document<B> = serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if doc.version != 1 || doc.kind != format!("ppf.pdrd_object_{name}") || doc.bodies.is_empty() {
        return Err(format!("invalid {name} drive document"));
    }
    Ok(doc.bodies)
}

fn unit_quaternion(q: &[f64; 4]) -> bool {
    let norm_sq = q.iter().map(|v| v * v).sum::<f64>();
    norm_sq.is_finite() && (norm_sq - 1.).abs() <= 2e-6
}

fn valid_reference(body: Option<u32>, material: Option<&str>, frames: &[ObjectReferenceKey]) -> bool {
    if let Some(id) = material {
        return body.is_none() && frames.is_empty() && !id.is_empty();
    }
    frames.is_empty() || (body.is_none() && frames[0].time_s == 0.
        && frames.windows(2).all(|w| w[0].time_s < w[1].time_s)
        && frames.iter().all(|k| k.time_s.is_finite()
            && k.origin_world_m.iter().all(|v| v.is_finite())
            && unit_quaternion(&k.rotation_world_wxyz)))
}

fn valid_channels(
    order: &str, location: &[bool; 3], rotation: &[bool; 3],
    origin: &[f64; 3], basis: &[f64; 4], keys: &[ObjectMotionKey],
) -> bool {
    matches!(order, "XYZ" | "XZY" | "YXZ" | "YZX" | "ZXY" | "ZYX")
        && location.iter().chain(rotation).any(|&on| on)
        && origin.iter().all(|v| v.is_finite())
        && unit_quaternion(basis)
        && keys.first().map(|key| key.time_s) == Some(0.)
        && keys.windows(2).all(|w| w[0].time_s < w[1].time_s)
        && keys.iter().all(|key| key.time_s.is_finite()
            && key.location_m.iter().chain(&key.euler_rad).all(|v| v.is_finite()))
}

pub fn load(
    root: &Path,
    animation: bool,
    force: bool,
    spring: bool,
    count: usize,
) -> Result<(Vec<ObjectMotionBody>, Vec<ObjectForceBody>, Vec<ObjectSpringBody>), String> {
    let motions = read::<ObjectMotionBody>(root, "animation", animation)?;
    let forces = read::<ObjectForceBody>(root, "force", force)?;
    let springs = read::<ObjectSpringBody>(root, "spring", spring)?;
    let mut seen = HashSet::new();
    for body in &motions {
        if !valid_channels(&body.euler_order, &body.location_mask, &body.rotation_mask,
            &body.reference_origin_world_m, &body.reference_rotation_world_wxyz, &body.keys)
            || !valid_reference(body.reference_body_index, body.reference_fem_body_uuid.as_deref(), &body.reference_frames)
            || (body.reference_body_index.is_some() || body.reference_fem_body_uuid.is_some()) != body.reference_body_rotation_world_wxyz.is_some()
            || body.reference_body_rotation_world_wxyz.as_ref().is_some_and(|q| !unit_quaternion(q))
        {
            return Err(format!(
                "invalid channel data for body {}",
                body.runtime_body_index
            ));
        }
    }
    for body in &forces {
        if !matches!(body.space.as_str(), "LOCAL" | "WORLD" | "REFERENCE")
            || !valid_reference(body.reference_body_index, body.reference_fem_body_uuid.as_deref(), &body.reference_frames)
            || (body.space == "REFERENCE") != (body.reference_body_index.is_some() || body.reference_fem_body_uuid.is_some() || !body.reference_frames.is_empty())
            || !(body.start_time_s.is_finite()
                && body.end_time_s.is_finite()
                && body.start_time_s < body.end_time_s)
            || !body
                .force_n
                .iter()
                .chain(&body.torque_nm)
                .all(|v| v.is_finite())
            || body
                .wrench_curves
                .as_ref()
                .is_some_and(|curves| !curves.valid())
        {
            return Err(format!(
                "invalid wrench for body {}",
                body.runtime_body_index
            ));
        }
    }
    for body in &springs {
        if !matches!(body.axis_space.as_str(), "LOCAL" | "WORLD")
            || !valid_reference(body.reference_body_index, body.reference_fem_body_uuid.as_deref(), &body.reference_frames)
            || (body.reference_body_index.is_some() || body.reference_fem_body_uuid.is_some()) != body.reference_body_rotation_world_wxyz.is_some()
            || body.reference_body_rotation_world_wxyz.as_ref().is_some_and(|q| !unit_quaternion(q))
            || ![body.linear_stiffness_n_m, body.linear_damping_ns_m, body.angular_stiffness_nm_rad,
                body.angular_damping_nms_rad].iter().all(|v| v.is_finite() && *v >= 0.)
            || !valid_channels(&body.euler_order, &body.location_mask, &body.rotation_mask,
                &body.reference_origin_world_m, &body.reference_rotation_world_wxyz, &body.keys)
        {
            return Err(format!("invalid spring channels or coefficients for body {}", body.runtime_body_index));
        }
    }
    for (id, reference) in motions.iter().map(|b| (b.runtime_body_index, b.reference_body_index))
        .chain(forces.iter().map(|b| (b.runtime_body_index, b.reference_body_index)))
        .chain(springs.iter().map(|b| (b.runtime_body_index, b.reference_body_index)))
    {
        if id as usize >= count || !seen.insert(id) {
            return Err(format!("invalid or duplicate PDRD body {id}"));
        }
        if reference.is_some_and(|r| r == id || r as usize >= count) {
            return Err(format!("invalid PDRD reference body {reference:?} for {id}"));
        }
    }
    Ok((motions, forces, springs))
}
