//! Committed, continuously unwrapped PDRD object-drive angles. The record
//! is carried by the same immutable State transaction, never by a mutable
//! per-run sidecar. The immutable program and original geometry are required:
//! neither a displayed orientation nor a principal Euler angle is a restore.
use crate::data::{PdrdBodyProp, PdrdRigidState};
use crate::object_motion_wire::ObjectMotionBody;
use bincode::Options;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, io::Read, path::Path};

pub(crate) type Row = (u32, [f64; 3]);
pub(crate) type Identity = [u8; 32];
// This first u32 in the signed block is independent of the outer envelope.
// Advertise it so the session service never offers a cold v1 replay.
pub(crate) const RECORD_VERSION: u32 = 2;

/// The retry transaction snapshots this complete device buffer before
/// proposing its very first step. The persistent running rotation is a
/// different quantity: it cannot reconstruct a pre-rollback polar fit.
pub(crate) struct Accepted {
    pub rows: Vec<Row>,
    pub fitted: Vec<PdrdRigidState>,
    pub pattern: ContactPattern,
    pub schedule: Option<(usize, usize)>,
}

// Explicit fields, never host padding, a device handle, or a raw ABI dump.
#[derive(Serialize, Deserialize)]
struct Fit {
    body: u32,
    anchor: [f32; 3],
    x: [f32; 3],
    rotation: [f32; 9],
    reference_inertia: [f32; 9],
    mass_total: f32,
    count: u32,
}

impl Fit {
    fn capture(index: usize, state: PdrdRigidState) -> Self {
        let PdrdRigidState { anchor, x, rotation, reference_inertia, mass_total, count } = state;
        Self { body: index as u32, anchor, x, rotation, reference_inertia, mass_total, count }
    }

    fn restore(self, index: usize, prop: &PdrdBodyProp) -> Result<PdrdRigidState, String> {
        if self.body as usize != index || self.count != prop.vertex_count
            || !self.mass_total.is_finite()
            || self.mass_total.to_bits() != (prop.mass_per_vertex * self.count as f32).to_bits()
            || !self.anchor.iter().chain(&self.x).chain(&self.reference_inertia).all(|v| v.is_finite())
        {
            return Err(invalid(format!("rigid fit ownership, mass or values differ on body {index}")));
        }
        crate::checkpoint_values::validate_running_rotation(&self.rotation, 1).map_err(invalid)?;
        let Self { anchor, x, rotation, reference_inertia, mass_total, count, .. } = self;
        Ok(PdrdRigidState { anchor, x, rotation, reference_inertia, mass_total, count })
    }
}

/// The contact matrix carries only an ordered column pattern into the next
/// assembly. Existing and new columns follow different accumulation paths.
/// Omitting this map on resume can change the first PCG result even when the
/// starting positions, right-hand side and diagonal are byte-identical.
///
/// Encode only nonempty rows as (row, cumulative end), never the matrix
/// values. An extent of zero denotes disabled mesh contact.
#[derive(Default, Serialize, Deserialize)]
pub(crate) struct ContactPattern {
    pub extent: u32,
    pub ends: Vec<(u32, u32)>,
    pub columns: Vec<u32>,
}

impl ContactPattern {
    pub(crate) fn validate(&self, expected: u32) -> Result<(), String> {
        if self.extent != expected || self.ends.len() > expected as usize {
            return Err(invalid("dynamic contact row count differs from this scene"));
        }
        let mut previous = None;
        let mut start = 0;
        for &(row, end) in &self.ends {
            let end = end as usize;
            if row >= expected || previous.is_some_and(|last| row <= last)
                || end <= start || end > self.columns.len()
            {
                return Err(invalid("invalid dynamic contact row ownership or offset"));
            }
            let columns = &self.columns[start..end];
            // The emitted carry pattern (unlike the flat matrix) is sorted
            // and unique. Validate as stored; never canonicalize bad input.
            if columns[0] < row || columns[columns.len() - 1] >= expected
                || columns.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(invalid("invalid dynamic contact column range or duplicate"));
            }
            previous = Some(row);
            start = end;
        }
        if start != self.columns.len() {
            return Err(invalid("unowned dynamic contact columns"));
        }
        Ok(())
    }

    // A malformed length must not cause a bincode allocation. Each count
    // must fit both the immutable scene and the bytes actually available.
    fn preflight(bytes: &[u8], expected: u32) -> Result<(), String> {
        let bad = || invalid("invalid dynamic contact dimensions or payload length");
        // Two u32 logical friction record limits follow the sparse columns.
        if bytes.len() < 28 || bytes[..4] != expected.to_le_bytes() {
            return Err(bad());
        }
        let rows = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
        if rows > u64::from(expected) || rows > ((bytes.len() - 28) / 8) as u64 {
            return Err(bad());
        }
        let count_at = 12 + 8 * rows as usize;
        let count = u64::from_le_bytes(bytes[count_at..count_at + 8].try_into().unwrap());
        let payload = bytes.len() - count_at - 16;
        if count > u64::from(u32::MAX) || count < rows
            || count > rows * u64::from(expected)
            || payload % 4 != 0 || count != (payload / 4) as u64
        {
            return Err(bad());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Block {
    version: u32,
    input: Identity,
    frame: i32,
    accepted_time_bits: u64,
    previous_dt_bits: u32,
    rows: Vec<Row>,
    fitted: Vec<Fit>,
    pattern: ContactPattern,
    record_limits: [u32; 2],
}

fn invalid(reason: impl std::fmt::Display) -> String {
    format!("PDRD_OBJECT_DRIVE_RESUME: {reason}")
}

/// An explicit extension is not authority to invent motion after the last
/// sealed sample. A single key or an unchanging sampled program is constant.
/// Compare Euler values, not endpoint object matrices: a full turn counts.
pub(crate) fn validate_extension(program: &[ObjectMotionBody], target: f64) -> Result<(), String> {
    for body in program {
        let missing = |channel: &str, end: f64| format!(
            "RESUME_GENERIC_ANIMATION_COVERAGE_INSUFFICIENT: PDRD_OBJECT_DRIVE_RESUME: body {} {channel} ends at {end}, requested {target}",
            body.runtime_body_index,
        );
        if let (Some(a), Some(z)) = (body.keys.first(), body.keys.last()) {
            let changes = |k: &crate::object_motion_wire::ObjectMotionKey| (0..3).any(|axis| {
                (body.location_mask[axis] && k.location_m[axis] != a.location_m[axis])
                    || (body.rotation_mask[axis] && k.euler_rad[axis] != a.euler_rad[axis])
            });
            if z.time_s < target && body.keys.iter().any(changes) {
                return Err(missing("animation", z.time_s));
            }
        }
        let frames = &body.reference_frames;
        if let (Some(a), Some(z)) = (frames.first(), frames.last()) {
            let q = a.rotation_world_wxyz;
            if z.time_s < target && frames.iter().any(|k| {
                k.origin_world_m != a.origin_world_m
                    || (k.rotation_world_wxyz != q && k.rotation_world_wxyz != q.map(|x| -x))
            }) {
                return Err(missing("carrier", z.time_s));
            }
        }
    }
    Ok(())
}

/// The existing native input inventory excludes frontend caches, launchers
/// and outputs. Add the ownership seal; the drive program is in bin/.
pub(crate) fn identity(root: &Path) -> Result<Identity, String> {
    let mut files = crate::joint::scan_consumed_paths(root).map_err(invalid)?;
    let seal = "mixed-static-anchors.json";
    if root.join(seal).try_exists().map_err(invalid)? {
        files.push(seal.to_owned());
    }
    let mut h = Sha256::new();
    h.update(b"ppf.object-drive.checkpoint.input.v1");
    let mut buffer = [0u8; 65_536];
    for name in files.into_iter().filter(|name| name != "map.pickle" && name != "command.bat") {
        let path = crate::joint::safe_existing_file(root, &name).map_err(invalid)?;
        let mut f = std::fs::File::open(path).map_err(invalid)?;
        let bytes = f.metadata().map_err(invalid)?.len();
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(bytes.to_le_bytes());
        let mut total = 0u64;
        loop {
            let n = f.read(&mut buffer).map_err(invalid)?;
            if n == 0 { break; }
            h.update(&buffer[..n]);
            total += n as u64;
        }
        if total != bytes {
            return Err(invalid(format!("scene changed while reading {name}")));
        }
    }
    Ok(h.finalize().into())
}

/// The cap and the pending growth of the frozen first-iteration record.
/// A physical allocation can be larger after rollback, so only these two
/// logical limits belong in a continuation. Zero/zero is the lazy default.
fn checked_schedule(
    limits: [u32; 2], data: &crate::data::DataSet, contact_rows: u32, plane: bool,
) -> Result<Option<(usize, usize)>, String> {
    if limits == [0, 0] { return Ok(None); }
    let [capacity, wanted] = limits;
    let floor = data.surface_vert_count.max(16);
    let mesh = &data.constraint.mesh;
    let primitives = [data.surface_vert_count, data.mesh.mesh.edge.size, data.mesh.mesh.face.size,
                      mesh.vertex.size, mesh.edge.size, mesh.face.size]
        .into_iter().map(u64::from).sum::<u64>();
    // At most two slots of scheduled growth per possible directed pair,
    // capped by size_record's dynamic block bound. A complete accepted
    // record cannot have requested more than twice its current capacity.
    let bound = primitives.saturating_mul(primitives).saturating_mul(2)
        .max(u64::from(floor)).min(u64::from(u32::MAX / 10));
    if contact_rows == 0 || plane || data.grain_inv_inertia.as_slice().iter().any(|&x| x > 0.0)
        || capacity < floor || wanted < capacity || wanted > capacity.saturating_mul(2)
        || wanted == floor || (capacity != floor && capacity % 2 != 0)
        || wanted % 2 != 0 || u64::from(wanted) > bound
    {
        return Err(invalid("invalid mesh friction record limits"));
    }
    Ok(Some((capacity as usize, wanted as usize)))
}

fn valid_rows(rows: &[Row]) -> bool {
    let mut seen = BTreeSet::new();
    !rows.is_empty() && rows.iter().all(|(id, angles)| {
        seen.insert(*id) && angles.iter().all(|v| v.is_finite())
    })
}

pub(crate) fn encode(
    input: Identity, state: &crate::backend::State, snapshot: Accepted,
) -> Result<Vec<u8>, String> {
    let Accepted { rows, fitted, pattern, schedule } = snapshot;
    let (capacity, wanted) = schedule.unwrap_or_default();
    let record_limits = [u32::try_from(capacity).map_err(invalid)?, u32::try_from(wanted).map_err(invalid)?];
    if !valid_rows(&rows) || fitted.is_empty() || !state.time.is_finite() || state.time < 0.0 {
        return Err(invalid("invalid accepted trajectory state"));
    }
    let record = Block {
        version: RECORD_VERSION, input, frame: state.curr_frame, pattern, record_limits,
        accepted_time_bits: state.time.to_bits(),
        previous_dt_bits: state.prev_dt.to_bits(), rows,
        fitted: fitted.into_iter().enumerate().map(|(i, f)| Fit::capture(i, f)).collect(),
    };
    bincode::serialize(&record).map_err(invalid)
}

pub(crate) fn restore(
    bytes: Option<&[u8]>, program: &[ObjectMotionBody], path: &Path,
    state: &crate::backend::State, data: &crate::data::DataSet, disable_contact: bool, plane: bool,
) -> Result<Option<(Identity, Accepted)>, String> {
    if program.is_empty() {
        return if bytes.is_none() { Ok(None) } else { Err(invalid("unexpected drive history")) };
    }
    let bytes = bytes.ok_or_else(|| invalid(
        "the checkpoint does not store the continuous Euler state; run this keyed scene from its first frame"
    ))?;
    let props = data.prop.pdrd_body.as_slice();
    let contact_rows = if disable_contact { 0 } else { data.vertex.curr.size };
    // The outer marker describes the bound drive envelope. The
    // private v1 body lacked the continuation pattern; never infer it by
    // falling back to a cold start, even when the saved motion was static.
    if !bytes.starts_with(&RECORD_VERSION.to_le_bytes()) {
        return Err(invalid("unsupported drive record; restart from the first frame"));
    }
    let fit_offset = program.len().checked_mul(28).and_then(|n| n.checked_add(60))
        .ok_or_else(|| invalid("too many drive tracks"))?;
    let pattern_at = props.len().checked_mul(108).and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(fit_offset)).ok_or_else(|| invalid("too many bodies"))?;
    if bytes.len() < pattern_at || bytes[52..60] != (program.len() as u64).to_le_bytes()
        || bytes[fit_offset..fit_offset+8] != (props.len() as u64).to_le_bytes()
    {
        return Err(invalid("drive record does not match track and body counts"));
    }
    ContactPattern::preflight(&bytes[pattern_at..], contact_rows)?;
    let block: Block = bincode::DefaultOptions::new().with_fixint_encoding()
        .with_limit(bytes.len() as u64).reject_trailing_bytes()
        .deserialize(bytes).map_err(invalid)?;
    let expected: BTreeSet<_> = program.iter().map(|m| m.runtime_body_index).collect();
    block.pattern.validate(contact_rows)?;
    let schedule = checked_schedule(block.record_limits, data, contact_rows, plane)?;
    if block.version != RECORD_VERSION || block.frame != state.curr_frame
        || block.accepted_time_bits != state.time.to_bits()
        || block.previous_dt_bits != state.prev_dt.to_bits()
        || !valid_rows(&block.rows) || block.rows.len() != expected.len()
        || block.rows.iter().any(|row| !expected.contains(&row.0))
    {
        return Err(invalid("checkpoint clock, drive version or body ownership differs"));
    }
    let input = identity(path)?;
    if block.input != input {
        return Err(invalid("checkpoint scene, drive program or Static ownership changed"));
    }
    let fitted = block.fitted.into_iter().zip(props).enumerate()
        .map(|(i, (fit, prop))| fit.restore(i, prop)).collect::<Result<Vec<_>, _>>()?;
    Ok(Some((input, Accepted { rows: block.rows, fitted, pattern: block.pattern, schedule })))
}
