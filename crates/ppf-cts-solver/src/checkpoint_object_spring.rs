//! Continuously unwrapped angles at a committed native step boundary.
use crate::object_motion_wire::ObjectSpringBody;
use bincode::Options;
use serde::{Deserialize, Serialize};

pub(crate) type Row = (u32, [f64; 3], [f64; 3]);

#[derive(Serialize, Deserialize)]
pub(crate) struct Angles {
    pub previous_time: f64,
    pub rows: Vec<Row>,
}

#[derive(Serialize, Deserialize)]
struct Block {
    frame: i32,
    time: f64,
    program: Vec<ObjectSpringBody>,
    history: Angles,
}

pub(crate) fn needs_history(program: &[ObjectSpringBody]) -> bool {
    program.iter().any(|body| body.rotation_mask.iter().any(|&on| on)
        && (body.angular_stiffness_nm_rad > 0. || body.angular_damping_nms_rad > 0.))
}

pub(crate) fn encode(program: &[ObjectSpringBody], frame: i32, time: f64,
                     angles: Option<(f64, Vec<Row>)>) -> Result<Option<Vec<u8>>,String> {
    let Some((previous_time, rows)) = angles else {
        return if needs_history(program) {Err("CHECKPOINT_SPRING_INVALID: accepted angles missing".into())}
               else {Ok(None)};
    };
    if !previous_time.is_finite() || previous_time < 0. || previous_time > time || rows.is_empty() {
        return Err("CHECKPOINT_SPRING_INVALID: invalid accepted history".into());
    }
    let block = Block { frame, time, program: program.to_vec(), history: Angles { previous_time, rows } };
    bincode::serialize(&block).map(Some).map_err(|e|e.to_string())
}

pub(crate) fn restore(bytes: Option<&[u8]>, program: &[ObjectSpringBody], frame: i32,
                      time: f64) -> Result<Option<Angles>,String> {
    if !needs_history(program) {
        return if bytes.is_none() {Ok(None)} else {Err("CHECKPOINT_SPRING_INVALID: unexpected angle history".into())};
    }
    let bytes = bytes.ok_or("CHECKPOINT_SPRING_INVALID: continuous angle history is missing")?;
    let block: Block = bincode::DefaultOptions::new().with_fixint_encoding().with_limit(bytes.len() as u64)
        .reject_trailing_bytes().deserialize(bytes).map_err(|e|format!("CHECKPOINT_SPRING_INVALID: {e}"))?;
    if block.frame != frame || block.time.to_bits() != time.to_bits() || block.program != program
        || !block.history.previous_time.is_finite() || block.history.previous_time < 0.
        || block.history.previous_time > time || block.history.rows.is_empty() {
        return Err("CHECKPOINT_SPRING_INVALID: clock, drive program or angle history differs".into());
    }
    Ok(Some(block.history))
}
