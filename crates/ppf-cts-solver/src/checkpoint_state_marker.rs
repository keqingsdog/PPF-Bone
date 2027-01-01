//! Forward checkpoint provenance carried inside the existing immutable State file.
//! Ordinary State keeps its bincode layout. Plastic binds its sidecar in an envelope.
use std::borrow::Cow;
use std::io::{Read,Write};
use flate2::{Compression,GzBuilder};
use flate2::bufread::GzDecoder;

pub const MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_V1";
const RECURSIVE_MESH_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_MESH_RECURSIVE_V1";
const PLANE_RECURSIVE_MESH_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_PLANE_MESH_RECURSIVE_V1";
const OUR_PREFIX: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED";
// Keep the State and runtime history payload formats unchanged. Older readers
// reject these comments rather than silently resuming with a legacy PCG test.
const NATIVE_PCG_STATE_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_NATIVE_PCG_UNBOUND_V1";
const NATIVE_PCG_HISTORY_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_NATIVE_PCG_V1";
const NATIVE_PCG_SAND_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_SAND_NATIVE_PCG_V1";
const NATIVE_PCG_PLANE_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_PLANE_NATIVE_PCG_V1";
const GLOBAL_STATE_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_NATIVE_PCG_UNBOUND_V2";
const GLOBAL_HISTORY_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_NATIVE_PCG_V2";
const GLOBAL_SAND_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_SAND_NATIVE_PCG_V2";
const GLOBAL_PLANE_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_PLANE_NATIVE_PCG_V2";
const PLASTIC_MARKER: &[u8] = b"PPF_PLASTIC_BOUND_V1";
const PLASTIC_MAGIC: &[u8] = b"PPFPLS01";
const DRIVE_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_OBJECT_DRIVE_V1";
const DRIVE_MAGIC: &[u8; 8] = b"PPFDRV01";
const CAPS_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_SHELL_PRESSURE_CAPS_V1";
const CAPS_MAGIC: &[u8;8]=b"PPFCAP01";
const SPRING_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_OBJECT_SPRING_V1";
const SPRING_MAGIC: &[u8; 8] = b"PPFSPR01";
const MESH_FRICTION_MARKER: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_MESH_FRICTION_V1";
const MESH_FRICTION_MAGIC: &[u8; 8] = b"PPFMFR01";
// No new hard State-size policy: the existing loader is unbounded.
// Explicit bounded callers may use decode_bounded.

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum HistoryRequirement {
    /// No forward marker: cannot establish historical sidecar requirements.
    LegacyUnmarkedAmbiguous,
    RequiredV1,
    RequiredSandV1,
    RequiredPlaneV1,
    RequiredRecursiveMeshV1,
    RequiredPlaneRecursiveMeshV1,
}
impl HistoryRequirement {
    pub(crate) fn uses_recursive_mesh(self) -> bool {
        matches!(self, Self::RequiredRecursiveMeshV1 | Self::RequiredPlaneRecursiveMeshV1)
    }
}
#[derive(Debug,PartialEq,Eq)]
pub struct DecodedState {
    pub requirement: HistoryRequirement,
    pub native_pcg: bool,
    pub global_pcg: bool,
    pub payload: Vec<u8>,
    pub(crate) sand: Option<Vec<u8>>,
    pub(crate) plane: Option<Vec<u8>>,
    pub(crate) drive: Option<Vec<u8>>,
    pub(crate) spring: Option<Vec<u8>>,
    pub(crate) mesh_friction: Option<Vec<u8>>,
    pub(crate) plastic_binding: Option<Option<(u64,String)>>,
    pub(crate) shell_pressure_caps_binding:Option<String>,
}

/// Full gzip validation includes header, payload, CRC and length; never inspect
/// a comment alone and call a corrupt/truncated state readable. Single member
/// only, as produced by State saves; reject extra bytes rather than ignore them.
pub fn decode(bytes: &[u8]) -> Result<DecodedState,String> {
    decode_bounded(bytes,u64::MAX-1)
}
pub fn decode_bounded(bytes:&[u8],limit:u64)->Result<DecodedState,String>{
    decode_member(bytes, limit, true, true, true, true,true)
}

fn decode_member(bytes:&[u8],limit:u64,allow_plastic_binding:bool,allow_spring:bool,allow_mesh_friction:bool,allow_drive:bool,allow_caps:bool)->Result<DecodedState,String>{
    let mut decoder=GzDecoder::new(bytes);
    let comment=decoder.header().and_then(|h|h.comment()).map(|b|b.to_vec());
    let bound=comment.as_deref()==Some(PLASTIC_MARKER);
    let drive = comment.as_deref() == Some(DRIVE_MARKER);
    let caps = comment.as_deref() == Some(CAPS_MARKER);
    let spring=comment.as_deref()==Some(SPRING_MARKER);
    let mesh_friction=comment.as_deref()==Some(MESH_FRICTION_MARKER);
    let global_pcg = matches!(comment.as_deref(), Some(c) if c == GLOBAL_STATE_MARKER || c == GLOBAL_HISTORY_MARKER || c == GLOBAL_SAND_MARKER || c == GLOBAL_PLANE_MARKER);
    let (requirement, native_pcg)=match comment.as_deref(){
        Some(c) if c==SPRING_MARKER || c==MESH_FRICTION_MARKER || c==DRIVE_MARKER || c==CAPS_MARKER => (HistoryRequirement::LegacyUnmarkedAmbiguous, false),
        Some(c) if c==GLOBAL_STATE_MARKER => (HistoryRequirement::LegacyUnmarkedAmbiguous, true),
        Some(c) if c==GLOBAL_HISTORY_MARKER => (HistoryRequirement::RequiredV1, true),
        Some(c) if c==GLOBAL_SAND_MARKER => (HistoryRequirement::RequiredSandV1, true),
        Some(c) if c==GLOBAL_PLANE_MARKER => (HistoryRequirement::RequiredPlaneV1, true),

        // Unbound State needs no sidecar. The comment still records its PCG policy.
        Some(c) if c==NATIVE_PCG_STATE_MARKER => (HistoryRequirement::LegacyUnmarkedAmbiguous, true),
        Some(c) if c==NATIVE_PCG_HISTORY_MARKER => (HistoryRequirement::RequiredV1, true),
        Some(c) if c==NATIVE_PCG_SAND_MARKER => (HistoryRequirement::RequiredSandV1, true),
        Some(c) if c==NATIVE_PCG_PLANE_MARKER => (HistoryRequirement::RequiredPlaneV1, true),
        Some(c) if c==crate::checkpoint_sand::MARKER=>(HistoryRequirement::RequiredSandV1, false),
        Some(c) if c==crate::checkpoint_plane_friction::MARKER=>(HistoryRequirement::RequiredPlaneV1, false),
        Some(c) if c==RECURSIVE_MESH_MARKER=>(HistoryRequirement::RequiredRecursiveMeshV1, false),
        Some(c) if c==PLANE_RECURSIVE_MESH_MARKER=>(HistoryRequirement::RequiredPlaneRecursiveMeshV1, false),
        Some(c) if c==MARKER=>(HistoryRequirement::RequiredV1, false),
        Some(c) if c.starts_with(b"PPF_PLASTIC_BOUND") && !bound=>return Err("CHECKPOINT_PLASTIC_INVALID: unsupported marker".into()),
        Some(c) if c.starts_with(OUR_PREFIX)=>return Err("CHECKPOINT_HISTORY_MARKER_UNSUPPORTED: unknown or malformed version".into()),
        _=>(HistoryRequirement::LegacyUnmarkedAmbiguous, false),
    };
    let mut payload=Vec::new();
    decoder.by_ref().take(limit.checked_add(1).ok_or("CHECKPOINT_STATE_INVALID: bound overflow")?).read_to_end(&mut payload)
        .map_err(|e|format!("CHECKPOINT_STATE_INVALID: gzip decode: {e}"))?;
    if payload.len() as u64 > limit {return Err("CHECKPOINT_STATE_INVALID: expanded state oversized".into());}
    if !decoder.into_inner().is_empty(){return Err("CHECKPOINT_STATE_INVALID: trailing or concatenated gzip bytes".into());}
    if caps {
        if !allow_caps{return Err("CHECKPOINT_SHELL_PRESSURE_CAPS_REQUIRED: nested cap envelope".into());}
        let (state,signed)=split_extension(&payload,CAPS_MAGIC).ok_or("CHECKPOINT_SHELL_PRESSURE_CAPS_REQUIRED: invalid State envelope")?;
        if signed.len()!=96{return Err("CHECKPOINT_SHELL_PRESSURE_CAPS_REQUIRED: malformed binding".into());}
        let (check,digest)=signed.split_at(32);
        let digest_str=std::str::from_utf8(digest).map_err(|_|"CHECKPOINT_SHELL_PRESSURE_CAPS_REQUIRED: non-UTF8 binding")?;
        if !digest.iter().all(|v|v.is_ascii_hexdigit())||check!=caps_state_binding(state,digest){
            return Err("CHECKPOINT_SHELL_PRESSURE_CAPS_REQUIRED: State binding mismatch".into());
        }
        let mut inner=decode_member(state,limit,true,true,true,true,false)?;
        inner.shell_pressure_caps_binding=Some(digest_str.to_owned());
        return Ok(inner);
    }
    if payload.starts_with(CAPS_MAGIC){return Err("CHECKPOINT_SHELL_PRESSURE_CAPS_REQUIRED: missing provenance marker".into());}
    if drive {
        if !allow_drive { return Err("PDRD_OBJECT_DRIVE_RESUME: nested envelope".into()); }
        if bytes.get(3) != Some(&0x10) {
            return Err("PDRD_OBJECT_DRIVE_RESUME: unexpected header flags".into());
        }
        let (state, signed) = split_extension(&payload, DRIVE_MAGIC)
            .ok_or("PDRD_OBJECT_DRIVE_RESUME: malformed drive envelope")?;
        if signed.len() <= 32 {
            return Err("PDRD_OBJECT_DRIVE_RESUME: missing drive history".into());
        }
        let (check, rows) = signed.split_at(32);
        if check != drive_binding(state, rows) {
            return Err("PDRD_OBJECT_DRIVE_RESUME: drive history belongs to another state".into());
        }
        let mut inner = decode_member(state, limit, true, true, true, false,false)?;
        if inner.requirement == HistoryRequirement::LegacyUnmarkedAmbiguous {
            return Err("PDRD_OBJECT_DRIVE_RESUME: runtime history is not sealed".into());
        }
        inner.drive = Some(rows.to_vec());
        return Ok(inner);
    }
    if payload.starts_with(DRIVE_MAGIC) {
        return Err("PDRD_OBJECT_DRIVE_RESUME: missing drive marker".into());
    }
    if mesh_friction {
        if !allow_mesh_friction { return Err("CHECKPOINT_MESH_FRICTION_INVALID: nested envelope".into()); }
        let (state, rows) = split_extension(&payload, MESH_FRICTION_MAGIC)
            .ok_or("CHECKPOINT_MESH_FRICTION_INVALID: missing accepted history")?;
        let mut inner = decode_member(state, limit, true, true, false, false,false)?;
        if inner.sand.is_some() || inner.plane.is_some() {
            return Err("CHECKPOINT_MESH_FRICTION_INVALID: conflicts with specialized history".into());
        }
        inner.mesh_friction = Some(rows.to_vec());
        return Ok(inner);
    }
    if payload.starts_with(MESH_FRICTION_MAGIC) {
        return Err("CHECKPOINT_MESH_FRICTION_INVALID: missing marker".into());
    }
    if spring {
        if !allow_spring { return Err("CHECKPOINT_SPRING_INVALID: nested envelope".into()); }
        let (state, rows) = split_extension(&payload, SPRING_MAGIC)
            .ok_or("CHECKPOINT_SPRING_INVALID: missing spring state")?;
        let mut inner = decode_member(state, limit, true, false, false, false,false)?;
        inner.spring = Some(rows.to_vec());
        return Ok(inner);
    }
    if payload.starts_with(SPRING_MAGIC) {return Err("CHECKPOINT_SPRING_INVALID: missing spring marker".into());}
    if bound {
        if !allow_plastic_binding || !payload.starts_with(PLASTIC_MAGIC) || payload.len() < 81 {
            return Err("CHECKPOINT_PLASTIC_INVALID: invalid or nested envelope".into());
        }
        let len=u64::from_le_bytes(payload[8..16].try_into().unwrap());
        let hash=std::str::from_utf8(&payload[16..80])
            .map_err(|_| "CHECKPOINT_PLASTIC_INVALID: digest")?;
        if len==0 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err("CHECKPOINT_PLASTIC_INVALID: digest or sidecar length".into());
        }
        let mut inner=decode_member(&payload[80..],limit,false,false,false,false,false)?;
        inner.plastic_binding=Some(Some((len,hash.to_owned())));
        return Ok(inner);
    }
    if payload.starts_with(PLASTIC_MAGIC) {
        return Err("CHECKPOINT_PLASTIC_INVALID: missing plastic marker".into());
    }
    let extension = match requirement {
        HistoryRequirement::RequiredSandV1 => Some((crate::checkpoint_sand::MAGIC, "CHECKPOINT_SAND_INVALID")),
        HistoryRequirement::RequiredPlaneV1 | HistoryRequirement::RequiredPlaneRecursiveMeshV1
            => Some((crate::checkpoint_plane_friction::MAGIC, "CHECKPOINT_PLANE_FRICTION_INVALID")),
        _ => None,
    };
    if let Some((magic, error)) = extension {
        let (state, history) = split_extension(&payload, magic).ok_or_else(|| format!("{error}: invalid envelope or missing history block"))?;
        let (sand, plane) = if requirement == HistoryRequirement::RequiredSandV1 {
            (Some(history.to_vec()), None)
        } else {
            (None, Some(history.to_vec()))
        };
        return Ok(DecodedState { requirement, native_pcg, global_pcg, payload: state.to_vec(), sand, plane, drive:None, spring:None, mesh_friction:None, plastic_binding:None,shell_pressure_caps_binding:None });
    }
    if payload.starts_with(crate::checkpoint_sand::MAGIC) {return Err("CHECKPOINT_SAND_INVALID: missing sand marker".into());}
    if payload.starts_with(crate::checkpoint_plane_friction::MAGIC) {return Err("CHECKPOINT_PLANE_FRICTION_INVALID: missing plane marker".into());}
    Ok(DecodedState{requirement,native_pcg,global_pcg,payload,sand:None,plane:None,drive:None,spring:None,mesh_friction:None,plastic_binding:None,shell_pressure_caps_binding:None})
}

fn caps_state_binding(state:&[u8],digest:&[u8])->[u8;32]{
    use sha2::{Digest,Sha256};
    let mut hash=Sha256::new();hash.update(CAPS_MAGIC);hash.update((state.len() as u64).to_le_bytes());hash.update(state);hash.update(digest);hash.finalize().into()
}
pub(crate) fn bind_shell_pressure_caps(state:Vec<u8>,binding:Option<&str>)->Result<Vec<u8>,String>{
    let Some(binding)=binding else{return Ok(state);};
    let digest=binding.as_bytes();
    if digest.len()!=64||!digest.iter().all(|v|v.is_ascii_hexdigit()){return Err("CHECKPOINT_SHELL_PRESSURE_CAPS_REQUIRED: invalid digest".into());}
    let check=caps_state_binding(&state,digest);
    let mut encoder=GzBuilder::new().comment(CAPS_MARKER).write(Vec::new(),Compression::default());
    for part in [CAPS_MAGIC.as_slice(),&(state.len()as u64).to_le_bytes(),&96u64.to_le_bytes(),&state,&check,digest]{
        encoder.write_all(part).map_err(|e|e.to_string())?;
    }
    encoder.finish().map_err(|e|e.to_string())
}
fn drive_binding(state: &[u8], rows: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(DRIVE_MAGIC);
    hash.update((state.len() as u64).to_le_bytes());
    hash.update(state);
    hash.update((rows.len() as u64).to_le_bytes());
    hash.update(rows);
    hash.finalize().into()
}

/// Keep State, plastic, spring and friction bytes intact inside the
/// outermost drive envelope. Older readers reject this version rather
/// than silently discarding multi-turn angles. No-drive is byte-identical.
pub(crate) fn bind_drive(state: Vec<u8>, block: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let Some(rows) = block else { return Ok(state) };
    if rows.is_empty() { return Err("PDRD_OBJECT_DRIVE_RESUME: empty drive history".into()); }
    let binding = drive_binding(&state, rows);
    let mut encoder = GzBuilder::new().comment(DRIVE_MARKER).write(Vec::new(), Compression::default());
    for part in [DRIVE_MAGIC.as_slice(), &(state.len() as u64).to_le_bytes(),
                 &((rows.len() + binding.len()) as u64).to_le_bytes(), &state, &binding, rows] {
        encoder.write_all(part).map_err(|e| e.to_string())?;
    }
    encoder.finish().map_err(|e| e.to_string())
}

pub(crate) fn bind_spring(state: Vec<u8>, block: Option<&[u8]>) -> Result<Vec<u8>,String> {
    let Some(block) = block else { return Ok(state); };
    let mut encoder = GzBuilder::new().comment(SPRING_MARKER).write(Vec::new(), Compression::default());
    for part in [SPRING_MAGIC.as_slice(), &(state.len() as u64).to_le_bytes(),
                 &(block.len() as u64).to_le_bytes(), &state, block] {
        encoder.write_all(part).map_err(|e| e.to_string())?;
    }
    encoder.finish().map_err(|e| e.to_string())
}

/// Mesh history is inside the same immutable State transaction as its pose.
/// Older Bone readers reject the new outer marker instead of silently
/// accepting a trajectory they cannot resume with the same sticking state.
pub(crate) fn bind_mesh_friction(state: Vec<u8>, block: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let Some(block) = block else { return Ok(state); };
    let mut encoder = GzBuilder::new().comment(MESH_FRICTION_MARKER)
        .write(Vec::new(), Compression::default());
    for part in [MESH_FRICTION_MAGIC.as_slice(), &(state.len() as u64).to_le_bytes(),
                 &(block.len() as u64).to_le_bytes(), &state, block] {
        encoder.write_all(part).map_err(|e| e.to_string())?;
    }
    encoder.finish().map_err(|e| e.to_string())
}

fn split_extension<'a>(payload: &'a [u8], magic: &[u8; 8]) -> Option<(&'a [u8], &'a [u8])> {
    if payload.len() < 24 || !payload.starts_with(magic) {
        return None;
    }
    let state_len = usize::try_from(u64::from_le_bytes(payload[8..16].try_into().ok()?)).ok()?;
    let history_len = usize::try_from(u64::from_le_bytes(payload[16..24].try_into().ok()?)).ok()?;
    let split = 24_usize.checked_add(state_len)?;
    (state_len != 0 && history_len != 0 && split.checked_add(history_len)? == payload.len())
        .then(|| (&payload[24..split], &payload[split..]))
}

pub(crate) fn bind_plastic(state:&[u8],plastic:Option<&[u8]>)->Result<Vec<u8>,String>{
    let Some(plastic)=plastic else { return Ok(state.to_vec()); };
    let len=(plastic.len() as u64).to_le_bytes();
    let hash=crate::joint::sha256(plastic);
    let mut encoder=GzBuilder::new().comment(PLASTIC_MARKER.to_vec())
        .write(Vec::new(),Compression::default());
    encoder.write_all(PLASTIC_MAGIC).and_then(|_|encoder.write_all(&len))
        .and_then(|_|encoder.write_all(hash.as_bytes()))
        .and_then(|_|encoder.write_all(state)).map_err(|e|e.to_string())?;
    encoder.finish().map_err(|e|e.to_string())
}

pub(crate) fn validate_plastic(binding:&Option<Option<(u64,String)>>,plastic:Option<&[u8]>,scene_plastic:bool)->Result<(),String>{
    match (binding,plastic) {
        (Some(Some((len,hash))),Some(bytes)) if *len==bytes.len() as u64 && *hash==crate::joint::sha256(bytes)=>Ok(()),
        (Some(None),None) | (None,None) if !scene_plastic=>Ok(()),
        (None,_)=>Err("CHECKPOINT_PLASTIC_LEGACY_UNBOUND: plastic checkpoint cannot be verified".into()),
        _=>Err("CHECKPOINT_PLASTIC_MISMATCH: sidecar missing, unexpected, or differs from State binding".into()),
    }
}

/// `validated_history` means the existing sidecar passed content, frame/time,
/// parameter, runtime and generation checks, not merely that a file exists.
/// Preserve other feature-derived requirements by OR-ing them at call site.
pub fn require_validated_history(requirement:HistoryRequirement,validated_history:bool)->Result<(),String>{
    if requirement!=HistoryRequirement::LegacyUnmarkedAmbiguous&&!validated_history {
        Err("CHECKPOINT_HISTORY_REQUIRED: marked State requires validated runtime history".into())
    }else{Ok(())}
}

pub fn encode_state<T:serde::Serialize>(state:&T,history_required:bool)->Result<Vec<u8>,String>{
    encode_state_marker(state, history_required.then_some(MARKER))
}

pub(crate) fn encode_native_pcg_state<T: serde::Serialize>(state: &T, history_required: bool) -> Result<Vec<u8>, String> {
    let marker = if history_required { NATIVE_PCG_HISTORY_MARKER } else { NATIVE_PCG_STATE_MARKER };
    encode_state_marker(state, Some(marker))
}

pub(crate) fn encode_global_pcg_state<T: serde::Serialize>(state: &T, history_required: bool) -> Result<Vec<u8>, String> {
    encode_state_marker(state, Some(if history_required { GLOBAL_HISTORY_MARKER } else { GLOBAL_STATE_MARKER }))
}

pub(crate) fn encode_recursive_mesh_state<T: serde::Serialize>(state: &T) -> Result<Vec<u8>, String> {
    encode_state_marker(state, Some(RECURSIVE_MESH_MARKER))
}

fn encode_state_marker<T: serde::Serialize>(state: &T, marker: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let payload=bincode::serialize(state).map_err(|e|format!("CHECKPOINT_STATE_INVALID: {e}"))?;
    let builder=if let Some(marker)=marker {GzBuilder::new().comment(marker.to_vec())}else{GzBuilder::new()};
    let mut encoder=builder.write(Vec::new(),Compression::default());
    encoder.write_all(&payload).map_err(|e|e.to_string())?;
    encoder.finish().map_err(|e|e.to_string())
}

pub(crate) fn encode_sand_state<T:serde::Serialize>(state:&T,sand:&[u8],native_pcg:bool)->Result<Vec<u8>,String>{
    encode_sand_state_policy(state, sand, native_pcg, false)
}

pub(crate) fn encode_sand_state_policy<T:serde::Serialize>(state:&T,sand:&[u8],native_pcg:bool,global_pcg:bool)->Result<Vec<u8>,String>{
    if sand.is_empty(){return Err("CHECKPOINT_SAND_INVALID: empty grain block".into());}
    let body=bincode::serialize(state).map_err(|e|format!("CHECKPOINT_STATE_INVALID: {e}"))?;
    let size=24usize.checked_add(body.len()).and_then(|v|v.checked_add(sand.len())).ok_or("CHECKPOINT_SAND_INVALID: envelope overflow")?;
    let mut payload=Vec::with_capacity(size);payload.extend_from_slice(crate::checkpoint_sand::MAGIC);
    payload.extend_from_slice(&(body.len() as u64).to_le_bytes());payload.extend_from_slice(&(sand.len() as u64).to_le_bytes());
    payload.extend_from_slice(&body);payload.extend_from_slice(sand);
    let marker = if global_pcg { GLOBAL_SAND_MARKER } else if native_pcg { NATIVE_PCG_SAND_MARKER } else { crate::checkpoint_sand::MARKER };
    let mut encoder=GzBuilder::new().comment(marker.to_vec()).write(Vec::new(),Compression::default());
    encoder.write_all(&payload).map_err(|e|e.to_string())?;encoder.finish().map_err(|e|e.to_string())
}

pub(crate) fn encode_plane_state(state: &[u8], plane: &[u8], native_pcg: bool) -> Result<Vec<u8>, String> {
    encode_plane_state_policy(state, plane, native_pcg, false)
}

pub(crate) fn encode_plane_state_policy(state: &[u8], plane: &[u8], native_pcg: bool, global_pcg: bool) -> Result<Vec<u8>, String> {
    let marker = if global_pcg { GLOBAL_PLANE_MARKER } else if native_pcg { NATIVE_PCG_PLANE_MARKER } else { crate::checkpoint_plane_friction::MARKER };
    encode_plane_state_marker(state, plane, marker)
}

pub(crate) fn encode_plane_recursive_mesh_state(state: &[u8], plane: &[u8]) -> Result<Vec<u8>, String> {
    encode_plane_state_marker(state, plane, PLANE_RECURSIVE_MESH_MARKER)
}

fn encode_plane_state_marker(state: &[u8], plane: &[u8], marker: &[u8]) -> Result<Vec<u8>, String> {
    if plane.is_empty() {
        return Err("CHECKPOINT_PLANE_FRICTION_INVALID: empty history block".into());
    }
    let mut encoder = GzBuilder::new().comment(marker.to_vec()).write(Vec::new(), Compression::default());
    encoder.write_all(crate::checkpoint_plane_friction::MAGIC)
        .and_then(|_| encoder.write_all(&(state.len() as u64).to_le_bytes()))
        .and_then(|_| encoder.write_all(&(plane.len() as u64).to_le_bytes()))
        .and_then(|_| encoder.write_all(state))
        .and_then(|_| encoder.write_all(plane))
        .map_err(|e| e.to_string())?;
    encoder.finish().map_err(|e| e.to_string())
}

/// Immutable same-frame selection, no writes. The caller MUST separately check
/// existing history semantic equivalence and validate that sidecar before the
/// publisher uses this result. Marker metadata must never trigger migration.
/// Even legacy/alternate-compression bytes are returned EXACTLY as existing.
/// A changed decompressed State is refused, not rewritten or normalized.
pub fn select_immutable_bytes<'a>(existing:Option<&'a [u8]>,candidate:&'a [u8])->Result<Cow<'a,[u8]>,String>{
    let new=decode(candidate)?;
    match existing {
        None=>Ok(Cow::Borrowed(candidate)),
        Some(old_bytes)=>{
            let old=decode(old_bytes)?;
            if old.shell_pressure_caps_binding!=new.shell_pressure_caps_binding{return Err("CHECKPOINT_IMMUTABLE_STATE_MISMATCH: pressure cap binding differs".into());}
            let binding_ok=old.plastic_binding==new.plastic_binding || (old.plastic_binding.is_none() && new.plastic_binding==Some(None));
            if old.native_pcg != new.native_pcg || old.global_pcg != new.global_pcg
                || old.requirement.uses_recursive_mesh() != new.requirement.uses_recursive_mesh()
            {
                return Err("CHECKPOINT_IMMUTABLE_STATE_MISMATCH: same frame has different mesh PCG policy".into());
            }
            if old.plane != new.plane {
                return Err("CHECKPOINT_IMMUTABLE_STATE_MISMATCH: same frame has different plane friction history".into());
            }
            if old.mesh_friction != new.mesh_friction {
                return Err("CHECKPOINT_IMMUTABLE_STATE_MISMATCH: same frame has different mesh friction history".into());
            }
            if old.drive != new.drive {
                return Err("CHECKPOINT_IMMUTABLE_STATE_MISMATCH: same frame has different drive history".into());
            }
            if old.spring != new.spring {
                return Err("CHECKPOINT_IMMUTABLE_STATE_MISMATCH: same frame has different spring history".into());
            }
            if !binding_ok || old.payload!=new.payload || ((old.sand.is_some() || new.sand.is_some()) && old.sand!=new.sand) {return Err("CHECKPOINT_IMMUTABLE_STATE_MISMATCH: same frame has different State, plastic binding or grain spin".into());}
            Ok(Cow::Borrowed(old_bytes))
        }
    }
}

#[cfg(test)]
mod tests {
 use super::*;
 #[derive(Debug,PartialEq,serde::Serialize,serde::Deserialize)]
 struct MiniState{frame:i32,time:f64,previous_dt:f32,positions:Vec<[f32;3]>}
 fn state()->MiniState{MiniState{frame:22,time:0.224752152338624,previous_dt:0.005,positions:vec![[0.,1.,2.],[3.,4.,5.]]}}
 #[test] fn cap_binding_stays_inside_immutable_checkpoint() {
    let legacy=encode_state(&state(),false).unwrap();
    assert_eq!(bind_shell_pressure_caps(legacy.clone(),None).unwrap(),legacy);
    let digest="a".repeat(64);
    let cap=bind_shell_pressure_caps(legacy.clone(),Some(&digest)).unwrap();
    let decoded=decode(&cap).unwrap();
    assert_eq!(decoded.shell_pressure_caps_binding.as_deref(),Some(digest.as_str()));
    assert_eq!(decoded.payload,decode(&legacy).unwrap().payload);
    // Removing both auxiliary files cannot alter the retained State.
    // A new unbound candidate cannot replace the accepted same frame.
    assert!(select_immutable_bytes(Some(&cap),&legacy).is_err());
    assert!(select_immutable_bytes(Some(&legacy),&cap).is_err());
    let changed=bind_shell_pressure_caps(legacy.clone(),Some(&"b".repeat(64))).unwrap();
    assert!(select_immutable_bytes(Some(&cap),&changed).is_err());
    let nested=bind_shell_pressure_caps(cap.clone(),Some(&digest)).unwrap();
    assert!(decode(&nested).is_err());
    let mut envelope=cap.clone();envelope.pop();
    assert!(decode(&envelope).is_err());
 }

 #[test]
 fn keyed_drive_envelope_preserves_and_binds_all_inner_layers() {
     let raw = encode_state(&state(), true).unwrap();
     let plastic = bind_plastic(&raw, Some(b"plastic")).unwrap();
     let spring = bind_spring(plastic, Some(b"spring")).unwrap();
     let inner = bind_mesh_friction(spring, Some(b"mesh friction")).unwrap();
     assert_eq!(bind_drive(inner.clone(), None).unwrap(), inner);
     let frame = bind_drive(inner.clone(), Some(b"drive")).unwrap();
     let mut expected = decode(&inner).unwrap();
     expected.drive = Some(b"drive".to_vec());
     assert_eq!(decode(&frame).unwrap(), expected);
     assert_eq!(frame[3], 0x10);
     assert_eq!(GzDecoder::new(frame.as_slice()).header().unwrap().comment(), Some(DRIVE_MARKER));
     let other = bind_drive(inner.clone(), Some(b"other angle")).unwrap();
     assert!(select_immutable_bytes(Some(&frame), &other).is_err());
     let nested = bind_drive(frame.clone(), Some(b"drive")).unwrap();
     assert!(decode(&nested).is_err());
     let mut payload = Vec::new();
     GzDecoder::new(frame.as_slice()).read_to_end(&mut payload).unwrap();
     *payload.last_mut().unwrap() ^= 1;
     let mut recompressed = GzBuilder::new().comment(DRIVE_MARKER).write(Vec::new(), Compression::default());
     recompressed.write_all(&payload).unwrap();
     assert!(decode(&recompressed.finish().unwrap()).is_err());
 }
 #[test]
 fn mesh_friction_wrap_preserves_legacy_metadata_and_is_immutable(){
     let raw = encode_state(&state(), true).unwrap();
     let plastic = bind_plastic(&raw, Some(b"rest at frame 22")).unwrap();
     let spring = bind_spring(plastic, Some(b"spring at frame 22")).unwrap();
     let accepted = bind_mesh_friction(spring.clone(), Some(b"contact rows at frame 22")).unwrap();
     let restored = decode(&accepted).unwrap();
     let mut expected = decode(&spring).unwrap();
     expected.mesh_friction = Some(b"contact rows at frame 22".to_vec());
     assert_eq!(restored, expected);
     assert!(select_immutable_bytes(Some(&accepted), &accepted).is_ok());
     assert!(select_immutable_bytes(Some(&accepted), &spring).is_err());
     assert!(decode(&bind_mesh_friction(accepted, Some(b"nested")).unwrap()).is_err());
 }
 #[test]fn plastic_binding_accepts_matching_and_refuses_swapped_and_legacy(){
  let raw=encode_state(&state(),true).unwrap();let wrapped=bind_plastic(&raw,Some(b"frame 22")).unwrap();let d=decode(&wrapped).unwrap();
  assert!(validate_plastic(&d.plastic_binding,Some(b"frame 22"),true).is_ok());
  assert!(validate_plastic(&d.plastic_binding,Some(b"frame 23"),true).is_err());
  assert!(validate_plastic(&d.plastic_binding,None,true).is_err());
  assert!(validate_plastic(&decode(&raw).unwrap().plastic_binding,Some(b"frame 22"),true).is_err());
  assert!(validate_plastic(&decode(&raw).unwrap().plastic_binding,None,false).is_ok());
 }
 fn gz(payload:&[u8],comment:Option<&[u8]>,mtime:u32,level:Compression)->Vec<u8>{
  let mut b=GzBuilder::new().mtime(mtime);if let Some(c)=comment{b=b.comment(c.to_vec());}
  let mut e=b.write(Vec::new(),level);e.write_all(payload).unwrap();e.finish().unwrap()
 }
 #[test]fn plastic_binding_preserves_history_and_sand_and_cannot_be_stripped(){
  let raw=encode_state(&state(),false).unwrap();
  assert_eq!(bind_plastic(&raw,None).unwrap(),raw);
  let sand=encode_sand_state(&state(),b"grain state",false).unwrap();
  for inner in [&raw,&sand] {
   let bytes=bind_plastic(inner,Some(b"frame 22")).unwrap();
   let decoded=decode(&bytes).unwrap();
   let raw_decoded=decode(inner).unwrap();
   assert_eq!(decoded.requirement,raw_decoded.requirement);
   assert_eq!(decoded.sand,raw_decoded.sand);
   assert!(validate_plastic(&decoded.plastic_binding,Some(b"frame 22"),true).is_ok());
   let wrong=bind_plastic(inner,Some(b"frame 23")).unwrap();
   assert!(select_immutable_bytes(Some(&bytes),&wrong).is_err());
   let payload=flate2::read::GzDecoder::new(bytes.as_slice()).bytes()
      .collect::<Result<Vec<_>,_>>().unwrap();
   assert!(decode(&gz(&payload,None,0,Compression::default())).is_err());
   assert!(decode(&bind_plastic(&bytes,Some(b"frame 22")).unwrap()).is_err());
  }
 }
 #[test]fn tagged_and_legacy_preserve_bincode_payload(){
  for marked in [false,true]{let bytes=encode_state(&state(),marked).unwrap();let d=decode(&bytes).unwrap();assert_eq!(d.payload,bincode::serialize(&state()).unwrap());let back:MiniState=bincode::deserialize(&d.payload).unwrap();assert_eq!(back,state());assert_eq!(d.requirement,if marked{HistoryRequirement::RequiredV1}else{HistoryRequirement::LegacyUnmarkedAmbiguous});}
 }
 #[test]fn old_plain_gzip_reader_decodes_marked_state(){
  let bytes=encode_state(&state(),true).unwrap();let mut d=flate2::read::GzDecoder::new(bytes.as_slice());let mut raw=Vec::new();d.read_to_end(&mut raw).unwrap();let back:MiniState=bincode::deserialize(&raw).unwrap();assert_eq!(back,state());
 }
 #[test]fn embedded_sand_state_roundtrip_and_immutable_boundary(){
  let s=state();let data=encode_sand_state(&s,b"accepted-grain",false).unwrap();let decoded=decode(&data).unwrap();
  assert_eq!(decoded.requirement,HistoryRequirement::RequiredSandV1);
  assert_eq!(decoded.payload,bincode::serialize(&s).unwrap());assert_eq!(decoded.sand.as_deref(),Some(b"accepted-grain".as_slice()));
  assert!(require_validated_history(decoded.requirement,false).is_err());
  assert!(select_immutable_bytes(Some(&data),&encode_sand_state(&s,b"different-grain",false).unwrap()).is_err());
  assert!(select_immutable_bytes(Some(&encode_state(&s,true).unwrap()),&data).is_err());
  let mut stripped=Vec::new();stripped.extend_from_slice(crate::checkpoint_sand::MAGIC);stripped.extend_from_slice(&0u64.to_le_bytes());stripped.extend_from_slice(&1u64.to_le_bytes());stripped.push(0);
  assert!(decode(&gz(&stripped,None,0,Compression::default())).is_err());
  let mut malformed=stripped;malformed[16..24].copy_from_slice(&100u64.to_le_bytes());
  assert!(decode(&gz(&malformed,Some(crate::checkpoint_sand::MARKER),0,Compression::default())).is_err());
 }
 #[test]
 fn plane_envelope_preserves_state_and_plastic_binding_and_rejects_stripping() {
    use crate::checkpoint_plane_friction::{MAGIC, MARKER};
    let state = bincode::serialize(&state()).unwrap();
    let plane = encode_plane_state(&state, b"accepted plane history", false).unwrap();
    let wrapped = bind_plastic(&plane, Some(b"plastic")).unwrap();
    let decoded = decode(&wrapped).unwrap();
    assert_eq!(decoded.requirement, HistoryRequirement::RequiredPlaneV1);
    assert_eq!(decoded.payload, state);
    assert_eq!(decoded.plane.as_deref(), Some(b"accepted plane history".as_slice()));
    assert!(validate_plastic(&decoded.plastic_binding, Some(b"plastic"), true).is_ok());
    assert!(require_validated_history(decoded.requirement, false).is_err());
    assert!(decode(&gz(&state, Some(MARKER), 0, Compression::default())).is_err());
    let unpacked = flate2::read::GzDecoder::new(plane.as_slice()).bytes()
        .collect::<Result<Vec<_>, _>>().unwrap();
    assert!(unpacked.starts_with(MAGIC));
    assert!(decode(&gz(&unpacked, None, 0, Compression::default())).is_err());
    let different = encode_plane_state(&state, b"different plane history", false).unwrap();
    assert!(select_immutable_bytes(Some(&plane), &different).is_err());
 }
 #[test]
 fn native_pcg_preserves_envelope_requirements_and_immutable_policy() {
    let state = state();
    let payload = bincode::serialize(&state).unwrap();
    let history = b"accepted extension history";
    let cases = [
        (encode_native_pcg_state(&state, false), encode_state(&state, false), HistoryRequirement::LegacyUnmarkedAmbiguous),
        (encode_native_pcg_state(&state, true), encode_state(&state, true), HistoryRequirement::RequiredV1),
        (encode_sand_state(&state, history, true), encode_sand_state(&state, history, false), HistoryRequirement::RequiredSandV1),
        (encode_plane_state(&payload, history, true), encode_plane_state(&payload, history, false), HistoryRequirement::RequiredPlaneV1),
    ];
    for (native, legacy, requirement) in cases {
        let native = native.unwrap();
        let legacy = legacy.unwrap();
        let decoded = decode(&native).unwrap();
        let old = decode(&legacy).unwrap();
        assert!(decoded.native_pcg);
        assert!(!old.native_pcg);
        assert_eq!(decoded.requirement, requirement);
        assert_eq!(decoded.requirement, old.requirement);
        assert_eq!(decoded.payload, payload);
        assert_eq!(decoded.sand, old.sand);
        assert_eq!(decoded.plane, old.plane);
        assert!(select_immutable_bytes(Some(&legacy), &native).is_err());
        assert!(select_immutable_bytes(Some(&native), &legacy).is_err());
        assert_eq!(select_immutable_bytes(Some(&native), &native).unwrap().as_ref(), native.as_slice());
        let plastic = bind_plastic(&native, Some(b"accepted plastic")).unwrap();
        let wrapped = decode(&plastic).unwrap();
        assert!(wrapped.native_pcg);
        assert_eq!(wrapped.requirement, requirement);
        assert_eq!(wrapped.payload, payload);
        assert_eq!(wrapped.sand, decoded.sand);
        assert_eq!(wrapped.plane, decoded.plane);
        assert!(validate_plastic(&wrapped.plastic_binding, Some(b"accepted plastic"), true).is_ok());
    }
    let recursive = encode_recursive_mesh_state(&state).unwrap();
    let recursive_decoded = decode(&recursive).unwrap();
    assert!(!recursive_decoded.native_pcg);
    assert!(recursive_decoded.requirement.uses_recursive_mesh());
    assert!(select_immutable_bytes(Some(&recursive), &encode_native_pcg_state(&state, true).unwrap()).is_err());
 }
 #[test]
 fn global_pcg_versions_round_trip_and_remain_immutable() {
    let value = state();
    let bytes = bincode::serialize(&value).unwrap();
    let ext = b"history";
    let pairs = [
        (encode_native_pcg_state(&value, false).unwrap(), encode_global_pcg_state(&value, false).unwrap()),
        (encode_native_pcg_state(&value, true).unwrap(), encode_global_pcg_state(&value, true).unwrap()),
        (encode_sand_state(&value, ext, true).unwrap(), encode_sand_state_policy(&value, ext, true, true).unwrap()),
        (encode_plane_state(&bytes, ext, true).unwrap(), encode_plane_state_policy(&bytes, ext, true, true).unwrap()),
    ];
    for (v1, v2) in pairs {
        let old = decode(&v1).unwrap();
        let new = decode(&v2).unwrap();
        assert!(old.native_pcg && !old.global_pcg);
        assert!(new.native_pcg && new.global_pcg);
        assert_eq!(old.requirement, new.requirement);
        assert_eq!(old.payload, new.payload);
        assert_eq!(old.sand, new.sand);
        assert_eq!(old.plane, new.plane);
        assert!(select_immutable_bytes(Some(&v1), &v2).is_err());
        assert!(select_immutable_bytes(Some(&v2), &v1).is_err());
        let wrapped = bind_plastic(&v2, Some(b"plastic")).unwrap();
        assert!(decode(&wrapped).unwrap().global_pcg);
    }
 }
 #[test]fn marker_requires_validated_history(){
  assert!(require_validated_history(HistoryRequirement::RequiredV1,false).unwrap_err().starts_with("CHECKPOINT_HISTORY_REQUIRED"));assert!(require_validated_history(HistoryRequirement::RequiredV1,true).is_ok());
 }
 #[test]fn legacy_is_ambiguous_not_retroactively_protected(){
  let d=decode(&encode_state(&state(),false).unwrap()).unwrap();assert_eq!(d.requirement,HistoryRequirement::LegacyUnmarkedAmbiguous);assert!(require_validated_history(d.requirement,false).is_ok());
 }
 #[test]fn unknown_our_versions_and_malformed_markers_refused(){
  for c in [b"PPF_RUNTIME_HISTORY_REQUIRED_V2".as_slice(),b"PPF_RUNTIME_HISTORY_REQUIRED_V1_extra",b"PPF_RUNTIME_HISTORY_REQUIRED",b"PPF_RUNTIME_HISTORY_REQUIRED_V"]{let bytes=gz(b"x",Some(c),0,Compression::default());assert!(decode(&bytes).unwrap_err().starts_with("CHECKPOINT_HISTORY_MARKER_UNSUPPORTED"));}
 }
 #[test]fn unrelated_comment_remains_legacy_ambiguous(){let d=decode(&gz(b"x",Some(b"another application"),0,Compression::default())).unwrap();assert_eq!(d.requirement,HistoryRequirement::LegacyUnmarkedAmbiguous);}
 #[test]fn truncated_header_and_missing_comment_terminator_refused(){
  let bytes=encode_state(&state(),true).unwrap();for n in 0..=10+MARKER.len(){assert!(decode(&bytes[..n]).is_err(),"accepted prefix length {n}");}
 }
 #[test]fn corrupt_payload_crc_and_truncated_trailer_refused(){
  let bytes=encode_state(&state(),true).unwrap();let mut corrupt=bytes.clone();let n=corrupt.len();corrupt[n-8]^=1;assert!(decode(&corrupt).is_err());for cut in 1..=8 {assert!(decode(&bytes[..bytes.len()-cut]).is_err());}assert!(decode(b"not gzip").is_err());
 }
 #[test]fn same_payload_preserves_exact_legacy_gzip_bytes(){
  let payload=bincode::serialize(&state()).unwrap();let old=gz(&payload,Some(b"legacy arbitrary comment"),1234,Compression::none());let new=encode_state(&state(),true).unwrap();assert_ne!(old,new);let chosen=select_immutable_bytes(Some(&old),&new).unwrap();assert!(matches!(chosen,Cow::Borrowed(_)));assert_eq!(chosen.as_ref(),old.as_slice());assert_eq!(decode(&chosen).unwrap().requirement,HistoryRequirement::LegacyUnmarkedAmbiguous);
 }
 #[test]fn same_payload_preserves_exact_marked_bytes(){let payload=bincode::serialize(&state()).unwrap();let old=gz(&payload,Some(MARKER),1234,Compression::none());let new=encode_state(&state(),true).unwrap();assert_ne!(old,new);assert_eq!(select_immutable_bytes(Some(&old),&new).unwrap().as_ref(),old.as_slice());}
 #[test]fn changed_payload_refused_not_rewritten(){let old=encode_state(&state(),false).unwrap();let mut s=state();s.positions[0][0]=1.;let candidate=encode_state(&s,true).unwrap();assert!(select_immutable_bytes(Some(&old),&candidate).unwrap_err().starts_with("CHECKPOINT_IMMUTABLE_STATE_MISMATCH"));}
 #[test]fn invalid_existing_or_candidate_refused(){let good=encode_state(&state(),true).unwrap();assert!(select_immutable_bytes(Some(b"bad"),&good).is_err());assert!(select_immutable_bytes(Some(&good),b"bad").is_err());}
 #[test]fn first_save_preserves_candidate_bytes(){let good=encode_state(&state(),true).unwrap();assert_eq!(select_immutable_bytes(None,&good).unwrap().as_ref(),good.as_slice());}
 #[test]fn concatenated_or_trailing_data_refused(){let a=encode_state(&state(),true).unwrap();let mut b=a.clone();b.extend_from_slice(&a);assert!(decode(&b).is_err());let mut c=a;c.push(0);assert!(decode(&c).is_err());}
 #[test]fn expanded_bound_enforced(){let bytes=gz(&[0;100],None,0,Compression::default());assert!(decode_bounded(&bytes,99).is_err());assert_eq!(decode_bounded(&bytes,100).unwrap().payload.len(),100);}
}
