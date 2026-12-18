//! Screen keyed checkpoints before advertising Resume or opening the launch
//! log. The native reader still owns State, CSR and per-scene validation.
use std::collections::HashMap;
use std::fs::{File, Metadata};
use std::io::{self, BufRead, BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

use flate2::bufread::GzDecoder;
use parking_lot::Mutex;
use ppf_cts_formats::files::{session_dir, session_output_dir, state_filename};
use sha2::{Digest, Sha256};

use crate::config::EngineConfig;

pub(crate) const REASON: &str = "PDRD_OBJECT_DRIVE_RESUME";
const COMMENT: &[u8] = b"PPF_RUNTIME_HISTORY_REQUIRED_OBJECT_DRIVE_V1";
const MAGIC: &[u8; 8] = b"PPFDRV01";
const SIDECAR: &str = "bin/pdrd_object_animation_v1.json";

fn hash_bytes(reader: &mut impl Read, hash: &mut Sha256, mut len: u64) -> io::Result<()> {
    // Neither length in the file is trusted as an allocation size.
    let mut chunk = [0u8; 32 * 1024];
    while len > 0 {
        let take = len.min(chunk.len() as u64) as usize;
        reader.read_exact(&mut chunk[..take])?;
        hash.update(&chunk[..take]);
        len -= take as u64;
    }
    Ok(())
}

fn scan(file: File) -> io::Result<bool> {
    let mut reader = BufReader::new(file);
    // Verify FCOMMENT alone and its exact size before handing untrusted
    // optional gzip fields to a decoder. The outer wire version is still 1.
    let mut header = [0u8; 10 + COMMENT.len() + 1];
    reader.read_exact(&mut header)?;
    if header[..4] != [0x1f, 0x8b, 8, 0x10]
        || &header[10..header.len()-1] != COMMENT
        || header[header.len()-1] != 0
    {
        return Ok(false);
    }
    reader.rewind()?;
    let mut gz = GzDecoder::new(&mut reader);
    let mut prefix = [0u8; 24];
    gz.read_exact(&mut prefix)?;
    let n = u64::from_le_bytes(prefix[8..16].try_into().unwrap());
    let b = u64::from_le_bytes(prefix[16..24].try_into().unwrap());
    // n = nested gzip; b = binding + at least one v2 drive, body and
    // pattern history. End-of-member below enforces the exact total length.
    if &prefix[..8] != MAGIC || n < 20 || b < 264 || b % 4 != 0
        || 24u64.checked_add(n).and_then(|k| k.checked_add(b)).is_none()
    {
        return Ok(false);
    }
    let mut hash = Sha256::new();
    hash.update(&prefix[..16]);
    let mut nested = [0u8; 3];
    gz.read_exact(&mut nested)?;
    if nested != [0x1f, 0x8b, 8] {
        return Ok(false);
    }
    hash.update(nested);
    hash_bytes(&mut gz, &mut hash, n - 3)?;
    let mut binding = [0u8; 32];
    let mut version = [0u8; 4];
    gz.read_exact(&mut binding)?;
    gz.read_exact(&mut version)?;
    if u32::from_le_bytes(version) != 2 {
        return Ok(false);
    }
    // Same binding as checkpoint_state_marker::drive_binding. An edit to
    // the version alone must not promote a stale v1 checkpoint.
    hash.update((b - 32).to_le_bytes());
    hash.update(version);
    hash_bytes(&mut gz, &mut hash, b - 36)?;
    let calculated: [u8; 32] = hash.finalize().into();
    // Read through CRC / ISIZE, reject additional plaintext, another gzip
    // member or trailing bytes. The bufread decoder preserves lookahead.
    Ok(binding == calculated && gz.read(&mut [0u8])? == 0 && gz.into_inner().fill_buf()?.is_empty())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Identity {
    len: u64,
    modified: SystemTime,
    created: Option<SystemTime>,
    #[cfg(unix)]
    inode: (u64, u64, i64, i64),
}

fn identity(m: Metadata) -> Option<Identity> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    Some(Identity {
        len: m.len(),
        modified: m.modified().ok()?,
        created: m.created().ok(),
        #[cfg(unix)]
        inode: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
    })
}

type Index = HashMap<PathBuf, (Identity, bool)>;

fn compatible(path: &Path, polling: bool) -> bool {
    static INDEX: OnceLock<Mutex<Index>> = OnceLock::new();
    let index = INDEX.get_or_init(Mutex::default);
    let Some(before) = std::fs::metadata(path).ok().and_then(identity) else {
        return false;
    };
    if polling {
        if let Some((key, value)) = index.lock().get(path) {
            if *key == before {
                return *value;
            }
        }
    }
    // Do not hold the cache lock across any file I/O. A launch never trusts
    // a polling result, even if an in-place replacement preserved timestamps.
    let Ok(file) = File::open(path) else { return false; };
    let value = scan(file).unwrap_or(false);
    if std::fs::metadata(path).ok().and_then(identity).as_ref() != Some(&before) {
        return false;
    }
    let mut index = index.lock();
    if index.len() >= 16384 && !index.contains_key(path) {
        index.clear();
    }
    index.insert(path.to_owned(), (before, value));
    value
}

fn filter_with(root: &Path, frames: &mut Vec<u64>, polling: bool, supported: impl FnOnce() -> bool) -> bool {
    if !frames.iter().any(|&f| f > 0) || !session_dir(root).join(SIDECAR).is_file() {
        return false;
    }
    let dir = session_output_dir(root);
    frames.retain(|&f| f == 0 || i32::try_from(f).is_ok_and(|i| compatible(&dir.join(state_filename(i)),polling)));
    if frames.iter().any(|&f| f > 0) && supported() {
        return false;
    }
    frames.retain(|&f| f == 0);
    true
}

pub(crate) fn filter(root: &Path, frames: &mut Vec<u64>, config: &EngineConfig) -> bool {
    filter_with(root, frames, true, || {
        crate::executor::build::object_drive_resume_capable(&config.solver_target_dir, true)
    })
}

pub(crate) fn reject(root: &Path, frame: i32, config: &EngineConfig) -> bool {
    if frame == 0 || !session_dir(root).join(SIDECAR).is_file() {
        return false;
    }
    let selected = if frame < 0 {
        ppf_cts_core::datamodel::list_saved_states(&session_output_dir(root)).into_iter().max()
    } else {
        Some(frame as u64)
    };
    selected.is_none_or(|f| f == 0 || filter_with(root, &mut vec![f], false, || {
        crate::executor::build::object_drive_resume_capable(&config.solver_target_dir, false)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, GzBuilder};
    use std::io::Write;

    fn wrap(bytes: &[u8], comment: &[u8]) -> Vec<u8> {
        let mut gzip = GzBuilder::new().comment(comment).write(Vec::new(),Compression::fast());
        gzip.write_all(bytes).unwrap();
        gzip.finish().unwrap()
    }

    // Correct outer envelope for this admission filter, deliberately not a
    // native State. Solver-level validation has independent real fixtures.
    fn payload(version: u32, padding: usize) -> Vec<u8> {
        let mut state=wrap(b"nested",b"test");
        state.extend(vec![1; padding]);
        let mut rows=version.to_le_bytes().to_vec();
        rows.resize(232, 0);
        let mut tag=Sha256::new();
        tag.update(MAGIC);
        tag.update((state.len() as u64).to_le_bytes());
        tag.update(&state);
        tag.update((rows.len() as u64).to_le_bytes());
        tag.update(&rows);
        let binding: [u8;32]=tag.finalize().into();
        [MAGIC.as_slice(), &(state.len() as u64).to_le_bytes(),
            &((32+rows.len()) as u64).to_le_bytes(), &state, &binding, &rows].concat()
    }

    #[test]
    fn strict_v2_lengths_checksum_magic_version_and_one_member() {
        let tmp=tempfile::tempdir().unwrap();
        let path=tmp.path().join("state_5.bin.gz");
        let accept=|bytes:&[u8]| {
            std::fs::write(&path,bytes).unwrap();
            compatible(&path,false)
        };
        let p=payload(2,65_537);
        let good=wrap(&p,COMMENT);
        assert!(accept(&good));
        assert!(!accept(&wrap(&p,b"PPF_RUNTIME_HISTORY_REQUIRED_NATIVE_PCG_V2")));
        let mut corrupt=good.clone();
        corrupt[3]=0;
        assert!(!accept(&corrupt));
        for offset in [0,8,16,24,67,p.len()-232,p.len()-1] {
            let mut wrong=p.clone();
            wrong[offset]^=1;
            assert!(!accept(&wrap(&wrong,COMMENT)),"offset {offset}");
        }
        for (field,value) in [(8,0),(8,19),(8,u64::MAX),(16,0),(16,260),(16,265),(16,u64::MAX-3)] {
            let mut wrong=p.clone();
            wrong[field..field+8].copy_from_slice(&value.to_le_bytes());
            assert!(!accept(&wrap(&wrong,COMMENT)));
        }
        let mut wrong=payload(1,65_537);
        let end=wrong.len();
        wrong[end-232]=2; // v2 string with v1 checksum
        assert!(!accept(&wrap(&wrong,COMMENT)));
        for v in [0,1,3,u32::MAX] {
            assert!(!accept(&wrap(&payload(v,0),COMMENT)));
        }
        assert!(!accept(&wrap(&p[..p.len()-1],COMMENT)));
        assert!(!accept(&wrap(&[p.as_slice(),b"x"].concat(),COMMENT)));
        for trim in [1,4,8,good.len()-1] {
            assert!(!accept(&good[..good.len()-trim]));
        }
        let mut crc=good.clone();
        crc[good.len()-8]^=1;
        assert!(!accept(&crc));
        assert!(!accept(&[good.as_slice(),good.as_slice()].concat()));
        assert!(!accept(&[good.as_slice(),b"x"].concat()));
    }

    #[test]
    fn only_motion_checkpoints_require_both_v2_reader_and_record() {
        let tmp=tempfile::tempdir().unwrap();
        let root=tmp.path();
        let output=session_output_dir(root);
        std::fs::create_dir_all(&output).unwrap();
        std::fs::create_dir_all(session_dir(root).join("bin")).unwrap();
        let new=wrap(&payload(2,0),COMMENT);
        let old=wrap(&payload(1,17),COMMENT);
        let a=output.join(state_filename(5));
        let b=output.join(state_filename(11));
        std::fs::write(&a,&new).unwrap();
        std::fs::write(&b,&old).unwrap();
        let mut frames=vec![0,5,11];
        assert!(!filter_with(root,&mut frames,true,||panic!("ordinary solver not probed")));
        assert_eq!(frames,vec![0,5,11]);
        assert!(!reject(root,11,&EngineConfig::default()));
        std::fs::write(session_dir(root).join(SIDECAR),b"{}").unwrap();
        assert!(!filter_with(root,&mut frames,true,||true));
        assert_eq!(frames,vec![0,5]);
        assert!(!reject(root,0,&EngineConfig::default()));
        assert!(reject(root,-1,&EngineConfig::default()));
        assert!(reject(root,11,&EngineConfig::default()));
        assert!(reject(root,5,&EngineConfig::default())); // no reader
        assert!(filter_with(root,&mut frames,true,||false));
        assert_eq!(frames,vec![0]);
        std::fs::write(&a,&old).unwrap();
        frames=vec![0,5,11];
        assert!(filter_with(root,&mut frames,true,||panic!("no v2 record")));
        assert_eq!(frames,vec![0]);
        std::fs::write(&b,&new).unwrap();
        frames=vec![0,5,11];
        assert!(!filter_with(root,&mut frames,true,||true));
        assert_eq!(frames,vec![0,11]);
        std::fs::write(&a,&new).unwrap();
        frames=vec![0,5,11];
        assert!(!filter_with(root,&mut frames,true,||true));
        assert_eq!(frames,vec![0,5,11]);
        assert_eq!(std::fs::read(a).unwrap(),new);
        assert_eq!(std::fs::read(b).unwrap(),new);
    }
}
