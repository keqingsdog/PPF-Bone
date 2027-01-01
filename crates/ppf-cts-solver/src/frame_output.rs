//! Optional owned-CPU frame publisher. No simulation/GPU references cross threads.
use std::{io::Write, path::{Path,PathBuf}, sync::{Arc,Mutex,Condvar,LazyLock,mpsc::{self,SyncSender}}, thread::{self,JoinHandle}, time::Duration};
const BYTE_LIMIT:usize=64*1024*1024;
type DrainHandle = (SyncSender<Message>, Shared);
static ACTIVE_DRAIN: LazyLock<Mutex<Option<DrainHandle>>> = LazyLock::new(|| Mutex::new(None));

/// Best-effort drain called before `process::exit(1)` so already-accepted
/// frames queued on the background writer finish atomic commit.
pub(crate) fn barrier_best_effort() {
    let handle = ACTIVE_DRAIN.lock().ok().and_then(|g| g.clone());
    let Some((tx, shared)) = handle else { return; };
    let (ack_tx, ack_rx) = mpsc::channel();
    if tx.send(Message::Barrier(ack_tx)).is_ok() {
        let _ = ack_rx.recv_timeout(Duration::from_secs(10));
    }
    let err = shared.0.lock().ok().and_then(|s| s.error.clone());
    if let Some(err) = err {
        eprintln!("### frame publisher error during fatal drain: {err}");
    }
}
#[cfg(neutral_driver)]
pub(crate) struct RigidPoseJob {
    pub meta: Arc<crate::driver::pose_output::ImmutablePoseMeta>,
    pub scene_uuid: String,
    pub scene_inputs_sha256: String,
    pub bindings: Vec<crate::pose_output::Binding>,
    pub t_frame: f64,
    pub t_prev: f64,
    pub t_curr: f64,
    pub pose_accepted_steps: u64,
    pub world_scaling: f32,
}
pub(crate) struct FramePacket {
    pub frame:i32, pub vertices:Vec<u8>, pub statistics:Option<Vec<u8>>,
    pub rigid_pose:Option<Vec<u8>>,
    #[cfg(neutral_driver)]
    pub rigid_pose_job:Option<RigidPoseJob>,
    pub fem_pose:Option<Vec<u8>>, pub display_pins:Option<Vec<u8>>,
    pub fluid_frames:Option<Vec<crate::fluid_sim_frame::SimFrame>>,
    pub keep_verts:i32, pub progress:Option<f64>,
}
impl FramePacket {
    fn bytes(&self)->usize {
        let fluid_bytes = self.fluid_frames.as_ref().map_or(0, |sims| {
            sims.capacity() * std::mem::size_of::<crate::fluid_sim_frame::SimFrame>()
                + sims.iter().map(|sim| sim.retained_bytes()).sum::<usize>()
        });
        self.vertices.capacity() + fluid_bytes + [&self.statistics,&self.rigid_pose,&self.fem_pose,&self.display_pins].iter().map(|v|v.as_ref().map_or(0,|b|b.capacity())).sum::<usize>()
    }
}
#[derive(Default)]
struct State { pending:usize, peak:usize, published:u64, fallback:u64, final_frame:Option<i32>, error:Option<String> }
type Shared=Arc<(Mutex<State>,Condvar)>;
enum Message { Frame(FramePacket,usize), Barrier(mpsc::Sender<()>) }
pub(crate) struct Publisher { output:PathBuf, tx:Option<SyncSender<Message>>, worker:Option<JoinHandle<()>>, shared:Shared, last:Option<i32>, finished:bool }
fn failed(shared:&Shared,error:String) { let (lock,cv)=&**shared; let mut s=lock.lock().unwrap_or_else(|p|p.into_inner()); if s.error.is_none(){s.error=Some(error);} cv.notify_all(); }
fn publish(output:&Path,p:&FramePacket)->Result<(),String> {
    let dir=output.to_str().ok_or("output path is not UTF-8")?;
    // Fluid frame written BEFORE vert_<N>.bin so any watcher alerted by vert_<N>.bin
    // is guaranteed fluid_<N>.bin is already atomically in place.
    if let Some(sims) = &p.fluid_frames {
        let fluid_path = output.join(ppf_cts_formats::files::fluid_frame_filename(p.frame));
        crate::fluid_sim_frame::write(&fluid_path, sims)?;
        crate::remove_old_files(dir, ppf_cts_formats::files::FLUID_FRAME_PREFIX, ppf_cts_formats::files::FLUID_FRAME_SUFFIX, p.keep_verts, p.frame);
    }
    let name=ppf_cts_formats::files::vert_filename(p.frame);
    let tmp=output.join(format!("{name}.tmp"));
    let mut writer=std::io::BufWriter::with_capacity(crate::IO_BUF_CAPACITY,std::fs::OpenOptions::new().write(true).create(true).truncate(true).open(&tmp).map_err(|e|e.to_string())?);
    writer.write_all(&p.vertices).map_err(|e|e.to_string())?;
    writer.flush().map_err(|e|e.to_string())?;
    if let Some(b)=&p.statistics { crate::statistics::publish_encoded(output,p.frame as u32,b); }
    // Keep the original vertex flush/rename semantics (no added or removed fsync).
    std::fs::rename(&tmp,output.join(name)).map_err(|e|e.to_string())?;
    #[cfg(neutral_driver)]
    {
        if let Some(job) = &p.rigid_pose_job {
            if p.vertices.len() % 12 != 0 {
                return Err("pose frame is not f32 xyz".into());
            }
            let positions: Vec<f32> = p.vertices.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
            let native = job.meta.measure(&positions, job.world_scaling)?;
            let frame_id = u32::try_from(p.frame).map_err(|_| "negative pose frame".to_string())?;
            let pose = crate::pose_output::PoseFrame::from_geometry_measurements(
                job.scene_uuid.clone(),
                job.scene_inputs_sha256.clone(),
                &p.vertices,
                frame_id,
                job.t_frame,
                job.t_prev,
                job.t_curr,
                job.pose_accepted_steps,
                &job.bindings,
                &native,
                job.world_scaling,
            )?;
            let encoded = crate::pose_output::encode_verified(&pose)?;
            crate::pose_output::publish_verified_bytes(output, frame_id, &encoded)?;
        } else if let Some(b)=&p.rigid_pose {
            // Bytes were verified and encoded from the exact immutable `p.vertices`
            // written and renamed right above; skip redundant re-decode/re-encode/fs::read.
            crate::pose_output::publish_verified_bytes(output,p.frame as u32,b)?;
        }
        if let Some(b)=&p.fem_pose {
            crate::soft_pose_output::publish_verified_bytes(output,p.frame as u32,b)?;
        }
    }
    crate::remove_old_files(dir,ppf_cts_formats::files::VERT_PREFIX,ppf_cts_formats::files::VERT_SUFFIX,p.keep_verts,p.frame);
    if let Some(b)=&p.display_pins {
        let name=ppf_cts_formats::files::display_pin_filename(p.frame);
        let tmp=output.join(format!("{name}.tmp"));
        std::fs::write(&tmp,b).map_err(|e|e.to_string())?;
        std::fs::rename(tmp,output.join(name)).map_err(|e|e.to_string())?;
        crate::remove_old_files(dir,ppf_cts_formats::files::DISPLAY_PIN_PREFIX,ppf_cts_formats::files::DISPLAY_PIN_SUFFIX,p.keep_verts,p.frame);
    }
    if let Some(t)=p.progress { crate::status_writer::progress(ppf_cts_formats::status::Phase::Running,p.frame,t); }
    Ok(())
}
// Both the FIFO worker and the oversized synchronous fallback use this path.
fn commit(output:&Path,p:&FramePacket,shared:&Shared)->Result<(),String> {
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||publish(output,p)))
        .unwrap_or_else(|_|Err("frame publisher panicked".into()));
    match result {
        Ok(())=>{let mut s=shared.0.lock().unwrap_or_else(|p|p.into_inner());s.published+=1;s.final_frame=Some(p.frame);Ok(())},
        Err(e)=>{failed(shared,e.clone());Err(e)}
    }
}
impl Publisher {
    pub fn new(output:&str)->Self {
        let output=PathBuf::from(output); let directory=output.clone();
        let shared=Arc::new((Mutex::new(State::default()),Condvar::new()));let state=shared.clone();
        let (tx,rx)=mpsc::sync_channel(2);
        let worker=thread::Builder::new().name("ppf-frame-publisher".into()).spawn(move||{
            let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                while let Ok(message)=rx.recv() { match message {
                    Message::Frame(packet,n)=>{
                        let result=commit(&directory,&packet,&state);
                        drop(packet); // release bytes before releasing budget
                        let (lock,cv)=&*state;let mut s=lock.lock().unwrap_or_else(|p|p.into_inner());s.pending-=n;cv.notify_all();drop(s);
                        if result.is_err(){break;}
                    },
                    Message::Barrier(ack)=>{let _=ack.send(());}
                }}
            }));
            if result.is_err(){failed(&state,"frame publisher thread panicked".into());}
        }).expect("create frame publisher");
        if let Ok(mut slot) = ACTIVE_DRAIN.lock() {
            *slot = Some((tx.clone(), shared.clone()));
        }
        Self{output,tx:Some(tx),worker:Some(worker),shared,last:None,finished:false}
    }
    pub fn check(&self)->Result<(),String> {
        if let Some(e)=&self.shared.0.lock().unwrap_or_else(|p|p.into_inner()).error{return Err(e.clone());}
        if !self.finished && self.worker.as_ref().is_some_and(|w|w.is_finished()){return Err("frame publisher exited unexpectedly".into());}
        Ok(())
    }
    pub fn barrier(&mut self)->Result<(),String> {
        self.check()?; if self.finished{return Ok(());}
        let (tx,rx)=mpsc::channel();
        self.tx.as_ref().ok_or("publisher is closed")?.send(Message::Barrier(tx)).map_err(|_|"frame publisher disconnected".to_string())?;
        rx.recv().map_err(|_|"frame publisher barrier disconnected".to_string())?;self.check()
    }
    pub fn submit(&mut self,p:FramePacket)->Result<(),String> {
        self.check()?;if self.finished{return Err("frame submitted after finish".into());}
        if self.last.is_some_and(|v|p.frame!=v+1){return Err("nonconsecutive output frame".into());}
        let n=p.bytes(); let frame=p.frame;
        if n>BYTE_LIMIT {
            self.barrier()?;
            commit(&self.output,&p,&self.shared)?;
            self.shared.0.lock().unwrap_or_else(|p|p.into_inner()).fallback+=1;
        } else {
            let (lock,cv)=&*self.shared;let mut s=lock.lock().unwrap_or_else(|p|p.into_inner());
            while s.pending+n>BYTE_LIMIT && s.error.is_none(){s=cv.wait(s).unwrap_or_else(|p|p.into_inner());}
            if let Some(e)=&s.error{return Err(e.clone());}
            s.pending+=n;s.peak=s.peak.max(s.pending);drop(s);
            if self.tx.as_ref().ok_or("publisher is closed")?.send(Message::Frame(p,n)).is_err(){self.check()?;return Err("frame publisher disconnected".into());}
            self.last=Some(frame);
            return Ok(());
        }
        self.last=Some(p.frame);Ok(())
    }
    pub fn finish(&mut self)->Result<(),String> {
        if self.finished{return self.check();}
        if let Ok(mut slot) = ACTIVE_DRAIN.lock() { *slot = None; }
        self.tx.take();
        if let Some(w)=self.worker.take(){if w.join().is_err(){failed(&self.shared,"frame publisher join panic".into());}}
        self.finished=true;self.check()?;
        let s=self.shared.0.lock().unwrap_or_else(|p|p.into_inner());
        if s.pending!=0{return Err("frame publisher drained with pending bytes".into());}
        let receipt=serde_json::json!({"kind":"ppf.async_output.receipt","version":1,"mode":"async-output","queue_capacity":2,"byte_budget":BYTE_LIMIT,"peak_queued_inflight_bytes":s.peak,"published_frames":s.published,"oversized_sync_fallbacks":s.fallback,"final_frame":s.final_frame,"queue_drained":true});
        std::fs::write(self.output.join("async_output_receipt.json"),serde_json::to_vec_pretty(&receipt).map_err(|e|e.to_string())?).map_err(|e|e.to_string())
    }
}
impl Drop for Publisher {
    fn drop(&mut self) {
        if let Ok(mut slot) = ACTIVE_DRAIN.lock() {
            if slot.as_ref().is_some_and(|(_, s)| Arc::ptr_eq(s, &self.shared)) {
                *slot = None;
            }
        }
        self.tx.take();
        if let Some(w)=self.worker.take(){let _=w.join();}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_publisher_writes_ordered_bytes_and_propagates_errors() {
        let dir = std::env::temp_dir().join(format!("ppf_async_io_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut pub_ = Publisher::new(dir.to_str().unwrap());
        let v0: Vec<u8> = [1.0_f32, 2.0, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let v1: Vec<u8> = [4.0_f32, 5.0, 6.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        pub_.submit(FramePacket { frame: 0, vertices: v0.clone(), statistics: None, rigid_pose: None, #[cfg(neutral_driver)] rigid_pose_job: None, fem_pose: None, display_pins: None, fluid_frames: None, keep_verts: -1, progress: None }).unwrap();
        pub_.submit(FramePacket { frame: 1, vertices: v1.clone(), statistics: None, rigid_pose: None, #[cfg(neutral_driver)] rigid_pose_job: None, fem_pose: None, display_pins: None, fluid_frames: None, keep_verts: -1, progress: None }).unwrap();
        assert!(pub_.submit(FramePacket { frame: 3, vertices: v1.clone(), statistics: None, rigid_pose: None, #[cfg(neutral_driver)] rigid_pose_job: None, fem_pose: None, display_pins: None, fluid_frames: None, keep_verts: -1, progress: None }).is_err());
        pub_.finish().unwrap();
        assert_eq!(std::fs::read(dir.join("vert_0.bin")).unwrap(), v0);
        assert_eq!(std::fs::read(dir.join("vert_1.bin")).unwrap(), v1);
        assert!(dir.join("async_output_receipt.json").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_frame_io_env_defaults_on_with_escape_hatch() {
        use std::ffi::OsStr;
        assert!(crate::backend::parse_async_frame_io(None));
        assert!(crate::backend::parse_async_frame_io(Some(OsStr::new("1"))));
        assert!(!crate::backend::parse_async_frame_io(Some(OsStr::new("0"))));
        assert!(!crate::backend::parse_async_frame_io(Some(OsStr::new("off"))));
        assert!(crate::backend::parse_fem_cache_pose_publication(None));
        assert!(crate::backend::parse_fem_cache_pose_publication(Some(OsStr::new("1"))));
        assert!(!crate::backend::parse_fem_cache_pose_publication(Some(OsStr::new("0"))));
        assert!(!crate::backend::parse_fem_cache_pose_publication(Some(OsStr::new("off"))));
    }

    #[test]
    fn async_publisher_propagates_worker_io_error() {
        let bad = std::env::temp_dir().join(format!("ppf_async_io_missing_{}", std::process::id())).join("no_such_dir");
        let mut pub_ = Publisher::new(bad.to_str().unwrap());
        let v0 = vec![0_u8; 12];
        pub_.submit(FramePacket { frame: 0, vertices: v0, statistics: None, rigid_pose: None, #[cfg(neutral_driver)] rigid_pose_job: None, fem_pose: None, display_pins: None, fluid_frames: None, keep_verts: -1, progress: None }).unwrap();
        assert!(pub_.finish().is_err());
    }
}
