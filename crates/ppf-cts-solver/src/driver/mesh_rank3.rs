// SPDX-License-Identifier: Apache-2.0
//! Experimental same-attempt mesh PCG history. Only the preconditioner is
//! changed. A frozen 1/4-strength balanced correction is used for **all**
//! applications in a selected solve, including true-residual restarts.
use super::{Operator, Outcome, Report};
use crate::driver::kernels::{
    MeshRank3ApplyArgs, MeshRank3ApplyFusedArgs, MeshRank3CoefficientsArgs, MeshRank3ProjectArgs, MeshRank3XcompProjectArgs,
};
use crate::driver::operator::APPLY_GROUP;
use ppf_cts_compute::{AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle};

const RANK: usize = 3;
const COLS: usize = 2 * RANK;
const MIN_ITER: u32 = 128;
const FIRST_CHECKPOINT: u32 = 16;
const MIN_ROWS: u32 = 64;
// Bound host setup work and scratch in this experiment; not a physical cap.
const MAX_ROWS: u32 = 262_144;
// Coefficients are recomputed per CTA. Bound this tradeoff without touching
// the solver's problem size, PCG budget, or admission to the correction.
const MAX_FUSED_GROUPS: usize = 8;
static FUSE_APPLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[derive(Clone, Copy)]
pub(in crate::driver) struct Scope {
    pub time_bits: u64,
    pub newton_step: u32,
    pub dt_bits: u32,
    pub final_step: bool,
    pub dof_mask: Handle,
    pub enabled: bool,
    pub trace: bool,
}

struct Previous {
    bands: [Vec<f64>; RANK],
    scope: Scope,
}

#[derive(Default)]
pub(super) struct History {
    previous: Option<Previous>,
    samples: Buffer<f32>,
    marks: [u32; RANK],
    slot: usize,
    next: u32,
    transport: Buffer<f32>,
    image: Buffer<f32>,
    basis: Buffer<f32>,
    gram: Buffer<f32>,
    partials: Buffer<f32>,
    weights: Buffer<f32>,
    pub(super) active: bool,
    fused_apply: bool,
    extra_applies: u32,
    restarts: u32,
    min_probed_curvature: f32,
    status: &'static str,
    setup_ms: f64,
    record_ms: f64,
}

impl History {
    pub(super) fn clear_attempt(&mut self) {
        self.previous = None;
        self.active = false;
        self.fused_apply = false;
        self.next = 0;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        device: &mut impl Device,
        operator: &Operator,
        inv: Handle,
        x: Handle,
        absolute: Handle,
        curvature: Handle,
        scope: Scope,
        cap: u32,
    ) -> Result<(), Fault> {
        let started = std::time::Instant::now();
        self.active = false;
        self.fused_apply = false;
        self.extra_applies = 0;
        self.restarts = 0;
        self.min_probed_curvature = f32::INFINITY;
        self.next = 0;
        self.slot = 0;
        self.marks = [0; RANK];
        self.setup_ms = 0.0;
        self.record_ms = 0.0;
        let previous = self.previous.take();
        let rows = operator.rows();
        let n = 3 * rows as usize;
        let groups = rows.div_ceil(APPLY_GROUP) as usize;
        self.status = if !scope.enabled {
            "disabled"
        } else if scope.final_step {
            "final"
        } else if !(MIN_ROWS..=MAX_ROWS).contains(&rows) || cap < MIN_ITER {
            "size_or_cap"
        } else {
            if scope.newton_step > 1 {
                if let Some(prev) = previous.filter(|p| same_attempt(&p.scope, &scope) && p.bands[0].len() == n) {
                    self.active = self.setup(device, operator, inv, absolute, curvature, scope.dof_mask, prev.bands)?;
                }
            }
            self.samples.size(device, (RANK + 1) * n, AllocLabel("pcg.rank3.samples"))?;
            // Keep a general seeded correction. Never assume rhs is r0, or x0
            // is zero; fixed/prescribed rows may have a nonzero initial x.
            device.copy(self.samples.handle(), RANK * n * 4, x, 0, n * 4)?;
            self.next = FIRST_CHECKPOINT;
            if self.active { "balanced_quarter" }
            else if self.extra_applies != 0 { "basis_rejected_after_spmv" }
            else if scope.newton_step == 1 { "first" }
            else { "no_admissible_history" }
        };
        if self.active {
            self.fused_apply = groups <= MAX_FUSED_GROUPS
                && matches!(device.info().backend, "cuda" | "host")
                && *FUSE_APPLY.get_or_init(|| std::env::var_os("PPF_OPT_MESH_RANK3_FUSE_APPLY").is_some_and(|v| v == "1"));
            self.partials.size(device, COLS * groups, AllocLabel("pcg.rank3.partials"))?;
            self.weights.size(device, COLS, AllocLabel("pcg.rank3.weights"))?;
        }
        self.setup_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn setup(
        &mut self,
        device: &mut impl Device,
        operator: &Operator,
        inv: Handle,
        absolute: Handle,
        curvature: Handle,
        dof_mask: Handle,
        mut u: [Vec<f64>; RANK],
    ) -> Result<bool, Fault> {
        let rows = operator.rows() as usize;
        let n = 3 * rows;
        let mask: Vec<u32> = read(device, dof_mask, rows)?;
        if mask.iter().any(|&bit| bit > 1) {
            return Ok(false);
        }
        if !orthonormalize(&mut u, &mask) {
            return Ok(false);
        }
        let mut payload = Vec::<f32>::with_capacity(RANK * n);
        for col in &mut u {
            for value in col {
                let narrow = *value as f32;
                *value = f64::from(narrow);
                payload.push(narrow);
            }
        }
        self.transport.size(device, RANK * n, AllocLabel("pcg.rank3.columns"))?;
        self.image.size(device, RANK * n, AllocLabel("pcg.rank3.images"))?;
        self.transport.write(device, 0, &payload)?;
        // Use the current native assembled/Dirichlet-pruned operator, not a
        // cached previous matrix or a separately reconstructed contact COO.
        device.run("pcg.rank3.make", |encoder| {
            for i in 0..RANK {
                // SAFETY each source/destination owns n floats; curvature and
                // absolute scratch are the ordinary operator's vectors.
                unsafe {
                    operator.encode_apply(encoder, self.transport.span(i * n, n),
                        self.image.span(i * n, n), absolute, curvature)?;
                }
            }
            Ok(())
        })?;
        self.extra_applies = RANK as u32;
        self.image.read(device, 0, &mut payload)?;
        let mut v = std::array::from_fn(|i| payload[i * n..(i + 1) * n].iter().map(|&a| f64::from(a)).collect::<Vec<_>>());
        if v.iter().any(|col| col.iter().enumerate().any(|(i,&value)| !value.is_finite() || (mask[i / 3] != 0 && value != 0.0))) {
            return Ok(false);
        }
        if !energy_transform(&mut u, &mut v) {
            return Ok(false);
        }
        let inverse: Vec<f32> = read(device, inv, 9 * rows)?;
        let mut y: [Vec<f64>; RANK] = std::array::from_fn(|_| vec![0.0; n]);
        for i in 0..RANK {
            for row in 0..rows {
                let b = &inverse[9 * row..9 * (row + 1)];
                for c in 0..3 {
                    y[i][3 * row + c] = f64::from(b[c]) * v[i][3 * row]
                        + f64::from(b[3 + c]) * v[i][3 * row + 1]
                        + f64::from(b[6 + c]) * v[i][3 * row + 2];
                }
            }
        }
        let mut t = [0.0f32; RANK * RANK];
        for i in 0..RANK {
            for j in 0..RANK {
                t[RANK * i + j] = (0.5 * (dot(&v[i], &y[j]) + dot(&v[j], &y[i]))
                    + f64::from(u8::from(i == j))) as f32;
            }
        }
        payload.clear();
        for k in 0..n {
            for col in &u { payload.push(col[k] as f32); }
            for col in &y { payload.push(col[k] as f32); }
        }
        if t.iter().chain(&payload).any(|v| !v.is_finite()) {
            return Ok(false);
        }
        self.basis.size(device, COLS * n, AllocLabel("pcg.rank3.basis"))?;
        self.gram.size(device, RANK * RANK, AllocLabel("pcg.rank3.gram"))?;
        self.basis.write(device, 0, &payload)?;
        self.gram.write(device, 0, &t)?;
        Ok(true)
    }

    pub(super) fn checkpoint(&self) -> Option<u32> {
        (self.next != 0).then_some(self.next)
    }

    pub(super) fn capture(&mut self, device: &mut impl Device, x: Handle, step: u32, n: usize) -> Result<(), Fault> {
        debug_assert_eq!(self.next, step);
        let started = std::time::Instant::now();
        device.copy(self.samples.handle(), self.slot * n * 4, x, 0, n * 4)?;
        self.marks[self.slot] = step;
        self.slot = (self.slot + 1) % RANK;
        self.next = step.checked_mul(2).unwrap_or(0);
        self.record_ms += started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    pub(super) fn probe(&mut self, curvature: f32, noise: f32) {
        if noise > 0.0 && curvature.is_finite() {
            self.min_probed_curvature = self.min_probed_curvature.min(curvature / noise);
        }
    }

    pub(super) fn restart(&mut self) {
        self.restarts += 1;
    }

    pub(super) fn finish(
        &mut self,
        device: &mut impl Device,
        x: Handle,
        scope: Scope,
        report: &Report,
        tolerance: f32,
        n: usize,
    ) -> Result<(), Fault> {
        if self.next != 0 && report.iterations >= MIN_ITER &&
            report.outcome == Outcome::Converged && report.relative_residual < tolerance {
            if let Some((a, b)) = checkpoints(self.marks, report.iterations) {
                let timer = std::time::Instant::now();
                let mut snap = vec![0.0f32; (RANK + 1) * n];
                self.samples.read(device, 0, &mut snap)?;
                let end: Vec<f32> = read(device, x, n)?;
                if snap.iter().chain(&end).all(|p| p.is_finite()) {
                    let cols = [
                        (0..n).map(|i| f64::from(snap[a * n + i]) - f64::from(snap[RANK * n + i])).collect(),
                        (0..n).map(|i| f64::from(snap[b * n + i]) - f64::from(snap[a * n + i])).collect(),
                        (0..n).map(|i| f64::from(end[i]) - f64::from(snap[b * n + i])).collect(),
                    ];
                    self.previous = Some(Previous { bands: cols, scope });
                }
                self.record_ms += timer.elapsed().as_secs_f64() * 1000.0;
            }
        }
        if scope.trace {
            eprintln!("PPF_MESH_RANK3 time={:016x} dt={:08x} step={} final={} status={} hit={} history={} extra={} restarts={} min_sampled_curvature={:.6e} native={:.9e} tolerance={:.9e} iters={} outcome={:?} setup_ms={:.3} record_ms={:.3} fused_apply={}",
                scope.time_bits, scope.dt_bits, scope.newton_step, scope.final_step, self.status,
                self.active, self.previous.is_some(), self.extra_applies, self.restarts,
                self.min_probed_curvature, report.relative_residual, tolerance, report.iterations,
                report.outcome, self.setup_ms, self.record_ms, self.fused_apply);
        }
        Ok(())
    }

    /// Apply the same frozen preconditioner at seed, row update, and restart.
    /// All per-iteration values remain resident. No new host scalar download.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn encode(&self, encoder: &mut dyn Encoder,
        p: Handle, ap: Handle, alpha: Handle, inv: Handle, x: Handle, r: Handle,
        z: Handle, product: Handle, residual: Handle, rows: u32, update: bool, x_comp: Option<Handle>,
    ) -> Result<(), Fault> {
        debug_assert!(self.active);
        let groups = rows.div_ceil(APPLY_GROUP);
        if let Some(ch)=x_comp {
            debug_assert!(update);
        let project = MeshRank3XcompProjectArgs {
            direction: p, product_direction: ap, alpha, basis: self.basis.handle(),
            iterate: x, compensation: ch, residual: r, partials: self.partials.handle(),
            rows, groups, update: u32::from(update), count: groups, seam_arena_count: 0,
        };
        encoder.groups(&project, groups, APPLY_GROUP)?;
        } else {
        let project = MeshRank3ProjectArgs {
            direction: p, product_direction: ap, alpha, basis: self.basis.handle(),
            iterate: x, residual: r, partials: self.partials.handle(),
            rows, groups, update: u32::from(update), count: groups, seam_arena_count: 0,
        };
        encoder.groups(&project, groups, APPLY_GROUP)?;
        }
        if self.fused_apply {
            debug_assert!(groups as usize <= MAX_FUSED_GROUPS);
            let fused = MeshRank3ApplyFusedArgs {
                residual: r, inverse_diagonal: inv, basis: self.basis.handle(),
                partials: self.partials.handle(), gram: self.gram.handle(), preconditioned: z,
                product_total: product, residual_total: residual, rows, groups,
                count: groups, seam_arena_count: 0,
            };
            return encoder.groups(&fused, groups, APPLY_GROUP);
        }
        let coeff = MeshRank3CoefficientsArgs {
            partials: self.partials.handle(), gram: self.gram.handle(),
            coefficients: self.weights.handle(), groups, count: 1, seam_arena_count: 0,
        };
        let apply = MeshRank3ApplyArgs {
            residual: r, inverse_diagonal: inv, basis: self.basis.handle(),
            coefficients: self.weights.handle(), preconditioned: z,
            product_total: product, residual_total: residual, rows,
            count: groups, seam_arena_count: 0,
        };
        encoder.groups(&coeff, 1, APPLY_GROUP)?;
        encoder.groups(&apply, groups, APPLY_GROUP)
    }
}

fn same_attempt(previous: &Scope, now: &Scope) -> bool {
    !previous.final_step && !now.final_step &&
        previous.time_bits == now.time_bits && previous.dt_bits == now.dt_bits &&
        previous.newton_step.checked_add(1) == Some(now.newton_step)
}

fn checkpoints(where_at: [u32; RANK], it: u32) -> Option<(usize, usize)> {
    let mut best = u64::MAX;
    let mut selected = None;
    for a in 0..RANK {
        for b in 0..RANK {
            if where_at[a] == 0 || where_at[b] <= where_at[a] || where_at[b] >= it {
                continue;
            }
            let p = (3 * i64::from(where_at[a]) - i64::from(it)).unsigned_abs();
            let q = (3 * i64::from(where_at[b]) - 2 * i64::from(it)).unsigned_abs();
            let cost = p.saturating_mul(p).saturating_add(q.saturating_mul(q));
            if cost < best {
                best = cost;
                selected = Some((a,b));
            }
        }
    }
    selected
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x,y)| x * y).sum()
}

fn orthonormalize(u: &mut [Vec<f64>; RANK], mask: &[u32]) -> bool {
    for i in 0..RANK {
        for (k, a) in u[i].iter_mut().enumerate() {
            if mask[k / 3] != 0 { *a = 0.0; }
        }
        let original = dot(&u[i], &u[i]);
        if !(original > 1e-36 && original.is_finite()) {
            return false;
        }
        for _ in 0..2 {
            let (prior, rest) = u.split_at_mut(i);
            let curr = &mut rest[0];
            for old in prior {
                let h = dot(curr, old);
                for (a, p) in curr.iter_mut().zip(old.iter()) { *a -= h * p; }
            }
        }
        let n2 = dot(&u[i], &u[i]);
        if !(n2 > original * 1e-12 && n2.is_finite()) {
            return false;
        }
        let s = n2.sqrt().recip();
        for a in &mut u[i] { *a *= s; }
    }
    true
}

fn energy_transform(u: &mut [Vec<f64>; RANK], v: &mut [Vec<f64>; RANK]) -> bool {
    let maximum = (0..RANK).map(|i| dot(&u[i], &v[i])).fold(0.0, f64::max);
    if !(maximum > 0.0 && maximum.is_finite()) {
        return false;
    }
    let mut l = [[0.0f64; RANK]; RANK];
    for i in 0..RANK {
        for j in 0..=i {
            let mut a = 0.5 * (dot(&u[i], &v[j]) + dot(&u[j], &v[i]));
            for k in 0..j { a -= l[i][k] * l[j][k]; }
            if i == j {
                if !(a > 1e-10 * maximum && a.is_finite()) {
                    return false;
                }
                l[i][i] = a.sqrt();
            } else {
                l[i][j] = a / l[j][j];
            }
        }
    }
    for i in 0..RANK {
        for j in 0..i {
            let (prior_u, rest_u) = u.split_at_mut(i);
            let (prior_v, rest_v) = v.split_at_mut(i);
            for (a, b) in rest_u[0].iter_mut().zip(&prior_u[j]) { *a -= l[i][j] * b; }
            for (a, b) in rest_v[0].iter_mut().zip(&prior_v[j]) { *a -= l[i][j] * b; }
        }
        let inverse = l[i][i].recip();
        for a in &mut u[i] { *a *= inverse; }
        for a in &mut v[i] { *a *= inverse; }
    }
    (0..RANK).all(|i| (0..RANK).all(|j| {
        let g = 0.5 * (dot(&u[i], &v[j]) + dot(&u[j], &v[i]));
        (g - f64::from(u8::from(i == j))).abs() < 1e-6
    }))
}

fn read<T: ppf_cts_compute::Pod + Default>(device: &mut impl Device, handle: Handle, n: usize) -> Result<Vec<T>, Fault> {
    let mut values = vec![T::default(); n];
    // SAFETY Pod is the compute seam's contract: the device writes all bytes
    // of exactly the typed length, with no invalid representation.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), n * std::mem::size_of::<T>())
    };
    device.read(handle, 0, bytes)?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_choose_prior_cuts_and_never_end() {
        assert_eq!(checkpoints([128, 32, 64], 128), Some((1, 2)));
        assert_eq!(checkpoints([16, 32, 0], 32), None);
        assert_eq!(checkpoints([128, 256, 512], 810), Some((1, 2)));
    }

    #[test]
    fn rejects_bad_bases_and_excludes_pinned_rows() {
        let mut u = [vec![1.,0.,0.,9.,0.,0.],vec![0.,1.,0.,0.,9.,0.],vec![0.,0.,1.,0.,0.,9.]];
        assert!(orthonormalize(&mut u,&[0,1]));
        assert!(u.iter().all(|v| v[3..6] == [0.,0.,0.]));
        let mut r = [u[0].clone(),u[0].clone(),u[0].clone()];
        assert!(!orthonormalize(&mut r,&[0,1]));
        let mut flat = [vec![0.;6],vec![0.;6],vec![0.;6]];
        assert!(!energy_transform(&mut u,&mut flat));
        let mut positive = [vec![14.,0.,0.,0.,0.,0.],vec![0.,8.,0.,0.,0.,0.],vec![0.,0.,1.5,0.,0.,0.]];
        assert!(energy_transform(&mut u,&mut positive));
    }

    #[test]
    fn admission_rejects_final_gaps_new_dt_and_other_time() {
        let a=Scope{time_bits:1,newton_step:1,dt_bits:2,final_step:false,dof_mask:Handle::NONE,enabled:true,trace:false};
        let b=Scope{newton_step:2,..a};
        assert!(same_attempt(&a,&b));
        assert!(!same_attempt(&a,&Scope{final_step:true,..b}));
        assert!(!same_attempt(&a,&Scope{time_bits:7,..b}));
        assert!(!same_attempt(&a,&Scope{dt_bits:7,..b}));
        assert!(!same_attempt(&a,&Scope{newton_step:3,..b}));
    }
}
