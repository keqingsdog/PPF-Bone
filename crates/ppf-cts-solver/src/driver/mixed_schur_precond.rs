//! Exact f64 coupled Schur-complement preconditioner for small/medium mixed
//! PDRD systems (`0 < n_cloth <= 6144`, `0 < n_bodies <= 32`, `body_dofs <= 192`).
//!
//! Forms the exact reduced coupled matrix in f64:
//!
//! ```text
//! A = [ A_mm  A_mb ]
//!     [ A_bm  A_bb ]
//! ```
//!
//! from all live operator contributions:
//! 1. `op.diagonal` (free vertices -> `A_mm`, body vertices -> `J^T D J` into `A_bb`),
//! 2. `op.fixed` (or `tet_factor.non_tet` + exact rank-9 f64 spectral tet Hessian),
//! 3. `op.dynamic` (contact CSR blocks),
//! 4. frozen `soft` + `legacy` joint Hessians (including `(m,m)`, `(m,b)`, `(b,b)`).
//!
//! Factors `A_mm = L_mm L_mm^T` via 3x3-block sparse Cholesky, computes
//! `Y = A_mm^{-1} A_mb` in f64, forms `S = A_bb - A_mb^T Y` in f64, and factors
//! `S = L_S L_S^T` with strict SPD relative-pivot health checks.
//!
//! Every failure mode is fail-closed: returns `Ok(None)` / `false` so the caller
//! seamlessly falls back to `AMM+ABB` or the native preconditioner.

use ppf_cts_compute::{Device, Fault, Handle};
use rayon::prelude::*;

use super::body_block_capture;
use super::pcg::FullBodyScratch;
use super::joints;
use super::mesh_amm_precond::{
    add_col_major_f32, coalesce_upper_blocks, is_all_zero_f32_block, push_upper_block_raw,
    push_upper_mat3_raw, read_fixed_csr_pattern, read_slice_or_copy, Mat3, MeshAmmPrecond,
    SymbolicCache, MAX_PIVOT_RATIO, MAX_VERTICES, MIN_REL_PIVOT, ZERO_MAT3,
};
use super::operator::Operator;
use super::pdrd::Reduction;
use super::rigid_map::RIGID_UNSET;
use super::roots;

pub const MAX_CLOTH_VERTICES: usize = MAX_VERTICES;
pub const MAX_BODIES: usize = 32;
pub const MAX_BODY_DOFS: usize = 192;
const MAX_SCHUR_WORK_BYTES: usize = 64 << 20;

/// Check whether dimensions qualify for the exact coupled Schur complement.
/// Pure rigid (`n_cloth == 0`) and pure mesh (`n_bodies == 0`) never qualify.
#[inline]
pub(super) fn dims_eligible(n_cloth: usize, n_bodies: usize) -> bool {
    n_cloth > 0
        && n_cloth <= MAX_CLOTH_VERTICES
        && n_bodies > 0
        && n_bodies <= MAX_BODIES
        && n_bodies.saturating_mul(6) <= MAX_BODY_DOFS
}

#[inline]
fn col_major_f32_to_mat3(src: &[f32]) -> Mat3 {
    [
        [src[0] as f64, src[3] as f64, src[6] as f64],
        [src[1] as f64, src[4] as f64, src[7] as f64],
        [src[2] as f64, src[5] as f64, src[8] as f64],
    ]
}

#[inline]
fn mat3_t(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
fn body_jac(p: [f64; 3]) -> [[f64; 6]; 3] {
    let (x, y, z) = (p[0], p[1], p[2]);
    [
        [1.0, 0.0, 0.0, 0.0, z, -y],
        [0.0, 1.0, 0.0, -z, 0.0, x],
        [0.0, 0.0, 1.0, y, -x, 0.0],
    ]
}

#[inline]
fn is_zero_mat3(m: &Mat3) -> bool {
    m[0][0] == 0.0
        && m[0][1] == 0.0
        && m[0][2] == 0.0
        && m[1][0] == 0.0
        && m[1][1] == 0.0
        && m[1][2] == 0.0
        && m[2][0] == 0.0
        && m[2][1] == 0.0
        && m[2][2] == 0.0
}

#[inline]
fn upper_pair_index(a: usize, b: usize) -> usize {
    const MAP: [[usize; 4]; 4] = [
        [0, 1, 2, 3],
        [1, 4, 5, 6],
        [2, 5, 7, 8],
        [3, 6, 8, 9],
    ];
    MAP[a][b]
}

#[inline]
fn push_amb_entry(a_mb_cols: &mut [Vec<(u32, f64)>], col: usize, row: usize, val: f64) {
    if val == 0.0 {
        return;
    }
    let list = &mut a_mb_cols[col];
    if list.len() >= 256 {
        coalesce_amb_col(list);
    }
    list.push((row as u32, val));
}

#[inline]
fn coalesce_amb_col(list: &mut Vec<(u32, f64)>) {
    if list.is_empty() {
        return;
    }
    if list.len() == 1 {
        if list[0].1 == 0.0 {
            list.clear();
        }
        return;
    }
    if !list.windows(2).all(|w| w[0].0 < w[1].0) {
        list.sort_unstable_by_key(|&(r, _)| r);
        let mut write = 0usize;
        let mut has_out = false;
        for read in 0..list.len() {
            let (r, v) = list[read];
            if has_out && r == list[write].0 {
                list[write].1 += v;
            } else {
                if has_out && list[write].1 != 0.0 {
                    write += 1;
                }
                list[write] = (r, v);
                has_out = true;
            }
        }
        let len = if has_out && list[write].1 != 0.0 {
            write + 1
        } else {
            write
        };
        list.truncate(len);
    } else {
        list.retain(|&(_, v)| v != 0.0);
    }
}

#[inline]
fn add_mat3_mul_jac_to_amb_sparse(
    a_mb_cols: &mut [Vec<(u32, f64)>],
    m_off: usize,
    body_col_slots: &[usize; 6],
    blk: &Mat3,
    jb: &[[f64; 6]; 3],
) {
    for lane in 0..6 {
        let col = body_col_slots[lane];
        if col == usize::MAX {
            continue;
        }
        let j0 = jb[0][lane];
        let j1 = jb[1][lane];
        let j2 = jb[2][lane];
        let v0 = blk[0][0] * j0 + blk[0][1] * j1 + blk[0][2] * j2;
        let v1 = blk[1][0] * j0 + blk[1][1] * j1 + blk[1][2] * j2;
        let v2 = blk[2][0] * j0 + blk[2][1] * j1 + blk[2][2] * j2;
        push_amb_entry(a_mb_cols, col, m_off, v0);
        push_amb_entry(a_mb_cols, col, m_off + 1, v1);
        push_amb_entry(a_mb_cols, col, m_off + 2, v2);
    }
}

#[inline]
fn add_jac_t_mat3_jac_to_abb(
    a_bb: &mut [f64],
    k: usize,
    slots_a: &[usize; 6],
    ja: &[[f64; 6]; 3],
    blk: &Mat3,
    slots_b: &[usize; 6],
    jb: &[[f64; 6]; 3],
    sym_mirror: bool,
) {
    // Compute tmp = blk * jb (3x6)
    let mut tmp = [[0.0f64; 6]; 3];
    for c in 0..6 {
        if slots_b[c] == usize::MAX {
            continue;
        }
        for r in 0..3 {
            tmp[r][c] = blk[r][0] * jb[0][c] + blk[r][1] * jb[1][c] + blk[r][2] * jb[2][c];
        }
    }
    for i in 0..6 {
        let ri = slots_a[i];
        if ri == usize::MAX {
            continue;
        }
        for j in 0..6 {
            let cj = slots_b[j];
            if cj == usize::MAX {
                continue;
            }
            let v = ja[0][i] * tmp[0][j] + ja[1][i] * tmp[1][j] + ja[2][i] * tmp[2][j];
            a_bb[ri * k + cj] += v;
            if sym_mirror {
                a_bb[cj * k + ri] += v;
            }
        }
    }
}

/// Dense symmetric positive-definite Cholesky in f64 with strict relative pivot checks.
/// Stores lower triangle `L` row-major (`L[i * k + j]`, `j <= i`) into reusable `out`.
fn chol_dense_f64_into(
    mat: &[f64],
    k: usize,
    ref_diag: &[f64],
    allow_modify: bool,
    l: &mut Vec<f64>,
) -> bool {
    if k == 0 {
        l.clear();
        return true;
    }
    const MOD_FLOOR_REL: f64 = 1e-6;
    l.clear();
    l.resize(k * k, 0.0f64);
    let mut min_pivot = f64::INFINITY;
    let mut max_pivot = 0.0f64;
    for i in 0..k {
        let ref_d = ref_diag[i];
        if !ref_d.is_finite() || ref_d <= 0.0 {
            return false;
        }
        let orig_s_ii = mat[i * k + i];
        if !orig_s_ii.is_finite() {
            return false;
        }
        if !allow_modify && (orig_s_ii <= 0.0 || orig_s_ii <= ref_d * MIN_REL_PIVOT) {
            return false;
        }
        let floor_i = ref_d * MIN_REL_PIVOT;
        for j in 0..=i {
            let sym_val = 0.5 * (mat[i * k + j] + mat[j * k + i]);
            if !sym_val.is_finite() {
                return false;
            }
            let mut sum = sym_val;
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p];
            }
            if !sum.is_finite() {
                return false;
            }
            if i == j {
                let pv = if sum > 0.0 && sum > floor_i {
                    sum
                } else if allow_modify {
                    sum.abs().max(ref_d * MOD_FLOOR_REL).max(1.0)
                } else {
                    return false;
                };
                let root = pv.sqrt();
                if !root.is_finite() || !(1.0 / root).is_finite() {
                    return false;
                }
                l[i * k + i] = root;
                min_pivot = min_pivot.min(pv);
                max_pivot = max_pivot.max(pv);
            } else {
                let val = sum / l[j * k + j];
                if !val.is_finite() {
                    return false;
                }
                l[i * k + j] = val;
            }
        }
    }
    if !min_pivot.is_finite()
        || !max_pivot.is_finite()
        || min_pivot <= 0.0
        || max_pivot / min_pivot > MAX_PIVOT_RATIO
    {
        return false;
    }
    true
}

#[cfg(test)]
fn chol_dense_f64(mat: &[f64], k: usize, ref_diag: &[f64], allow_modify: bool) -> Option<Vec<f64>> {
    let mut l = Vec::new();
    chol_dense_f64_into(mat, k, ref_diag, allow_modify, &mut l).then_some(l)
}

#[inline]
fn solve_dense_chol_f64(l: &[f64], k: usize, rhs: &[f64], out: &mut [f64]) -> bool {
    for i in 0..k {
        let mut sum = rhs[i];
        let row = i * k;
        for j in 0..i {
            sum -= l[row + j] * out[j];
        }
        let v = sum / l[row + i];
        if !v.is_finite() {
            return false;
        }
        out[i] = v;
    }
    for i in (0..k).rev() {
        let mut sum = out[i];
        for j in (i + 1)..k {
            sum -= l[j * k + i] * out[j];
        }
        let v = sum / l[i * k + i];
        if !v.is_finite() {
            return false;
        }
        out[i] = v;
    }
    true
}

#[inline]
fn try_resize_zero<T: Copy + Default>(v: &mut Vec<T>, len: usize) -> bool {
    v.clear();
    if v.capacity() < len && v.try_reserve_exact(len - v.len()).is_err() {
        return false;
    }
    v.resize(len, T::default());
    true
}

#[derive(Default)]
pub(super) struct MixedSchurScratch {
    pub(super) symbolic: SymbolicCache,
    body_fixed: Vec<bool>,
    free_cols: Vec<usize>,
    body_slot: Vec<[usize; 6]>,
    dof_to_col: Vec<usize>,
    diag_blocks: Vec<Mat3>,
    upper_blocks: Vec<Vec<(u32, Mat3)>>,
    u32_a: Vec<u32>,
    u32_b: Vec<u32>,
    f32_a: Vec<f32>,
    f32_b: Vec<f32>,
    prot_buf: Vec<f32>,
    v_jac: Vec<[[f64; 6]; 3]>,
    targets_buf: Vec<crate::joint_root_motion_gpu::RootTargetGpu>,
    // Recycled Schur matrix & apply buffers (zero steady-state heap allocation).
    a_mb_nz_pool: Vec<Vec<(u32, f64)>>,
    nz_cols: Vec<usize>,
    a_bb_pool: Vec<f64>,
    y_mat_pool: Vec<f64>,
    s_mat: Vec<f64>,
    ref_diag: Vec<f64>,
    s_chol_pool: Vec<f64>,
    y_batch_outs: Vec<Vec<f64>>,
    y_batch_work: Vec<Vec<[[f64; 8]; 3]>>,
    wm_pool: Vec<f64>,
    zm_pool: Vec<f64>,
    rhs_b_pool: Vec<f64>,
    zb_pool: Vec<f64>,
    r_buf_pool: Vec<f32>,
    z_buf_pool: Vec<f32>,
}

pub struct MixedSchurPrecond {
    amm: MeshAmmPrecond,
    dim_m: usize,
    dim_b_total: usize,
    free_cols: Vec<usize>,
    /// Per-column sparse `(row, val)` entries of `A_mb` (no dense `dim_m * k` storage).
    a_mb_nz: Vec<Vec<(u32, f64)>>,
    /// `Y = A_mm^{-1} A_mb` stored column-major: `k` columns, each of length `dim_m`.
    y_mat: Vec<f64>,
    /// Lower-triangular Cholesky factor `L_S` of `S = A_bb - A_mb^T Y`, row-major `k x k`.
    s_chol: Vec<f64>,
    /// Reusable per-apply scratch (zero allocation inside PCG loop).
    wm: Vec<f64>,
    zm: Vec<f64>,
    rhs_b: Vec<f64>,
    zb: Vec<f64>,
    r_buf: Vec<f32>,
    z_buf: Vec<f32>,
    /// Optional copies kept only when `PPF_MIXED_SCHUR_VERIFY=1` is requested.
    verify_diag: Option<Vec<Mat3>>,
    verify_upper: Option<Vec<Vec<(u32, Mat3)>>>,
    verify_abb: Option<Vec<f64>>,
}

impl MixedSchurPrecond {
    /// Return all owned heap buffers back into `scratch` (including `amm` into `scratch.symbolic`).
    pub(super) fn recycle_into(self, scratch: &mut MixedSchurScratch) {
        self.amm.recycle_into(&mut scratch.symbolic);
        scratch.a_mb_nz_pool = self.a_mb_nz;
        scratch.y_mat_pool = self.y_mat;
        scratch.s_chol_pool = self.s_chol;
        scratch.wm_pool = self.wm;
        scratch.zm_pool = self.zm;
        scratch.rhs_b_pool = self.rhs_b;
        scratch.zb_pool = self.zb;
        scratch.r_buf_pool = self.r_buf;
        scratch.z_buf_pool = self.z_buf;
        if let Some(abb) = self.verify_abb {
            scratch.a_bb_pool = abb;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn factor_from_explicit_borrowed(
        n_cloth: usize,
        n_bodies: usize,
        free_cols: &[usize],
        diag_blocks: &[Mat3],
        upper_blocks: &mut [Vec<(u32, Mat3)>],
        mut a_mb_nz: Vec<Vec<(u32, f64)>>,
        a_bb: Vec<f64>,
        schur_scratch: &mut MixedSchurScratch,
        verify_blocks: Option<(Vec<Mat3>, Vec<Vec<(u32, Mat3)>>)>,
    ) -> Option<Self> {
        let dim_m = 3 * n_cloth;
        let dim_b_total = 6 * n_bodies;
        let k = free_cols.len();
        if a_mb_nz.len() != k || a_bb.len() != k * k || n_cloth == 0 || !dims_eligible(n_cloth, n_bodies) {
            schur_scratch.a_mb_nz_pool = a_mb_nz;
            schur_scratch.a_bb_pool = a_bb;
            return None;
        }
        let w1b_probe = std::env::var_os("PPF_W1B_PROBE").is_some_and(|v| v == "1");
        let w1b_t0 = w1b_probe.then(std::time::Instant::now);
        let w1b_amm_t = w1b_probe.then(std::time::Instant::now);
        let Some((amm, amm_modified)) = MeshAmmPrecond::factor_from_blocks_allow_modified_cached(
            n_cloth,
            diag_blocks,
            upper_blocks,
            &mut schur_scratch.symbolic,
        ) else {
            schur_scratch.a_mb_nz_pool = a_mb_nz;
            schur_scratch.a_bb_pool = a_bb;
            return None;
        };
        let w1b_amm_ns = w1b_amm_t.map(|t| t.elapsed().as_nanos());
        let w1b_amm_hit = schur_scratch.symbolic.last_cache_hit;
        let w1b_y_t = w1b_probe.then(std::time::Instant::now);

        // Coalesce sparse columns of A_mb and collect active (non-empty) column indices.
        let nz_cols = &mut schur_scratch.nz_cols;
        nz_cols.clear();
        for j in 0..k {
            coalesce_amb_col(&mut a_mb_nz[j]);
            if !a_mb_nz[j].is_empty() {
                nz_cols.push(j);
            }
        }

        // Compute Y = A_mm^{-1} A_mb in pure f64 in SoA-8 batches.
        // Only active columns (`nz_cols`) are written and later read.
        let mut y_mat = std::mem::take(&mut schur_scratch.y_mat_pool);
        if y_mat.len() < dim_m * k {
            if y_mat.try_reserve_exact(dim_m * k - y_mat.len()).is_err() {
                amm.recycle_into(&mut schur_scratch.symbolic);
                schur_scratch.a_mb_nz_pool = a_mb_nz;
                schur_scratch.a_bb_pool = a_bb;
                schur_scratch.y_mat_pool = y_mat;
                return None;
            }
            y_mat.resize(dim_m * k, 0.0f64);
        } else {
            y_mat.truncate(dim_m * k);
        }

        let n_nz = nz_cols.len();
        let n_batches = (n_nz + 7) / 8;
        if n_batches > 0 {
            let mut y_batch_outs = std::mem::take(&mut schur_scratch.y_batch_outs);
            let mut y_batch_work = std::mem::take(&mut schur_scratch.y_batch_work);
            if y_batch_outs.len() < n_batches {
                y_batch_outs.resize_with(n_batches, Vec::new);
            }
            if y_batch_work.len() < n_batches {
                y_batch_work.resize_with(n_batches, Vec::new);
            }
            for bi in 0..n_batches {
                let b_len = (n_nz - bi * 8).min(8);
                let out_len = b_len * dim_m;
                if y_batch_outs[bi].len() < out_len {
                    y_batch_outs[bi].resize(out_len, 0.0f64);
                }
                if y_batch_work[bi].len() < n_cloth {
                    y_batch_work[bi].resize(n_cloth, [[0.0f64; 8]; 3]);
                }
            }
            let run_batch = |bi: usize, bout: &mut Vec<f64>, bwork: &mut Vec<[[f64; 8]; 3]>| -> bool {
                let start = bi * 8;
                let end = (start + 8).min(n_nz);
                let chunk = &nz_cols[start..end];
                let m = chunk.len();
                let mut src_arr: [&[(u32, f64)]; 8] = [&[]; 8];
                for (ci, &j) in chunk.iter().enumerate() {
                    src_arr[ci] = a_mb_nz[j].as_slice();
                }
                let mut dst_vec: Vec<&mut [f64]> = bout[..m * dim_m]
                    .chunks_exact_mut(dim_m)
                    .collect();
                amm.solve_f64_batch8_sparse(&src_arr[..m], &mut dst_vec, &mut bwork[..n_cloth])
            };
            let batch_ok = if n_nz >= 16 {
                y_batch_outs[..n_batches]
                    .par_iter_mut()
                    .zip(y_batch_work[..n_batches].par_iter_mut())
                    .enumerate()
                    .all(|(bi, (bout, bwork))| run_batch(bi, bout, bwork))
            } else {
                (0..n_batches).all(|bi| run_batch(bi, &mut y_batch_outs[bi], &mut y_batch_work[bi]))
            };
            if batch_ok {
                for bi in 0..n_batches {
                    let start = bi * 8;
                    let end = (start + 8).min(n_nz);
                    let bout = &y_batch_outs[bi];
                    for (ci, &j) in nz_cols[start..end].iter().enumerate() {
                        y_mat[j * dim_m..(j + 1) * dim_m]
                            .copy_from_slice(&bout[ci * dim_m..(ci + 1) * dim_m]);
                    }
                }
            }
            schur_scratch.y_batch_outs = y_batch_outs;
            schur_scratch.y_batch_work = y_batch_work;
            if !batch_ok {
                amm.recycle_into(&mut schur_scratch.symbolic);
                schur_scratch.a_mb_nz_pool = a_mb_nz;
                schur_scratch.a_bb_pool = a_bb;
                schur_scratch.y_mat_pool = y_mat;
                return None;
            }
        }

        let w1b_y_ns = w1b_y_t.map(|t| t.elapsed().as_nanos());
        let w1b_s_t = w1b_probe.then(std::time::Instant::now);
        // Form S = A_bb - A_mb^T Y (f64, sparse over non-zeros of A_mb) and factor S = L_S L_S^T.
        if !try_resize_zero(&mut schur_scratch.s_mat, k * k)
            || !try_resize_zero(&mut schur_scratch.ref_diag, k)
        {
            amm.recycle_into(&mut schur_scratch.symbolic);
            schur_scratch.a_mb_nz_pool = a_mb_nz;
            schur_scratch.a_bb_pool = a_bb;
            schur_scratch.y_mat_pool = y_mat;
            return None;
        }
        let s_mat = &mut schur_scratch.s_mat;
        let ref_diag = &mut schur_scratch.ref_diag;
        for i in 0..k {
            ref_diag[i] = a_bb[i * k + i];
        }
        for i in 0..k {
            let nzi = &a_mb_nz[i];
            let i_empty = nzi.is_empty();
            for j in 0..=i {
                let mut dot = 0.0f64;
                if !i_empty && !a_mb_nz[j].is_empty() {
                    let yj = &y_mat[j * dim_m..(j + 1) * dim_m];
                    for &(r, av) in nzi {
                        dot += av * yj[r as usize];
                    }
                }
                let val = 0.5 * (a_bb[i * k + j] + a_bb[j * k + i]) - dot;
                if !val.is_finite() {
                    amm.recycle_into(&mut schur_scratch.symbolic);
                    schur_scratch.a_mb_nz_pool = a_mb_nz;
                    schur_scratch.a_bb_pool = a_bb;
                    schur_scratch.y_mat_pool = y_mat;
                    return None;
                }
                s_mat[i * k + j] = val;
                s_mat[j * k + i] = val;
            }
        }
        let mut s_chol = std::mem::take(&mut schur_scratch.s_chol_pool);
        if !chol_dense_f64_into(s_mat, k, ref_diag, false, &mut s_chol)
            && !chol_dense_f64_into(s_mat, k, ref_diag, true, &mut s_chol)
        {
            if std::env::var_os("PPF_MIXED_PRECOND_TRACE").is_some_and(|v| v == "1") {
                eprintln!("PPF_MIXED_CHOL_REFUSED stage=schur_s k={k}");
            }
            amm.recycle_into(&mut schur_scratch.symbolic);
            schur_scratch.a_mb_nz_pool = a_mb_nz;
            schur_scratch.a_bb_pool = a_bb;
            schur_scratch.y_mat_pool = y_mat;
            schur_scratch.s_chol_pool = s_chol;
            return None;
        }
        if amm_modified && std::env::var_os("PPF_MIXED_PRECOND_TRACE").is_some_and(|v| v == "1") {
            eprintln!("PPF_MIXED_SCHUR_MODIFIED amm_modified=true k={k}");
        }

        let (verify_diag, verify_upper, verify_abb) = match verify_blocks {
            Some((vd, vu)) => (Some(vd), Some(vu), Some(a_bb)),
            None => {
                schur_scratch.a_bb_pool = a_bb;
                (None, None, None)
            }
        };

        let mut wm = std::mem::take(&mut schur_scratch.wm_pool);
        wm.resize(dim_m, 0.0);
        let mut zm = std::mem::take(&mut schur_scratch.zm_pool);
        zm.resize(dim_m, 0.0);
        let mut rhs_b = std::mem::take(&mut schur_scratch.rhs_b_pool);
        rhs_b.resize(k, 0.0);
        let mut zb = std::mem::take(&mut schur_scratch.zb_pool);
        zb.resize(k, 0.0);
        let r_buf = std::mem::take(&mut schur_scratch.r_buf_pool);
        let z_buf = std::mem::take(&mut schur_scratch.z_buf_pool);

        if let (Some(t0), Some(amm_ns), Some(y_ns), Some(s_t)) =
            (w1b_t0, w1b_amm_ns, w1b_y_ns, w1b_s_t)
        {
            let total = t0.elapsed().as_secs_f64() * 1000.0;
            let amm_ms = amm_ns as f64 / 1e6;
            let y_ms = y_ns as f64 / 1e6;
            let s_ms = s_t.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "W1B_FACTOR total_ms={:.3} amm_ms={:.3} amm_hit={} y_ms={:.3} s_ms={:.3} other_ms={:.3} k={} n_cloth={} nz_cols={}",
                total,
                amm_ms,
                w1b_amm_hit,
                y_ms,
                s_ms,
                total - amm_ms - y_ms - s_ms,
                k,
                n_cloth,
                n_nz
            );
        }

        Some(Self {
            amm,
            dim_m,
            dim_b_total,
            free_cols: free_cols.to_vec(),
            a_mb_nz,
            y_mat,
            s_chol,
            wm,
            zm,
            rhs_b,
            zb,
            r_buf,
            z_buf,
            verify_diag,
            verify_upper,
            verify_abb,
        })
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn factor_from_explicit(
        n_cloth: usize,
        n_bodies: usize,
        free_cols: Vec<usize>,
        diag_blocks: Vec<Mat3>,
        mut upper_blocks: Vec<Vec<(u32, Mat3)>>,
        a_mb_dense: Vec<f64>,
        a_bb: Vec<f64>,
        keep_verify: bool,
    ) -> Option<Self> {
        let dim_m = 3 * n_cloth;
        let k = free_cols.len();
        if a_mb_dense.len() != dim_m * k {
            return None;
        }
        let mut a_mb_nz: Vec<Vec<(u32, f64)>> = Vec::with_capacity(k);
        for j in 0..k {
            let mut col = Vec::new();
            for (r, &v) in a_mb_dense[j * dim_m..(j + 1) * dim_m].iter().enumerate() {
                if v != 0.0 {
                    col.push((r as u32, v));
                }
            }
            a_mb_nz.push(col);
        }
        let mut scratch = MixedSchurScratch::default();
        let verify_blocks = keep_verify.then(|| (diag_blocks.clone(), upper_blocks.clone()));
        Self::factor_from_explicit_borrowed(
            n_cloth,
            n_bodies,
            &free_cols,
            &diag_blocks,
            &mut upper_blocks,
            a_mb_nz,
            a_bb,
            &mut scratch,
            verify_blocks,
        )
    }

    pub(super) fn dim(&self) -> usize {
        self.dim_m + self.dim_b_total
    }

    pub(super) fn free_body_dofs(&self) -> usize {
        self.free_cols.len()
    }

    /// Evaluate the exact explicit coupled matrix-vector product `y = A x` in f64
    /// (available when `PPF_MIXED_SCHUR_VERIFY=1` or in unit tests).
    pub(super) fn apply_explicit_f64(&self, x: &[f32], y: &mut [f64]) -> bool {
        let (Some(diag), Some(upper), Some(abb)) = (
            self.verify_diag.as_deref(),
            self.verify_upper.as_deref(),
            self.verify_abb.as_deref(),
        ) else {
            return false;
        };
        let dim = self.dim();
        let dim_m = self.dim_m;
        let k = self.free_cols.len();
        if x.len() < dim || y.len() < dim {
            return false;
        }
        y[..dim].fill(0.0);

        // A_mm * x_m
        let n_cloth = dim_m / 3;
        for i in 0..n_cloth {
            let xi = [x[3 * i] as f64, x[3 * i + 1] as f64, x[3 * i + 2] as f64];
            let d = &diag[i];
            y[3 * i] += d[0][0] * xi[0] + d[0][1] * xi[1] + d[0][2] * xi[2];
            y[3 * i + 1] += d[1][0] * xi[0] + d[1][1] * xi[1] + d[1][2] * xi[2];
            y[3 * i + 2] += d[2][0] * xi[0] + d[2][1] * xi[1] + d[2][2] * xi[2];
        }
        for col in 0..n_cloth {
            let xc = [x[3 * col] as f64, x[3 * col + 1] as f64, x[3 * col + 2] as f64];
            for &(row_u32, ref b) in &upper[col] {
                let row = row_u32 as usize;
                let xr = [x[3 * row] as f64, x[3 * row + 1] as f64, x[3 * row + 2] as f64];
                for r in 0..3 {
                    y[3 * row + r] += b[r][0] * xc[0] + b[r][1] * xc[1] + b[r][2] * xc[2];
                    y[3 * col + r] += b[0][r] * xr[0] + b[1][r] * xr[1] + b[2][r] * xr[2];
                }
            }
        }

        // A_mb * x_b and A_bm * x_m (sparse)
        for j in 0..k {
            let col_idx = dim_m + self.free_cols[j];
            let xbj = x[col_idx] as f64;
            let mut bm = 0.0f64;
            for &(ri, a) in &self.a_mb_nz[j] {
                let r = ri as usize;
                y[r] += a * xbj;
                bm += a * (x[r] as f64);
            }
            y[col_idx] += bm;
        }

        // A_bb * x_b
        for i in 0..k {
            let ri = dim_m + self.free_cols[i];
            let mut acc = 0.0f64;
            for j in 0..k {
                let cj = dim_m + self.free_cols[j];
                acc += abb[i * k + j] * (x[cj] as f64);
            }
            y[ri] += acc;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn try_build<D: Device>(
        device: &mut D,
        op: &Operator<'_>,
        reduction: &mut Reduction<'_>,
        joints: joints::View,
        roots: Option<roots::View>,
        scratch: &mut FullBodyScratch,
        schur_scratch: &mut MixedSchurScratch,
        keep_verify: bool,
    ) -> Result<Option<Self>, Fault> {
        let map = &*reduction.map;
        let n_cloth = map.n_cloth;
        let n_bodies = map.n_bodies;
        let rows = op.rows() as usize;
        let dim_m = 3 * n_cloth;
        let dim_b_total = 6 * n_bodies;
        if !dims_eligible(n_cloth, n_bodies)
            || rows == 0
            || map.body_base != dim_m
            || map.dim != dim_m + dim_b_total
            || map.vbody.len() < rows
            || map.cloth_off.len() < rows
            || map.needs_projection()
        {
            return Ok(None);
        }
        let w1b_build_t = std::env::var_os("PPF_W1B_PROBE")
            .is_some_and(|v| v == "1")
            .then(std::time::Instant::now);
        if roots.is_some_and(|r| r.object_motion.is_some()) {
            return Ok(None);
        }

        // Determine root-fixed bodies; fixed body DOFs are excluded and zeroed on solve.
        schur_scratch.body_fixed.clear();
        schur_scratch.body_fixed.resize(n_bodies, false);
        let body_fixed = &mut schur_scratch.body_fixed;
        if let Some(root) = roots {
            use crate::joint_root_motion_gpu::RootTargetGpu;
            let root_count = root.count as usize;
            if root_count > 0 {
                schur_scratch.targets_buf.clear();
                schur_scratch.targets_buf.resize(root_count, RootTargetGpu::default());
                let bytes = std::slice::from_raw_parts_mut(
                    schur_scratch.targets_buf.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of_val(schur_scratch.targets_buf.as_slice()),
                );
                device.read(root.targets, 0, bytes)?;
                for target in schur_scratch.targets_buf.iter().filter(|t| t.enabled != 0) {
                    let Some(flag) = body_fixed.get_mut(target.body as usize) else {
                        return Ok(None);
                    };
                    *flag = true;
                }
            }
        }
        schur_scratch.free_cols.clear();
        schur_scratch.body_slot.clear();
        schur_scratch.body_slot.resize(n_bodies, [usize::MAX; 6]);
        schur_scratch.dof_to_col.clear();
        schur_scratch.dof_to_col.resize(dim_b_total, usize::MAX);
        let free_cols = &mut schur_scratch.free_cols;
        let body_slot = &mut schur_scratch.body_slot;
        let dof_to_col = &mut schur_scratch.dof_to_col;
        for (b, &is_fixed) in body_fixed.iter().enumerate() {
            if !is_fixed {
                for lane in 0..6 {
                    let col = free_cols.len();
                    let raw = 6 * b + lane;
                    free_cols.push(raw);
                    body_slot[b][lane] = col;
                    dof_to_col[raw] = col;
                }
            }
        }
        let k = free_cols.len();
        let work_bytes = dim_m
            .checked_mul(k)
            .and_then(|n| n.checked_mul(16))
            .and_then(|b| b.checked_add(k.saturating_mul(k).saturating_mul(16)));
        if work_bytes.map_or(true, |b| b > MAX_SCHUR_WORK_BYTES) {
            return Ok(None);
        }

        schur_scratch.diag_blocks.clear();
        if schur_scratch.diag_blocks.try_reserve(n_cloth).is_err() {
            return Ok(None);
        }
        schur_scratch.diag_blocks.resize(n_cloth, ZERO_MAT3);
        let diag_blocks = &mut schur_scratch.diag_blocks;

        if schur_scratch.upper_blocks.len() < n_cloth {
            schur_scratch.upper_blocks.resize_with(n_cloth, Vec::new);
        }
        for list in &mut schur_scratch.upper_blocks[..n_cloth] {
            list.clear();
        }
        let upper_blocks = &mut schur_scratch.upper_blocks[..n_cloth];
        let mut a_mb_cols = std::mem::take(&mut schur_scratch.a_mb_nz_pool);
        if a_mb_cols.len() < k {
            a_mb_cols.resize_with(k, Vec::new);
        }
        for col in &mut a_mb_cols[..k] {
            col.clear();
        }
        a_mb_cols.truncate(k);
        let mut a_bb = std::mem::take(&mut schur_scratch.a_bb_pool);
        if !try_resize_zero(&mut a_bb, k * k) {
            schur_scratch.a_mb_nz_pool = a_mb_cols;
            schur_scratch.a_bb_pool = a_bb;
            return Ok(None);
        }

        let u32_a = &mut schur_scratch.u32_a;
        let u32_b = &mut schur_scratch.u32_b;
        let f32_a = &mut schur_scratch.f32_a;
        let f32_b = &mut schur_scratch.f32_b;
        let prot_buf = &mut schur_scratch.prot_buf;

        // Read rotated rest vectors `prot` for rigid Jacobian `J_v = [I, -[p_v]_x]`.
        let prot = read_slice_or_copy(device, reduction.staged.prot.handle(), 3 * rows, prot_buf)?;
        if schur_scratch.v_jac.len() < rows {
            schur_scratch.v_jac.resize(rows, [[0.0f64; 6]; 3]);
        }
        let v_jac = &mut schur_scratch.v_jac;
        for v in 0..rows {
            if map.vbody[v] != RIGID_UNSET {
                let p = [prot[3 * v] as f64, prot[3 * v + 1] as f64, prot[3 * v + 2] as f64];
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    schur_scratch.a_mb_nz_pool = a_mb_cols;
                    schur_scratch.a_bb_pool = a_bb;
                    return Ok(None);
                }
                v_jac[v] = body_jac(p);
            }
        }

        // Helper closure-style logic inlined for borrow hygiene:
        // 1. `op.diagonal`.
        let diag_raw = read_slice_or_copy(device, op.diagonal, 9 * rows, f32_a)?;
        for v in 0..rows {
            let blk = &diag_raw[9 * v..9 * v + 9];
            if is_all_zero_f32_block(blk) {
                continue;
            }
            let vb = map.vbody[v];
            if vb == RIGID_UNSET {
                let m = (map.cloth_off[v] / 3) as usize;
                if m >= n_cloth {
                    return Ok(None);
                }
                add_col_major_f32(&mut diag_blocks[m], blk);
            } else {
                let b = vb as usize;
                if b >= n_bodies {
                    return Ok(None);
                }
                if !body_fixed[b] && k > 0 {
                    let mat = col_major_f32_to_mat3(blk);
                    let slots = &body_slot[b];
                    let j = &v_jac[v];
                    add_jac_t_mat3_jac_to_abb(&mut a_bb, k, slots, j, &mat, slots, j, false);
                }
            }
        }

        // 2. `op.fixed` (reads `tet_factor.non_tet` when `tet_factor` is active to eliminate f32 cancellation;
        //    reuses host `op.fixed_pattern` to skip 2 GPU D2H reads on CUDA).
        let fixed_val_handle = op.tet_factor.map_or(op.fixed.value, |tf| tf.non_tet);
        let f_val_len = fixed_val_handle.size as usize;
        if let Some((f_off, f_idx)) = read_fixed_csr_pattern(device, op, rows, u32_a, u32_b)? {
            if f_val_len >= 9 * f_idx.len() {
                let f_val = read_slice_or_copy(device, fixed_val_handle, f_val_len, f32_b)?;
                for v in 0..rows {
                    let begin = f_off[v] as usize;
                    let end = f_off[v + 1] as usize;
                    if end > f_idx.len() {
                        schur_scratch.a_mb_nz_pool = a_mb_cols;
                        schur_scratch.a_bb_pool = a_bb;
                        return Ok(None);
                    }
                    let vb_v = map.vbody[v];
                    for slot in begin..end {
                        let c = f_idx[slot] as usize;
                        if c >= rows {
                            continue;
                        }
                        let blk_f32 = &f_val[9 * slot..9 * slot + 9];
                        if is_all_zero_f32_block(blk_f32) {
                            continue;
                        }
                        let vb_c = map.vbody[c];
                        match (vb_v == RIGID_UNSET, vb_c == RIGID_UNSET) {
                            (true, true) => {
                                let mv = (map.cloth_off[v] / 3) as usize;
                                let mc = (map.cloth_off[c] / 3) as usize;
                                if mv == mc {
                                    add_col_major_f32(&mut diag_blocks[mv], blk_f32);
                                } else if mv < mc {
                                    push_upper_block_raw(upper_blocks, mv, mc, blk_f32, false);
                                } else {
                                    push_upper_block_raw(upper_blocks, mc, mv, blk_f32, true);
                                }
                            }
                            (true, false) => {
                                let bc = vb_c as usize;
                                if bc >= n_bodies {
                                    schur_scratch.a_mb_nz_pool = a_mb_cols;
                                    schur_scratch.a_bb_pool = a_bb;
                                    return Ok(None);
                                }
                                if !body_fixed[bc] && k > 0 {
                                    let mv_off = map.cloth_off[v] as usize;
                                    let mat = col_major_f32_to_mat3(blk_f32);
                                    add_mat3_mul_jac_to_amb_sparse(
                                        &mut a_mb_cols,
                                        mv_off,
                                        &body_slot[bc],
                                        &mat,
                                        &v_jac[c],
                                    );
                                }
                            }
                            (false, true) => {
                                let bv = vb_v as usize;
                                if bv >= n_bodies {
                                    schur_scratch.a_mb_nz_pool = a_mb_cols;
                                    schur_scratch.a_bb_pool = a_bb;
                                    return Ok(None);
                                }
                                if !body_fixed[bv] && k > 0 {
                                    let mc_off = map.cloth_off[c] as usize;
                                    let mat_t = mat3_t(&col_major_f32_to_mat3(blk_f32));
                                    add_mat3_mul_jac_to_amb_sparse(
                                        &mut a_mb_cols,
                                        mc_off,
                                        &body_slot[bv],
                                        &mat_t,
                                        &v_jac[v],
                                    );
                                }
                            }
                            (false, false) => {
                                let bv = vb_v as usize;
                                let bc = vb_c as usize;
                                if bv >= n_bodies || bc >= n_bodies {
                                    schur_scratch.a_mb_nz_pool = a_mb_cols;
                                    schur_scratch.a_bb_pool = a_bb;
                                    return Ok(None);
                                }
                                if !body_fixed[bv] && !body_fixed[bc] && k > 0 {
                                    let mat = col_major_f32_to_mat3(blk_f32);
                                    add_jac_t_mat3_jac_to_abb(
                                        &mut a_bb,
                                        k,
                                        &body_slot[bv],
                                        &v_jac[v],
                                        &mat,
                                        &body_slot[bc],
                                        &v_jac[c],
                                        v != c,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Exact f64 rank-9 spectral tet Hessian (matches `factor_tet.kernel.cpp` verbatim).
        if let Some(tf) = op.tet_factor {
            let snap = tf.capture_snapshot();
            let tets = snap.tets as usize;
            if tets > 0 {
                if (snap.tet.size as usize) < 4 * tets
                    || (snap.factor.size as usize) < 81 * tets
                    || (snap.weight.size as usize) < 9 * tets
                    || (snap.mask.size as usize) < rows
                {
                    return Ok(None);
                }
                let tet = read_slice_or_copy(device, snap.tet, 4 * tets, u32_a)?;
                let mask = read_slice_or_copy(device, snap.mask, rows, u32_b)?;
                let factor = read_slice_or_copy(device, snap.factor, 81 * tets, f32_a)?;
                let weight = read_slice_or_copy(device, snap.weight, 9 * tets, f32_b)?;
                for e in 0..tets {
                    let mut verts = [usize::MAX; 4];
                    let mut any_active = false;
                    for a in 0..4 {
                        let v = tet[4 * e + a] as usize;
                        if v >= rows {
                            return Ok(None);
                        }
                        if mask[v] == 0 {
                            verts[a] = v;
                            any_active = true;
                        }
                    }
                    if !any_active {
                        continue;
                    }
                    // Invert mode loop inside `(a, b)` accumulation so each active tet pair
                    // emits at most one upper-block push / Jacobian product instead of up to 9.
                    let mut pair_blk = [ZERO_MAT3; 10];
                    let mut any_mode = false;
                    for mode in 0..9 {
                        let w = weight[9 * e + mode] as f64;
                        if !w.is_finite() || w < 0.0 {
                            schur_scratch.a_mb_nz_pool = a_mb_cols;
                            schur_scratch.a_bb_pool = a_bb;
                            return Ok(None);
                        }
                        if w == 0.0 {
                            continue;
                        }
                        let base = 81 * e + 9 * mode;
                        let p1 = [factor[base] as f64, factor[base + 1] as f64, factor[base + 2] as f64];
                        let p2 = [factor[base + 3] as f64, factor[base + 4] as f64, factor[base + 5] as f64];
                        let p3 = [factor[base + 6] as f64, factor[base + 7] as f64, factor[base + 8] as f64];
                        let p0 = [
                            -(p1[0] + p2[0] + p3[0]),
                            -(p1[1] + p2[1] + p3[1]),
                            -(p1[2] + p2[2] + p3[2]),
                        ];
                        let p = [p0, p1, p2, p3];
                        for pa in &p {
                            if !pa[0].is_finite() || !pa[1].is_finite() || !pa[2].is_finite() {
                                schur_scratch.a_mb_nz_pool = a_mb_cols;
                                schur_scratch.a_bb_pool = a_bb;
                                return Ok(None);
                            }
                        }
                        any_mode = true;
                        for a in 0..4 {
                            if verts[a] == usize::MAX {
                                continue;
                            }
                            let pa = p[a];
                            for b in a..4 {
                                if verts[b] == usize::MAX {
                                    continue;
                                }
                                let pb = p[b];
                                let dst = &mut pair_blk[upper_pair_index(a, b)];
                                for r in 0..3 {
                                    let wp = w * pa[r];
                                    dst[r][0] += wp * pb[0];
                                    dst[r][1] += wp * pb[1];
                                    dst[r][2] += wp * pb[2];
                                }
                            }
                        }
                    }
                    if !any_mode {
                        continue;
                    }
                    for a in 0..4 {
                        let va = verts[a];
                        if va == usize::MAX {
                            continue;
                        }
                        let vb_a = map.vbody[va];
                        for b in a..4 {
                            let vb = verts[b];
                            if vb == usize::MAX {
                                continue;
                            }
                            let blk = &pair_blk[upper_pair_index(a, b)];
                            if is_zero_mat3(blk) {
                                continue;
                            }
                            let vb_b = map.vbody[vb];
                            let mirror = a != b;
                            match (vb_a == RIGID_UNSET, vb_b == RIGID_UNSET) {
                                (true, true) => {
                                    let ma = (map.cloth_off[va] / 3) as usize;
                                    let mb = (map.cloth_off[vb] / 3) as usize;
                                    if ma == mb {
                                        let d = &mut diag_blocks[ma];
                                        for r in 0..3 {
                                            for c in 0..3 {
                                                d[r][c] += blk[r][c]
                                                    + if mirror { blk[c][r] } else { 0.0 };
                                            }
                                        }
                                    } else if ma < mb {
                                        push_upper_mat3_raw(upper_blocks, ma, mb, blk);
                                    } else {
                                        push_upper_mat3_raw(upper_blocks, mb, ma, &mat3_t(blk));
                                    }
                                }
                                (true, false) => {
                                    let bb = vb_b as usize;
                                    if !body_fixed[bb] && k > 0 {
                                        add_mat3_mul_jac_to_amb_sparse(
                                            &mut a_mb_cols,
                                            map.cloth_off[va] as usize,
                                            &body_slot[bb],
                                            blk,
                                            &v_jac[vb],
                                        );
                                    }
                                }
                                (false, true) => {
                                    let ba = vb_a as usize;
                                    if !body_fixed[ba] && k > 0 {
                                        let bt = mat3_t(blk);
                                        add_mat3_mul_jac_to_amb_sparse(
                                            &mut a_mb_cols,
                                            map.cloth_off[vb] as usize,
                                            &body_slot[ba],
                                            &bt,
                                            &v_jac[va],
                                        );
                                    }
                                }
                                (false, false) => {
                                    let ba = vb_a as usize;
                                    let bb = vb_b as usize;
                                    if !body_fixed[ba] && !body_fixed[bb] && k > 0 {
                                        add_jac_t_mat3_jac_to_abb(
                                            &mut a_bb,
                                            k,
                                            &body_slot[ba],
                                            &v_jac[va],
                                            blk,
                                            &body_slot[bb],
                                            &v_jac[vb],
                                            mirror,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. `op.dynamic` (contact CSR).
        if let Some(dyn_view) = op.dynamic {
            let d_off_len = dyn_view.offset.size as usize;
            let d_idx_len = dyn_view.index.size as usize;
            let d_val_len = dyn_view.value.size as usize;
            if d_off_len >= rows + 1 && d_val_len >= 9 * d_idx_len {
                let d_off = read_slice_or_copy(device, dyn_view.offset, d_off_len, u32_a)?;
                let d_idx = read_slice_or_copy(device, dyn_view.index, d_idx_len, u32_b)?;
                let d_val = read_slice_or_copy(device, dyn_view.value, d_val_len, f32_b)?;
                for v in 0..rows {
                    let begin = d_off[v] as usize;
                    let end = d_off[v + 1] as usize;
                    if end > d_idx.len() {
                        return Ok(None);
                    }
                    let vb_v = map.vbody[v];
                    for slot in begin..end {
                        let c = d_idx[slot] as usize;
                        if c >= rows {
                            continue;
                        }
                        let blk_f32 = &d_val[9 * slot..9 * slot + 9];
                        if is_all_zero_f32_block(blk_f32) {
                            continue;
                        }
                        let vb_c = map.vbody[c];
                        match (vb_v == RIGID_UNSET, vb_c == RIGID_UNSET) {
                            (true, true) => {
                                let mv = (map.cloth_off[v] / 3) as usize;
                                let mc = (map.cloth_off[c] / 3) as usize;
                                if mv == mc {
                                    add_col_major_f32(&mut diag_blocks[mv], blk_f32);
                                } else if mv < mc {
                                    push_upper_block_raw(upper_blocks, mv, mc, blk_f32, false);
                                } else {
                                    push_upper_block_raw(upper_blocks, mc, mv, blk_f32, true);
                                }
                            }
                            (true, false) => {
                                let bc = vb_c as usize;
                                if bc >= n_bodies {
                                    schur_scratch.a_mb_nz_pool = a_mb_cols;
                                    schur_scratch.a_bb_pool = a_bb;
                                    return Ok(None);
                                }
                                if !body_fixed[bc] && k > 0 {
                                    let mv_off = map.cloth_off[v] as usize;
                                    let mat = col_major_f32_to_mat3(blk_f32);
                                    add_mat3_mul_jac_to_amb_sparse(
                                        &mut a_mb_cols,
                                        mv_off,
                                        &body_slot[bc],
                                        &mat,
                                        &v_jac[c],
                                    );
                                }
                            }
                            (false, true) => {
                                let bv = vb_v as usize;
                                if bv >= n_bodies {
                                    schur_scratch.a_mb_nz_pool = a_mb_cols;
                                    schur_scratch.a_bb_pool = a_bb;
                                    return Ok(None);
                                }
                                if !body_fixed[bv] && k > 0 {
                                    let mc_off = map.cloth_off[c] as usize;
                                    let mat_t = mat3_t(&col_major_f32_to_mat3(blk_f32));
                                    add_mat3_mul_jac_to_amb_sparse(
                                        &mut a_mb_cols,
                                        mc_off,
                                        &body_slot[bv],
                                        &mat_t,
                                        &v_jac[v],
                                    );
                                }
                            }
                            (false, false) => {
                                let bv = vb_v as usize;
                                let bc = vb_c as usize;
                                if bv >= n_bodies || bc >= n_bodies {
                                    return Ok(None);
                                }
                                if !body_fixed[bv] && !body_fixed[bc] && k > 0 {
                                    let mat = col_major_f32_to_mat3(blk_f32);
                                    add_jac_t_mat3_jac_to_abb(
                                        &mut a_bb,
                                        k,
                                        &body_slot[bv],
                                        &v_jac[v],
                                        &mat,
                                        &body_slot[bc],
                                        &v_jac[c],
                                        v != c,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5. Frozen `soft` + `legacy` joint Hessians (`(m,m)`, `(m,b)`, `(b,b)`).
        if joints.count != 0 || joints.soft.is_some_and(|s| s.count != 0) {
            let private_joints = match scratch.bind_private_joints(device, joints) {
                Ok(v) => v,
                Err(_) => return Ok(None),
            };
            let cap_res = body_block_capture::capture_mixed_joints_with(
                device,
                private_joints,
                scratch.capture_scratch_mut(),
                |js| -> bool {
                    let dim_total = dim_m + dim_b_total;
                    for joint in js {
                        let q = joint.ids.len();
                        if q > 24 || joint.h.len() != q * q {
                            return false;
                        }
                        for i in 0..q {
                            let a = joint.ids[i] as usize;
                            if a == u32::MAX as usize || a >= dim_total {
                                continue;
                            }
                            for j in i..q {
                                let b = joint.ids[j] as usize;
                                if b == u32::MAX as usize || b >= dim_total {
                                    continue;
                                }
                                let hij = joint.h[q * i + j] as f64;
                                let hji = joint.h[q * j + i] as f64;
                                if !hij.is_finite() || !hji.is_finite() {
                                    return false;
                                }
                                let h = 0.5 * (hij + hji);
                                if h == 0.0 {
                                    continue;
                                }
                                let mirror = i != j;
                                match (a < dim_m, b < dim_m) {
                                    (true, true) => {
                                        let (ma, ra) = (a / 3, a % 3);
                                        let (mb, rb) = (b / 3, b % 3);
                                        if ma == mb {
                                            diag_blocks[ma][ra][rb] += h;
                                            if mirror {
                                                diag_blocks[ma][rb][ra] += h;
                                            }
                                        } else if ma < mb {
                                            let mut blk = ZERO_MAT3;
                                            blk[ra][rb] = h;
                                            push_upper_mat3_raw(upper_blocks, ma, mb, &blk);
                                        } else {
                                            let mut blk = ZERO_MAT3;
                                            blk[rb][ra] = h;
                                            push_upper_mat3_raw(upper_blocks, mb, ma, &blk);
                                        }
                                    }
                                    (true, false) => {
                                        let col = dof_to_col[b - dim_m];
                                        if col != usize::MAX {
                                            push_amb_entry(&mut a_mb_cols, col, a, h);
                                        }
                                    }
                                    (false, true) => {
                                        let col = dof_to_col[a - dim_m];
                                        if col != usize::MAX {
                                            push_amb_entry(&mut a_mb_cols, col, b, h);
                                        }
                                    }
                                    (false, false) => {
                                        let ca = dof_to_col[a - dim_m];
                                        let cb = dof_to_col[b - dim_m];
                                        if ca != usize::MAX && cb != usize::MAX {
                                            a_bb[ca * k + cb] += h;
                                            if mirror {
                                                a_bb[cb * k + ca] += h;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    true
                },
            );
            match cap_res {
                Ok(Some(true)) => {}
                Ok(Some(false)) | Ok(None) | Err(_) => {
                    schur_scratch.a_mb_nz_pool = a_mb_cols;
                    schur_scratch.a_bb_pool = a_bb;
                    return Ok(None);
                }
            }
        }

        // Handle all-roots-fixed degenerate case: pure exact mesh solve with zeroed body DOFs.
        if k == 0 {
            let Some(amm) = MeshAmmPrecond::factor_from_blocks_cached(
                n_cloth,
                diag_blocks,
                upper_blocks,
                &mut schur_scratch.symbolic,
            ) else {
                schur_scratch.a_mb_nz_pool = a_mb_cols;
                schur_scratch.a_bb_pool = a_bb;
                return Ok(None);
            };
            let (verify_diag, verify_upper, verify_abb) = if keep_verify {
                (Some(diag_blocks.clone()), Some(upper_blocks.to_vec()), Some(a_bb))
            } else {
                schur_scratch.a_bb_pool = a_bb;
                (None, None, None)
            };
            let mut wm = std::mem::take(&mut schur_scratch.wm_pool);
            wm.resize(dim_m, 0.0);
            let mut zm = std::mem::take(&mut schur_scratch.zm_pool);
            zm.resize(dim_m, 0.0);
            let r_buf = std::mem::take(&mut schur_scratch.r_buf_pool);
            let z_buf = std::mem::take(&mut schur_scratch.z_buf_pool);
            return Ok(Some(Self {
                amm,
                dim_m,
                dim_b_total,
                free_cols: free_cols.clone(),
                a_mb_nz: a_mb_cols,
                y_mat: Vec::new(),
                s_chol: Vec::new(),
                wm,
                zm,
                rhs_b: Vec::new(),
                zb: Vec::new(),
                r_buf,
                z_buf,
                verify_diag,
                verify_upper,
                verify_abb,
            }));
        }

        let verify_blocks = if keep_verify {
            coalesce_upper_blocks(upper_blocks);
            Some((diag_blocks.clone(), upper_blocks.to_vec()))
        } else {
            None
        };
        let free_cols_owned = std::mem::take(&mut schur_scratch.free_cols);
        let diag_owned = std::mem::take(&mut schur_scratch.diag_blocks);
        let mut upper_owned = std::mem::take(&mut schur_scratch.upper_blocks);
        let built = Self::factor_from_explicit_borrowed(
            n_cloth,
            n_bodies,
            &free_cols_owned,
            &diag_owned,
            &mut upper_owned[..n_cloth],
            a_mb_cols,
            a_bb,
            schur_scratch,
            verify_blocks,
        );
        schur_scratch.free_cols = free_cols_owned;
        schur_scratch.diag_blocks = diag_owned;
        schur_scratch.upper_blocks = upper_owned;
        if w1b_build_t.is_some() && built.is_some() {
            eprintln!(
                "W1B_BUILD build_ms={:.3} rows={} k={} n_cloth={} n_bodies={}",
                w1b_build_t.unwrap().elapsed().as_secs_f64() * 1000.0,
                rows,
                schur_scratch.free_cols.len(),
                n_cloth,
                n_bodies
            );
        }
        Ok(built)
    }

    pub(super) fn solve_full_slice(&mut self, r: &[f32], z: &mut [f32]) -> bool {
        let w1b_probe = std::env::var_os("PPF_W1B_PROBE").is_some_and(|v| v == "1");
        let w1b_t0 = w1b_probe.then(std::time::Instant::now);
        let ok = self.solve_full_slice_inner(r, z);
        if let Some(t0) = w1b_t0 {
            eprintln!(
                "W1B_SOLVE solve_ms={:.4} ok={} dim={} k={}",
                t0.elapsed().as_secs_f64() * 1000.0,
                ok,
                self.dim(),
                self.free_cols.len()
            );
        }
        ok
    }

    fn solve_full_slice_inner(&mut self, r: &[f32], z: &mut [f32]) -> bool {
        let dim = self.dim();
        let dim_m = self.dim_m;
        let k = self.free_cols.len();
        if r.len() < dim || z.len() < dim {
            return false;
        }
        // Step 1: w_m = A_mm^{-1} r_m in f64.
        self.wm.resize(dim_m, 0.0);
        for i in 0..dim_m {
            let v = r[i] as f64;
            if !v.is_finite() {
                return false;
            }
            self.wm[i] = v;
        }
        // Copy rhs_m into zm as temp input -> solve into wm.
        self.zm.resize(dim_m, 0.0);
        self.zm.copy_from_slice(&self.wm);
        if !self.amm.solve_f64_in_place(&self.zm, &mut self.wm) {
            return false;
        }

        if k == 0 {
            for i in 0..dim_m {
                let v = self.wm[i] as f32;
                if !v.is_finite() {
                    return false;
                }
                z[i] = v;
            }
            z[dim_m..dim].fill(0.0);
            return true;
        }

        // Step 2: rhs_b = r_b_free - A_mb^T w_m (sparse), then z_b = S^{-1} rhs_b.
        for j in 0..k {
            let rb = r[dim_m + self.free_cols[j]] as f64;
            if !rb.is_finite() {
                return false;
            }
            let mut dot = 0.0f64;
            for &(ri, av) in &self.a_mb_nz[j] {
                dot += av * self.wm[ri as usize];
            }
            let v = rb - dot;
            if !v.is_finite() {
                return false;
            }
            self.rhs_b[j] = v;
        }
        if !solve_dense_chol_f64(&self.s_chol, k, &self.rhs_b, &mut self.zb) {
            return false;
        }

        // Step 3: z_m = w_m - Y z_b (skip zero columns of A_mb).
        self.zm.copy_from_slice(&self.wm);
        for j in 0..k {
            let zj = self.zb[j];
            if zj == 0.0 || self.a_mb_nz[j].is_empty() {
                continue;
            }
            let y_col = &self.y_mat[j * dim_m..(j + 1) * dim_m];
            for i in 0..dim_m {
                self.zm[i] -= y_col[i] * zj;
            }
        }

        // Export to f32 output buffer after full finiteness check.
        for i in 0..dim_m {
            let v = self.zm[i] as f32;
            if !v.is_finite() {
                return false;
            }
            z[i] = v;
        }
        for j in 0..k {
            let v = self.zb[j] as f32;
            if !v.is_finite() {
                return false;
            }
            let _ = v;
        }
        z[dim_m..dim].fill(0.0);
        for j in 0..k {
            z[dim_m + self.free_cols[j]] = self.zb[j] as f32;
        }
        true
    }

    /// Single D2H + exact host f64 coupled Schur solve + single H2D (zero-copy on CPU).
    pub(super) fn apply<D: Device>(
        &mut self,
        device: &mut D,
        r_handle: Handle,
        z_handle: Handle,
        dim: usize,
    ) -> Result<bool, Fault> {
        if dim != self.dim() || dim > r_handle.size as usize || dim > z_handle.size as usize {
            return Ok(false);
        }
        let bytes = dim * 4;
        if device.info().backend == "host" {
            let r_view = unsafe { device.cpu_host_view(r_handle, 0, bytes)? };
            let z_view = unsafe { device.cpu_host_view(z_handle, 0, bytes)? };
            if let (Some(rv), Some(zv)) = (r_view, z_view) {
                let rp = rv.as_ptr();
                let zp = zv.as_ptr();
                if (rp as usize) % 4 == 0 && (zp as usize) % 4 == 0 && rp != zp {
                    let r_slice = unsafe { std::slice::from_raw_parts(rp.cast::<f32>(), dim) };
                    let z_slice = unsafe { std::slice::from_raw_parts_mut(zp.cast::<f32>(), dim) };
                    return Ok(self.solve_full_slice(r_slice, z_slice));
                }
            }
        }
        let mut r_buf = std::mem::take(&mut self.r_buf);
        let mut z_buf = std::mem::take(&mut self.z_buf);
        r_buf.resize(dim, 0.0);
        z_buf.resize(dim, 0.0);
        let r_bytes =
            unsafe { std::slice::from_raw_parts_mut(r_buf.as_mut_ptr().cast::<u8>(), bytes) };
        if let Err(e) = device.read(r_handle, 0, r_bytes) {
            self.r_buf = r_buf;
            self.z_buf = z_buf;
            return Err(e);
        }
        let ok = self.solve_full_slice(&r_buf, &mut z_buf);
        self.r_buf = r_buf;
        if !ok {
            self.z_buf = z_buf;
            return Ok(false);
        }
        let z_bytes = unsafe { std::slice::from_raw_parts(z_buf.as_ptr().cast::<u8>(), bytes) };
        let res = device.write(z_handle, 0, z_bytes);
        self.z_buf = z_buf;
        res?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_coupled_spd(
        n_cloth: usize,
        n_bodies: usize,
        fixed_body: Option<usize>,
    ) -> (Vec<usize>, Vec<Mat3>, Vec<Vec<(u32, Mat3)>>, Vec<f64>, Vec<f64>) {
        let dim_m = 3 * n_cloth;
        let free_cols: Vec<usize> = (0..n_bodies)
            .filter(|&b| fixed_body != Some(b))
            .flat_map(|b| (0..6).map(move |l| 6 * b + l))
            .collect();
        let k = free_cols.len();
        let mut diag = vec![
            [[14.0, 0.8, -0.4], [0.8, 13.0, 0.5], [-0.4, 0.5, 15.0]];
            n_cloth
        ];
        let mut upper: Vec<Vec<(u32, Mat3)>> = vec![Vec::new(); n_cloth];
        for i in 0..n_cloth.saturating_sub(1) {
            let b: Mat3 = [
                [-1.2, 0.3, -0.1],
                [-0.2, -1.0, 0.25],
                [0.15, -0.2, -1.1],
            ];
            upper[i + 1].push((i as u32, b));
            for d in 0..3 {
                diag[i][d][d] += 3.0;
                diag[i + 1][d][d] += 3.0;
            }
        }
        let mut a_mb = vec![0.0f64; dim_m * k];
        for j in 0..k {
            for r in 0..dim_m {
                if (r + 3 * j) % 5 == 0 {
                    a_mb[j * dim_m + r] = (((r * 13 + j * 7) % 11) as f64 - 5.0) * 0.2;
                }
            }
        }
        let mut a_bb = vec![0.0f64; k * k];
        for i in 0..k {
            a_bb[i * k + i] = 25.0 + i as f64;
            for j in (i + 1)..k {
                let v = if (i + j) % 3 == 0 { 0.35 } else { -0.12 };
                a_bb[i * k + j] = v;
                a_bb[j * k + i] = v;
            }
        }
        (free_cols, diag, upper, a_mb, a_bb)
    }

    #[test]
    fn dims_eligibility_excludes_pure_mesh_and_pure_rigid() {
        assert!(!dims_eligible(0, 8));
        assert!(!dims_eligible(930, 0));
        assert!(dims_eligible(930, 1));
        assert!(dims_eligible(1155, 8));
        assert!(dims_eligible(MAX_CLOTH_VERTICES, MAX_BODIES));
        assert!(!dims_eligible(MAX_CLOTH_VERTICES + 1, 1));
        assert!(!dims_eligible(100, MAX_BODIES + 1));
    }

    #[test]
    fn schur_solves_coupled_spd_system_to_machine_precision() {
        let (free_cols, diag, upper, a_mb, a_bb) = make_coupled_spd(5, 2, None);
        let mut schur = MixedSchurPrecond::factor_from_explicit(
            5, 2, free_cols, diag, upper, a_mb, a_bb, true,
        )
        .expect("coupled SPD should factor");
        let dim = schur.dim();
        let rhs: Vec<f32> = (0..dim)
            .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.25)
            .collect();
        let mut sol = vec![0.0f32; dim];
        assert!(schur.solve_full_slice(&rhs, &mut sol));
        let mut ax = vec![0.0f64; dim];
        assert!(schur.apply_explicit_f64(&sol, &mut ax));
        let rhs_norm: f64 = rhs.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let err_norm: f64 = (0..dim)
            .map(|i| {
                let d = ax[i] - rhs[i] as f64;
                d * d
            })
            .sum::<f64>()
            .sqrt();
        assert!(
            err_norm / rhs_norm < 1e-6,
            "coupled Schur solve relative error too large: {:e}",
            err_norm / rhs_norm
        );
    }

    #[test]
    fn schur_zeroes_fixed_root_body_and_preserves_symmetry() {
        let (free_cols, diag, upper, a_mb, a_bb) = make_coupled_spd(4, 2, Some(0));
        let mut schur = MixedSchurPrecond::factor_from_explicit(
            4, 2, free_cols, diag, upper, a_mb, a_bb, true,
        )
        .expect("fixed-root coupled SPD should factor");
        let dim = schur.dim();
        let mut r1: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut r2: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.71).cos()).collect();
        // Fixed body 0 lives at 12..18.
        for v in &mut r1[12..18] {
            *v = 999.0;
        }
        let mut z1 = vec![77.0f32; dim];
        let mut z2 = vec![88.0f32; dim];
        assert!(schur.solve_full_slice(&r1, &mut z1));
        assert!(schur.solve_full_slice(&r2, &mut z2));
        assert!(z1[12..18].iter().all(|&v| v == 0.0), "fixed body must be zero");
        // Verify symmetry on free subspace.
        let d1: f64 = (0..dim)
            .filter(|&i| !(12..18).contains(&i))
            .map(|i| r1[i] as f64 * z2[i] as f64)
            .sum();
        let d2: f64 = (0..dim)
            .filter(|&i| !(12..18).contains(&i))
            .map(|i| r2[i] as f64 * z1[i] as f64)
            .sum();
        assert!((d1 - d2).abs() < 1e-5 * d1.abs().max(1.0), "asymmetric S^-1: {d1} vs {d2}");
        // Non-finite input must fail cleanly.
        r2[0] = f32::NAN;
        assert!(!schur.solve_full_slice(&r2, &mut z2));
    }

    #[test]
    fn schur_strict_chol_rejects_indefinite_schur_complement() {
        let mut s_mat = vec![0.0f64; 36];
        let ref_diag = vec![10.0f64; 6];
        for i in 0..6 {
            s_mat[i * 6 + i] = if i == 0 { -2.5 } else { 10.0 };
        }
        assert!(chol_dense_f64(&s_mat, 6, &ref_diag, false).is_none());
        // Modified fallback repairs slightly negative rounding pivots while staying SPD.
        let l = chol_dense_f64(&s_mat, 6, &ref_diag, true).expect("modified SPD");
        assert!((0..6).all(|i| l[i * 6 + i] > 0.0 && l[i * 6 + i].is_finite()));
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn schur_apply_via_host_device_exact() {
        use ppf_cts_compute::{AllocLabel, Buffer};
        let (free_cols, diag, upper, a_mb, a_bb) = make_coupled_spd(4, 1, None);
        let mut schur = MixedSchurPrecond::factor_from_explicit(
            4, 1, free_cols, diag, upper, a_mb, a_bb, true,
        )
        .expect("SPD");
        let dim = schur.dim();
        let mut device = crate::driver::launch::host_device();
        let mut r = Buffer::<f32>::default();
        let mut z = Buffer::<f32>::default();
        r.size(&mut device, dim, AllocLabel("test.schur.r")).unwrap();
        z.size(&mut device, dim, AllocLabel("test.schur.z")).unwrap();
        let rhs: Vec<f32> = (0..dim).map(|i| ((i * 7 + 1) % 13) as f32 - 6.0).collect();
        r.write(&mut device, 0, &rhs).unwrap();
        assert!(schur.apply(&mut device, r.handle(), z.handle(), dim).unwrap());
        let mut sol = vec![0.0f32; dim];
        z.read(&mut device, 0, &mut sol).unwrap();
        let mut ax = vec![0.0f64; dim];
        assert!(schur.apply_explicit_f64(&sol, &mut ax));
        let max_err = (0..dim).map(|i| (ax[i] - rhs[i] as f64).abs()).fold(0.0f64, f64::max);
        assert!(max_err < 1e-4, "max_err={max_err:e}");
        r.free(&mut device).unwrap();
        z.free(&mut device).unwrap();
    }
}
