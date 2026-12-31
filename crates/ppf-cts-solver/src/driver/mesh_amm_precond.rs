//! CPU 3x3-block sparse Cholesky preconditioner (`L L^T`) with AMD-style
//! minimum-degree ordering and exact elimination-tree numeric factorization.
//!
//! Reads symmetric block-sparse Newton matrices `A = diagonal + fixed + dynamic`
//! where `fixed` and `dynamic` store column-major 3x3 blocks in the upper
//! triangle plus diagonal (`col >= row`). Used as the mesh-block preconditioner
//! in mixed PDRD solves (`PPF_MIXED_AMM_PRECOND`) and as an opt-in pure-mesh
//! solver preconditioner (`PPF_CPU_MESH_CHOLESKY`).

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use ppf_cts_compute::{Device, Fault, Handle};

use super::operator::Operator;
use super::rigid_map::{RigidMap, RIGID_UNSET};

pub const MAX_VERTICES: usize = 6144;
pub const MAX_FILL_BLOCKS: usize = 600_000;

/// Minimum allowed post-elimination pivot relative to the corresponding
/// original diagonal entry (guards against >14 digits of cancellation in f64).
pub(super) const MIN_REL_PIVOT: f64 = 1e-14;
/// Maximum allowed relative asymmetry on a 3x3 diagonal block.
pub(super) const MAX_BLOCK_ASYM_REL: f64 = 1e-2;
/// Maximum allowed global ratio `max_pivot / min_pivot` (note: Dirichlet pinned
/// rows sit at 1.0 while extreme contact/tet modes can reach 1e14..1e16 in f64).
pub(super) const MAX_PIVOT_RATIO: f64 = 1e18;

/// 3x3 matrix stored row-major as `m[row][col]`.
pub(super) type Mat3 = [[f64; 3]; 3];

pub(super) const ZERO_MAT3: Mat3 = [[0.0; 3]; 3];

#[inline]
pub(super) fn is_all_zero_f32_block(b: &[f32]) -> bool {
    b[0] == 0.0
        && b[1] == 0.0
        && b[2] == 0.0
        && b[3] == 0.0
        && b[4] == 0.0
        && b[5] == 0.0
        && b[6] == 0.0
        && b[7] == 0.0
        && b[8] == 0.0
}

#[inline]
pub(super) fn add_col_major_f32(dst: &mut Mat3, src: &[f32]) {
    for c in 0..3 {
        let base = 3 * c;
        dst[0][c] += src[base] as f64;
        dst[1][c] += src[base + 1] as f64;
        dst[2][c] += src[base + 2] as f64;
    }
}

#[inline]
pub(super) fn add_col_major_f32_t(dst: &mut Mat3, src: &[f32]) {
    for c in 0..3 {
        let base = 3 * c;
        dst[c][0] += src[base] as f64;
        dst[c][1] += src[base + 1] as f64;
        dst[c][2] += src[base + 2] as f64;
    }
}

#[inline]
pub(super) fn transpose3(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
fn chol3_inner(d: &Mat3, orig_diag: [f64; 3], allow_modify: bool) -> Option<(Mat3, bool)> {
    if !orig_diag[0].is_finite()
        || !orig_diag[1].is_finite()
        || !orig_diag[2].is_finite()
        || orig_diag[0] <= 0.0
        || orig_diag[1] <= 0.0
        || orig_diag[2] <= 0.0
    {
        return None;
    }
    let asym01 = (d[1][0] - d[0][1]).abs();
    let asym02 = (d[2][0] - d[0][2]).abs();
    let asym12 = (d[2][1] - d[1][2]).abs();
    if !asym01.is_finite()
        || !asym02.is_finite()
        || !asym12.is_finite()
        || asym01 > MAX_BLOCK_ASYM_REL * (orig_diag[0] + orig_diag[1] + 1e-30)
        || asym02 > MAX_BLOCK_ASYM_REL * (orig_diag[0] + orig_diag[2] + 1e-30)
        || asym12 > MAX_BLOCK_ASYM_REL * (orig_diag[1] + orig_diag[2] + 1e-30)
    {
        return None;
    }

    let d00 = d[0][0];
    let d10 = 0.5 * (d[1][0] + d[0][1]);
    let d20 = 0.5 * (d[2][0] + d[0][2]);
    let d11 = d[1][1];
    let d21 = 0.5 * (d[2][1] + d[1][2]);
    let d22 = d[2][2];
    if !d00.is_finite()
        || !d10.is_finite()
        || !d20.is_finite()
        || !d11.is_finite()
        || !d21.is_finite()
        || !d22.is_finite()
    {
        return None;
    }
    let mut modified = false;
    const MOD_FLOOR_REL: f64 = 1e-6;

    let floor0 = orig_diag[0] * MIN_REL_PIVOT;
    let p00 = if d00 > 0.0 && d00 > floor0 {
        d00
    } else if allow_modify {
        modified = true;
        // Gershgorin-bounded floor prevents `l^2 / p` exponential cascade across columns.
        d00.abs()
            .max(d10.abs() + d20.abs())
            .max(orig_diag[0] * MOD_FLOOR_REL)
            .max(1.0)
    } else {
        return None;
    };
    let l00 = p00.sqrt();
    let inv_l00 = 1.0 / l00;
    if !inv_l00.is_finite() {
        return None;
    }
    let l10 = d10 * inv_l00;
    let l20 = d20 * inv_l00;

    let rem11 = d11 - l10 * l10;
    let floor1 = orig_diag[1] * MIN_REL_PIVOT;
    let p11 = if rem11.is_finite() && rem11 > 0.0 && rem11 > floor1 {
        rem11
    } else if allow_modify && rem11.is_finite() {
        modified = true;
        let off1 = (d21 - l20 * l10).abs();
        rem11
            .abs()
            .max(off1)
            .max(orig_diag[1] * MOD_FLOOR_REL)
            .max(1.0)
    } else {
        return None;
    };
    let l11 = p11.sqrt();
    let inv_l11 = 1.0 / l11;
    if !inv_l11.is_finite() {
        return None;
    }
    let l21 = (d21 - l20 * l10) * inv_l11;

    let rem22 = d22 - l20 * l20 - l21 * l21;
    let floor2 = orig_diag[2] * MIN_REL_PIVOT;
    let p22 = if rem22.is_finite() && rem22 > 0.0 && rem22 > floor2 {
        rem22
    } else if allow_modify && rem22.is_finite() {
        modified = true;
        rem22.abs().max(orig_diag[2] * MOD_FLOOR_REL).max(1.0)
    } else {
        return None;
    };
    let l22 = p22.sqrt();
    if !(1.0 / l22).is_finite() {
        return None;
    }

    let out = [[l00, 0.0, 0.0], [l10, l11, 0.0], [l20, l21, l22]];
    if !l00.is_finite()
        || !l10.is_finite()
        || !l20.is_finite()
        || !l11.is_finite()
        || !l21.is_finite()
        || !l22.is_finite()
    {
        return None;
    }
    Some((out, modified))
}

#[inline]
fn solve_l3(l: &Mat3, rhs: [f64; 3]) -> [f64; 3] {
    let y0 = rhs[0] / l[0][0];
    let y1 = (rhs[1] - l[1][0] * y0) / l[1][1];
    let y2 = (rhs[2] - l[2][0] * y0 - l[2][1] * y1) / l[2][2];
    [y0, y1, y2]
}

#[inline]
fn solve_lt3(l: &Mat3, rhs: [f64; 3]) -> [f64; 3] {
    let z2 = rhs[2] / l[2][2];
    let z1 = (rhs[1] - l[2][1] * z2) / l[1][1];
    let z0 = (rhs[0] - l[1][0] * z1 - l[2][0] * z2) / l[0][0];
    [z0, z1, z2]
}

/// Solve `L * Y = X` for 3x3 `X`, where `L` is lower triangular.
#[inline]
fn solve_l3_mat(l: &Mat3, x: &Mat3) -> Mat3 {
    let mut y = ZERO_MAT3;
    for c in 0..3 {
        let col = solve_l3(l, [x[0][c], x[1][c], x[2][c]]);
        y[0][c] = col[0];
        y[1][c] = col[1];
        y[2][c] = col[2];
    }
    y
}

/// `dst -= a * b` for 3x3 matrices.
#[inline]
fn sub_mul_assign(dst: &mut Mat3, a: &Mat3, b: &Mat3) {
    for r in 0..3 {
        let a0 = a[r][0];
        let a1 = a[r][1];
        let a2 = a[r][2];
        dst[r][0] -= a0 * b[0][0] + a1 * b[1][0] + a2 * b[2][0];
        dst[r][1] -= a0 * b[0][1] + a1 * b[1][1] + a2 * b[2][1];
        dst[r][2] -= a0 * b[0][2] + a1 * b[1][2] + a2 * b[2][2];
    }
}

/// `dst -= y^T * y` for 3x3 matrices.
#[inline]
fn sub_t_mul_assign(dst: &mut Mat3, y: &Mat3) {
    for r in 0..3 {
        for c in 0..3 {
            dst[r][c] -= y[0][r] * y[0][c] + y[1][r] * y[1][c] + y[2][r] * y[2][c];
        }
    }
}

/// Accumulate `src` into row `col`'s upper-triangle block `(row, col)` with `row < col`.
#[allow(dead_code)]
pub(super) fn push_upper_block(upper: &mut [Vec<(u32, Mat3)>], row: usize, col: usize, block: &[f32], transposed: bool) {
    debug_assert!(row < col);
    let list = &mut upper[col];
    for entry in list.iter_mut() {
        if entry.0 as usize == row {
            if transposed {
                add_col_major_f32_t(&mut entry.1, block);
            } else {
                add_col_major_f32(&mut entry.1, block);
            }
            return;
        }
    }
    let mut m = ZERO_MAT3;
    if transposed {
        add_col_major_f32_t(&mut m, block);
    } else {
        add_col_major_f32(&mut m, block);
    }
    list.push((row as u32, m));
}

/// Accumulate an exact f64 3x3 block into row `col`'s upper triangle (`row < col`).
#[allow(dead_code)]
pub(super) fn push_upper_mat3(upper: &mut [Vec<(u32, Mat3)>], row: usize, col: usize, block: &Mat3) {
    debug_assert!(row < col);
    let list = &mut upper[col];
    for entry in list.iter_mut() {
        if entry.0 as usize == row {
            for r in 0..3 {
                entry.1[r][0] += block[r][0];
                entry.1[r][1] += block[r][1];
                entry.1[r][2] += block[r][2];
            }
            return;
        }
    }
    list.push((row as u32, *block));
}

/// Sort and merge duplicate `(row, Mat3)` entries in one column in-place.
#[inline]
fn coalesce_upper_col(list: &mut Vec<(u32, Mat3)>) {
    if list.len() <= 1 {
        return;
    }
    let already_strict = list.windows(2).all(|w| w[0].0 < w[1].0);
    if already_strict {
        return;
    }
    list.sort_unstable_by_key(|&(r, _)| r);
    let mut write = 0usize;
    for read in 1..list.len() {
        let (r, m) = list[read];
        if r == list[write].0 {
            let dst = &mut list[write].1;
            for rr in 0..3 {
                dst[rr][0] += m[rr][0];
                dst[rr][1] += m[rr][1];
                dst[rr][2] += m[rr][2];
            }
        } else {
            write += 1;
            list[write] = (r, m);
        }
    }
    list.truncate(write + 1);
}

/// Sort and merge duplicate `(row, Mat3)` entries across all columns `0..upper.len()`.
pub(super) fn coalesce_upper_blocks(upper: &mut [Vec<(u32, Mat3)>]) {
    for list in upper.iter_mut() {
        coalesce_upper_col(list);
    }
}

/// O(1) amortized append into upper triangle (`row < col`); caller calls
/// `coalesce_upper_blocks` before symbolic lookup / numeric factorization.
#[inline]
pub(super) fn push_upper_block_raw(
    upper: &mut [Vec<(u32, Mat3)>],
    row: usize,
    col: usize,
    block: &[f32],
    transposed: bool,
) {
    debug_assert!(row < col);
    let mut m = ZERO_MAT3;
    if transposed {
        add_col_major_f32_t(&mut m, block);
    } else {
        add_col_major_f32(&mut m, block);
    }
    let list = &mut upper[col];
    if list.len() >= 128 {
        coalesce_upper_col(list);
    }
    list.push((row as u32, m));
}

/// O(1) amortized append of an f64 3x3 block into upper triangle (`row < col`).
#[inline]
pub(super) fn push_upper_mat3_raw(
    upper: &mut [Vec<(u32, Mat3)>],
    row: usize,
    col: usize,
    block: &Mat3,
) {
    debug_assert!(row < col);
    let list = &mut upper[col];
    if list.len() >= 128 {
        coalesce_upper_col(list);
    }
    list.push((row as u32, *block));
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

/// Read fixed CSR `(offset, index)` directly from host `op.fixed_pattern` when
/// available, avoiding two GPU D2H transfers on CUDA.
#[inline]
pub(super) unsafe fn read_fixed_csr_pattern<'a, D: Device>(
    device: &mut D,
    op: &Operator<'a>,
    rows: usize,
    u32_a: &'a mut Vec<u32>,
    u32_b: &'a mut Vec<u32>,
) -> Result<Option<(&'a [u32], &'a [u32])>, Fault> {
    if let Some(p) = op.fixed_pattern {
        if p.rows as usize != rows || p.offset.len() != rows + 1 {
            return Ok(None);
        }
        let nnz = p.offset[rows] as usize;
        if p.index.len() < nnz {
            return Ok(None);
        }
        return Ok(Some((p.offset, &p.index[..nnz])));
    }
    let f_off_len = op.fixed.offset.size as usize;
    let f_idx_len = op.fixed.index.size as usize;
    if f_off_len < rows + 1 {
        return Ok(None);
    }
    let f_off = read_slice_or_copy(device, op.fixed.offset, f_off_len, u32_a)?;
    let f_idx = read_slice_or_copy(device, op.fixed.index, f_idx_len, u32_b)?;
    Ok(Some((f_off, f_idx)))
}

#[inline]
pub(super) unsafe fn read_slice_or_copy<'a, D: Device, T: Copy + Default>(
    device: &mut D,
    handle: Handle,
    len: usize,
    scratch: &'a mut Vec<T>,
) -> Result<&'a [T], Fault> {
    let elem = std::mem::size_of::<T>();
    let bytes = len * elem;
    if bytes == 0 {
        scratch.clear();
        return Ok(&scratch[..]);
    }
    if device.info().backend == "host" {
        if let Some(view) = device.cpu_host_view(handle, 0, bytes)? {
            let ptr = view.as_ptr();
            if (ptr as usize) % std::mem::align_of::<T>() == 0 {
                return Ok(std::slice::from_raw_parts(ptr.cast::<T>(), len));
            }
        }
    }
    scratch.resize(len, T::default());
    let dst = std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<u8>(), bytes);
    device.read(handle, 0, dst)?;
    Ok(&scratch[..len])
}

/// Quotient-graph minimum-degree ordering (AMD-style approximate external degree).
/// Returns `None` if exact off-diagonal `nnz(L)` exceeds `max_fill_blocks`.
fn min_degree_order(n: usize, upper_blocks: &[Vec<(u32, Mat3)>], max_fill_blocks: usize) -> Option<Vec<u32>> {
    let mut adj_v = vec![Vec::<u32>::new(); n];
    for col in 0..n {
        for &(row, _) in &upper_blocks[col] {
            let r = row as usize;
            adj_v[r].push(col as u32);
            adj_v[col].push(row);
        }
    }
    let mut active_v = vec![true; n];
    let mut v_cliques = vec![Vec::<u32>::new(); n];
    let mut cliques: Vec<Vec<u32>> = Vec::new();
    let mut clique_alive: Vec<bool> = Vec::new();
    let mut deg: Vec<usize> = adj_v.iter().map(|v| v.len()).collect();
    let mut heap: BinaryHeap<Reverse<(usize, u32)>> = BinaryHeap::with_capacity(n);
    for (v, &d) in deg.iter().enumerate() {
        heap.push(Reverse((d, v as u32)));
    }
    let mut perm = Vec::with_capacity(n);
    let mut mark = vec![0u32; n];
    let mut w_mark = vec![0u32; n];
    let mut stamp = 0u32;
    let mut w_stamp = 0u32;
    let mut nbrs: Vec<u32> = Vec::new();
    let mut est_nnz_l = 0usize;

    while let Some(Reverse((d, p_u32))) = heap.pop() {
        let p = p_u32 as usize;
        if !active_v[p] || d != deg[p] {
            continue;
        }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            mark.fill(0);
            stamp = 1;
        }
        mark[p] = stamp;
        active_v[p] = false;
        nbrs.clear();

        for &u in &adj_v[p] {
            let ui = u as usize;
            if active_v[ui] && mark[ui] != stamp {
                mark[ui] = stamp;
                nbrs.push(u);
            }
        }
        adj_v[p].clear();

        for &ci in &v_cliques[p] {
            let cidx = ci as usize;
            if !clique_alive[cidx] {
                continue;
            }
            clique_alive[cidx] = false;
            for &u in &cliques[cidx] {
                let ui = u as usize;
                if active_v[ui] && mark[ui] != stamp {
                    mark[ui] = stamp;
                    nbrs.push(u);
                }
            }
            cliques[cidx].clear();
        }
        v_cliques[p].clear();

        perm.push(p_u32);
        est_nnz_l = est_nnz_l.checked_add(nbrs.len())?;
        if est_nnz_l > max_fill_blocks {
            return None;
        }
        if nbrs.is_empty() {
            continue;
        }

        let new_ci = cliques.len() as u32;
        let rem = n - perm.len();
        let new_len = nbrs.len() - 1;
        for &u in &nbrs {
            let ui = u as usize;
            v_cliques[ui].retain(|&ci| clique_alive[ci as usize]);
            adj_v[ui].retain(|&w| active_v[w as usize]);
            let est = if v_cliques[ui].len() <= 16 {
                // Exact external degree (eliminates overlapping clique double-counting,
                // cutting 3D tet and folded-cloth Cholesky fill updates by 2x-2.8x).
                w_stamp = w_stamp.wrapping_add(1);
                if w_stamp == 0 {
                    w_mark.fill(0);
                    w_stamp = 1;
                }
                let mut cnt = 0usize;
                for &w in &nbrs {
                    if w != u {
                        w_mark[w as usize] = w_stamp;
                        cnt += 1;
                    }
                }
                for &w in &adj_v[ui] {
                    if w_mark[w as usize] != w_stamp {
                        w_mark[w as usize] = w_stamp;
                        cnt += 1;
                    }
                }
                for &ci in &v_cliques[ui] {
                    for &w in &cliques[ci as usize] {
                        let wi = w as usize;
                        if active_v[wi] && w_mark[wi] != w_stamp {
                            w_mark[wi] = w_stamp;
                            cnt += 1;
                        }
                    }
                }
                cnt
            } else {
                let mut e = new_len;
                for &ci in &v_cliques[ui] {
                    e += cliques[ci as usize].len().saturating_sub(1);
                }
                for &w in &adj_v[ui] {
                    if mark[w as usize] != stamp {
                        e += 1;
                    }
                }
                e
            };
            v_cliques[ui].push(new_ci);
            let est = est.min(rem);
            deg[ui] = est;
            heap.push(Reverse((est, u)));
        }
        cliques.push(nbrs.clone());
        clique_alive.push(true);
    }

    if perm.len() != n {
        return None;
    }
    Some(perm)
}

#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
pub(super) struct FactorStats {
    pub n: usize,
    pub nnz_blocks: usize,
    pub min_diag: f64,
    pub max_diag: f64,
    pub min_pivot: f64,
    pub max_pivot: f64,
    pub max_asym: f64,
    pub min_l_diag: f64,
    pub max_l_diag: f64,
}

impl FactorStats {
    pub(super) fn pivot_ratio(&self) -> f64 {
        if self.min_pivot > 0.0 && self.max_pivot.is_finite() {
            self.max_pivot / self.min_pivot
        } else {
            f64::INFINITY
        }
    }
}

/// Exact structural factorization plan for a sorted, deduplicated upper-triangle
/// block graph (`row < col`). Cache hits require exact `(col_ptr, row_idx)` match
/// after a fast FNV-1a reject, eliminating false hits.
pub(super) struct SymbolicPlan {
    n: usize,
    topo_hash: u64,
    orig_col_ptr: Vec<usize>,
    orig_row_idx: Vec<u32>,
    perm: Vec<u32>,
    iperm: Vec<u32>,
    r_col_ptr: Vec<usize>,
    r_row_idx: Vec<u32>,
    /// For each entry in reordered `r_upper`, points straight to `(orig_col, orig_slot, transposed)`.
    r_src_pos: Vec<(u32, u32, bool)>,
    col_ptr: Vec<usize>,
    row_idx: Vec<u32>,
    /// Precomputed sorted elimination-tree pattern for each column `i`.
    pat_ptr: Vec<usize>,
    pat_nodes: Vec<u32>,
    /// Exact write position in `values` for each `(i, k in pat_i)`.
    pat_write_pos: Vec<u32>,
    total_nnz: usize,
    /// True when this plan's ordering/factor pattern was borrowed from a cached
    /// superset topology (W2-A `PPF_MIXED_SCHUR_SUPERSET`). Pattern arrays are the
    /// superset plan's; `r_src_pos` maps into the subset's `upper_blocks` and uses
    /// `old_col == u32::MAX` as a zero-block sentinel for superset-only edges.
    superset_adapted: bool,
}

#[inline]
fn hash_upper_topology(n: usize, upper_blocks: &[Vec<(u32, Mat3)>]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ (n as u64);
    for (col, list) in upper_blocks.iter().enumerate() {
        h = (h ^ (col as u64)).wrapping_mul(0x100000001b3);
        h = (h ^ (list.len() as u64)).wrapping_mul(0x100000001b3);
        for &(row, _) in list {
            h = (h ^ (row as u64)).wrapping_mul(0x100000001b3);
        }
    }
    h
}

impl SymbolicPlan {
    #[inline]
    fn matches(&self, n: usize, topo_hash: u64, upper_blocks: &[Vec<(u32, Mat3)>]) -> bool {
        if self.n != n || self.topo_hash != topo_hash || upper_blocks.len() != n {
            return false;
        }
        for col in 0..n {
            let start = self.orig_col_ptr[col];
            let end = self.orig_col_ptr[col + 1];
            let list = &upper_blocks[col];
            if list.len() != end - start {
                return false;
            }
            for (slot, &(row, _)) in list.iter().enumerate() {
                if self.orig_row_idx[start + slot] != row {
                    return false;
                }
            }
        }
        true
    }

    /// Exact subset test `A ⊆ self.orig` on coalesced sorted upper columns:
    /// every `(col, row)` edge of `upper_blocks` must appear in this plan's original
    /// column rows. Never guesses by pair count or hash.
    fn is_superset_of(&self, n: usize, upper_blocks: &[Vec<(u32, Mat3)>]) -> bool {
        if self.n != n || upper_blocks.len() != n {
            return false;
        }
        for col in 0..n {
            let list = &upper_blocks[col];
            let start = self.orig_col_ptr[col];
            let end = self.orig_col_ptr[col + 1];
            if list.len() > end - start {
                return false;
            }
            let s_rows = &self.orig_row_idx[start..end];
            for &(row, _) in list {
                if s_rows.binary_search(&row).is_err() {
                    return false;
                }
            }
        }
        true
    }

    /// Build a plan for a strict subset topology `upper_blocks` that reuses a
    /// superset plan's minimum-degree permutation and filled L pattern. For a fixed
    /// ordering, elimination fill of a subgraph is contained in elimination fill
    /// of its supergraph, so `col_ptr`/`row_idx`/`pat_*` remain a valid (possibly
    /// slightly wider) exact Cholesky pattern for the subset; superset-only `r_src_pos`
    /// entries gather exact zero blocks so the numeric loop runs unchanged.
    fn adapt_from_superset(
        sup: &Self,
        topo_hash: u64,
        upper_blocks: &[Vec<(u32, Mat3)>],
    ) -> Self {
        let n = sup.n;
        let mut orig_col_ptr = Vec::with_capacity(n + 1);
        let mut orig_row_idx = Vec::new();
        orig_col_ptr.push(0);
        for list in upper_blocks.iter().take(n) {
            for &(row, _) in list {
                orig_row_idx.push(row);
            }
            orig_col_ptr.push(orig_row_idx.len());
        }
        let mut r_src_pos = Vec::with_capacity(sup.r_src_pos.len());
        for &(oc, os, tr) in &sup.r_src_pos {
            if oc == u32::MAX {
                r_src_pos.push((u32::MAX, 0, false));
                continue;
            }
            let oc_u = oc as usize;
            let s_row = sup.orig_row_idx[sup.orig_col_ptr[oc_u] + os as usize];
            match upper_blocks[oc_u].binary_search_by_key(&s_row, |&(r, _)| r) {
                Ok(a_slot) => r_src_pos.push((oc, a_slot as u32, tr)),
                Err(_) => r_src_pos.push((u32::MAX, 0, false)),
            }
        }
        Self {
            n,
            topo_hash,
            orig_col_ptr,
            orig_row_idx,
            perm: sup.perm.clone(),
            iperm: sup.iperm.clone(),
            r_col_ptr: sup.r_col_ptr.clone(),
            r_row_idx: sup.r_row_idx.clone(),
            r_src_pos,
            col_ptr: sup.col_ptr.clone(),
            row_idx: sup.row_idx.clone(),
            pat_ptr: sup.pat_ptr.clone(),
            pat_nodes: sup.pat_nodes.clone(),
            pat_write_pos: sup.pat_write_pos.clone(),
            total_nnz: sup.total_nnz,
            superset_adapted: true,
        }
    }

    fn analyze(n: usize, topo_hash: u64, upper_blocks: &[Vec<(u32, Mat3)>]) -> Option<Self> {
        if n == 0 || n > MAX_VERTICES || upper_blocks.len() != n {
            return None;
        }
        let mut orig_col_ptr = Vec::with_capacity(n + 1);
        let mut orig_nnz = 0usize;
        orig_col_ptr.push(0);
        for list in upper_blocks {
            debug_assert!(list.windows(2).all(|w| w[0].0 < w[1].0));
            orig_nnz = orig_nnz.checked_add(list.len())?;
            orig_col_ptr.push(orig_nnz);
        }
        let mut orig_row_idx = Vec::with_capacity(orig_nnz);
        for list in upper_blocks {
            for &(row, _) in list {
                orig_row_idx.push(row);
            }
        }

        let perm = min_degree_order(n, upper_blocks, MAX_FILL_BLOCKS)?;
        let mut iperm = vec![0u32; n];
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            iperm[old_idx as usize] = new_idx as u32;
        }

        // Reorder symmetric graph into upper triangle `(nr < nc)` with direct source slot map.
        let mut r_entries: Vec<Vec<(u32, u32, u32, bool)>> = vec![Vec::new(); n];
        for (old_col, list) in upper_blocks.iter().enumerate() {
            let nc = iperm[old_col] as usize;
            for (old_slot, &(old_row, _)) in list.iter().enumerate() {
                let nr = iperm[old_row as usize] as usize;
                if nr < nc {
                    r_entries[nc].push((nr as u32, old_col as u32, old_slot as u32, false));
                } else {
                    r_entries[nr].push((nc as u32, old_col as u32, old_slot as u32, true));
                }
            }
        }
        let mut r_col_ptr = Vec::with_capacity(n + 1);
        let mut r_row_idx = Vec::with_capacity(orig_nnz);
        let mut r_src_pos = Vec::with_capacity(orig_nnz);
        r_col_ptr.push(0);
        for entries in &mut r_entries {
            entries.sort_unstable_by_key(|&(r, _, _, _)| r);
            for &(r, oc, os, tr) in entries.iter() {
                r_row_idx.push(r);
                r_src_pos.push((oc, os, tr));
            }
            r_col_ptr.push(r_row_idx.len());
        }

        // Tim Davis `cs_etree`.
        let mut parent = vec![u32::MAX; n];
        let mut ancestor = vec![u32::MAX; n];
        for col in 0..n {
            for &row in &r_row_idx[r_col_ptr[col]..r_col_ptr[col + 1]] {
                let mut r = row as usize;
                while r != col {
                    let next = ancestor[r];
                    ancestor[r] = col as u32;
                    if next == u32::MAX {
                        parent[r] = col as u32;
                        break;
                    }
                    r = next as usize;
                }
            }
        }

        // Exact column counts of strictly lower part of L.
        let mut col_counts = vec![0usize; n];
        let mut mark = vec![0u32; n];
        for i in 0..n {
            let stamp = i as u32 + 1;
            mark[i] = stamp;
            for &row in &r_row_idx[r_col_ptr[i]..r_col_ptr[i + 1]] {
                let mut k = row as usize;
                while mark[k] != stamp {
                    mark[k] = stamp;
                    col_counts[k] += 1;
                    let p = parent[k];
                    if p == u32::MAX {
                        break;
                    }
                    k = p as usize;
                }
            }
        }

        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut total_nnz = 0usize;
        col_ptr.push(0);
        for &c in &col_counts {
            total_nnz = total_nnz.checked_add(c)?;
            if total_nnz > MAX_FILL_BLOCKS {
                return None;
            }
            col_ptr.push(total_nnz);
        }

        // Precompute `row_idx`, sorted column patterns `pat_nodes`, and `pat_write_pos`.
        let mut row_idx = vec![0u32; total_nnz];
        let mut col_cursor = col_ptr[..n].to_vec();
        let mut pat_ptr = Vec::with_capacity(n + 1);
        let mut pat_nodes = Vec::with_capacity(total_nnz);
        let mut pat_write_pos = Vec::with_capacity(total_nnz);
        let mut pat_tmp = Vec::new();
        pat_ptr.push(0);
        mark.fill(0);
        for i in 0..n {
            let stamp = i as u32 + 1;
            mark[i] = stamp;
            pat_tmp.clear();
            for &row in &r_row_idx[r_col_ptr[i]..r_col_ptr[i + 1]] {
                let mut k = row as usize;
                while mark[k] != stamp {
                    mark[k] = stamp;
                    pat_tmp.push(k as u32);
                    let p = parent[k];
                    if p == u32::MAX {
                        break;
                    }
                    k = p as usize;
                }
            }
            pat_tmp.sort_unstable();
            for &k_u32 in &pat_tmp {
                let k = k_u32 as usize;
                let pos = col_cursor[k];
                row_idx[pos] = i as u32;
                pat_nodes.push(k_u32);
                pat_write_pos.push(pos as u32);
                col_cursor[k] = pos + 1;
            }
            pat_ptr.push(pat_nodes.len());
        }
        debug_assert_eq!(&col_cursor[..n], &col_ptr[1..=n]);

        Some(Self {
            n,
            topo_hash,
            orig_col_ptr,
            orig_row_idx,
            perm,
            iperm,
            r_col_ptr,
            r_row_idx,
            r_src_pos,
            col_ptr,
            row_idx,
            pat_ptr,
            pat_nodes,
            pat_write_pos,
            total_nnz,
            superset_adapted: false,
        })
    }
}

/// Reusable symbolic plan cache + numeric/assembly scratch buffers.
#[derive(Default)]
pub(super) struct SymbolicCache {
    /// Exact-topology symbolic plans, most-recently-used first. Every hit is
    /// verified against the full `(col, row)` topology by `SymbolicPlan::matches`
    /// (never by pair count or hash alone); only the elimination plan is reused,
    /// numeric values are always refactored.
    plans: Vec<Arc<SymbolicPlan>>,
    x_acc: Vec<Mat3>,
    r_vals: Vec<Mat3>,
    shifted_diag: Vec<Mat3>,
    diag_l_pool: Vec<Mat3>,
    values_pool: Vec<Mat3>,
    work_y_pool: Vec<[f64; 3]>,
    work_buf_pool: Vec<f32>,
    work_out_pool: Vec<f32>,
    // Reusable host assembly scratch for pure-mesh and AMM-only builds.
    pub(super) u32_a: Vec<u32>,
    pub(super) u32_b: Vec<u32>,
    pub(super) f32_a: Vec<f32>,
    pub(super) f32_b: Vec<f32>,
    pub(super) diag_blocks: Vec<Mat3>,
    pub(super) upper_blocks: Vec<Vec<(u32, Mat3)>>,
    pub(super) cache_hits: u64,
    pub(super) cache_misses: u64,
    pub(super) superset_hits: u64,
    pub(super) superset_resets: u64,
    pub(super) last_cache_hit: bool,
    /// Last symbolic lookup class for `W2A_AMM_SYMNUM` probe: 1 = exact hit on an
    /// exact-analyzed plan, 2 = new superset adaptation, 3 = full `analyze` miss,
    /// 4 = exact hit on a previously adapted plan.
    last_plan_kind: u8,
    last_sym_ms: f64,
    last_nnz_ratio: f64,
}

impl SymbolicCache {
    /// W1-B gate: exact symbolic-plan reuse is ON by default. `PPF_MIXED_SCHUR_SYMBOLIC_REUSE=0`
    /// restores the uncached path; `PPF_MIXED_SCHUR_SYMBOLIC_SLOTS` (default 4, 1..=16)
    /// bounds the number of retained exact-topology plans.
    fn symbolic_slots() -> usize {
        static SLOTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *SLOTS.get_or_init(|| {
            if std::env::var_os("PPF_MIXED_SCHUR_SYMBOLIC_REUSE").is_some_and(|v| v == "0") {
                return 0;
            }
            std::env::var_os("PPF_MIXED_SCHUR_SYMBOLIC_SLOTS")
                .and_then(|v| v.to_str().and_then(|s| s.parse::<usize>().ok()))
                .map_or(4, |n| n.clamp(1, 16))
        })
    }

    /// W2-A superset SymbolicPlan reuse: `Some((max_edge_ratio, max_l_ratio))` or None.
    /// `PPF_MIXED_SCHUR_SUPERSET` defaults OFF (`=1` enables; `=0`/unset = Wave 1 exact-only).
    /// Anti-bloat guards: candidate superset's original off-diagonal nnz must be at
    /// most `max_edge_ratio` times current nnz (`PPF_MIXED_SCHUR_SUPERSET_MAX_EDGE_RATIO`,
    /// default 1.35, 1.0..=4.0) and its filled L nnz at most `max_l_ratio` times the
    /// minimum L nnz among same-size cached plans (`PPF_MIXED_SCHUR_SUPERSET_MAX_L_RATIO`,
    /// default 1.5, 1.0..=4.0).
    fn superset_cfg_from_env() -> Option<(f64, f64)> {
        static PARAMS: std::sync::OnceLock<Option<(f64, f64)>> = std::sync::OnceLock::new();
        *PARAMS.get_or_init(|| {
            let enabled = std::env::var_os("PPF_MIXED_SCHUR_SUPERSET")
                .is_some_and(|v| v == "1" || v == "on" || v == "ON");
            if !enabled {
                return None;
            }
            let parse = |key: &str, def: f64| {
                std::env::var_os(key)
                    .and_then(|v| v.to_str().and_then(|s| s.parse::<f64>().ok()))
                    .filter(|x| x.is_finite())
                    .unwrap_or(def)
            };
            let er = parse("PPF_MIXED_SCHUR_SUPERSET_MAX_EDGE_RATIO", 1.35).clamp(1.0, 4.0);
            let lr = parse("PPF_MIXED_SCHUR_SUPERSET_MAX_L_RATIO", 1.5).clamp(1.0, 4.0);
            Some((er, lr))
        })
    }

    fn get_or_analyze_with(
        &mut self,
        n: usize,
        upper_blocks: &[Vec<(u32, Mat3)>],
        sup_cfg: Option<(f64, f64)>,
    ) -> Option<Arc<SymbolicPlan>> {
        let w1b_probe = std::env::var_os("PPF_W1B_PROBE").is_some_and(|v| v == "1");
        let sym_t0 = w1b_probe.then(std::time::Instant::now);
        let topo_hash = hash_upper_topology(n, upper_blocks);
        let slots = Self::symbolic_slots();
        if slots > 0 {
            if let Some(pos) = self
                .plans
                .iter()
                .position(|plan| plan.matches(n, topo_hash, upper_blocks))
            {
                let plan = Arc::clone(&self.plans[pos]);
                if pos != 0 {
                    let moved = self.plans.remove(pos);
                    self.plans.insert(0, moved);
                }
                self.cache_hits = self.cache_hits.saturating_add(1);
                self.last_cache_hit = true;
                self.last_plan_kind = if plan.superset_adapted { 4 } else { 1 };
                self.last_nnz_ratio = 1.0;
                self.last_sym_ms = sym_t0
                    .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                return Some(plan);
            }
            if let Some((max_er, max_lr)) = sup_cfg {
                let nnz_a: usize = upper_blocks.iter().map(Vec::len).sum();
                if nnz_a > 0 {
                    let min_l_nnz = self
                        .plans
                        .iter()
                        .filter(|p| p.n == n && !p.superset_adapted)
                        .map(|p| p.total_nnz)
                        .min()
                        .unwrap_or(usize::MAX);
                    // Pick tightest superset (fewest extra edges), then MRU tie-break.
                    // Only exact-analyzed plans may serve as superset sources: an
                    // adapted plan's `r_src_pos` indexes its ancestor superset's
                    // `upper_blocks` (and holds `u32::MAX` zero-block sentinels),
                    // not the adapted plan's own `orig_*` subset columns.
                    let mut best: Option<(usize, usize)> = None;
                    for (idx, p) in self.plans.iter().enumerate() {
                        if p.n != n || p.superset_adapted {
                            continue;
                        }
                        let nnz_s = p.orig_row_idx.len();
                        if nnz_s < nnz_a || nnz_s as f64 > nnz_a as f64 * max_er {
                            continue;
                        }
                        if p.total_nnz as f64 > min_l_nnz as f64 * max_lr {
                            continue;
                        }
                        if p.is_superset_of(n, upper_blocks) {
                            let extra = nnz_s - nnz_a;
                            if best.map_or(true, |(be, _)| extra < be) {
                                best = Some((extra, idx));
                            }
                        }
                    }
                    if let Some((_, idx)) = best {
                        let src = Arc::clone(&self.plans[idx]);
                        if idx != 0 {
                            let moved = self.plans.remove(idx);
                            self.plans.insert(0, moved);
                        }
                        let plan = Arc::new(SymbolicPlan::adapt_from_superset(
                            &src,
                            topo_hash,
                            upper_blocks,
                        ));
                        // Retain the adapted subset topology itself in the MRU slots:
                        // its `orig_*` is the exact subset topology (so `matches` and
                        // `is_superset_of` are exact) and its pattern is a valid
                        // Cholesky pattern for that subset.
                        self.plans.insert(0, Arc::clone(&plan));
                        self.plans.truncate(slots);
                        self.superset_hits = self.superset_hits.saturating_add(1);
                        self.last_cache_hit = true;
                        self.last_plan_kind = 2;
                        self.last_nnz_ratio = src.orig_row_idx.len() as f64 / nnz_a as f64;
                        self.last_sym_ms = sym_t0
                            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                            .unwrap_or(0.0);
                        if w1b_probe {
                            eprintln!(
                                "W2A_SUPERSET_HIT n={} nnz_a={} nnz_s={} l_nnz={} nnz_ratio={:.4} sym_ms={:.3}",
                                n,
                                nnz_a,
                                src.orig_row_idx.len(),
                                plan.total_nnz,
                                self.last_nnz_ratio,
                                self.last_sym_ms
                            );
                        }
                        return Some(plan);
                    }
                }
            }
        }
        let analyze_started = w1b_probe.then(std::time::Instant::now);
        let plan = Arc::new(SymbolicPlan::analyze(n, topo_hash, upper_blocks)?);
        if let Some(started) = analyze_started {
            eprintln!(
                "W1B_SYMBOLIC_MISS analyze_ms={:.3} n={} nnz={}",
                started.elapsed().as_secs_f64() * 1000.0,
                n,
                plan.orig_row_idx.len()
            );
        }
        if slots > 0 {
            self.plans.insert(0, Arc::clone(&plan));
            self.plans.truncate(slots);
        }
        self.cache_misses = self.cache_misses.saturating_add(1);
        self.last_cache_hit = false;
        self.last_plan_kind = 3;
        self.last_nnz_ratio = 0.0;
        self.last_sym_ms = sym_t0
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        Some(plan)
    }
}

pub struct MeshAmmPrecond {
    n: usize,
    plan: Arc<SymbolicPlan>,
    diag_l: Vec<Mat3>,
    values: Vec<Mat3>,
    #[allow(dead_code)]
    stats: FactorStats,
    work_y: Vec<[f64; 3]>,
    work_buf: Vec<f32>,
    work_out: Vec<f32>,
}

impl MeshAmmPrecond {
    /// Return heap buffers back into `cache` for zero-alloc steady-state reuse.
    pub(super) fn recycle_into(self, cache: &mut SymbolicCache) {
        cache.diag_l_pool = self.diag_l;
        cache.values_pool = self.values;
        cache.work_y_pool = self.work_y;
        cache.work_buf_pool = self.work_buf;
        cache.work_out_pool = self.work_out;
    }

    #[cfg(test)]
    pub(super) fn factor_from_blocks(
        n: usize,
        diag_blocks: &[Mat3],
        upper_blocks: &[Vec<(u32, Mat3)>],
    ) -> Option<Self> {
        let mut owned = upper_blocks.to_vec();
        coalesce_upper_blocks(&mut owned);
        let mut cache = SymbolicCache::default();
        Self::factor_from_blocks_cached(n, diag_blocks, &mut owned, &mut cache)
    }

    pub(super) fn factor_from_blocks_cached(
        n: usize,
        diag_blocks: &[Mat3],
        upper_blocks: &mut [Vec<(u32, Mat3)>],
        cache: &mut SymbolicCache,
    ) -> Option<Self> {
        let sup_cfg = SymbolicCache::superset_cfg_from_env();
        Self::factor_from_blocks_cached_with_sup(n, diag_blocks, upper_blocks, cache, sup_cfg)
    }

    fn factor_from_blocks_cached_with_sup(
        n: usize,
        diag_blocks: &[Mat3],
        upper_blocks: &mut [Vec<(u32, Mat3)>],
        cache: &mut SymbolicCache,
        sup_cfg: Option<(f64, f64)>,
    ) -> Option<Self> {
        if n == 0 || n > MAX_VERTICES || diag_blocks.len() < n || upper_blocks.len() < n {
            return None;
        }
        let w1b_probe = std::env::var_os("PPF_W1B_PROBE").is_some_and(|v| v == "1");
        let upper = &mut upper_blocks[..n];
        coalesce_upper_blocks(upper);
        let plan = cache.get_or_analyze_with(n, upper, sup_cfg)?;
        let kind = Self::sym_kind_str(cache.last_plan_kind);
        let sym_ms = cache.last_sym_ms;
        let nnz_ratio = cache.last_nnz_ratio;
        let numeric_t0 = w1b_probe.then(std::time::Instant::now);
        Self::gather_r_vals(&plan, upper, &mut cache.r_vals);
        let mut l_nnz = plan.total_nnz;
        let mut did_reset = false;
        let out = if plan.superset_adapted {
            if let Some((p, _)) = Self::numeric_factor(Arc::clone(&plan), &diag_blocks[..n], false, cache) {
                Some(p)
            } else {
                // Safety net: never let superset pattern reuse cause a refusal that an
                // exact plan would avoid. Re-analyze exact topology and factor afresh.
                cache.superset_resets = cache.superset_resets.saturating_add(1);
                did_reset = true;
                if w1b_probe {
                    eprintln!("W2A_SUPERSET_RESET n={n} reason=numeric_refusal");
                }
                let fresh = Arc::new(SymbolicPlan::analyze(n, hash_upper_topology(n, upper), upper)?);
                l_nnz = fresh.total_nnz;
                let slots = SymbolicCache::symbolic_slots();
                if slots > 0 {
                    cache.plans.insert(0, Arc::clone(&fresh));
                    cache.plans.truncate(slots);
                }
                Self::gather_r_vals(&fresh, upper, &mut cache.r_vals);
                Self::numeric_factor(fresh, &diag_blocks[..n], false, cache).map(|(p, _)| p)
            }
        } else {
            Self::numeric_factor(plan, &diag_blocks[..n], false, cache).map(|(p, _)| p)
        };
        if w1b_probe {
            let numeric_ms = numeric_t0.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
            let nnz_a: usize = upper.iter().map(Vec::len).sum();
            eprintln!(
                "W2A_AMM_SYMNUM kind={} symbolic_ms={:.4} numeric_ms={:.4} l_nnz={} nnz_a={} nnz_ratio={:.4} ok={} reset={} sup_hits={} exact_hits={} misses={} resets={}",
                kind,
                sym_ms,
                numeric_ms,
                l_nnz,
                nnz_a,
                nnz_ratio,
                u8::from(out.is_some()),
                u8::from(did_reset),
                cache.superset_hits,
                cache.cache_hits,
                cache.cache_misses,
                cache.superset_resets
            );
        }
        out
    }

    fn sym_kind_str(k: u8) -> &'static str {
        match k {
            1 => "exact",
            2 => "sup",
            3 => "miss",
            4 => "exact_adapted",
            _ => "unknown",
        }
    }

    /// Escalating strictly-SPD fallback for rare f32-rounding-induced indefiniteness
    /// on ultra-stiff (`~1e12`) contact/tet matrices. Symbolic analysis and `r_vals`
    /// gathering run **once** outside the `rel_shift` ladder.
    #[allow(dead_code)]
    pub(super) fn factor_from_blocks_allow_modified(
        n: usize,
        diag_blocks: &[Mat3],
        upper_blocks: &[Vec<(u32, Mat3)>],
    ) -> Option<(Self, bool)> {
        let mut owned = upper_blocks.to_vec();
        let mut cache = SymbolicCache::default();
        Self::factor_from_blocks_allow_modified_cached(n, diag_blocks, &mut owned, &mut cache)
    }

    pub(super) fn factor_from_blocks_allow_modified_cached(
        n: usize,
        diag_blocks: &[Mat3],
        upper_blocks: &mut [Vec<(u32, Mat3)>],
        cache: &mut SymbolicCache,
    ) -> Option<(Self, bool)> {
        Self::factor_from_blocks_allow_modified_cached_with_sup(
            n,
            diag_blocks,
            upper_blocks,
            cache,
            SymbolicCache::superset_cfg_from_env(),
        )
    }

    fn factor_from_blocks_allow_modified_cached_with_sup(
        n: usize,
        diag_blocks: &[Mat3],
        upper_blocks: &mut [Vec<(u32, Mat3)>],
        cache: &mut SymbolicCache,
        sup_cfg: Option<(f64, f64)>,
    ) -> Option<(Self, bool)> {
        if n == 0 || n > MAX_VERTICES || diag_blocks.len() < n || upper_blocks.len() < n {
            return None;
        }
        let w1b_probe = std::env::var_os("PPF_W1B_PROBE").is_some_and(|v| v == "1");
        let upper = &mut upper_blocks[..n];
        coalesce_upper_blocks(upper);
        let plan = cache.get_or_analyze_with(n, upper, sup_cfg)?;
        let kind = Self::sym_kind_str(cache.last_plan_kind);
        let sym_ms = cache.last_sym_ms;
        let nnz_ratio = cache.last_nnz_ratio;
        let numeric_t0 = w1b_probe.then(std::time::Instant::now);
        Self::gather_r_vals(&plan, upper, &mut cache.r_vals);
        let (res, l_nnz, did_reset) = (|| {
            if let Some((p, _)) = Self::numeric_factor(Arc::clone(&plan), &diag_blocks[..n], false, cache) {
                return (Some((p, false)), plan.total_nnz, false);
            }
            let mut cur = plan;
            let mut did_reset = false;
            if cur.superset_adapted {
                cache.superset_resets = cache.superset_resets.saturating_add(1);
                did_reset = true;
                if w1b_probe {
                    eprintln!("W2A_SUPERSET_RESET n={n} reason=numeric_refusal");
                }
                let Some(fresh) = SymbolicPlan::analyze(n, hash_upper_topology(n, upper), upper).map(Arc::new) else {
                    return (None, 0, did_reset);
                };
                let slots = SymbolicCache::symbolic_slots();
                if slots > 0 {
                    cache.plans.insert(0, Arc::clone(&fresh));
                    cache.plans.truncate(slots);
                }
                Self::gather_r_vals(&fresh, upper, &mut cache.r_vals);
                if let Some((p, _)) = Self::numeric_factor(Arc::clone(&fresh), &diag_blocks[..n], false, cache) {
                    return (Some((p, false)), fresh.total_nnz, did_reset);
                }
                cur = fresh;
            }
            let mut shifted = std::mem::take(&mut cache.shifted_diag);
            shifted.resize(n, ZERO_MAT3);
            for &rel_shift in &[1e-6_f64, 1e-5, 1e-4, 1e-3, 1e-2] {
                for (dst, src) in shifted[..n].iter_mut().zip(&diag_blocks[..n]) {
                    let mut s = *src;
                    for k in 0..3 {
                        if s[k][k] > 0.0 && s[k][k].is_finite() {
                            s[k][k] *= 1.0 + rel_shift;
                        }
                    }
                    *dst = s;
                }
                if let Some((p, _)) = Self::numeric_factor(Arc::clone(&cur), &shifted[..n], false, cache) {
                    cache.shifted_diag = shifted;
                    if std::env::var_os("PPF_MIXED_PRECOND_TRACE").is_some_and(|v| v == "1") {
                        eprintln!("PPF_MIXED_AMM_SHIFTED rel_shift={rel_shift:.0e} n={n}");
                    }
                    return (Some((p, true)), cur.total_nnz, did_reset);
                }
            }
            cache.shifted_diag = shifted;
            (
                Self::numeric_factor(Arc::clone(&cur), &diag_blocks[..n], true, cache)
                    .map(|(p, _)| (p, true)),
                cur.total_nnz,
                did_reset,
            )
        })();
        if w1b_probe {
            let numeric_ms = numeric_t0.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
            let nnz_a: usize = upper.iter().map(Vec::len).sum();
            eprintln!(
                "W2A_AMM_SYMNUM kind={} symbolic_ms={:.4} numeric_ms={:.4} l_nnz={} nnz_a={} nnz_ratio={:.4} ok={} reset={} sup_hits={} exact_hits={} misses={} resets={}",
                kind,
                sym_ms,
                numeric_ms,
                l_nnz,
                nnz_a,
                nnz_ratio,
                u8::from(res.is_some()),
                u8::from(did_reset),
                cache.superset_hits,
                cache.cache_hits,
                cache.cache_misses,
                cache.superset_resets
            );
        }
        res
    }

    #[inline]
    fn gather_r_vals(plan: &SymbolicPlan, upper_blocks: &[Vec<(u32, Mat3)>], r_vals: &mut Vec<Mat3>) {
        r_vals.resize(plan.r_src_pos.len(), ZERO_MAT3);
        for (rp, &(old_col, old_slot, tr)) in plan.r_src_pos.iter().enumerate() {
            if old_col == u32::MAX {
                // Superset-only edge absent from current subset topology: exact zero.
                r_vals[rp] = ZERO_MAT3;
                continue;
            }
            let blk = &upper_blocks[old_col as usize][old_slot as usize].1;
            r_vals[rp] = if tr { transpose3(blk) } else { *blk };
        }
    }

    fn numeric_factor(
        plan: Arc<SymbolicPlan>,
        diag_blocks: &[Mat3],
        allow_modify: bool,
        cache: &mut SymbolicCache,
    ) -> Option<(Self, bool)> {
        let n = plan.n;
        let total_nnz = plan.total_nnz;

        let mut values = std::mem::take(&mut cache.values_pool);
        values.clear();
        values.resize(total_nnz, ZERO_MAT3);
        let mut diag_l = std::mem::take(&mut cache.diag_l_pool);
        diag_l.clear();
        diag_l.resize(n, ZERO_MAT3);
        let x_acc = &mut cache.x_acc;
        x_acc.resize(n, ZERO_MAT3);
        let r_vals = &cache.r_vals;

        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0f64;
        let mut min_pivot = f64::INFINITY;
        let mut max_pivot = 0.0f64;
        let mut max_asym = 0.0f64;
        let mut min_l_diag = f64::INFINITY;
        let mut max_l_diag = 0.0f64;
        for m in diag_blocks {
            for k in 0..3 {
                min_diag = min_diag.min(m[k][k]);
                max_diag = max_diag.max(m[k][k].abs());
            }
            max_asym = max_asym
                .max((m[0][1] - m[1][0]).abs())
                .max((m[0][2] - m[2][0]).abs())
                .max((m[1][2] - m[2][1]).abs());
        }

        let mut any_modified = false;
        // Up-looking numeric 3x3-block Cholesky (`A = L L^T`) using precomputed plan.
        for i in 0..n {
            let pat_start = plan.pat_ptr[i];
            let pat_end = plan.pat_ptr[i + 1];
            for &k_u32 in &plan.pat_nodes[pat_start..pat_end] {
                x_acc[k_u32 as usize] = ZERO_MAT3;
            }
            for rp in plan.r_col_ptr[i]..plan.r_col_ptr[i + 1] {
                x_acc[plan.r_row_idx[rp] as usize] = r_vals[rp];
            }

            let orig_blk = &diag_blocks[plan.perm[i] as usize];
            let orig_diag = [orig_blk[0][0], orig_blk[1][1], orig_blk[2][2]];
            let mut diag = *orig_blk;
            for p in pat_start..pat_end {
                let k = plan.pat_nodes[p] as usize;
                let write_pos = plan.pat_write_pos[p] as usize;
                let y = solve_l3_mat(&diag_l[k], &x_acc[k]);
                let c_start = plan.col_ptr[k];
                for pos in c_start..write_pos {
                    let r = plan.row_idx[pos] as usize;
                    sub_mul_assign(&mut x_acc[r], &values[pos], &y);
                }
                sub_t_mul_assign(&mut diag, &y);
                values[write_pos] = transpose3(&y);
            }
            let (l, was_mod) = match chol3_inner(&diag, orig_diag, allow_modify) {
                Some(v) => v,
                None => {
                    cache.values_pool = values;
                    cache.diag_l_pool = diag_l;
                    if !allow_modify && std::env::var_os("PPF_MIXED_PRECOND_TRACE").is_some_and(|v| v == "1") {
                        eprintln!(
                            "PPF_MIXED_CHOL_REFUSED stage=chol3 i={i} orig={orig_diag:?} diag={diag:?}"
                        );
                    }
                    return None;
                }
            };
            any_modified |= was_mod;
            for k in 0..3 {
                let ld = l[k][k];
                let pv = ld * ld;
                min_l_diag = min_l_diag.min(ld);
                max_l_diag = max_l_diag.max(ld);
                min_pivot = min_pivot.min(pv);
                max_pivot = max_pivot.max(pv);
            }
            diag_l[i] = l;
        }

        let stats = FactorStats {
            n,
            nnz_blocks: total_nnz,
            min_diag,
            max_diag,
            min_pivot,
            max_pivot,
            max_asym,
            min_l_diag,
            max_l_diag,
        };
        if !stats.min_pivot.is_finite()
            || !stats.max_pivot.is_finite()
            || stats.min_pivot <= 0.0
            || stats.pivot_ratio() > MAX_PIVOT_RATIO
        {
            cache.values_pool = values;
            cache.diag_l_pool = diag_l;
            if std::env::var_os("PPF_MIXED_PRECOND_TRACE").is_some_and(|v| v == "1") {
                eprintln!(
                    "PPF_MIXED_CHOL_REFUSED stage=ratio min_pivot={:.3e} max_pivot={:.3e} ratio={:.3e}",
                    stats.min_pivot, stats.max_pivot, stats.pivot_ratio()
                );
            }
            return None;
        }

        let mut work_y = std::mem::take(&mut cache.work_y_pool);
        work_y.resize(n, [0.0; 3]);
        let work_buf = std::mem::take(&mut cache.work_buf_pool);
        let work_out = std::mem::take(&mut cache.work_out_pool);
        Some((
            Self {
                n,
                plan,
                diag_l,
                values,
                stats,
                work_y,
                work_buf,
                work_out,
            },
            any_modified,
        ))
    }

    /// Build for the free mesh (`n_cloth`) subblock of a mixed PDRD solve using `cache`.
    pub unsafe fn try_build_mixed_cached<D: Device>(
        device: &mut D,
        op: &Operator<'_>,
        map: &RigidMap,
        cache: &mut SymbolicCache,
    ) -> Result<Option<Self>, Fault> {
        let n_cloth = map.n_cloth;
        let rows = op.rows() as usize;
        if n_cloth == 0 || n_cloth > MAX_VERTICES || rows == 0 || map.body_base != 3 * n_cloth {
            return Ok(None);
        }
        if map.vbody.len() < rows || map.cloth_off.len() < rows {
            return Ok(None);
        }

        let mut u32_a = std::mem::take(&mut cache.u32_a);
        let mut u32_b = std::mem::take(&mut cache.u32_b);
        let mut f32_a = std::mem::take(&mut cache.f32_a);
        let mut f32_b = std::mem::take(&mut cache.f32_b);
        let mut diag_blocks = std::mem::take(&mut cache.diag_blocks);
        let mut upper_blocks = std::mem::take(&mut cache.upper_blocks);

        diag_blocks.clear();
        diag_blocks.resize(n_cloth, ZERO_MAT3);
        if upper_blocks.len() < n_cloth {
            upper_blocks.resize_with(n_cloth, Vec::new);
        }
        for list in &mut upper_blocks[..n_cloth] {
            list.clear();
        }
        let mut off_diag_count = 0usize;

        let ok = (|| -> Result<bool, Fault> {
            let diag_raw = read_slice_or_copy(device, op.diagonal, 9 * rows, &mut f32_a)?;
            for v in 0..rows {
                if map.vbody[v] != RIGID_UNSET {
                    continue;
                }
                let m = (map.cloth_off[v] / 3) as usize;
                if m >= n_cloth {
                    return Ok(false);
                }
                add_col_major_f32(&mut diag_blocks[m], &diag_raw[9 * v..9 * v + 9]);
            }

            let fixed_val_handle = op.tet_factor.map_or(op.fixed.value, |tf| tf.non_tet);
            if let Some((f_off, f_idx)) = read_fixed_csr_pattern(device, op, rows, &mut u32_a, &mut u32_b)? {
                let f_val_len = fixed_val_handle.size as usize;
                if f_val_len >= 9 * f_idx.len() {
                    let f_val = read_slice_or_copy(device, fixed_val_handle, f_val_len, &mut f32_b)?;
                    for v in 0..rows {
                        if map.vbody[v] != RIGID_UNSET {
                            continue;
                        }
                        let mv = (map.cloth_off[v] / 3) as usize;
                        let begin = f_off[v] as usize;
                        let end = f_off[v + 1] as usize;
                        if end > f_idx.len() {
                            return Ok(false);
                        }
                        for slot in begin..end {
                            let c = f_idx[slot] as usize;
                            if c >= rows || map.vbody[c] != RIGID_UNSET {
                                continue;
                            }
                            let blk = &f_val[9 * slot..9 * slot + 9];
                            if is_all_zero_f32_block(blk) {
                                continue;
                            }
                            let mc = (map.cloth_off[c] / 3) as usize;
                            if mv == mc {
                                add_col_major_f32(&mut diag_blocks[mv], blk);
                            } else if mv < mc {
                                push_upper_block_raw(&mut upper_blocks[..n_cloth], mv, mc, blk, false);
                                off_diag_count += 1;
                            } else {
                                push_upper_block_raw(&mut upper_blocks[..n_cloth], mc, mv, blk, true);
                                off_diag_count += 1;
                            }
                        }
                    }
                }
            }

            if let Some(tf) = op.tet_factor {
                let ok = accumulate_tet_factor_f64(
                    device,
                    tf,
                    rows,
                    Some(map),
                    &mut diag_blocks,
                    &mut upper_blocks[..n_cloth],
                    &mut off_diag_count,
                    &mut u32_a,
                    &mut u32_b,
                    &mut f32_a,
                    &mut f32_b,
                )?;
                if !ok {
                    return Ok(false);
                }
            }

            if let Some(dyn_view) = op.dynamic {
                let d_off_len = dyn_view.offset.size as usize;
                let d_idx_len = dyn_view.index.size as usize;
                let d_val_len = dyn_view.value.size as usize;
                if d_off_len >= rows + 1 && d_val_len >= 9 * d_idx_len {
                    let d_off = read_slice_or_copy(device, dyn_view.offset, d_off_len, &mut u32_a)?;
                    let d_idx = read_slice_or_copy(device, dyn_view.index, d_idx_len, &mut u32_b)?;
                    let d_val = read_slice_or_copy(device, dyn_view.value, d_val_len, &mut f32_b)?;
                    for v in 0..rows {
                        if map.vbody[v] != RIGID_UNSET {
                            continue;
                        }
                        let mv = (map.cloth_off[v] / 3) as usize;
                        let begin = d_off[v] as usize;
                        let end = d_off[v + 1] as usize;
                        if end > d_idx.len() {
                            return Ok(false);
                        }
                        for slot in begin..end {
                            let c = d_idx[slot] as usize;
                            if c >= rows || map.vbody[c] != RIGID_UNSET {
                                continue;
                            }
                            let blk = &d_val[9 * slot..9 * slot + 9];
                            if is_all_zero_f32_block(blk) {
                                continue;
                            }
                            let mc = (map.cloth_off[c] / 3) as usize;
                            if mv == mc {
                                add_col_major_f32(&mut diag_blocks[mv], blk);
                            } else if mv < mc {
                                push_upper_block_raw(&mut upper_blocks[..n_cloth], mv, mc, blk, false);
                                off_diag_count += 1;
                            } else {
                                push_upper_block_raw(&mut upper_blocks[..n_cloth], mc, mv, blk, true);
                                off_diag_count += 1;
                            }
                        }
                    }
                }
            }
            Ok(true)
        })();

        cache.u32_a = u32_a;
        cache.u32_b = u32_b;
        cache.f32_a = f32_a;
        cache.f32_b = f32_b;
        let built = match ok {
            Ok(true) if off_diag_count > 0 => {
                let allow_shifted = !matches!(
                    std::env::var("PPF_MIXED_AMM_ALLOW_SHIFTED").as_deref(),
                    Ok("0") | Ok("off") | Ok("OFF")
                );
                if allow_shifted {
                    Self::factor_from_blocks_allow_modified_cached(
                        n_cloth, &diag_blocks, &mut upper_blocks[..n_cloth], cache,
                    )
                    .map(|(p, _)| p)
                } else {
                    Self::factor_from_blocks_cached(
                        n_cloth, &diag_blocks, &mut upper_blocks[..n_cloth], cache,
                    )
                }
            }
            Ok(_) => None,
            Err(e) => {
                cache.diag_blocks = diag_blocks;
                cache.upper_blocks = upper_blocks;
                return Err(e);
            }
        };
        cache.diag_blocks = diag_blocks;
        cache.upper_blocks = upper_blocks;
        Ok(built)
    }

    /// Build for the full pure-mesh system `0..rows` reusing `cache` and its
    /// symbolic topology plan across solves.
    pub unsafe fn try_build_pure_mesh_cached<D: Device>(
        device: &mut D,
        op: &Operator<'_>,
        cache: &mut SymbolicCache,
        allow_shifted: bool,
    ) -> Result<Option<Self>, Fault> {
        let rows = op.rows() as usize;
        if rows == 0 || rows > MAX_VERTICES {
            return Ok(None);
        }

        let mut u32_a = std::mem::take(&mut cache.u32_a);
        let mut u32_b = std::mem::take(&mut cache.u32_b);
        let mut f32_a = std::mem::take(&mut cache.f32_a);
        let mut f32_b = std::mem::take(&mut cache.f32_b);
        let mut diag_blocks = std::mem::take(&mut cache.diag_blocks);
        let mut upper_blocks = std::mem::take(&mut cache.upper_blocks);

        diag_blocks.clear();
        diag_blocks.resize(rows, ZERO_MAT3);
        if upper_blocks.len() < rows {
            upper_blocks.resize_with(rows, Vec::new);
        }
        for list in &mut upper_blocks[..rows] {
            list.clear();
        }

        let ok = (|| -> Result<bool, Fault> {
            let diag_raw = read_slice_or_copy(device, op.diagonal, 9 * rows, &mut f32_a)?;
            for v in 0..rows {
                add_col_major_f32(&mut diag_blocks[v], &diag_raw[9 * v..9 * v + 9]);
            }

            let fixed_val_handle = op.tet_factor.map_or(op.fixed.value, |tf| tf.non_tet);
            if let Some((f_off, f_idx)) = read_fixed_csr_pattern(device, op, rows, &mut u32_a, &mut u32_b)? {
                let f_val_len = fixed_val_handle.size as usize;
                if f_val_len >= 9 * f_idx.len() {
                    let f_val = read_slice_or_copy(device, fixed_val_handle, f_val_len, &mut f32_b)?;
                    for v in 0..rows {
                        let begin = f_off[v] as usize;
                        let end = f_off[v + 1] as usize;
                        if end > f_idx.len() {
                            return Ok(false);
                        }
                        for slot in begin..end {
                            let c = f_idx[slot] as usize;
                            if c >= rows {
                                continue;
                            }
                            let blk = &f_val[9 * slot..9 * slot + 9];
                            if is_all_zero_f32_block(blk) {
                                continue;
                            }
                            if v == c {
                                add_col_major_f32(&mut diag_blocks[v], blk);
                            } else if v < c {
                                push_upper_block_raw(&mut upper_blocks[..rows], v, c, blk, false);
                            } else {
                                push_upper_block_raw(&mut upper_blocks[..rows], c, v, blk, true);
                            }
                        }
                    }
                }
            }

            if let Some(tf) = op.tet_factor {
                let mut dummy_off = 0usize;
                let ok = accumulate_tet_factor_f64(
                    device,
                    tf,
                    rows,
                    None,
                    &mut diag_blocks,
                    &mut upper_blocks[..rows],
                    &mut dummy_off,
                    &mut u32_a,
                    &mut u32_b,
                    &mut f32_a,
                    &mut f32_b,
                )?;
                if !ok {
                    return Ok(false);
                }
            }

            if let Some(dyn_view) = op.dynamic {
                let d_off_len = dyn_view.offset.size as usize;
                let d_idx_len = dyn_view.index.size as usize;
                let d_val_len = dyn_view.value.size as usize;
                if d_off_len >= rows + 1 && d_val_len >= 9 * d_idx_len {
                    let d_off = read_slice_or_copy(device, dyn_view.offset, d_off_len, &mut u32_a)?;
                    let d_idx = read_slice_or_copy(device, dyn_view.index, d_idx_len, &mut u32_b)?;
                    let d_val = read_slice_or_copy(device, dyn_view.value, d_val_len, &mut f32_b)?;
                    for v in 0..rows {
                        let begin = d_off[v] as usize;
                        let end = d_off[v + 1] as usize;
                        if end > d_idx.len() {
                            return Ok(false);
                        }
                        for slot in begin..end {
                            let c = d_idx[slot] as usize;
                            if c >= rows {
                                continue;
                            }
                            let blk = &d_val[9 * slot..9 * slot + 9];
                            if is_all_zero_f32_block(blk) {
                                continue;
                            }
                            if v == c {
                                add_col_major_f32(&mut diag_blocks[v], blk);
                            } else if v < c {
                                push_upper_block_raw(&mut upper_blocks[..rows], v, c, blk, false);
                            } else {
                                push_upper_block_raw(&mut upper_blocks[..rows], c, v, blk, true);
                            }
                        }
                    }
                }
            }
            Ok(true)
        })();

        cache.u32_a = u32_a;
        cache.u32_b = u32_b;
        cache.f32_a = f32_a;
        cache.f32_b = f32_b;
        let built = match ok {
            Ok(true) => {
                if allow_shifted {
                    Self::factor_from_blocks_allow_modified_cached(
                        rows, &diag_blocks, &mut upper_blocks[..rows], cache,
                    )
                    .map(|(p, _)| p)
                } else {
                    Self::factor_from_blocks_cached(
                        rows, &diag_blocks, &mut upper_blocks[..rows], cache,
                    )
                }
            }
            Ok(false) => None,
            Err(e) => {
                cache.diag_blocks = diag_blocks;
                cache.upper_blocks = upper_blocks;
                return Err(e);
            }
        };
        cache.diag_blocks = diag_blocks;
        cache.upper_blocks = upper_blocks;
        Ok(built)
    }

    #[cfg(test)]
    pub fn nnz_blocks(&self) -> usize {
        self.plan.row_idx.len()
    }

    pub(super) fn factor_nnz_blocks(&self) -> usize {
        self.plan.row_idx.len()
    }

    #[allow(dead_code)]
    pub(super) fn stats(&self) -> FactorStats {
        self.stats
    }

    pub(super) fn len(&self) -> usize {
        3 * self.n
    }

    /// Thread-safe (`&self`), zero-allocation SoA-8 batched exact f64 solve for
    /// up to 8 sparse RHS columns in a single pass over `L` and `L^T`.
    /// Callers may run disjoint 8-column batches concurrently via `rayon`.
    pub(super) fn solve_f64_batch8_sparse(
        &self,
        sparse_cols: &[&[(u32, f64)]],
        outs: &mut [&mut [f64]],
        y_scratch: &mut [[[f64; 8]; 3]],
    ) -> bool {
        let m = sparse_cols.len();
        if m == 0 {
            return true;
        }
        if m > 8 || outs.len() != m {
            return false;
        }
        let n = self.n;
        let dim = 3 * n;
        if y_scratch.len() < n {
            return false;
        }
        for c in 0..m {
            if outs[c].len() < dim {
                return false;
            }
        }
        let y = &mut y_scratch[..n];
        y.fill([[0.0f64; 8]; 3]);
        let iperm = &self.plan.iperm;
        for (c, col) in sparse_cols.iter().enumerate() {
            for &(row_u32, val) in *col {
                let row = row_u32 as usize;
                if row >= dim || !val.is_finite() {
                    return false;
                }
                let nv = iperm[row / 3] as usize;
                y[nv][row % 3][c] += val;
            }
        }
        let col_ptr = &self.plan.col_ptr;
        let row_idx = &self.plan.row_idx;
        // Forward solve: L w = y (fixed 8-lane SoA enables clean AVX2 vectorization).
        for k in 0..n {
            let dk = &self.diag_l[k];
            let inv00 = 1.0 / dk[0][0];
            let inv11 = 1.0 / dk[1][1];
            let inv22 = 1.0 / dk[2][2];
            let l10 = dk[1][0];
            let l20 = dk[2][0];
            let l21 = dk[2][1];
            let yk = &mut y[k];
            let mut w0 = [0.0f64; 8];
            let mut w1 = [0.0f64; 8];
            let mut w2 = [0.0f64; 8];
            for lane in 0..8 {
                let v0 = yk[0][lane] * inv00;
                let v1 = (yk[1][lane] - l10 * v0) * inv11;
                let v2 = (yk[2][lane] - l20 * v0 - l21 * v1) * inv22;
                w0[lane] = v0;
                w1[lane] = v1;
                w2[lane] = v2;
            }
            yk[0] = w0;
            yk[1] = w1;
            yk[2] = w2;
            for pos in col_ptr[k]..col_ptr[k + 1] {
                let r = row_idx[pos] as usize;
                let b = &self.values[pos];
                let yr = &mut y[r];
                let b00 = b[0][0]; let b01 = b[0][1]; let b02 = b[0][2];
                let b10 = b[1][0]; let b11 = b[1][1]; let b12 = b[1][2];
                let b20 = b[2][0]; let b21 = b[2][1]; let b22 = b[2][2];
                for lane in 0..8 {
                    let u0 = w0[lane];
                    let u1 = w1[lane];
                    let u2 = w2[lane];
                    yr[0][lane] -= b00 * u0 + b01 * u1 + b02 * u2;
                    yr[1][lane] -= b10 * u0 + b11 * u1 + b12 * u2;
                    yr[2][lane] -= b20 * u0 + b21 * u1 + b22 * u2;
                }
            }
        }
        // Backward solve: L^T z = w.
        for k in (0..n).rev() {
            let mut acc0 = y[k][0];
            let mut acc1 = y[k][1];
            let mut acc2 = y[k][2];
            for pos in col_ptr[k]..col_ptr[k + 1] {
                let r = row_idx[pos] as usize;
                let b = &self.values[pos];
                let yr = &y[r];
                let b00 = b[0][0]; let b01 = b[0][1]; let b02 = b[0][2];
                let b10 = b[1][0]; let b11 = b[1][1]; let b12 = b[1][2];
                let b20 = b[2][0]; let b21 = b[2][1]; let b22 = b[2][2];
                for lane in 0..8 {
                    let v0 = yr[0][lane];
                    let v1 = yr[1][lane];
                    let v2 = yr[2][lane];
                    acc0[lane] -= b00 * v0 + b10 * v1 + b20 * v2;
                    acc1[lane] -= b01 * v0 + b11 * v1 + b21 * v2;
                    acc2[lane] -= b02 * v0 + b12 * v1 + b22 * v2;
                }
            }
            let dk = &self.diag_l[k];
            let inv00 = 1.0 / dk[0][0];
            let inv11 = 1.0 / dk[1][1];
            let inv22 = 1.0 / dk[2][2];
            let l10 = dk[1][0];
            let l20 = dk[2][0];
            let l21 = dk[2][1];
            let yk = &mut y[k];
            for lane in 0..8 {
                let z2 = acc2[lane] * inv22;
                let z1 = (acc1[lane] - l21 * z2) * inv11;
                let z0 = (acc0[lane] - l10 * z1 - l20 * z2) * inv00;
                yk[0][lane] = z0;
                yk[1][lane] = z1;
                yk[2][lane] = z2;
            }
        }
        let perm = &self.plan.perm;
        for new_i in 0..n {
            let old = perm[new_i] as usize * 3;
            let z = &y[new_i];
            for c in 0..m {
                let z0 = z[0][c];
                let z1 = z[1][c];
                let z2 = z[2][c];
                if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
                    return false;
                }
                outs[c][old] = z0;
                outs[c][old + 1] = z1;
                outs[c][old + 2] = z2;
            }
        }
        true
    }

    /// Exact f64 solve `L L^T out = rhs` (zero intermediate f32 truncation).
    pub(super) fn solve_f64_in_place(&mut self, rhs: &[f64], out: &mut [f64]) -> bool {
        let n = self.n;
        if rhs.len() < 3 * n || out.len() < 3 * n {
            return false;
        }
        let y = &mut self.work_y;
        let perm = &self.plan.perm;
        let col_ptr = &self.plan.col_ptr;
        let row_idx = &self.plan.row_idx;
        for new_i in 0..n {
            let old = perm[new_i] as usize * 3;
            let v0 = rhs[old];
            let v1 = rhs[old + 1];
            let v2 = rhs[old + 2];
            if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
                return false;
            }
            y[new_i] = [v0, v1, v2];
        }
        for k in 0..n {
            let wk = solve_l3(&self.diag_l[k], y[k]);
            y[k] = wk;
            let start = col_ptr[k];
            let end = col_ptr[k + 1];
            for pos in start..end {
                let r = row_idx[pos] as usize;
                let b = &self.values[pos];
                y[r][0] -= b[0][0] * wk[0] + b[0][1] * wk[1] + b[0][2] * wk[2];
                y[r][1] -= b[1][0] * wk[0] + b[1][1] * wk[1] + b[1][2] * wk[2];
                y[r][2] -= b[2][0] * wk[0] + b[2][1] * wk[1] + b[2][2] * wk[2];
            }
        }
        for k in (0..n).rev() {
            let mut acc = y[k];
            let start = col_ptr[k];
            let end = col_ptr[k + 1];
            for pos in start..end {
                let r = row_idx[pos] as usize;
                let b = &self.values[pos];
                let yr = y[r];
                acc[0] -= b[0][0] * yr[0] + b[1][0] * yr[1] + b[2][0] * yr[2];
                acc[1] -= b[0][1] * yr[0] + b[1][1] * yr[1] + b[2][1] * yr[2];
                acc[2] -= b[0][2] * yr[0] + b[1][2] * yr[1] + b[2][2] * yr[2];
            }
            y[k] = solve_lt3(&self.diag_l[k], acc);
        }
        for new_i in 0..n {
            let old = perm[new_i] as usize * 3;
            let z0 = y[new_i][0];
            let z1 = y[new_i][1];
            let z2 = y[new_i][2];
            if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
                return false;
            }
            out[old] = z0;
            out[old + 1] = z1;
            out[old + 2] = z2;
        }
        true
    }

    pub(super) fn solve_in_place(&mut self, rhs: &[f32], out: &mut [f32]) -> bool {
        let n = self.n;
        if rhs.len() < 3 * n || out.len() < 3 * n {
            return false;
        }
        let y = &mut self.work_y;
        let perm = &self.plan.perm;
        let col_ptr = &self.plan.col_ptr;
        let row_idx = &self.plan.row_idx;
        // Permute rhs -> y.
        for new_i in 0..n {
            let old = perm[new_i] as usize * 3;
            let v0 = rhs[old] as f64;
            let v1 = rhs[old + 1] as f64;
            let v2 = rhs[old + 2] as f64;
            if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
                return false;
            }
            y[new_i] = [v0, v1, v2];
        }
        // Forward solve: L w = y.
        for k in 0..n {
            let wk = solve_l3(&self.diag_l[k], y[k]);
            y[k] = wk;
            let start = col_ptr[k];
            let end = col_ptr[k + 1];
            for pos in start..end {
                let r = row_idx[pos] as usize;
                let b = &self.values[pos];
                y[r][0] -= b[0][0] * wk[0] + b[0][1] * wk[1] + b[0][2] * wk[2];
                y[r][1] -= b[1][0] * wk[0] + b[1][1] * wk[1] + b[1][2] * wk[2];
                y[r][2] -= b[2][0] * wk[0] + b[2][1] * wk[1] + b[2][2] * wk[2];
            }
        }
        // Backward solve: L^T u = w.
        for k in (0..n).rev() {
            let mut acc = y[k];
            let start = col_ptr[k];
            let end = col_ptr[k + 1];
            for pos in start..end {
                let r = row_idx[pos] as usize;
                let b = &self.values[pos];
                let yr = y[r];
                acc[0] -= b[0][0] * yr[0] + b[1][0] * yr[1] + b[2][0] * yr[2];
                acc[1] -= b[0][1] * yr[0] + b[1][1] * yr[1] + b[2][1] * yr[2];
                acc[2] -= b[0][2] * yr[0] + b[1][2] * yr[1] + b[2][2] * yr[2];
            }
            y[k] = solve_lt3(&self.diag_l[k], acc);
        }
        // Unpermute y -> out.
        for new_i in 0..n {
            let old = perm[new_i] as usize * 3;
            let z0 = y[new_i][0] as f32;
            let z1 = y[new_i][1] as f32;
            let z2 = y[new_i][2] as f32;
            if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
                return false;
            }
            out[old] = z0;
            out[old + 1] = z1;
            out[old + 2] = z2;
        }
        true
    }

    /// Solve `L L^T z[0..len] = r[0..len]` where `len == 3 * self.n`.
    /// Uses zero-copy `cpu_host_view` on CPU with zero per-call heap allocation.
    pub fn apply<D: Device>(
        &mut self,
        device: &mut D,
        r_handle: Handle,
        z_handle: Handle,
        len: usize,
    ) -> Result<bool, Fault> {
        let expected = 3 * self.n;
        if len != expected || len > r_handle.size as usize || len > z_handle.size as usize {
            return Ok(false);
        }
        let bytes = len * 4;
        if device.info().backend == "host" {
            let r_view = unsafe { device.cpu_host_view(r_handle, 0, bytes)? };
            let z_view = unsafe { device.cpu_host_view(z_handle, 0, bytes)? };
            if let (Some(rv), Some(zv)) = (r_view, z_view) {
                let rp = rv.as_ptr();
                let zp = zv.as_ptr();
                if (rp as usize) % 4 == 0 && (zp as usize) % 4 == 0 && rp != zp {
                    let r_slice = unsafe { std::slice::from_raw_parts(rp.cast::<f32>(), len) };
                    let z_slice = unsafe { std::slice::from_raw_parts_mut(zp.cast::<f32>(), len) };
                    return Ok(self.solve_in_place(r_slice, z_slice));
                }
            }
        }
        let mut rhs = std::mem::take(&mut self.work_buf);
        let mut out = std::mem::take(&mut self.work_out);
        rhs.resize(len, 0.0);
        out.resize(len, 0.0);
        let r_bytes = unsafe {
            std::slice::from_raw_parts_mut(rhs.as_mut_ptr().cast::<u8>(), bytes)
        };
        if let Err(e) = device.read(r_handle, 0, r_bytes) {
            self.work_buf = rhs;
            self.work_out = out;
            return Err(e);
        }
        let ok = self.solve_in_place(&rhs, &mut out);
        self.work_buf = rhs;
        if !ok {
            self.work_out = out;
            return Ok(false);
        }
        let z_bytes = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), bytes) };
        let write_res = device.write(z_handle, 0, z_bytes);
        self.work_out = out;
        write_res?;
        Ok(true)
    }
    #[cfg(test)]
    pub(super) fn build_test_precond(
        diag: &[Mat3],
        upper: &[Vec<(u32, Mat3)>],
    ) -> Self {
        Self::factor_from_blocks(diag.len(), diag, upper).expect("test AMM SPD")
    }
}

/// Accumulate exact rank-9 spectral tet Hessians `E^T (sum_m w_m p_m p_m^T) E`
/// in f64 directly from `factor_tet::View`, matching `factor_tet.kernel.cpp`
/// (`mask[v] == 0` and `p_0 = -(p_1 + p_2 + p_3)`).
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_tet_factor_f64<D: Device>(
    device: &mut D,
    tf: super::factor_tet::View,
    rows: usize,
    map: Option<&RigidMap>,
    diag_blocks: &mut [Mat3],
    upper_blocks: &mut [Vec<(u32, Mat3)>],
    off_diag_count: &mut usize,
    u32_a: &mut Vec<u32>,
    u32_b: &mut Vec<u32>,
    f32_a: &mut Vec<f32>,
    f32_b: &mut Vec<f32>,
) -> Result<bool, Fault> {
    let snap = tf.capture_snapshot();
    let tets = snap.tets as usize;
    if tets == 0 {
        return Ok(true);
    }
    if (snap.tet.size as usize) < 4 * tets
        || (snap.factor.size as usize) < 81 * tets
        || (snap.weight.size as usize) < 9 * tets
        || (snap.mask.size as usize) < rows
    {
        return Ok(false);
    }
    let tet = read_slice_or_copy(device, snap.tet, 4 * tets, u32_a)?;
    let mask = read_slice_or_copy(device, snap.mask, rows, u32_b)?;
    let factor = read_slice_or_copy(device, snap.factor, 81 * tets, f32_a)?;
    let weight = read_slice_or_copy(device, snap.weight, 9 * tets, f32_b)?;

    for e in 0..tets {
        let mut slot_m = [usize::MAX; 4];
        let mut active_cnt = 0usize;
        for a in 0..4 {
            let v = tet[4 * e + a] as usize;
            if v >= rows {
                return Ok(false);
            }
            if mask[v] != 0 {
                continue;
            }
            let mv = match map {
                Some(m) => {
                    if m.vbody[v] != RIGID_UNSET {
                        continue;
                    }
                    (m.cloth_off[v] / 3) as usize
                }
                None => v,
            };
            if mv >= diag_blocks.len() {
                return Ok(false);
            }
            slot_m[a] = mv;
            active_cnt += 1;
        }
        if active_cnt == 0 {
            continue;
        }
        // Invert mode loop inside `(a, b)` accumulation so each active pair is
        // pushed into `upper_blocks` once per element instead of up to 9 times.
        let mut pair_blk = [ZERO_MAT3; 10];
        let mut any_mode = false;
        for mode in 0..9 {
            let w = weight[9 * e + mode] as f64;
            if !w.is_finite() || w < 0.0 {
                return Ok(false);
            }
            if w == 0.0 {
                continue;
            }
            let base = 81 * e + 9 * mode;
            let p1 = [factor[base] as f64, factor[base + 1] as f64, factor[base + 2] as f64];
            let p2 = [factor[base + 3] as f64, factor[base + 4] as f64, factor[base + 5] as f64];
            let p3 = [factor[base + 6] as f64, factor[base + 7] as f64, factor[base + 8] as f64];
            let p0 = [-(p1[0] + p2[0] + p3[0]), -(p1[1] + p2[1] + p3[1]), -(p1[2] + p2[2] + p3[2])];
            let p = [p0, p1, p2, p3];
            for pa in &p {
                if !pa[0].is_finite() || !pa[1].is_finite() || !pa[2].is_finite() {
                    return Ok(false);
                }
            }
            any_mode = true;
            for a in 0..4 {
                if slot_m[a] == usize::MAX {
                    continue;
                }
                let pa = p[a];
                for b in a..4 {
                    if slot_m[b] == usize::MAX {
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
            let ma = slot_m[a];
            if ma == usize::MAX {
                continue;
            }
            let blk_aa = &pair_blk[upper_pair_index(a, a)];
            if !is_zero_mat3(blk_aa) {
                let da = &mut diag_blocks[ma];
                for r in 0..3 {
                    da[r][0] += blk_aa[r][0];
                    da[r][1] += blk_aa[r][1];
                    da[r][2] += blk_aa[r][2];
                }
            }
            for b in (a + 1)..4 {
                let mb = slot_m[b];
                if mb == usize::MAX {
                    continue;
                }
                let blk = &pair_blk[upper_pair_index(a, b)];
                if is_zero_mat3(blk) {
                    continue;
                }
                if ma == mb {
                    let d = &mut diag_blocks[ma];
                    for r in 0..3 {
                        d[r][0] += blk[r][0] + blk[0][r];
                        d[r][1] += blk[r][1] + blk[1][r];
                        d[r][2] += blk[r][2] + blk[2][r];
                    }
                } else if ma < mb {
                    push_upper_mat3_raw(upper_blocks, ma, mb, blk);
                    *off_diag_count += 1;
                } else {
                    push_upper_mat3_raw(upper_blocks, mb, ma, &transpose3(blk));
                    *off_diag_count += 1;
                }
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat3_mul_vec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    fn apply_dense(
        n: usize,
        diag: &[Mat3],
        upper: &[Vec<(u32, Mat3)>],
        x: &[f32],
    ) -> Vec<f64> {
        let mut y = vec![0.0f64; 3 * n];
        for i in 0..n {
            let xi = [x[3 * i] as f64, x[3 * i + 1] as f64, x[3 * i + 2] as f64];
            let dxi = mat3_mul_vec(&diag[i], xi);
            y[3 * i] += dxi[0];
            y[3 * i + 1] += dxi[1];
            y[3 * i + 2] += dxi[2];
        }
        for col in 0..n {
            let xc = [
                x[3 * col] as f64,
                x[3 * col + 1] as f64,
                x[3 * col + 2] as f64,
            ];
            for &(row_u32, ref b) in &upper[col] {
                let row = row_u32 as usize;
                let xr = [
                    x[3 * row] as f64,
                    x[3 * row + 1] as f64,
                    x[3 * row + 2] as f64,
                ];
                let bx = mat3_mul_vec(b, xc);
                y[3 * row] += bx[0];
                y[3 * row + 1] += bx[1];
                y[3 * row + 2] += bx[2];
                let bt = transpose3(b);
                let btx = mat3_mul_vec(&bt, xr);
                y[3 * col] += btx[0];
                y[3 * col + 1] += btx[1];
                y[3 * col + 2] += btx[2];
            }
        }
        y
    }

    #[test]
    fn factors_and_solves_3x3_block_spd_with_fill_and_asymmetric_blocks() {
        // 4x4 grid (16 vertices) with diagonals to force non-trivial Cholesky fill-in
        // and asymmetric off-diagonal 3x3 blocks B (with B^T in the lower triangle).
        let side = 4usize;
        let n = side * side;
        let mut diag = vec![
            [[12.0, 0.5, -0.3], [0.5, 11.0, 0.2], [-0.3, 0.2, 13.0]];
            n
        ];
        let mut upper: Vec<Vec<(u32, Mat3)>> = vec![Vec::new(); n];
        let mut add_edge = |u: usize, v: usize, seed: f64| {
            let (r, c) = if u < v { (u, v) } else { (v, u) };
            // Asymmetric 3x3 off-diagonal block B.
            let b: Mat3 = [
                [-1.1 + 0.05 * seed, 0.23, -0.17],
                [-0.31, -0.9 + 0.03 * seed, 0.19],
                [0.27, -0.13, -1.0 - 0.02 * seed],
            ];
            upper[c].push((r as u32, b));
            // Keep strictly diagonally dominant -> guaranteed SPD.
            for k in 0..3 {
                diag[r][k][k] += 2.5;
                diag[c][k][k] += 2.5;
            }
        };
        let mut seed = 1.0;
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                if x + 1 < side {
                    add_edge(u, u + 1, seed);
                    seed += 1.0;
                }
                if y + 1 < side {
                    add_edge(u, u + side, seed);
                    seed += 1.0;
                }
                if x + 1 < side && y + 1 < side {
                    add_edge(u, u + side + 1, seed);
                    seed += 1.0;
                }
            }
        }
        let mut pre = MeshAmmPrecond::factor_from_blocks(n, &diag, &upper)
            .expect("SPD graph should factor");
        assert!(pre.nnz_blocks() > 0);
        let rhs: Vec<f32> = (0..3 * n)
            .map(|i| (((i * 19 + 7) % 29) as f32 - 14.0) * 0.125)
            .collect();
        let mut sol = vec![0.0f32; 3 * n];
        assert!(pre.solve_in_place(&rhs, &mut sol));
        let ax = apply_dense(n, &diag, &upper, &sol);
        let mut max_err = 0.0f64;
        for i in 0..3 * n {
            max_err = max_err.max((ax[i] - rhs[i] as f64).abs());
        }
        assert!(
            max_err < 1e-4,
            "3x3 block sparse Cholesky solve residual too large: {max_err:e}"
        );
    }

    #[test]
    fn refuses_non_spd_matrix() {
        let diag = vec![
            [[1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 1.0]],
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        ];
        let upper = vec![Vec::new(), Vec::new()];
        assert!(MeshAmmPrecond::factor_from_blocks(2, &diag, &upper).is_none());
    }

    #[test]
    fn refuses_coupled_non_spd_matrix() {
        let diag = vec![
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ];
        let upper = vec![
            Vec::new(),
            vec![(0u32, [[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])],
        ];
        assert!(MeshAmmPrecond::factor_from_blocks(2, &diag, &upper).is_none());
    }

    #[test]
    fn test_mesh_amm_spd_factor_for_orthogonal_apply() {
        let diag = vec![
            [[4.0, 0.5, 0.0], [0.5, 5.0, -0.25], [0.0, -0.25, 6.0]],
            [[5.0, 0.2, 0.1], [0.2, 4.0, 0.0], [0.1, 0.0, 7.0]],
        ];
        let upper = vec![
            Vec::new(),
            vec![(0u32, [[-0.5, 0.1, 0.0], [0.0, -0.4, 0.1], [0.1, 0.0, -0.3]])],
        ];
        let mut pre = MeshAmmPrecond::factor_from_blocks(2, &diag, &upper).expect("SPD");
        assert_eq!(pre.len(), 6);
        let rhs = [1.0f32, -2.0, 0.5, 3.0, -1.0, 2.0];
        let mut out_a = [0.0f32; 6];
        assert!(pre.solve_in_place(&rhs, &mut out_a));
        let mut out_b = [99.0f32; 6];
        assert!(pre.solve_in_place(&rhs, &mut out_b));
        assert_eq!(out_a, out_b);
        // Verify symmetry: x^T M^{-1} y == y^T M^{-1} x
        let rhs2 = [-0.5f32, 1.5, 2.0, -1.0, 0.25, -3.0];
        let mut out2 = [0.0f32; 6];
        assert!(pre.solve_in_place(&rhs2, &mut out2));
        let dot1: f64 = rhs.iter().zip(&out2).map(|(&a, &b)| a as f64 * b as f64).sum();
        let dot2: f64 = rhs2.iter().zip(&out_a).map(|(&a, &b)| a as f64 * b as f64).sum();
        assert!((dot1 - dot2).abs() < 1e-6, "asymmetric M_mm^-1: {dot1} vs {dot2}");
        let quad: f64 = rhs.iter().zip(&out_a).map(|(&a, &b)| a as f64 * b as f64).sum();
        assert!(quad > 0.0, "non-SPD M_mm^-1: {quad}");
        // Non-finite input is rejected cleanly without mutating output.
        let mut out_bad = [123.0f32; 6];
        let bad_rhs = [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(!pre.solve_in_place(&bad_rhs, &mut out_bad));
        assert_eq!(out_bad, [123.0f32; 6]);
    }

    #[test]
    fn chol3_rejects_tiny_relative_pivot_and_severe_asymmetry_and_bad_ratio() {
        // Near-zero relative cancellation pivot (rem / orig_diag = 1e-15 <= 1e-14).
        let diag_cancel = vec![
            [[1.0e12, 0.0, 0.0], [0.0, 1.0e12, 0.0], [0.0, 0.0, 1.0e12]],
            [[1.0e12, 0.0, 0.0], [0.0, 1.0e12, 0.0], [0.0, 0.0, 1.0e12]],
        ];
        let c = 1.0e12 * (1.0 - 1.0e-15);
        let upper_cancel = vec![
            Vec::new(),
            vec![(0u32, [[c, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])],
        ];
        assert!(MeshAmmPrecond::factor_from_blocks(2, &diag_cancel, &upper_cancel).is_none());

        // Severe asymmetry in diagonal block.
        let diag_asym = vec![[[10.0, 2.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]];
        assert!(MeshAmmPrecond::factor_from_blocks(1, &diag_asym, &[Vec::new()]).is_none());

        // Extreme global pivot ratio (> 1e18).
        let diag_ratio = vec![
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0e19, 0.0, 0.0], [0.0, 1.0e19, 0.0], [0.0, 0.0, 1.0e19]],
        ];
        assert!(MeshAmmPrecond::factor_from_blocks(2, &diag_ratio, &[Vec::new(), Vec::new()]).is_none());
    }

    #[test]
    fn solve_f64_in_place_reaches_machine_precision() {
        let diag = vec![
            [[1.0e12, 0.0, 0.0], [0.0, 2.0e6, 1.0e3], [0.0, 1.0e3, 3.0e6]],
            [[1.0e12, 0.0, 0.0], [0.0, 1.0e6, 0.0], [0.0, 0.0, 5.0e6]],
        ];
        let upper = vec![
            Vec::new(),
            vec![(0u32, [[-0.99e12, 0.0, 0.0], [0.0, -2.0e5, 0.0], [0.0, 0.0, -1.0e5]])],
        ];
        let mut pre = MeshAmmPrecond::factor_from_blocks(2, &diag, &upper).expect("SPD f64");
        let rhs = [1.5f64, -2.0, 0.25, -0.75, 3.0, -1.25];
        let mut sol = [0.0f64; 6];
        assert!(pre.solve_f64_in_place(&rhs, &mut sol));
        let sol_f32: Vec<f32> = sol.iter().map(|&v| v as f32).collect();
        let mut ax = [0.0f64; 6];
        // Recompute A * sol in f64 directly.
        for i in 0..2 {
            let xi = [sol[3 * i], sol[3 * i + 1], sol[3 * i + 2]];
            let d = mat3_mul_vec(&diag[i], xi);
            for k in 0..3 { ax[3 * i + k] += d[k]; }
        }
        let b = &upper[1][0].1;
        let x1 = [sol[3], sol[4], sol[5]];
        let bx1 = mat3_mul_vec(b, x1);
        let btx0 = mat3_mul_vec(&transpose3(b), [sol[0], sol[1], sol[2]]);
        for k in 0..3 { ax[k] += bx1[k]; ax[3 + k] += btx0[k]; }
        let _ = sol_f32;
        let max_rel = (0..6).map(|i| (ax[i] - rhs[i]).abs()).fold(0.0f64, f64::max)
            / rhs.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        assert!(max_rel < 1e-12, "f64 solve rel err too high: {max_rel:e}");
    }

    #[test]
    fn symbolic_cache_hits_exact_topology_invalidates_on_change_and_skips_reanalysis_on_shift() {
        let diag = vec![
            [[10.0, 0.2, 0.0], [0.2, 10.0, 0.1], [0.0, 0.1, 10.0]],
            [[10.0, 0.0, 0.1], [0.0, 10.0, 0.0], [0.1, 0.0, 10.0]],
            [[10.0, 0.1, 0.0], [0.1, 10.0, 0.2], [0.0, 0.2, 10.0]],
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.1], [0.0, 0.1, 10.0]],
        ];
        let edge_a: Mat3 = [[-1.0, 0.1, 0.0], [0.0, -1.0, 0.1], [0.1, 0.0, -1.0]];
        let edge_b: Mat3 = [[-0.5, 0.0, 0.1], [0.1, -0.6, 0.0], [0.0, 0.1, -0.7]];
        let mut upper = vec![
            Vec::new(),
            vec![(0u32, edge_a)],
            vec![(1u32, edge_a)],
            vec![(0u32, edge_b)],
        ];
        let mut cache = SymbolicCache::default();
        let (p1, mod1) = MeshAmmPrecond::factor_from_blocks_allow_modified_cached(4, &diag, &mut upper, &mut cache)
            .expect("initial factor");
        assert!(!mod1);
        assert_eq!((cache.cache_hits, cache.cache_misses), (0, 1));
        p1.recycle_into(&mut cache);

        // Same topology, updated values -> exact cache hit.
        upper[1][0].1 = [[-1.5, 0.2, 0.0], [0.0, -1.2, 0.0], [0.0, 0.0, -1.1]];
        let (mut p2, _) = MeshAmmPrecond::factor_from_blocks_allow_modified_cached(4, &diag, &mut upper, &mut cache)
            .expect("hit factor");
        assert_eq!((cache.cache_hits, cache.cache_misses), (1, 1));
        let rhs = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.25, 0.75, -1.5, 2.0, 1.0, -0.5];
        let mut sol = [0.0f64; 12];
        assert!(p2.solve_f64_in_place(&rhs, &mut sol));
        p2.recycle_into(&mut cache);

        // Same edge count (3 edges) but different `(row, col)` pair `(2, 3)` instead of `(0, 3)` -> MUST miss.
        let mut upper_diff = vec![
            Vec::new(),
            vec![(0u32, edge_a)],
            vec![(1u32, edge_a)],
            vec![(2u32, edge_b)],
        ];
        let (p3, _) = MeshAmmPrecond::factor_from_blocks_allow_modified_cached(4, &diag, &mut upper_diff, &mut cache)
            .expect("changed topology");
        assert_eq!((cache.cache_hits, cache.cache_misses), (1, 2));
        p3.recycle_into(&mut cache);

        // Shifted fallback reuses plan once (no extra misses on rel_shift ladder).
        let mut diag_bad = diag.clone();
        diag_bad[0] = [[1.0e12, 0.0, 0.0], [0.0, 1.0e12, 0.0], [0.0, 0.0, 1.0e12]];
        diag_bad[1] = [[1.0e12, 0.0, 0.0], [0.0, 1.0e12, 0.0], [0.0, 0.0, 1.0e12]];
        let mut upper_bad = vec![
            Vec::new(),
            vec![(0u32, [[1.0e12 * (1.0 + 1.0e-7), 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])],
            vec![(1u32, edge_a)],
            vec![(2u32, edge_b)],
        ];
        let (p4, mod4) = MeshAmmPrecond::factor_from_blocks_allow_modified_cached(4, &diag_bad, &mut upper_bad, &mut cache)
            .expect("shifted SPD");
        assert!(mod4);
        assert_eq!((cache.cache_hits, cache.cache_misses), (2, 2));
        p4.recycle_into(&mut cache);
    }

    #[test]
    fn symbolic_cache_multi_slot_reuses_exact_prior_topology() {
        let diag = vec![
            [[10.0, 0.1, 0.0], [0.1, 10.0, 0.0], [0.0, 0.0, 10.0]],
            [[10.0, 0.0, 0.1], [0.0, 10.0, 0.1], [0.1, 0.1, 10.0]],
            [[10.0, 0.2, 0.0], [0.2, 10.0, 0.0], [0.0, 0.0, 10.0]],
        ];
        let e: Mat3 = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let mut upper_a = vec![Vec::new(), Vec::new(), vec![(1u32, e)]];
        let mut upper_b = vec![Vec::new(), Vec::new(), vec![(0u32, e)]];
        let mut cache = SymbolicCache::default();
        let (p, _) = MeshAmmPrecond::factor_from_blocks_allow_modified_cached(3, &diag, &mut upper_a, &mut cache)
            .expect("A");
        assert_eq!((cache.cache_hits, cache.cache_misses), (0, 1));
        p.recycle_into(&mut cache);
        let (p, _) = MeshAmmPrecond::factor_from_blocks_allow_modified_cached(3, &diag, &mut upper_b, &mut cache)
            .expect("B");
        assert_eq!((cache.cache_hits, cache.cache_misses), (0, 2));
        p.recycle_into(&mut cache);
        // A returns after B: same `(col,row)` topology, so the retained slot hits.
        let (p, _) = MeshAmmPrecond::factor_from_blocks_allow_modified_cached(3, &diag, &mut upper_a, &mut cache)
            .expect("A again");
        assert_eq!((cache.cache_hits, cache.cache_misses), (1, 2));
        p.recycle_into(&mut cache);
    }

    #[test]
    fn symbolic_cache_superset_adapts_subset_and_matches_exact_factor() {
        let n = 6usize;
        let mut diag = vec![[[0.0; 3]; 3]; n];
        for i in 0..n {
            diag[i] = [[20.0, 0.1, 0.05], [0.1, 22.0, -0.08], [0.05, -0.08, 19.0]];
        }
        let edge = |s: f64| -> Mat3 {
            [[-0.7 * s, 0.05 * s, 0.02], [0.03 * s, -0.6 * s, -0.04], [0.01, -0.02, -0.8 * s]]
        };
        let mut upper_s = vec![
            Vec::new(),
            vec![(0u32, edge(1.0))],
            vec![(0u32, edge(1.3)), (1u32, edge(0.7))],
            vec![(1u32, edge(0.9)), (2u32, edge(1.2))],
            vec![(0u32, edge(0.6)), (2u32, edge(1.1))],
            vec![(1u32, edge(0.8)), (3u32, edge(1.4)), (4u32, edge(0.5))],
        ];
        let mut upper_a = upper_s.clone();
        // Remove one S-only edge: (0, col 2) -> nnz 10 -> 9 (ratio 1.11 < 1.25).
        upper_a[2].remove(0);

        let cfg = Some((1.35, 1.5));
        let mut shared = SymbolicCache::default();
        let ps = MeshAmmPrecond::factor_from_blocks_cached_with_sup(
            n, &diag, &mut upper_s, &mut shared, cfg,
        )
        .expect("superset S factor");
        assert_eq!((shared.cache_hits, shared.cache_misses, shared.superset_hits), (0, 1, 0));
        ps.recycle_into(&mut shared);

        let mut pa = MeshAmmPrecond::factor_from_blocks_cached_with_sup(
            n, &diag, &mut upper_a, &mut shared, cfg,
        )
        .expect("subset A superset factor");
        assert!(pa.plan.superset_adapted);
        assert_eq!(shared.superset_hits, 1);
        assert_eq!(shared.cache_misses, 1);
        assert_eq!(shared.cache_hits, 0);

        // Repeating A now exact-hits the retained adapted plan (kind=4), not re-analyze.
        let mut pa2 = MeshAmmPrecond::factor_from_blocks_cached_with_sup(
            n, &diag, &mut upper_a, &mut shared, cfg,
        )
        .expect("subset A repeat hit");
        assert_eq!((shared.cache_hits, shared.cache_misses, shared.superset_hits), (1, 1, 1));

        // Transitive subset B of A (and S): adapted-of-adapted must remain exact.
        let mut upper_b = upper_a.clone();
        upper_b[4].remove(0);
        let mut pb = MeshAmmPrecond::factor_from_blocks_cached_with_sup(
            n, &diag, &mut upper_b, &mut shared, cfg,
        )
        .expect("subset B transitive superset factor");
        assert!(pb.plan.superset_adapted);
        assert!(shared.superset_hits >= 2);

        let mut fresh = SymbolicCache::default();
        let mut upper_a_ref = upper_a.clone();
        let mut pa_exact = MeshAmmPrecond::factor_from_blocks_cached_with_sup(
            n, &diag, &mut upper_a_ref, &mut fresh, None,
        )
        .expect("subset A exact factor");
        assert!(!pa_exact.plan.superset_adapted);
        let mut upper_b_ref = upper_b.clone();
        let mut pb_exact = MeshAmmPrecond::factor_from_blocks_cached_with_sup(
            n, &diag, &mut upper_b_ref, &mut fresh, None,
        )
        .expect("subset B exact factor");
        assert!(!pb_exact.plan.superset_adapted);

        let rhss: Vec<Vec<f64>> = vec![
            (0..3 * n).map(|i| 0.3 * (i as f64) - 2.1).collect(),
            (0..3 * n).map(|i| -0.7 * (i as f64) + 1.3 * ((i % 5) as f64)).collect(),
        ];
        // Adapted plans reuse the superset AMD ordering while exact plans use
        // their own; raw diag_l arrays are therefore in different permutations.
        // Equivalence of the exact Cholesky operators is asserted by two
        // independent RHS solves instead.
        let check_solve = |p_sup: &mut MeshAmmPrecond, p_ex: &mut MeshAmmPrecond| {
            for rhs in &rhss {
                let mut sol_sup = vec![0.0; 3 * n];
                let mut sol_exact = vec![0.0; 3 * n];
                assert!(p_sup.solve_f64_in_place(rhs, &mut sol_sup));
                assert!(p_ex.solve_f64_in_place(rhs, &mut sol_exact));
                let max_sol_diff = sol_sup.iter().zip(&sol_exact).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(max_sol_diff < 1e-11, "superset vs exact solution diff {max_sol_diff:e}");
            }
        };
        check_solve(&mut pa, &mut pa_exact);
        check_solve(&mut pa2, &mut pa_exact);
        check_solve(&mut pb, &mut pb_exact);
    }

    #[test]
    fn symbolic_cache_superset_rejects_non_subset_and_bloat() {
        let n = 4usize;
        let diag = vec![[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]; n];
        let e: Mat3 = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let cfg = Some((1.35, 1.5));
        let mut upper_s = vec![Vec::new(), vec![(0u32, e)], vec![(1u32, e)], vec![(0u32, e), (1u32, e)]];
        let mut cache = SymbolicCache::default();
        let p = MeshAmmPrecond::factor_from_blocks_cached_with_sup(n, &diag, &mut upper_s, &mut cache, cfg).expect("S");
        p.recycle_into(&mut cache);

        // Same length as S col3 (2 entries) but row 2 not in S -> NOT a subset.
        let mut upper_not_sub = vec![Vec::new(), vec![(0u32, e)], vec![(1u32, e)], vec![(0u32, e), (2u32, e)]];
        let p2 = MeshAmmPrecond::factor_from_blocks_cached_with_sup(n, &diag, &mut upper_not_sub, &mut cache, cfg).expect("not sub");
        p2.recycle_into(&mut cache);
        assert_eq!(cache.superset_hits, 0);
        assert_eq!(cache.cache_misses, 2);

        // Strict subset with too many extra superset edges (ratio 12/4 = 3.0 > 1.35).
        let mut wide = vec![Vec::new(); 8];
        for col in 1..8usize {
            wide[col].push(((col - 1) as u32, e));
            if col >= 3 {
                wide[col].push(((col - 3) as u32, e));
            }
        }
        let mut few = wide.clone();
        for col in 1..8usize {
            few[col].clear();
        }
        few[1].push((0u32, e));
        few[3].push((0u32, e));
        few[5].push((2u32, e));
        few[7].push((4u32, e)); // 4 edges vs 12 in wide -> ratio 3.0
        let mut cache2 = SymbolicCache::default();
        let pw = MeshAmmPrecond::factor_from_blocks_cached_with_sup(8, &vec![diag[0]; 8], &mut wide, &mut cache2, cfg).expect("wide");
        pw.recycle_into(&mut cache2);
        let pf = MeshAmmPrecond::factor_from_blocks_cached_with_sup(8, &vec![diag[0]; 8], &mut few, &mut cache2, cfg).expect("few");
        pf.recycle_into(&mut cache2);
        assert_eq!(cache2.superset_hits, 0);
        assert_eq!(cache2.cache_misses, 2);

        // Same `few` must superset-hit when max_edge_ratio is relaxed to 4.0,
        // using a cache that holds only `wide` (otherwise exact `few` hits first).
        let mut cache3 = SymbolicCache::default();
        let pw3 = MeshAmmPrecond::factor_from_blocks_cached_with_sup(
            8, &vec![diag[0]; 8], &mut wide, &mut cache3, cfg,
        ).expect("wide3");
        pw3.recycle_into(&mut cache3);
        let pf2 = MeshAmmPrecond::factor_from_blocks_cached_with_sup(
            8, &vec![diag[0]; 8], &mut few, &mut cache3, Some((4.0, 4.0)),
        ).expect("few relaxed");
        pf2.recycle_into(&mut cache3);
        assert_eq!(cache3.superset_hits, 1);
        assert_eq!(cache3.cache_misses, 1);
    }

    #[test]
    fn coalesce_upper_blocks_merges_duplicates_and_sorts() {
        let m1: Mat3 = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let m2: Mat3 = [[10.0, 0.0, 1.0], [0.0, 20.0, 0.0], [-1.0, 0.0, 30.0]];
        let mut upper = vec![vec![], vec![], vec![(1, m1), (0, m2), (1, m2)]];
        coalesce_upper_blocks(&mut upper);
        assert_eq!(upper[2].len(), 2);
        assert_eq!(upper[2][0].0, 0);
        assert_eq!(upper[2][1].0, 1);
        assert_eq!(upper[2][1].1[0][0], 11.0);
        assert_eq!(upper[2][1].1[1][1], 25.0);
        assert_eq!(upper[2][1].1[2][2], 39.0);
    }

    #[test]
    fn solve_f64_batch8_sparse_matches_single_column_solves() {
        let n = 6usize;
        let mut diag = vec![
            [[14.0, 0.5, -0.2], [0.5, 13.0, 0.3], [-0.2, 0.3, 15.0]];
            n
        ];
        let mut upper: Vec<Vec<(u32, Mat3)>> = vec![Vec::new(); n];
        for i in 0..n - 1 {
            upper[i + 1].push((i as u32, [[-1.1, 0.2, 0.0], [-0.1, -1.0, 0.15], [0.05, -0.1, -0.9]]));
            for d in 0..3 {
                diag[i][d][d] += 2.0;
                diag[i + 1][d][d] += 2.0;
            }
        }
        upper[3].push((0u32, [[-0.4, 0.0, 0.1], [0.0, -0.3, 0.0], [-0.1, 0.0, -0.5]]));
        let mut pre = MeshAmmPrecond::factor_from_blocks(n, &diag, &upper).expect("SPD");
        let dim = 3 * n;
        let sparse_all: Vec<Vec<(u32, f64)>> = (0..8)
            .map(|c| vec![((c * 2) as u32 % dim as u32, (c as f64) + 1.5), (((c * 5 + 3) % dim) as u32, -0.75 * (c as f64 + 1.0))])
            .collect();
        let mut y_scratch = vec![[[0.0f64; 8]; 3]; n];
        for m in [1usize, 3, 6, 8] {
            let cols: Vec<&[(u32, f64)]> = sparse_all[..m].iter().map(|v| v.as_slice()).collect();
            let mut batch_flat = vec![0.0f64; m * dim];
            let mut outs: Vec<&mut [f64]> = batch_flat.chunks_exact_mut(dim).collect();
            assert!(pre.solve_f64_batch8_sparse(&cols, &mut outs, &mut y_scratch));
            for c in 0..m {
                let mut dense = vec![0.0f64; dim];
                for &(ri, v) in &sparse_all[c] {
                    dense[ri as usize] += v;
                }
                let mut ref_out = vec![0.0f64; dim];
                assert!(pre.solve_f64_in_place(&dense, &mut ref_out));
                let max_err = ref_out
                    .iter()
                    .zip(&batch_flat[c * dim..(c + 1) * dim])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(max_err < 1e-12, "m={m} c={c} max_err={max_err:e}");
            }
        }
    }
}
