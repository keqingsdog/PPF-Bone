//! Sparse rigid projection with stable additions and contiguous pair storage.
use super::{add_projected, all_zero, Block, FlatBodyMatrix, FlatBodyMatrixF64, Joint, SparseBodyMatrix, SparseBodyMatrixF64};
use std::collections::{BTreeMap, HashMap};

type Matrix = [[f64; 6]; 6];
type Key = (usize, usize);
const ABSENT: usize = usize::MAX;
const EMPTY_KEY: u64 = u64::MAX;

/// Flat open-addressed hash table keyed by packed `(row << 32) | col`,
/// avoiding SipHash and per-node allocations while keeping reusable storage.
#[derive(Default)]
struct FlatPairTable {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    shift: u32,
    len: usize,
}

impl FlatPairTable {
    fn clear_with_capacity(&mut self, expected: usize) -> Result<(), &'static str> {
        let cap = (expected.saturating_mul(2)).max(64).next_power_of_two();
        if self.keys.len() < cap {
            self.keys.clear();
            self.vals.clear();
            self.keys.try_reserve_exact(cap).map_err(|_| "workspace allocation")?;
            self.vals.try_reserve_exact(cap).map_err(|_| "workspace allocation")?;
            self.keys.resize(cap, EMPTY_KEY);
            self.vals.resize(cap, 0);
        } else {
            self.keys.fill(EMPTY_KEY);
        }
        let actual = self.keys.len();
        self.mask = actual - 1;
        self.shift = 64 - actual.trailing_zeros();
        self.len = 0;
        Ok(())
    }

    #[inline]
    fn hash(key: u64, shift: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize
    }

    fn grow(&mut self) -> Result<(), &'static str> {
        let new_cap = (self.keys.len() * 2).max(64);
        let mut new_keys = Vec::new();
        let mut new_vals = Vec::new();
        new_keys.try_reserve_exact(new_cap).map_err(|_| "workspace allocation")?;
        new_vals.try_reserve_exact(new_cap).map_err(|_| "workspace allocation")?;
        new_keys.resize(new_cap, EMPTY_KEY);
        new_vals.resize(new_cap, 0);
        let new_mask = new_cap - 1;
        let new_shift = 64 - new_cap.trailing_zeros();
        for (&k, &v) in self.keys.iter().zip(&self.vals) {
            if k != EMPTY_KEY {
                let mut pos = Self::hash(k, new_shift);
                while new_keys[pos] != EMPTY_KEY {
                    pos = (pos + 1) & new_mask;
                }
                new_keys[pos] = k;
                new_vals[pos] = v;
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
        self.shift = new_shift;
        Ok(())
    }

    #[inline]
    fn get_or_insert(&mut self, row: usize, col: usize, entries: &mut Vec<(Key, Matrix)>, limit: Option<usize>) -> Result<usize, &'static str> {
        let packed = ((row as u64) << 32) | (col as u64);
        let mut pos = Self::hash(packed, self.shift);
        loop {
            let existing = self.keys[pos];
            if existing == packed {
                return Ok(self.vals[pos] as usize);
            }
            if existing == EMPTY_KEY {
                let index = entries.len();
                if limit.is_some_and(|lim| index >= lim) {
                    return Err("host sparse pair budget");
                }
                entries.try_reserve(1).map_err(|_| "workspace allocation")?;
                entries.push(((row, col), [[0.0; 6]; 6]));
                if (self.len + 1) * 10 >= self.keys.len() * 7 {
                    self.grow()?;
                    let mut p2 = Self::hash(packed, self.shift);
                    while self.keys[p2] != EMPTY_KEY {
                        p2 = (p2 + 1) & self.mask;
                    }
                    self.keys[p2] = packed;
                    self.vals[p2] = index as u32;
                } else {
                    self.keys[pos] = packed;
                    self.vals[pos] = index as u32;
                }
                self.len += 1;
                return Ok(index);
            }
            pos = (pos + 1) & self.mask;
        }
    }
}

/// Reusable streaming accumulator that projects CSR/diagonal/joint blocks
/// directly into flat `(Key, [[f32; 6]; 6])` entries without intermediate
/// `Vec<Block>`, `HashMap`, or `BTreeMap`.
#[derive(Default)]
pub struct StreamScratch {
    slots: Vec<Option<usize>>,
    vertices: Vec<Vertex>,
    diagonal: Vec<usize>,
    off_diagonal: FlatPairTable,
    entries: Vec<(Key, Matrix)>,
}

#[inline]
fn all_zero_slice(values: &[f32]) -> bool {
    values[0] == 0.0
        && values[1] == 0.0
        && values[2] == 0.0
        && values[3] == 0.0
        && values[4] == 0.0
        && values[5] == 0.0
        && values[6] == 0.0
        && values[7] == 0.0
        && values[8] == 0.0
}

#[inline]
fn add_projected_pair(
    target_ab: &mut Matrix,
    target_ba: Option<&mut Matrix>,
    block: &[f32; 9],
    pa: [f32; 3],
    pb: [f32; 3],
) {
    // Compute M = J_a^T H J_b ONCE; its transpose M^T equals J_b^T H^T J_a.
    let a = basis(pa);
    let b = basis(pb);
    let mut m = [[0.0_f64; 6]; 6];
    add_projected(&mut m, block, &a, &b);
    if let Some(ba) = target_ba {
        for i in 0..6 {
            for j in 0..6 {
                target_ab[i][j] += m[i][j];
                ba[j][i] += m[i][j];
            }
        }
    } else {
        for i in 0..6 {
            for j in 0..6 {
                target_ab[i][j] += m[i][j] + m[j][i];
            }
        }
    }
}

impl StreamScratch {
    pub fn reset(
        &mut self,
        vbody: &[u32],
        prot: &[f32],
        bodies: usize,
        free: &[usize],
    ) -> Result<(), &'static str> {
        if prot.len() != vbody.len().checked_mul(3).ok_or("extent")? {
            return Err("prot extent");
        }
        self.slots.clear();
        self.slots.try_reserve(bodies).map_err(|_| "workspace allocation")?;
        self.slots.resize(bodies, None);
        for (slot, &body) in free.iter().enumerate() {
            if body >= bodies || self.slots[body].replace(slot).is_some() {
                return Err("free body mapping");
            }
        }
        free.len().checked_mul(6).ok_or("extent")?;
        self.vertices.clear();
        self.vertices.try_reserve(vbody.len()).map_err(|_| "workspace allocation")?;
        for (&body, position) in vbody.iter().zip(prot.chunks_exact(3)) {
            let entry = if body == u32::MAX {
                Vertex::Omitted
            } else {
                match self.slots.get(body as usize) {
                    Some(None) => Vertex::Omitted,
                    None => Vertex::InvalidBody,
                    Some(Some(slot)) if position.iter().all(|value| value.is_finite()) => {
                        Vertex::Free(*slot, [position[0], position[1], position[2]])
                    }
                    Some(Some(_)) => Vertex::InvalidPosition,
                }
            };
            self.vertices.push(entry);
        }
        self.diagonal.clear();
        self.diagonal.try_reserve(free.len()).map_err(|_| "workspace allocation")?;
        self.diagonal.resize(free.len(), ABSENT);
        self.entries.clear();
        self.off_diagonal.clear_with_capacity(free.len().saturating_mul(4))?;
        Ok(())
    }

    #[inline]
    fn pair_index(&mut self, row: usize, col: usize, limit: Option<usize>) -> Result<usize, &'static str> {
        if row == col {
            let idx = self.diagonal[row];
            if idx != ABSENT {
                return Ok(idx);
            }
            let idx = self.entries.len();
            if limit.is_some_and(|lim| idx >= lim) {
                return Err("host sparse pair budget");
            }
            self.entries.try_reserve(1).map_err(|_| "workspace allocation")?;
            self.diagonal[row] = idx;
            self.entries.push(((row, col), [[0.0; 6]; 6]));
            Ok(idx)
        } else {
            self.off_diagonal.get_or_insert(row, col, &mut self.entries, limit)
        }
    }

    #[inline]
    fn resolve_vertex(&self, index: usize) -> Result<Option<(usize, [f32; 3])>, &'static str> {
        self.vertices
            .get(index)
            .copied()
            .ok_or("vertex index")
            .and_then(Vertex::resolve)
    }

    /// Stream an upper-triangle CSR matrix (`r <= c`) and its off-diagonal
    /// transpose (`c != r` -> `(c, r, H^T)`) directly, skipping all-zero 3x3
    /// blocks before validation of endpoints or projection arithmetic.
    pub fn add_symmetric_csr_upper(
        &mut self,
        rows: usize,
        offsets: &[u32],
        index: &[u32],
        values: &[f32],
        limit: Option<usize>,
    ) -> Result<(), &'static str> {
        for r in 0..rows {
            let begin = offsets[r] as usize;
            let end = offsets[r + 1] as usize;
            if begin == end {
                continue;
            }
            let mut resolved_r: Option<Option<(usize, [f32; 3])>> = None;
            for k in begin..end {
                let slice = &values[9 * k..9 * k + 9];
                if all_zero_slice(slice) {
                    continue;
                }
                let c = index[k] as usize;
                if c >= rows {
                    return Err("CSR index");
                }
                if slice.iter().any(|v| !v.is_finite()) {
                    return Err("nonfinite block");
                }
                let va = match resolved_r {
                    Some(v) => v,
                    None => {
                        let v = self.resolve_vertex(r)?;
                        resolved_r = Some(v);
                        v
                    }
                };
                let (Some((a, pa)), Some((b, pb))) = (va, self.resolve_vertex(c)?) else {
                    continue;
                };
                let mut block = [0.0_f32; 9];
                block.copy_from_slice(slice);
                if r == c {
                    let idx = self.pair_index(a, a, limit)?;
                    add_projected(&mut self.entries[idx].1, &block, &basis(pa), &basis(pa));
                } else if a == b {
                    let idx = self.pair_index(a, a, limit)?;
                    add_projected_pair(&mut self.entries[idx].1, None, &block, pa, pb);
                } else {
                    let idx_ab = self.pair_index(a, b, limit)?;
                    let idx_ba = self.pair_index(b, a, limit)?;
                    debug_assert_ne!(idx_ab, idx_ba);
                    if idx_ab < idx_ba {
                        let (left, right) = self.entries.split_at_mut(idx_ba);
                        add_projected_pair(&mut left[idx_ab].1, Some(&mut right[0].1), &block, pa, pb);
                    } else {
                        let (left, right) = self.entries.split_at_mut(idx_ab);
                        add_projected_pair(&mut right[0].1, Some(&mut left[idx_ba].1), &block, pa, pb);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn add_diagonal(
        &mut self,
        rows: usize,
        diag: &[f32],
        limit: Option<usize>,
    ) -> Result<(), &'static str> {
        for r in 0..rows {
            let slice = &diag[9 * r..9 * r + 9];
            let zero = all_zero_slice(slice);
            if !zero && slice.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite block");
            }
            let Some((a, pa)) = self.resolve_vertex(r)? else {
                continue;
            };
            let idx = self.pair_index(a, a, limit)?;
            if !zero {
                let mut block = [0.0_f32; 9];
                block.copy_from_slice(slice);
                let ja = basis(pa);
                add_projected(&mut self.entries[idx].1, &block, &ja, &ja);
            }
        }
        Ok(())
    }

    pub fn add_joints(
        &mut self,
        joints: &[Joint<'_>],
        body_base: usize,
        limit: Option<usize>,
    ) -> Result<(), &'static str> {
        use Slot::*;
        let mut indices = [ABSENT; 24 * 24];
        for joint in joints {
            let count = joint.ids.len();
            if count > 24 || joint.h.len() != count * count {
                return Err("joint extent");
            }
            let mut dofs = [Ignore; 24];
            let mut bodies = [0usize; 24];
            let mut groups = 0usize;
            for (&id, dof) in joint.ids.iter().zip(&mut dofs) {
                let index = id as usize;
                if id == u32::MAX || index < body_base {
                    continue;
                }
                let index = index - body_base;
                *dof = match self.slots.get(index / 6) {
                    Some(Some(body)) => {
                        let group = bodies[..groups]
                            .iter()
                            .position(|old| old == body)
                            .unwrap_or_else(|| {
                                let group = groups;
                                bodies[group] = *body;
                                groups += 1;
                                group
                            });
                        Free(group, index % 6)
                    }
                    Some(None) => Fixed,
                    None => Invalid,
                };
            }
            indices[..groups * groups].fill(ABSENT);
            for (&row, source) in dofs[..count].iter().zip(joint.h.chunks_exact(count.max(1))) {
                for (&col, &value) in dofs[..count].iter().zip(source) {
                    if !value.is_finite() {
                        return Err("nonfinite joint");
                    }
                    match (row, col) {
                        (Ignore, _) | (_, Ignore) => {}
                        (Invalid, _) | (_, Invalid) => return Err("joint index"),
                        (Free(a, i), Free(b, j)) => {
                            let idx = &mut indices[a * groups + b];
                            if *idx == ABSENT {
                                *idx = self.pair_index(bodies[a], bodies[b], limit)?;
                            }
                            self.entries[*idx].1[i][j] += f64::from(value);
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }

    pub fn finish_flat(&self, bodies: usize, free: &[usize]) -> Result<FlatBodyMatrix, &'static str> {
        let mut blocks = reserve(self.entries.len())?;
        for &(key, values) in &self.entries {
            let block = values.map(|row| row.map(|value| value as f32));
            if block.iter().flatten().any(|value| !value.is_finite()) {
                return Err("nonfinite result");
            }
            blocks.push((key, block));
        }
        let mut free_bodies = reserve(free.len())?;
        free_bodies.extend_from_slice(free);
        Ok(FlatBodyMatrix {
            body_count: bodies,
            free: free_bodies,
            blocks,
        })
    }

    pub fn finish_flat_f64(&self, bodies: usize, free: &[usize]) -> Result<FlatBodyMatrixF64, &'static str> {
        let mut blocks = reserve(self.entries.len())?;
        for &(key, values) in &self.entries {
            if values.iter().flatten().any(|value| !value.is_finite()) {
                return Err("nonfinite result");
            }
            blocks.push((key, values));
        }
        let mut free_bodies = reserve(free.len())?;
        free_bodies.extend_from_slice(free);
        Ok(FlatBodyMatrixF64 {
            body_count: bodies,
            free: free_bodies,
            blocks,
        })
    }
}

#[derive(Clone, Copy)]
enum Vertex {
    Omitted,
    InvalidBody,
    InvalidPosition,
    Free(usize, [f32; 3]),
}

impl Vertex {
    fn resolve(self) -> Result<Option<(usize, [f32; 3])>, &'static str> {
        match self {
            Self::Omitted => Ok(None),
            Self::InvalidBody => Err("body index"),
            Self::InvalidPosition => Err("nonfinite prot"),
            Self::Free(slot, position) => Ok(Some((slot, position))),
        }
    }
}

struct Pairs {
    diagonal: Vec<usize>,
    off_diagonal: HashMap<Key, usize>,
    entries: Vec<(Key, Matrix)>,
    limit: Option<usize>,
}

impl Pairs {
    fn index(&mut self, key: Key) -> Result<usize, &'static str> {
        let (row, col) = key;
        if row == col {
            let index = self.diagonal[row];
            if index != ABSENT {
                return Ok(index);
            }
        } else if let Some(&index) = self.off_diagonal.get(&key) {
            return Ok(index);
        }
        let index = self.entries.len();
        if self.limit.is_some_and(|limit| index >= limit) {
            return Err("host sparse pair budget");
        }
        self.entries
            .try_reserve(1)
            .map_err(|_| "workspace allocation")?;
        if row == col {
            self.diagonal[row] = index;
        } else {
            self.off_diagonal
                .try_reserve(1)
                .map_err(|_| "workspace allocation")?;
            self.off_diagonal.insert(key, index);
        }
        self.entries.push((key, [[0.0; 6]; 6]));
        Ok(index)
    }

    fn finish(self, bodies: usize, free: &[usize]) -> Result<SparseBodyMatrix, &'static str> {
        let mut blocks = BTreeMap::new();
        for (key, values) in self.entries {
            let block = values.map(|row| row.map(|value| value as f32));
            if block.iter().flatten().any(|value| !value.is_finite()) {
                return Err("nonfinite result");
            }
            blocks.insert(key, block);
        }
        let mut free_bodies = reserve(free.len())?;
        free_bodies.extend_from_slice(free);
        Ok(SparseBodyMatrix {
            body_count: bodies,
            free: free_bodies,
            blocks,
        })
    }

    fn finish_f64(self, bodies: usize, free: &[usize]) -> Result<SparseBodyMatrixF64, &'static str> {
        let mut blocks = BTreeMap::new();
        for (key, values) in self.entries {
            if values.iter().flatten().any(|value| !value.is_finite()) {
                return Err("nonfinite result");
            }
            blocks.insert(key, values);
        }
        let mut free_bodies = reserve(free.len())?;
        free_bodies.extend_from_slice(free);
        Ok(SparseBodyMatrixF64 {
            body_count: bodies,
            free: free_bodies,
            blocks,
        })
    }
}

fn reserve<T>(len: usize) -> Result<Vec<T>, &'static str> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| "workspace allocation")?;
    Ok(values)
}

fn basis(position: [f32; 3]) -> [[f64; 6]; 3] {
    let [x, y, z] = position.map(f64::from);
    [
        [1., 0., 0., 0., z, -y],
        [0., 1., 0., -z, 0., x],
        [0., 0., 1., y, -x, 0.],
    ]
}

#[derive(Clone, Copy)]
enum Slot {
    Ignore,
    Invalid,
    Fixed,
    Free(usize, usize),
}

fn add_joint(
    pairs: &mut Pairs,
    joint: &Joint<'_>,
    slots: &[Option<usize>],
    body_base: usize,
    indices: &mut [usize; 24 * 24],
) -> Result<(), &'static str> {
    use Slot::*;
    let count = joint.ids.len();
    if count > 24 || joint.h.len() != count * count {
        return Err("joint extent");
    }
    let mut dofs = [Ignore; 24];
    let mut bodies = [0; 24];
    let mut groups = 0;
    for (&id, dof) in joint.ids.iter().zip(&mut dofs) {
        let index = id as usize;
        if id == u32::MAX || index < body_base {
            continue;
        }
        let index = index - body_base;
        *dof = match slots.get(index / 6) {
            Some(Some(body)) => {
                let group = bodies[..groups]
                    .iter()
                    .position(|old| old == body)
                    .unwrap_or_else(|| {
                        let group = groups;
                        bodies[group] = *body;
                        groups += 1;
                        group
                    });
                Free(group, index % 6)
            }
            Some(None) => Fixed,
            None => Invalid,
        };
    }
    indices[..groups * groups].fill(ABSENT);
    // Consume scalar records in source order. The small per-record table
    // bypasses repeated global lookup without changing duplicate additions.
    for (&row, source) in dofs[..count].iter().zip(joint.h.chunks_exact(count.max(1))) {
        for (&col, &value) in dofs[..count].iter().zip(source) {
            if !value.is_finite() {
                return Err("nonfinite joint");
            }
            match (row, col) {
                (Ignore, _) | (_, Ignore) => {}
                (Invalid, _) | (_, Invalid) => return Err("joint index"),
                (Free(a, i), Free(b, j)) => {
                    let index = &mut indices[a * groups + b];
                    if *index == ABSENT {
                        *index = pairs.index((bodies[a], bodies[b]))?;
                    }
                    pairs.entries[*index].1[i][j] += f64::from(value);
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn assemble_pairs(
    vbody: &[u32],
    prot: &[f32],
    bodies: usize,
    free: &[usize],
    blocks: &[Block],
    body_base: usize,
    joints: &[Joint<'_>],
    pair_limit: Option<usize>,
) -> Result<Pairs, &'static str> {
    if prot.len() != vbody.len().checked_mul(3).ok_or("extent")? {
        return Err("prot extent");
    }
    let mut slots = reserve(bodies)?;
    slots.resize(bodies, None);
    for (slot, &body) in free.iter().enumerate() {
        if body >= bodies || slots[body].replace(slot).is_some() {
            return Err("free body mapping");
        }
    }
    free.len().checked_mul(6).ok_or("extent")?;
    let mut vertices = reserve(vbody.len())?;
    for (&body, position) in vbody.iter().zip(prot.chunks_exact(3)) {
        let entry = if body == u32::MAX {
            Vertex::Omitted
        } else {
            match slots.get(body as usize) {
                Some(None) => Vertex::Omitted,
                None => Vertex::InvalidBody,
                Some(Some(slot)) if position.iter().all(|value| value.is_finite()) => {
                    Vertex::Free(*slot, [position[0], position[1], position[2]])
                }
                Some(Some(_)) => Vertex::InvalidPosition,
            }
        };
        vertices.push(entry);
    }
    let mut diagonal = reserve(free.len())?;
    diagonal.resize(free.len(), ABSENT);
    let mut pairs = Pairs {
        diagonal,
        off_diagonal: HashMap::new(),
        entries: Vec::new(),
        limit: pair_limit,
    };
    let vertex = |index| {
        vertices
            .get(index)
            .copied()
            .ok_or("vertex index")
            .and_then(Vertex::resolve)
    };
    for block in blocks {
        let zero = all_zero(&block.value);
        if !zero && block.value.iter().any(|value| !value.is_finite()) {
            return Err("nonfinite block");
        }
        let (Some((a, pa)), Some((b, pb))) = (vertex(block.row)?, vertex(block.col)?) else {
            continue;
        };
        let index = pairs.index((a, b))?;
        if !zero {
            add_projected(
                &mut pairs.entries[index].1,
                &block.value,
                &basis(pa),
                &basis(pb),
            );
        }
    }
    let mut joint_indices = [ABSENT; 24 * 24];
    for joint in joints {
        add_joint(&mut pairs, joint, &slots, body_base, &mut joint_indices)?;
    }
    Ok(pairs)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble(
    vbody: &[u32],
    prot: &[f32],
    bodies: usize,
    free: &[usize],
    blocks: &[Block],
    body_base: usize,
    joints: &[Joint<'_>],
    pair_limit: Option<usize>,
) -> Result<SparseBodyMatrix, &'static str> {
    assemble_pairs(vbody, prot, bodies, free, blocks, body_base, joints, pair_limit)?
        .finish(bodies, free)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_f64(
    vbody: &[u32],
    prot: &[f32],
    bodies: usize,
    free: &[usize],
    blocks: &[Block],
    body_base: usize,
    joints: &[Joint<'_>],
    pair_limit: Option<usize>,
) -> Result<SparseBodyMatrixF64, &'static str> {
    assemble_pairs(vbody, prot, bodies, free, blocks, body_base, joints, pair_limit)?
        .finish_f64(bodies, free)
}
