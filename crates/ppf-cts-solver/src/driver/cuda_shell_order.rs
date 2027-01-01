//! Stable scatter order for CUDA cloth coupled to air.
//!
//! A colour is a set of elements with disjoint vertex sets. No two elements of
//! one colour can write the same force row or the same CSR block. The stream
//! orders the colours, so the existing kernels still do the constitutive work.
//! The canonical topology (collision IDs, constraints and output) never moves.
use super::scene::{Fatal, FatalResult};
use crate::data::{FaceProp, HingeProp};
use ppf_cts_compute::{AllocLabel, Device, Pod, StagedBuffer};

#[derive(Default)]
struct Order {
    // ordered element -> original element
    ids: Vec<usize>,
    batches: Vec<(usize, usize)>,
}

impl Order {
    fn build<const K: usize>(mesh: &[u32], vertices: usize) -> FatalResult<Self> {
        if mesh.len() % K != 0 {
            return Err(Fatal::invariant(
                "incomplete shell element in CUDA colour plan".to_owned(),
            ));
        }
        let mut used = vec![0_u64; vertices];
        let mut spill = Vec::<usize>::new();
        let mut groups = Vec::<Vec<usize>>::new();
        for (id, element) in mesh.chunks_exact(K).enumerate() {
            let mut mask = 0_u64;
            for &i in element {
                mask |= *used.get(i as usize).ok_or_else(|| {
                    Fatal::invariant(format!(
                        "shell element {id} references invalid vertex {i} of {vertices}"
                    ))
                })?;
            }
            let c = if mask != u64::MAX {
                let c = mask.trailing_ones() as usize;
                for &i in element {
                    used[i as usize] |= 1_u64 << c;
                }
                c
            } else {
                // Never wrap the bit mask on high-valence or nonmanifold input.
                if spill.is_empty() {
                    spill.resize(vertices, 64);
                }
                let c = element
                    .iter()
                    .map(|&i| spill[i as usize])
                    .max()
                    .unwrap_or(64);
                for &i in element {
                    spill[i as usize] = c + 1;
                }
                c
            };
            if c >= groups.len() {
                groups.resize_with(c + 1, Vec::new);
            }
            groups[c].push(id);
        }
        let mut ids = Vec::with_capacity(mesh.len() / K);
        let mut batches = Vec::with_capacity(groups.len());
        for group in groups.into_iter().filter(|g| !g.is_empty()) {
            batches.push((ids.len(), group.len()));
            ids.extend(group);
        }
        Ok(Self { ids, batches })
    }

    fn stage<T: Pod + Default, D: Device>(
        &self,
        device: &mut D,
        src: &[T],
        width: usize,
        dst: &mut StagedBuffer<T>,
        label: &'static str,
    ) -> FatalResult<()> {
        let n = self.ids.len() * width;
        if src.len() < n {
            return Err(Fatal::invariant(format!(
                "{label} requires {n} entries, got {}",
                src.len()
            )));
        }
        if dst.len() != n {
            dst.size(device, n, AllocLabel(label))?;
        }
        let dst_values = dst.at();
        for (target, &source) in dst_values.chunks_exact_mut(width).zip(&self.ids) {
            target.copy_from_slice(&src[source * width..(source + 1) * width]);
        }
        dst.upload(device)?;
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct ShellOrder {
    face_order: Order,
    hinge_order: Order,
    pub faces: StagedBuffer<u32>,
    pub face_prop: StagedBuffer<FaceProp>,
    pub inverse_rest: StagedBuffer<f32>,
    pub hinges: StagedBuffer<u32>,
    pub hinge_prop: StagedBuffer<HingeProp>,
    pub kind: StagedBuffer<u32>,
    pub slots: StagedBuffer<u32>,
    pub face_ready: bool,
    pub hinge_ready: bool,
}

impl ShellOrder {
    pub(super) fn reset(&mut self) {
        self.face_order = Order::default();
        self.hinge_order = Order::default();
        self.begin_trial();
    }

    pub(super) fn begin_trial(&mut self) {
        // A retry is also a new trial. Fixed flags, animated rest data and
        // plastic state can change independently of the immutable connectivity.
        self.face_ready = false;
        self.hinge_ready = false;
    }

    pub(super) fn prepare_faces<D: Device>(
        &mut self,
        device: &mut D,
        vertices: usize,
        mesh: &[u32],
        props: &[FaceProp],
        inverse_rest: &[f32],
    ) -> FatalResult<()> {
        if self.face_order.ids.is_empty() {
            let plan = Order::build::<3>(mesh, vertices)?;
            plan.stage(device, mesh, 3, &mut self.faces, "air.face_order")?;
            self.face_order = plan;
        }
        self.face_order
            .stage(device, props, 1, &mut self.face_prop, "air.face_prop")?;
        self.face_order.stage(
            device,
            inverse_rest,
            4,
            &mut self.inverse_rest,
            "air.inv_rest",
        )?;
        self.face_ready = true;
        Ok(())
    }

    pub(super) fn prepare_hinges<D: Device>(
        &mut self,
        device: &mut D,
        vertices: usize,
        mesh: &[u32],
        props: &[HingeProp],
        kinds: &[u32],
        slots: &[u32],
    ) -> FatalResult<()> {
        if self.hinge_order.ids.is_empty() {
            let plan = Order::build::<4>(mesh, vertices)?;
            plan.stage(device, mesh, 4, &mut self.hinges, "air.hinge_order")?;
            plan.stage(device, kinds, 1, &mut self.kind, "air.hinge_kind")?;
            if !slots.is_empty() {
                plan.stage(device, slots, 16, &mut self.slots, "air.hinge_slots")?;
            }
            self.hinge_order = plan;
        }
        self.hinge_order
            .stage(device, props, 1, &mut self.hinge_prop, "air.hinge_prop")?;
        self.hinge_ready = true;
        Ok(())
    }

    pub(super) fn face_batches(&self) -> &[(usize, usize)] {
        &self.face_order.batches
    }
    pub(super) fn hinge_batches(&self) -> &[(usize, usize)] {
        &self.hinge_order.batches
    }
}
