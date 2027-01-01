// Fork modification: changed from the upstream baseline.
// File: crates/ppf-cts-solver/src/driver/contact.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! The contact subsystem: the broad phase, the barrier and friction assembly,
//! the ACCD line search and the intersection gate, wired into one step.
//!
//! # Three things make this solver penetration-free, and the barrier is not one
//!
//! The contact barrier is a CUBIC energy, finite at the surface with a finite
//! gradient there. It has no pole, so it BOUNDS NOTHING: a large enough step
//! walks straight through it. What prevents a crossing is [`Contact::line_search`],
//! which refuses the fraction of a step that would cross, plus
//! [`Contact::check_intersection`], which reports a crossing that got through
//! anyway. The barrier's job is to make the configurations near a contact
//! expensive, not to make them unreachable.
//!
//! All three are live here. A build with the barrier and only one of the other
//! two would COMPLETE and exit 0 with surfaces passed through each other, which
//! is the one outcome worse than refusing the scene, and it is why contact was
//! refused whole until the three arrived together.
//!
//! # The split
//!
//! | shared C++ | here, in Rust |
//! |---|---|
//! | the closest-point coefficients, the barrier, the dynamic stiffness, friction, the widening onto a contact's vertices (`entrypoints/shim_contact.cpp` over the neutral bodies) | which pairs, in what order, and where each result is scattered |
//! | the CCD line search: the traversal, the pair filters and all four ACCD sweeps (`contact/ccd_sweep.kernel.cpp` over `contact/accd.hpp`) | the seed, the dispatch order, and the reduce over the two per-primitive arrays |
//! | the pierce predicate and the allowance rule (`intersection.rs`) | which pairs are candidates |
//!
//! Dynamic contacts are assembled in two passes. A read-only walk appends
//! (query, primitive) pairs, counting even the pairs past the end of a list.
//! Only the four counts return to the host. If a list was short, we can grow
//! and repeat every walk before any force, block or friction record is written.
//!
//! Each embed dispatch gets a contiguous span of one list. The four kinds
//! share a dynamic-block reserve until it fills. On the host, only scratch
//! probes and disjoint collection run in parallel. List claims and deposits
//! stay ordered so split dispatches preserve the fp32 accumulation order.

use crate::data::{DataSet, ParamSet};

use super::ccd::{self, Filter};
use ppf_cts_compute::{AllocLabel, Device, EncoderExt, Fault, Pod, ReadbackBuffer, StagedBuffer};
use super::kernels::OverlapFirstFlaggedLeafArgs;
use super::dyncsr::{BLOCKS_PER_PAIR, DeviceStaging, DynCsrMat};
#[cfg(feature = "cpu")]
use super::kernels::{ContactEdgeEdgeCollectArgs, ContactEdgeEdgeGatherArgs};
#[cfg(all(test, feature = "cpu"))]
use super::kernels::ContactEdgeEdgeTraverseArgs;
use super::fixedcsr::FixedCsr;
use super::friction_memory::FrictionMemoryRefs;
use super::intersection::{self, Report};
use super::kernels::{
    AabbEdgeContactQueryArgs, AabbEdgeContactQueryMaskedArgs, AabbEdgeScanQueryArgs,
    AabbEdgeScanQueryMaskedArgs, AabbQualityArgs,
    AabbLeafActiveArgs, AabbPointContactQueryArgs, AabbPointContactQueryMaskedArgs,
    AabbVertexScanQueryMaskedArgs,
    AabbVertexScanQueryArgs, CcdCollisionEdgeEdgeArgs, CcdCollisionPointFaceC2mArgs,
    CcdCollisionPointFaceM2cArgs, CcdEdgeEdgeArgs, CcdPointFaceArgs, CcdPointPointArgs, CcdStandalonePointEdgeArgs,
    CollisionEdgeEdgeTraverseArgs,
    CollisionPointFaceC2mTraverseArgs,
    CollisionPointFaceM2cTraverseArgs,
    ContactEdgeEdgeListArgs, ContactPointEdgeListArgs, ContactPointFaceListArgs, ContactPointPointListArgs,
    ContactEdgeEdgePairsArgs, ContactPointEdgePairsArgs, ContactPointFacePairsArgs, ContactPointPointPairsArgs,
    EdgeCentroidArgs, FaceCentroidArgs, VecFillArgs, VecFillU32Args,
    VertexCentroidArgs};
use super::lbvh::{self, Aabb, Tree};
use super::scene::{Fatal, FatalResult};
use super::bvh;

/// The four contact types, in the order the assembly dispatches them.
///
/// The order is part of the answer: `force` and the two matrices are fp32
/// running sums, so a permutation of the four passes is a different last bit in
/// every entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    PointFace,
    PointEdge,
    PointPoint,
    EdgeEdge,
}

// Common fork fields for all four pair embeds. With memory disabled,
// residual is a live placeholder for the unused handles in the arena ABI.
macro_rules! embed_record {
    ($ty:ident, $a:ident, $force:ident, $out_fixed_value:ident, $dyn_stage:ident, $queries:ident;
     $($field:ident $(: $value:expr)?),* $(,)?) => {
        $ty {
            x0: $a.x0,
            x: $a.x,
            vertex_prop: $a.vertex_prop,
            start_link_index: $a.start_link.index,
            start_link_offset: $a.start_link.offset,
            has_start_link: $a.start_link.present,
            fixed_index: $a.fixed_index,
            fixed_offset: $a.fixed_offset,
            fixed_value: $a.fixed_value,
            row_count: $a.row_count,
            friction_mode: $a.friction_mode,
            friction_eps: $a.friction_eps,
            residual: $a.residual,
            memory_word0: $a.memory.map_or($a.residual, |m| m.memory_word0),
            memory_word1: $a.memory.map_or($a.residual, |m| m.memory_word1),
            memory_slip: $a.memory.map_or($a.residual, |m| m.memory_slip),
            record_word0: $a.memory.map_or($a.residual, |m| m.record_word0),
            record_word1: $a.memory.map_or($a.residual, |m| m.record_word1),
            record_vertex: $a.memory.map_or($a.residual, |m| m.record_vertex),
            record_float: $a.memory.map_or($a.residual, |m| m.record_float),
            record_count: $a.memory.map_or($a.residual, |m| m.record_count),
            memory_count: $a.memory.map_or(0, |m| m.memory_count),
            record_capacity: $a.memory.map_or(0, |m| m.record_capacity),
            mesh_memory_active: u32::from($a.memory.is_some()),
            dt: $a.dt,
            out_vertex_force: $force,
            out_fixed_value: $out_fixed_value,
            dyn_claim: $dyn_stage.claim,
            dyn_row: $dyn_stage.row,
            dyn_column: $dyn_stage.column,
            dyn_block: $dyn_stage.block,
            dyn_capacity: $dyn_stage.capacity,
            statistics_contact_count: $a.statistics.contact_count,
            statistics_contact_count_size: $a.statistics.contact_count_size,
            statistics_object_index: $a.statistics.object_index,
            statistics_object_index_size: $a.statistics.object_index_size,
            count: $queries as u32,
            seam_arena_count: 0,
            $($field $(: $value)?),*
        }
    };
}

impl Kind {
    const ORDER: [Kind; 4] = [
        Kind::PointFace,
        Kind::PointEdge,
        Kind::PointPoint,
        Kind::EdgeEdge,
    ];
}

/// The pairs each contact kind's walk found, two words each (the query and the
/// primitive it met), and the counters the walks claim slots from. Kept across
/// steps, and grown only.
///
/// ONE READBACK FOR THE FOUR COUNTS, once every walk has run: a wait for the
/// device a kind is most of the assembly's time in a scene of few contacts.
#[derive(Default)]
struct PairLists {
    claim: ReadbackBuffer<u32>,
    pair: [ppf_cts_compute::Buffer<u32>; Kind::ORDER.len()],
}

impl PairLists {
    // A span uses u32 byte offsets. Buffer::size requests a quarter of
    // headroom on growth, so budget that too for two words per pair.
    const MOST: usize = (u32::MAX as usize / std::mem::size_of::<u32>()) * 4 / 5 / 2;

    /// Zero the four counts, so a kind that walks nothing has found nothing.
    fn start<D: Device>(&mut self, device: &mut D) -> FatalResult<()> {
        let kinds = self.pair.len();
        if self.claim.len() < kinds {
            self.claim.size(device, kinds, AllocLabel("contact.pair_claim"))?;
        }
        device.fill_zero(self.claim.handle(), kinds * std::mem::size_of::<u32>())?;
        Ok(())
    }

    /// What the walk of `kind` over `queries` queries writes: its counter, its
    /// list, and how many pairs the list holds.
    fn open<D: Device>(
        &mut self,
        device: &mut D,
        kind: Kind,
        queries: usize,
    ) -> FatalResult<(ppf_cts_compute::Handle, ppf_cts_compute::Handle, u32)> {
        let list = &mut self.pair[kind as usize];
        // A query count is a sizing hint, never a bound on the walk.
        let queries = queries.min(Self::MOST);
        if list.len() < 2 * queries {
            list.size(device, 2 * queries, AllocLabel("contact.pair_list"))?;
        }
        Ok((self.claim.span(kind as usize, 1), list.handle(), (list.len() / 2) as u32))
    }

    /// Read the counts back. A walk that found more than its list holds has
    /// embedded nothing: its list grows to the count, and there is no answer
    /// until the walks have run again. The walk counts every pair, held or not,
    /// so the second walk of the same positions fits. More than `most` pairs of
    /// a kind is fatal.
    fn settle<D: Device>(
        &mut self,
        device: &mut D,
        most: usize,
    ) -> FatalResult<Option<[usize; Kind::ORDER.len()]>> {
        self.claim.download(device)?;
        let most = most.min(Self::MOST);
        let found = std::array::from_fn(|i| self.claim.host()[i] as usize);
        // Reject impossible counts before any list grows.
        for kind in Kind::ORDER {
            let claimed = found[kind as usize];
            if claimed > most {
                let capacity = self.pair[kind as usize].len() / 2;
                return Err(Fatal::out_of_memory(format!(
                    "solver driver: {claimed} contact pairs exceed the list limit \
                     kind={kind:?} claimed={claimed} capacity={capacity} most={most}"
                )));
            }
        }
        let mut short = false;
        for kind in Kind::ORDER {
            let claimed = found[kind as usize];
            let list = &mut self.pair[kind as usize];
            let capacity = list.len() / 2;
            if claimed > capacity {
                let label = AllocLabel("contact.pair_list");
                list.size(device, 2 * claimed, label).map_err(|fault| {
                    let mut fatal = Fatal::from(fault);
                    fatal.detail.push_str(&format!(
                        " kind={kind:?} claimed={claimed} capacity={capacity} most={most}"
                    ));
                    fatal
                })?;
                // Offer the spare words too. The next walk overwrites every
                // live slot, including any beyond the previous logical end.
                let grown = (list.handle().allocated as usize / 2).min(most);
                list.size(device, 2 * grown, label)?;
                if std::env::var_os("PPF_CONTACT_PAIR_TRACE").is_some_and(|v| v == "1") {
                    eprintln!(
                        "PPF_CONTACT_PAIR_GROW kind={kind:?} claimed={claimed} \
                         capacity={capacity} new_capacity={grown}"
                    );
                }
                short = true;
            }
        }
        Ok((!short).then_some(found))
    }
}

/// The pairs one embed dispatch takes from its kind's list.
struct PairSpan {
    first: usize,
    count: usize,
    /// Every pair the kind listed.
    found: usize,
}

/// Write a rest-pose static array to the device, once.
///
/// # Safety
/// `source` must address `count` elements for the call's duration.
unsafe fn stage_static<D: Device, T: ppf_cts_compute::Pod + Default>(
    device: &mut D,
    buffer: &mut ppf_cts_compute::Buffer<T>,
    source: *const T,
    count: usize,
    label: &'static str,
) -> FatalResult<()> {
    buffer.size(device, count, AllocLabel(label))?;
    if count > 0 {
        buffer.write(device, 0, std::slice::from_raw_parts(source, count))?;
    }
    Ok(())
}

#[path = "covered_point_edge.rs"]
pub(super) mod covered_point_edge;

// The normal topology builder supplies the immutable leaf permutation and
// validates a unique root and bounded levels. Unknown layouts keep the sweep
// that would have checked the tree during traversal.
fn generated_ccd_tree_layout(tree: &lbvh::Tree, primitives: usize) -> bool {
    let Some(nodes) = primitives.checked_mul(2).and_then(|n| n.checked_sub(1)) else {
        return false;
    };
    nodes == tree.node_count as usize
        && tree.root < tree.node_count
        && nodes.checked_mul(2) == Some(tree.node.len())
        && tree.aabb.len() == nodes
}

/// The mesh topology, as handles the caller already owns.
///
/// `SolverState` seeds `mesh_face` and `mesh_edge` once at `allocate`, and the
/// mesh does not move after the build, so what the contact subsystem needs is
/// the two handles rather than its own copies. Carried as one value so the five
/// methods that read topology take one parameter instead of two.
#[derive(Clone, Copy)]
pub struct MeshRefs {
    pub face: ppf_cts_compute::Handle,
    pub edge: ppf_cts_compute::Handle,
    /// The per-vertex properties. Staged rather than static, because the
    /// plastic creep still writes them on the host, but device-resident all the
    /// same, so the subsystems that read them take the handle.
    pub vertex_prop: ppf_cts_compute::Handle,
    pub face_prop: ppf_cts_compute::Handle,
    pub edge_prop: ppf_cts_compute::Handle,
    pub vertex_param: ppf_cts_compute::Handle,
    pub face_param: ppf_cts_compute::Handle,
    pub edge_param: ppf_cts_compute::Handle,
    /// The fixed sparsity pattern. Build-time and never rewritten, so the host
    /// readers keep the `DataSet` copy and these agree with it for the run.
    pub fixed_index: ppf_cts_compute::Handle,
    pub fixed_offset: ppf_cts_compute::Handle,
    /// The three neighbor adjacencies, each as its index array and row offsets.
    ///
    /// A table the scene does not carry is `Handle::NONE` here, beside a zero
    /// `has_*` flag the visitors branch on. The flag is what the body reads,
    /// because a body cannot ask whether a buffer is null on a target where a
    /// buffer cannot be null.
    pub vertex_edge_index: ppf_cts_compute::Handle,
    pub vertex_edge_offset: ppf_cts_compute::Handle,
    pub has_vertex_edge: u32,
    pub vertex_face_index: ppf_cts_compute::Handle,
    pub vertex_face_offset: ppf_cts_compute::Handle,
    pub has_vertex_face: u32,
    pub edge_face_index: ppf_cts_compute::Handle,
    pub edge_face_offset: ppf_cts_compute::Handle,
    pub has_edge_face: u32,
    /// Proof for the staged mesh's immutable edge/face topology and CSR.
    pub(super) covered_point_edges: bool,
    /// Allow Existing Intersections' link table; see [`StartLinkRefs`].
    pub start_link: StartLinkRefs,
}

#[derive(Default)]
struct ContactQueryProbe {
    witness: ppf_cts_compute::Buffer<u32>,
    query: ppf_cts_compute::Buffer<Aabb>,
    host_witness: Vec<u32>,
    host_query: Vec<Aabb>,
}

impl ContactQueryProbe {
    unsafe fn prepare<D: Device>(
        &mut self, device: &mut D, record: &ContactEdgeEdgeListArgs,
    ) -> Result<Option<ppf_cts_compute::Handle>, Fault> {
        let count = record.count as usize;
        let vertex_count = record.vertex_prop.size;
        let param_count = record.edge_param.size;
        if count == 0 || vertex_count == 0 || param_count == 0
            || record.x.size < vertex_count.saturating_mul(3)
            || !self.reserve(device, count)?
        {
            return Ok(None);
        }
        let _phase = crate::driver::phase::start("assembly.contact.ee_query_probe");
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace = *TRACE.get_or_init(|| {
            std::env::var_os("PPF_CPU_EE_QUERY_PROBE_TRACE").is_some_and(|v| v == "1")
        });
        let probe = ContactEdgeEdgeListArgs {
            // The ordinary list pass leaves dyn_capacity at zero.
            dyn_capacity: u32::MAX,
            statistics_contact_count_size: record.count,
            statistics_object_index_size: vertex_count,
            row_count: param_count,
            assembled: self.witness.handle(),
            ..*record
        };
        unsafe { self.launch_and_mask(
            device, "contact.edge_edge.witness", &probe, record.count, record.query,
            trace.then_some("PPF_CPU_EE_QUERY_PROBE"),
        ) }
    }

    #[cfg(feature = "cpu")]
    fn ordered_min_count() -> usize {
        static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MIN.get_or_init(|| {
            if std::env::var_os("PPF_CPU_ORDERED_SMALL_THRESHOLD").is_some_and(|v| v == "1") {
                512
            } else {
                1024
            }
        })
    }

    #[cfg(feature = "cpu")]
    unsafe fn launch_ordered<D: Device>(
        &mut self, device: &mut D, record: &ContactEdgeEdgeListArgs,
    ) -> Result<bool, Fault> {
        let count = record.count as usize;
        let vertices = record.vertex_prop.size;
        let params = record.edge_param.size;
        if count < Self::ordered_min_count() || count > 4 * 1024 * 1024 || vertices == 0 || params == 0
            || record.x.size < vertices.saturating_mul(3)
        {
            return Ok(false);
        }
        match self.witness.size(device, count, AllocLabel("contact.ee_ordered_witness")) {
            Ok(()) => {}
            Err(Fault::Alloc { .. }) => return Ok(false),
            Err(fault) => return Err(fault),
        }
        let probe = ContactEdgeEdgeListArgs {
            dyn_capacity: u32::MAX,
            statistics_contact_count_size: record.count,
            statistics_object_index_size: vertices,
            row_count: params,
            assembled: self.witness.handle(),
            ..*record
        };
        Ok(unsafe { device.launch_ordered_with_probe(
            "contact.edge_edge.list", record, &probe, self.witness.handle(), record.count, None,
        )? }.is_some())
    }

    /// Schedule read-only empty proofs on the same ordered host queue used
    /// by EE. This takes one scratch u32 per point; no full query readback.
    #[cfg(feature = "cpu")]
    unsafe fn launch_point_ordered<D: Device, A: ppf_cts_compute::KernelArgs>(
        &mut self, device: &mut D, region: &'static str, native: &A,
        count: u32, make_probe: impl FnOnce(ppf_cts_compute::Handle) -> A,
    ) -> Result<bool, Fault> {
        let count_usize = count as usize;
        if !(Self::ordered_min_count()..=4 * 1024 * 1024).contains(&count_usize) {
            return Ok(false);
        }
        if self.witness.len() != count_usize {
            match self.witness.size(device, count_usize, AllocLabel("contact.point_ordered_witness")) {
                Ok(()) => {}
                Err(Fault::Alloc { .. }) => return Ok(false),
                Err(fault) => return Err(fault),
            }
        }
        let witness = self.witness.handle();
        let probe = make_probe(witness);
        Ok(unsafe { device.launch_ordered_with_probe(
            region, native, &probe, witness, count, None,
        )? }.is_some())
    }

    #[cfg(feature = "cpu")]
    unsafe fn prepare_point<D: Device, A: ppf_cts_compute::KernelArgs>(
        &mut self, device: &mut D, phase: &'static str, region: &'static str,
        count: u32, query: ppf_cts_compute::Handle,
        record: impl FnOnce(ppf_cts_compute::Handle) -> A,
    ) -> Result<Option<ppf_cts_compute::Handle>, Fault> {
        let len = count as usize;
        if (self.witness.len() != len || self.query.len() != len || self.host_witness.len() != len
            || self.host_query.len() != len) && !self.reserve(device, len)?
        {
            return Ok(None);
        }
        let _phase = crate::driver::phase::start(phase);
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace = *TRACE.get_or_init(|| {
            std::env::var_os("PPF_CPU_POINT_QUERY_PROBE_TRACE").is_some_and(|v| v == "1")
        });
        unsafe { self.launch_and_mask(
            device, region, &record(self.witness.handle()), count, query,
            trace.then_some("PPF_CPU_POINT_QUERY_PROBE"),
        ) }
    }

    unsafe fn launch_and_mask<D: Device, A: ppf_cts_compute::KernelArgs>(
        &mut self, device: &mut D, region: &'static str, record: &A, count: u32,
        query: ppf_cts_compute::Handle, trace: Option<&'static str>,
    ) -> Result<Option<ppf_cts_compute::Handle>, Fault> {
        let started = trace.map(|label| (label, std::time::Instant::now()));
        // Each range writes only to its own private witness lanes. If the
        // proof raises a device diagnostic, rerun the original ordered path.
        match unsafe { device.launch_disjoint_probe(region, record, count) } {
            Ok(Some(_)) => {}
            Ok(None) | Err(Fault::Device { .. }) => {
                if let Some(label) = trace { eprintln!("{label} fallback=true region={region}"); }
                return Ok(None);
            }
            Err(fault) => return Err(fault),
        }
        let count = count as usize;
        self.witness.read(device, 0, &mut self.host_witness)?;
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(self.host_query.as_mut_ptr().cast::<u8>(),
                                            count * std::mem::size_of::<Aabb>())
        };
        device.read(query, 0, bytes)?;
        let mut active = 0usize;
        let mut kept = 0usize;
        for (entry, &witness) in self.host_query.iter_mut().zip(&self.host_witness) {
            active += usize::from(entry.active);
            entry.active &= witness != 0;
            kept += usize::from(entry.active);
        }
        let result = if active != kept {
            self.query.write(device, 0, &self.host_query)?;
            Some(self.query.handle())
        } else {
            None
        };
        if let Some((label, started)) = started {
            eprintln!("{label} fallback=false active={active} kept={kept} elapsed_us={} region={region}",
                      started.elapsed().as_micros());
        }
        Ok(result)
    }

    fn reserve<D: Device>(&mut self, device: &mut D, count: usize) -> Result<bool, Fault> {
        // Bound optional memory independently of the contact staging budget.
        const MAX_SCRATCH_BYTES: usize = 32 * 1024 * 1024;
        if count.saturating_mul(2 * (std::mem::size_of::<Aabb>() + std::mem::size_of::<u32>()))
            > MAX_SCRATCH_BYTES
            || self.host_witness.try_reserve(count.saturating_sub(self.host_witness.len())).is_err()
            || self.host_query.try_reserve(count.saturating_sub(self.host_query.len())).is_err()
        {
            return Ok(false);
        }
        self.host_witness.resize(count, 0);
        self.host_query.resize(count, Aabb::default());
        match self.witness.size(device, count, AllocLabel("contact.ee_witness")) {
            Ok(()) => {}
            Err(Fault::Alloc { .. }) => return Ok(false),
            Err(fault) => return Err(fault),
        }
        match self.query.size(device, count, AllocLabel("contact.ee_probe_query")) {
            Ok(()) => Ok(true),
            Err(Fault::Alloc { .. }) => Ok(false),
            Err(fault) => Err(fault),
        }
    }
}

// Optional CPU shell EE split. The device launch is still declared ordered:
// only the scratch-only classifier may bypass that declaration, through the
// already existing disjoint-probe API. The replay uses the same kernel and
// does not change the arithmetic order of any shared write.
#[cfg(feature = "cpu")]
#[derive(Default)]
struct EdgePairCache {
    words: ppf_cts_compute::Buffer<u32>,
}

#[cfg(feature = "cpu")]
impl EdgePairCache {
    // Keep these in step with contact_narrow.kernel.cpp. Speculative
    // collection uses a reserved dyn_capacity, replay a reserved
    // node_count. The low five root bits carry the per-query pair limit.
    const COLLECT: u32 = u32::MAX - 1;
    const REPLAY: u32 = u32::MAX;
    const PAIR_WORDS: usize = 8;
    const LIMIT_BITS: u32 = 5;
    const MAX_BYTES: usize = 64 * 1024 * 1024;

    fn configured_limit() -> usize {
        static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *LIMIT.get_or_init(|| {
            std::env::var("PPF_CPU_EE_PAIR_CACHE_LIMIT").ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v| (1..(1 << Self::LIMIT_BITS)).contains(&v))
                .unwrap_or(16)
        })
    }

    fn supported<D: Device>(
        device: &D, record: &ContactEdgeEdgeListArgs, shell_layout: bool,
    ) -> bool {
        let vertices = record.vertex_prop.size;
        let params = record.edge_param.size;
        !(!shell_layout || !device.supports_empty_claim_probe() || record.count == 0
            || (record.has_start_link != 0 && (!super::ordered_geom_cache::options().linked
                || !matches!(record.has_start_link, 1..=3)
                || record.start_link_offset.size <= vertices))
            || vertices == 0 || params == 0
            || record.count > (u32::MAX >> Self::LIMIT_BITS)
            || record.query.size != record.count
            || record.edge_prop.size != record.count
            || record.count.checked_mul(2) != Some(record.edge.size)
            || vertices.checked_mul(3).is_none_or(|n| n > record.x.size)
            || record.node_count.checked_mul(2).is_none_or(|n| n > record.node.size)
            || record.tree_aabb.size != record.node_count || record.root >= record.node_count)
    }

    unsafe fn records<D: Device>(
        &mut self, device: &mut D, record: &ContactEdgeEdgeListArgs, shell_layout: bool,
        pair_limit: usize,
    ) -> Result<Option<(ContactEdgeEdgeListArgs, ContactEdgeEdgeListArgs, u32)>, Fault> {
        let fallback = |_| Ok(None);
        let count = record.count as usize;
        if !Self::supported(device, record, shell_layout) {
            return fallback("unsupported");
        }
        let vertices = record.vertex_prop.size;
        let params = record.edge_param.size;
        let _phase = crate::driver::phase::start("assembly.contact.edge_edge.pair_collect");
        let budget_words = Self::MAX_BYTES / std::mem::size_of::<u32>();
        let limit = pair_limit.min((budget_words / count).saturating_sub(1)
                                                 / Self::PAIR_WORDS);
        if limit == 0 {
            return fallback("budget");
        }
        let words = count * (1 + Self::PAIR_WORDS * limit);
        if self.words.len() < words {
            match self.words.size(device, words, AllocLabel("contact.ee_pair_cache")) {
                Ok(()) => {}
                Err(Fault::Alloc { .. }) => return fallback("alloc"),
                Err(fault) => return Err(fault),
            }
        }
        let scratch = self.words.span(0, words);
        let collect = ContactEdgeEdgeListArgs {
            dyn_capacity: Self::COLLECT,
            dyn_row: scratch,
            barrier_id: limit as u32,
            statistics_contact_count_size: record.count,
            statistics_object_index_size: vertices,
            row_count: params,
            ..*record
        };
        let replay = ContactEdgeEdgeListArgs {
            node: scratch,
            node_count: Self::REPLAY,
            root: (record.count << Self::LIMIT_BITS) | limit as u32,
            ..*record
        };
        Ok(Some((collect, replay, limit as u32)))
    }

    unsafe fn launch_fused<D: Device>(
        &mut self, device: &mut D, record: &ContactEdgeEdgeListArgs, shell_layout: bool,
    ) -> Result<bool, Fault> {
        let min_count = if std::env::var_os("PPF_CPU_ORDERED_SMALL_THRESHOLD").is_some_and(|v| v == "1") {
            512u32
        } else {
            1024u32
        };
        if record.count < min_count { return Ok(false); }
        let Some((collect, replay, limit)) = (unsafe {
            self.records(device, record, shell_layout, Self::configured_limit())?
        }) else { return Ok(false); };
        Ok(unsafe { device.launch_ordered_with_probe(
            "contact.edge_edge.fused_pairs", record, &collect, collect.dyn_row,
            record.count, Some((&replay, limit, match super::ordered_geom_cache::options().ee {
                super::ordered_geom_cache::EdgeMode::Takeover =>
                    ppf_cts_compute::OrderedReplaySchedule::SpeculativeTakeover,
                _ => ppf_cts_compute::OrderedReplaySchedule::Speculative,
            })),
        )? }.is_some())
    }

    /// Parallel collection owns one header and one cache lane per query.
    /// Gather appends in query order, walking only overflowing lanes again.
    /// Decline before the first append if scratch is unavailable.
    unsafe fn gather<D: Device>(
        &mut self, device: &mut D, record: &ContactEdgeEdgeListArgs, shell_layout: bool,
        pair_limit: usize,
    ) -> Result<bool, Fault> {
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace = *TRACE.get_or_init(|| {
            std::env::var_os("PPF_CPU_EE_PAIR_CACHE_TRACE").is_some_and(|v| v == "1")
        });
        let started = trace.then(std::time::Instant::now);
        let fallback = |reason| {
            if trace { eprintln!("PPF_CPU_EE_PAIR_CACHE fallback=true reason={reason}"); }
            Ok(false)
        };
        if !Self::supported(device, record, shell_layout) || pair_limit == 0 {
            return fallback("unavailable");
        }
        let queries = record.count as usize;
        let chunk = queries.min(65_536);
        let words = chunk * (1 + pair_limit);
        if self.words.len() < words {
            match self.words.size(device, words, AllocLabel("contact.ee_pair_cache")) {
                Ok(()) => {}
                Err(Fault::Alloc { .. }) => return fallback("alloc"),
                Err(fault) => return Err(fault),
            }
        }
        let mut pairs = 0u64;
        let mut nonempty = 0;
        let mut counts = if trace { vec![0u32; chunk] } else { Vec::new() };
        let _phase = crate::driver::phase::start("assembly.contact.edge_edge.pair_collect");
        for first in (0..queries).step_by(chunk) {
            let count = chunk.min(queries - first);
            let collect = ContactEdgeEdgeCollectArgs {
                x: record.x,
                edge: record.edge,
                vertex_prop: record.vertex_prop,
                start_link_index: record.start_link_index,
                start_link_offset: record.start_link_offset,
                has_start_link: record.has_start_link,
                edge_prop: record.edge_prop,
                edge_param: record.edge_param,
                friction_mode: record.friction_mode,
                node: record.node,
                node_count: record.node_count,
                tree_aabb: record.tree_aabb,
                root: record.root,
                query: record.query,
                query_base: first as u32,
                cache_count: self.words.span(0, count),
                cache_other: self.words.span(chunk, count * pair_limit),
                cache_capacity: pair_limit as u32,
                count: count as u32,
                seam_arena_count: 0,
            };
            let gather = ContactEdgeEdgeGatherArgs {
                x: record.x,
                edge: record.edge,
                vertex_prop: record.vertex_prop,
                start_link_index: record.start_link_index,
                start_link_offset: record.start_link_offset,
                has_start_link: record.has_start_link,
                edge_prop: record.edge_prop,
                edge_param: record.edge_param,
                friction_mode: record.friction_mode,
                node: record.node,
                node_count: record.node_count,
                tree_aabb: record.tree_aabb,
                root: record.root,
                query: record.query,
                query_base: collect.query_base,
                cache_count: collect.cache_count,
                cache_other: collect.cache_other,
                cache_capacity: collect.cache_capacity,
                claim: record.claim,
                pair: record.pair,
                capacity: record.capacity,
                count: count as u32,
                seam_arena_count: 0,
            };
            unsafe {
                device.launch("contact.edge_edge.collect", &collect, count as u32)?;
                device.launch("contact.edge_edge.gather", &gather, count as u32)?;
            }
            if trace {
                self.words.read(device, 0, &mut counts[..count])?;
                pairs += counts[..count].iter().map(|&n| u64::from(n)).sum::<u64>();
                nonempty += counts[..count].iter().filter(|&&n| n != 0).count();
            }
        }
        if let Some(started) = started {
            eprintln!("PPF_CPU_EE_PAIR_CACHE fallback=false queries={queries} nonempty={nonempty} pairs={pairs} capacity={pair_limit} elapsed_us={}",
                      started.elapsed().as_micros());
        }
        Ok(true)
    }
}

#[cfg(feature = "cpu")]
#[derive(Default)]
struct PointPairCache {
    words: ppf_cts_compute::Buffer<u32>,
}

#[cfg(feature = "cpu")]
impl PointPairCache {
    unsafe fn launch<D: Device, A: ppf_cts_compute::KernelArgs>(
        &mut self, device: &mut D, region: &'static str, native: &A, count: u32,
        point: super::ordered_geom_cache::PointOptions,
        make_records: impl FnOnce(ppf_cts_compute::Handle, u32, u32) -> (A,A),
    ) -> Result<bool, Fault> {
        const PAIR_WORDS: usize = 8;
        const LIMIT_BITS: u32 = 5;
        const MAX_WORDS: usize = 64 * 1024 * 1024 / std::mem::size_of::<u32>();
        static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        static MIN_COUNT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let min_count = *MIN_COUNT.get_or_init(|| {
            if std::env::var_os("PPF_CPU_ORDERED_SMALL_THRESHOLD").is_some_and(|v| v == "1") {
                512
            } else {
                1024
            }
        });
        if count < min_count || count > (u32::MAX >> LIMIT_BITS) {
            return Ok(false);
        }
        let lanes = count as usize;
        let limit = (*LIMIT.get_or_init(|| {
            std::env::var("PPF_CPU_POINT_PAIR_CACHE_LIMIT").ok().and_then(|s| s.parse().ok())
                .filter(|n| (1..32).contains(n)).unwrap_or(16)
        })).min((MAX_WORDS / lanes).saturating_sub(1) / PAIR_WORDS);
        if limit == 0 { return Ok(false); }
        let n = lanes * (1 + PAIR_WORDS * limit);
        if self.words.len() < n {
            match self.words.size(device, n, AllocLabel("contact.point_pair_cache")) {
                Ok(()) => {}
                Err(Fault::Alloc { .. }) => return Ok(false),
                Err(e) => return Err(e),
            }
        }
        let scratch = self.words.span(0, n);
        let (collect, replay) = make_records(scratch, limit as u32, (count << LIMIT_BITS) | limit as u32);
        // Host dispatch publishes scratch-only collection before ordered replay.
        // Late lanes, diagnostics and overflowing lanes use the untouched native record.
        Ok(unsafe { device.launch_ordered_with_probe(
            region, native, &collect, scratch, count, Some((&replay, limit as u32,
                if point.mode == super::ordered_geom_cache::PointMode::Barrier {
                    ppf_cts_compute::OrderedReplaySchedule::CompleteFirst
                } else if point.takeover {
                    ppf_cts_compute::OrderedReplaySchedule::SpeculativeTakeover
                } else {
                    ppf_cts_compute::OrderedReplaySchedule::Speculative
                })),
        )? }.is_some())
    }
}

#[cfg(feature = "cpu")]
struct PointProbeBounds {
    vertices: u32,
    primitives: u32,
    vertex_params: u32,
    primitive_params: u32,
}

#[cfg(feature = "cpu")]
impl PointProbeBounds {
    fn new(
        count: u32, position: ppf_cts_compute::Handle, vertex_prop: ppf_cts_compute::Handle,
        element: ppf_cts_compute::Handle, element_width: u32, element_prop: ppf_cts_compute::Handle,
        vertex_param: ppf_cts_compute::Handle, element_param: ppf_cts_compute::Handle,
    ) -> Option<Self> {
        let bounds = Self {
            vertices: vertex_prop.size,
            primitives: element_prop.size,
            vertex_params: vertex_param.size,
            primitive_params: element_param.size,
        };
        if count == 0 || count > bounds.vertices || bounds.primitives == 0
            || bounds.vertex_params == 0 || bounds.primitive_params == 0
            || bounds.vertices.checked_mul(3)? > position.size
            || bounds.primitives.checked_mul(element_width)? != element.size
        {
            return None;
        }
        Some(bounds)
    }
}

#[cfg(feature = "cpu")]
fn cpu_point_query_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("PPF_CPU_POINT_QUERY_PROBE").is_some_and(|value| value == "1")
    })
}

/// An unflagged overlap slot is available only during one completed sweep.
/// No attributes are collected on the ordinary Newton path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CutCapture {
    Disabled,
    Rigid,
    Primitive,
}

impl CutCapture {
    pub(super) fn early_pressure_eligible(self, enabled: bool, finish_priority: bool) -> bool {
        self == Self::Rigid && enabled && finish_priority
    }

    pub(super) fn early_pressure_step(step: u32) -> bool {
        step >= 4 && step % 2 == 0
    }

    pub(super) fn for_early_mesh(self, captured: Self, step: u32, eligible: bool) -> Self {
        if eligible && self == Self::Rigid && Self::early_pressure_step(step) {
            Self::Rigid
        } else {
            captured
        }
    }

    pub(super) fn after_release_eligible(self, finish_priority: bool, released_in_chain: bool) -> bool {
        self == Self::Rigid && finish_priority && released_in_chain
    }

    /// Shared schedule for a new rigid witness after a confirmed release.
    pub(super) fn after_release_step(step: u32) -> bool {
        step >= 4 && step % 4 == 0
    }

    pub(super) fn on_step_after_release(self, step: u32, cap: u32, eligible: bool) -> Self {
        if eligible && self == Self::Rigid && Self::after_release_step(step) {
            Self::Rigid
        } else {
            self.on_step(step, cap)
        }
    }

    /// Request evidence only where the pressure detector may consume it.
    pub(super) fn on_step(self, step: u32, cap: u32) -> Self {
        let scheduled = match self {
            Self::Disabled => return Self::Disabled,
            Self::Rigid => step >= 16 && step % 8 == 0,
            Self::Primitive => step >= 32 && step % 32 == 0,
        };
        let first = if self == Self::Rigid { 16 } else { 32 };
        if scheduled || (step >= first && cap > 0 && step.saturating_add(1) >= cap) {
            self
        } else { Self::Disabled }
    }
}

pub struct Contact {
    // The stored per-query witnesses describe only the last completed rigid CCD.
    rigid_batch_toi: Option<u32>,
    rigid_filter_prune: RigidFilterPrune,
    /// The device fold's levels; see [`super::reduce::DeviceFold`]. The line
    /// search's two time-of-impact arrays are reduced through it rather than
    /// downloaded and folded on the host.
    fold: super::reduce::DeviceFold,
    /// The ladder that reduces the two overlap report arrays to the one slot
    /// [`Contact::collect_assembly_overlap`] reads.
    overlap_fold: super::reduce::DeviceWordFold,
    /// Per-internal-node normalized surface-area words for the adaptive tree
    /// policy, and the ladder that sums them into one scalar.
    quality_words: ppf_cts_compute::Buffer<u32>,
    quality_fold: super::reduce::DeviceWordFold,
    /// The tree-quality scalar recorded when the three trees were last built
    /// with a fresh Morton order. Zero means "not measured yet".
    quality_baseline: f64,
    /// The scene's per-vertex inverse rolling inertia and angular velocity,
    /// staged once. Non-zero inertia is what makes a vertex a SAND grain; the
    /// omega is what the point-point visitor turns into the contact-point slip
    /// the friction term sees. Both are inert for a scene with no grain.
    grain_inv_inertia: StagedBuffer<f32>,
    /// How many grains the scene carries, so a grain-free scene pays one
    /// comparison and no readback.
    grains: usize,
    /// The three trees the broad phase walks, over the faces, the edges and
    /// the surface vertices, rebuilt each step.
    face_tree: Tree,
    edge_tree: Tree,
    vertex_tree: Tree,
    /// The Morton codes the tree build sorts, persistent across steps.
    morton: ReadbackBuffer<u32>,
    /// The tree build's own staging, persistent for the same reason.
    tree_build: super::lbvh::BuildScratch,
    /// The query boxes, one per surface vertex and one per edge.
    ///
    /// PLAIN DEVICE BUFFERS, WITH NO HOST MIRROR. A query kernel writes them
    /// and the broad-phase walk reads them through a handle, so no host reader
    /// ever names an element: the box is built inside the dispatch that
    /// traverses with it and the value never leaves the device. A mirror here
    /// would be a download per pass with nothing to consume it.
    point_query: ppf_cts_compute::Buffer<Aabb>,
    edge_query: ppf_cts_compute::Buffer<Aabb>,
    #[cfg(feature = "cpu")]
    rigid_query_cull: super::rigid_query_cull::Scratch,
    ee_query_probe: ContactQueryProbe,
    #[cfg(feature = "cpu")]
    ee_pair_cache: EdgePairCache,
    #[cfg(feature = "cpu")]
    point_query_probe: ContactQueryProbe,
    #[cfg(feature = "cpu")]
    point_pair_cache: PointPairCache,
    #[cfg(feature = "cpu")]
    pp_query_probe: ppf_cts_compute::Buffer<Aabb>,
    #[cfg(feature = "cpu")]
    pp_query_host: Vec<Aabb>,
    /// The intersection scan's own query boxes, which carry no ghat margin.
    /// Device-resident for the reason above: the scan walks them by handle.
    scan_edge_query: ppf_cts_compute::Buffer<Aabb>,
    scan_vertex_query: ppf_cts_compute::Buffer<Aabb>,
    pub(super) zero_offset_scan: Option<intersection::ZeroOffsetProof>,
    /// Centroid scratch for the per-step tree rebuild.
    cx: ReadbackBuffer<f32>,
    cy: ReadbackBuffer<f32>,
    cz: ReadbackBuffer<f32>,
    /// The dynamic (contact) Hessian, whose pattern is discovered per step.
    pub matrix: DynCsrMat,
    /// The flattened form the linear operator reads, rebuilt after each
    /// assembly.
    pub flat: super::dyncsr::Flat,
    pub transpose: super::dyncsr::Transpose,
    /// The intersection scan's own device buffers: the two per-element flag
    /// arrays, the bounded record array and its claim counter. Persistent
    /// across steps for the reason every other buffer here is, and the only
    /// state the scan carries now that its four walks run on the device.
    scan: intersection::ScanState,
    pub(super) reverse_pin_face_edges: Vec<super::reverse_pin_contacts::Pair>,
    /// Per-primitive time of impact, one slot per query, min-folded by the six
    /// CCD sweeps and reduced once by `reduce::min`.
    ///
    /// `toi_vertex` IS AS WIDE AS THE WIDER OF TWO INDEX SPACES: the
    /// collider-to-mesh pass writes at the COLLIDER vertex index into the same
    /// array the three dynamic vertex sweeps write, so the allocation takes the
    /// larger of the two counts.
    toi_vertex: ReadbackBuffer<f32>,
    toi_edge: ReadbackBuffer<f32>,
    /// The overlapping-start report, `ccd::OVERLAP_WORDS` words per query.
    ///
    /// ALLOCATED AS `u32` RATHER THAN AS A RECORD MIRROR so one buffer serves
    /// both the `[[seam::pod(24)]]` field and the `vec_fill_u32` that clears it
    /// before every line search; see `ccd::decode_overlap`.
    overlap_vertex: ReadbackBuffer<u32>,
    overlap_edge: ReadbackBuffer<u32>,
    /// A real zero-length allocation, for a scene that authored no collision
    /// window.
    ///
    /// A generated entry resolves every buffer it is handed BEFORE the body
    /// runs, so an absent mask cannot be `Handle::NONE`, which carries
    /// `u32::MAX` as its arena. The `has_active` flag beside it is what the
    /// body reads; this only has to be resolvable.
    empty_mask: ppf_cts_compute::Buffer<u32>,
    vertices: usize,
    surface_vertices: usize,
    faces: usize,
    edges: usize,
    /// Dynamic/self-contact pairs deposited by the last dynamic assembly.
    pub assembled: u64,
    /// Static collision-mesh pairs from the last static assembly.
    pub assembled_collision_mesh: u64,
    /// One tally per self-contact kind, downloaded together after all passes.
    /// The host widens each count before summing, preserving the u64 total.
    assembled_device: ReadbackBuffer<u32>,
    pairs: PairLists,
    /// The fused collider passes' tally: slot 0 counts ACCEPTED contacts and
    /// slot 1 counts broad-phase CANDIDATES. Separate from
    /// `assembled_device` because the collider passes also report candidates.
    collider_tally: ReadbackBuffer<u32>,

    // The rest-pose STATIC collision mesh. It sits outside the solved namespace
    // and has ONE pose, so its two trees and the query boxes a collider vertex
    // walks the dynamic face tree with are built once at `initialize()` and
    // never refreshed: nothing about them can change between steps.
    collider_face_tree: Tree,
    collider_edge_tree: Tree,
    collider_point_query: ppf_cts_compute::Buffer<Aabb>,
    collider_vertices: usize,
    /// The rest-pose collider mesh, device-resident and seeded once.
    ///
    /// IT JOINS THE POSITION COMPONENT WITHOUT BEING A POSITION: the same
    /// broad-phase records serve it and the deformable arrays, and a record
    /// field is one type. It never moves, so it is written once and never
    /// downloaded.
    collider_vertex: ppf_cts_compute::Buffer<f32>,
    /// The COLLIDER's own per-vertex properties, which are a different array
    /// from the deformable's and are rest-pose static.
    collider_prop: ppf_cts_compute::Buffer<crate::data::VertexProp>,
    /// The REST of the collider's own arrays. All rest-pose static, so each is
    /// written once at `build_collider` and never downloaded; they are separate
    /// buffers from the deformable's because they are separate arrays.
    collider_face: ppf_cts_compute::Buffer<u32>,
    collider_edge: ppf_cts_compute::Buffer<u32>,
    collider_face_prop: ppf_cts_compute::Buffer<crate::data::FaceProp>,
    collider_edge_prop: ppf_cts_compute::Buffer<crate::data::EdgeProp>,
    collider_vertex_param: ppf_cts_compute::Buffer<crate::data::VertexParam>,
    collider_face_param: ppf_cts_compute::Buffer<crate::data::FaceParam>,
    collider_edge_param: ppf_cts_compute::Buffer<crate::data::EdgeParam>,
    collider_faces: usize,
    collider_edges: usize,
}

/// The mirror sibling of [`staged`], for an array the KERNEL writes and a test
/// reads back.
///
/// No PRODUCTION caller: `Contact::allocate` sizes each of its own readback
/// buffers in place. What reads this is the fixture `assemble_against_collider`
/// in this file's test module, which gives the collider assembly a force buffer
/// to read back; the two tests it serves are
/// `a_vertex_over_a_collider_triangle_is_pushed_off_it`, which checks the push
/// barrier's magnitude at a 1 mm gap, and
/// `a_vertex_clear_of_the_collider_contributes_nothing`.
#[allow(dead_code)]
fn readback<T: Pod + Default>(
    device: &mut impl Device,
    count: usize,
    label: &'static str,
) -> Result<ReadbackBuffer<T>, Fault> {
    let mut buffer = ReadbackBuffer::default();
    buffer.size(device, count, AllocLabel(label))?;
    Ok(buffer)
}

impl Contact {
    /// Size every buffer for this scene, once, at `initialize()`.
    ///
    /// # Safety
    /// `data` must address a live `DataSet`.
    pub unsafe fn allocate<D: Device>(device: &mut D, data: &DataSet) -> FatalResult<Self> {
        let vertices = data.vertex.curr.size as usize;
        let surface_vertices = data.surface_vert_count as usize;
        let faces = data.mesh.mesh.face.size as usize;
        let edges = data.mesh.mesh.edge.size as usize;
        if surface_vertices > vertices {
            return Err(Fatal::invariant(format!(
                "solver driver: the scene declares {surface_vertices} contact vertices over a \
                 vertex array of {vertices}. The contact vertices are a PREFIX of that array, \
                 so a longer prefix does not describe this mesh"
            )));
        }
        let collider_vertices = data.constraint.mesh.vertex.size as usize;
        let collider_faces = data.constraint.mesh.face.size as usize;
        let collider_edges = data.constraint.mesh.edge.size as usize;
        // The centroid scratch serves the collider's trees as well as the
        // dynamic mesh's, so it is sized over the widest of all six primitive
        // counts rather than the mesh's three.
        let widest = faces
            .max(edges)
            .max(surface_vertices)
            .max(collider_faces)
            .max(collider_edges)
            .max(collider_vertices);
        let mut live = Contact {
            rigid_batch_toi: None,
            rigid_filter_prune: RigidFilterPrune::default(),
            assembled_device: ReadbackBuffer::default(),
            pairs: PairLists::default(),
            collider_tally: ReadbackBuffer::default(),
            fold: super::reduce::DeviceFold::default(),
            overlap_fold: super::reduce::DeviceWordFold::default(),
            quality_words: ppf_cts_compute::Buffer::none(),
            quality_fold: super::reduce::DeviceWordFold::default(),
            quality_baseline: 0.0,
            grain_inv_inertia: Default::default(),
            grains: 0,
            face_tree: Tree::default(),
            edge_tree: Tree::default(),
            vertex_tree: Tree::default(),
            morton: ReadbackBuffer::default(),
            tree_build: super::lbvh::BuildScratch::default(),
            point_query: ppf_cts_compute::Buffer::none(),
            edge_query: ppf_cts_compute::Buffer::none(),
            #[cfg(feature = "cpu")]
            rigid_query_cull: super::rigid_query_cull::Scratch::default(),
            ee_query_probe: ContactQueryProbe::default(),
            #[cfg(feature = "cpu")]
            ee_pair_cache: EdgePairCache::default(),
            #[cfg(feature = "cpu")]
            point_query_probe: ContactQueryProbe::default(),
            #[cfg(feature = "cpu")]
            point_pair_cache: PointPairCache::default(),
            #[cfg(feature = "cpu")]
            pp_query_probe: ppf_cts_compute::Buffer::none(),
            #[cfg(feature = "cpu")]
            pp_query_host: Vec::new(),
            scan_edge_query: ppf_cts_compute::Buffer::none(),
            scan_vertex_query: ppf_cts_compute::Buffer::none(),
            zero_offset_scan: parse_intersection_skip_zero_offset(
                std::env::var_os("PPF_INTERSECTION_SKIP_ZERO_OFFSET").as_deref(),
            )
            .then(|| intersection::ZeroOffsetProof::from_scene(data)),
            cx: ReadbackBuffer::default(),
            cy: ReadbackBuffer::default(),
            cz: ReadbackBuffer::default(),
            matrix: DynCsrMat::new(vertices),
            flat: super::dyncsr::Flat::default(),
            transpose: super::dyncsr::Transpose::default(),
            scan: intersection::ScanState::default(),
            reverse_pin_face_edges: Vec::new(),
            toi_vertex: ReadbackBuffer::default(),
            toi_edge: ReadbackBuffer::default(),
            overlap_vertex: ReadbackBuffer::default(),
            overlap_edge: ReadbackBuffer::default(),
            empty_mask: ppf_cts_compute::Buffer::none(),
            vertices,
            surface_vertices,
            faces,
            edges,
            assembled: 0,
            assembled_collision_mesh: 0,
            collider_face_tree: Tree::default(),
            collider_edge_tree: Tree::default(),
            collider_point_query: ppf_cts_compute::Buffer::none(),
            collider_vertices,
            collider_vertex: ppf_cts_compute::Buffer::none(),
            collider_prop: ppf_cts_compute::Buffer::none(),
            collider_face: ppf_cts_compute::Buffer::none(),
            collider_edge: ppf_cts_compute::Buffer::none(),
            collider_face_prop: ppf_cts_compute::Buffer::none(),
            collider_edge_prop: ppf_cts_compute::Buffer::none(),
            collider_vertex_param: ppf_cts_compute::Buffer::none(),
            collider_face_param: ppf_cts_compute::Buffer::none(),
            collider_edge_param: ppf_cts_compute::Buffer::none(),
            collider_faces,
            collider_edges,
        };
        // EVERY QUERY BOX IS A DEVICE ALLOCATION AND NONE OF THEM CARRIES A
        // MIRROR: each is written by a query kernel and read by a walk that
        // takes a handle.
        live.edge_query
            .size(device, edges, AllocLabel("contact.edge_query"))?;
        live.scan_edge_query
            .size(device, edges, AllocLabel("contact.scan_edge_query"))?;
        live.scan_vertex_query
            .size(device, surface_vertices, AllocLabel("contact.scan_vertex_query"))?;
        // ONE ALLOCATION OF THE WIDEST ELEMENT COUNT, reused by all five
        // centroid passes; each takes the prefix its own pass writes, which is
        // what `span` is for.
        // THE SAND INPUTS, staged once. A scene with no grain gets zeros, which
        // is what every grain branch in the point-point visitor reads as false.
        {
            let vertices = data.vertex.curr.size as usize;
            live.grain_inv_inertia
                .size(device, vertices, AllocLabel("contact.grain_inv_inertia"))?;
            let inertia = (data.grain_inv_inertia.size as usize).min(vertices);
            if inertia > 0 {
                live.grain_inv_inertia.at()[..inertia].copy_from_slice(
                    std::slice::from_raw_parts(data.grain_inv_inertia.data, inertia),
                );
            }
            live.grain_inv_inertia.upload(device)?;
            live.grains = (0..inertia)
                .filter(|i| live.grain_inv_inertia.host()[*i] > 0.0)
                .count();
        }
        live.cx.size(device, widest, AllocLabel("contact.cx"))?;
        live.cy.size(device, widest, AllocLabel("contact.cy"))?;
        live.cz.size(device, widest, AllocLabel("contact.cz"))?;
        live.point_query
            .size(device, surface_vertices, AllocLabel("contact.point_query"))?;
        // THE CCD LINE SEARCH'S TWO OUTPUT ARRAYS AND THEIR REPORTS. The
        // vertex-space pair is as wide as the wider of the two index spaces
        // that write it, for the reason the field states.
        let ccd_vertex_slots = surface_vertices.max(collider_vertices);
        live.toi_vertex
            .size(device, ccd_vertex_slots, AllocLabel("contact.toi_vertex"))?;
        live.toi_edge
            .size(device, edges, AllocLabel("contact.toi_edge"))?;
        live.overlap_vertex.size(
            device,
            ccd::OVERLAP_WORDS * ccd_vertex_slots,
            AllocLabel("contact.overlap_vertex"),
        )?;
        live.overlap_edge.size(
            device,
            ccd::OVERLAP_WORDS * edges,
            AllocLabel("contact.overlap_edge"),
        )?;
        live.empty_mask
            .size(device, 0, AllocLabel("contact.empty_mask"))?;
        live.collider_point_query.size(
            device,
            collider_vertices,
            AllocLabel("contact.collider_point_query"),
        )?;
        live.build_collider(device, data)?;
        Ok(live)
    }

    /// Build the static collision mesh's two trees and its query boxes.
    ///
    /// ONCE, at `initialize()`, because the collider has one pose:
    /// `update_constraint` deliberately does not re-upload the mesh, so there
    /// is no later pose for a rebuild to track.
    /// The leaves are bounded with the collider's own start and end set to that
    /// one pose, which is the extrapolation-free form of the swept box.
    ///
    /// # Safety
    /// `data` must address a live `DataSet`.
    unsafe fn build_collider<D: Device>(&mut self, device: &mut D, data: &DataSet) -> FatalResult<()> {
        // THROUGH `stage_static`, WHICH IS THE GUARD. A scene with no collider
        // mesh leaves `data.constraint.mesh.vertex.data` NULL with a size of
        // zero, and `slice::from_raw_parts` is undefined behavior on a null
        // pointer even at length zero. Rust's debug precondition check traps
        // it and the panic is NON-UNWINDING, so it aborts the whole test
        // binary rather than failing one case. These two arrays are the
        // collider's own and rest-pose static exactly like the seven below, so
        // they take the same helper rather than a second spelling of the same
        // size-then-write.
        // Safety: the collider mesh holds `collider_vertices` position triples
        // and one prop per collider vertex.
        stage_static(device, &mut self.collider_vertex,
                     data.constraint.mesh.vertex.data as *const f32,
                     3 * self.collider_vertices, "contact.collider_vertex")?;
        stage_static(device, &mut self.collider_prop,
                     data.constraint.mesh.prop.vertex.data,
                     data.constraint.mesh.prop.vertex.size as usize,
                     "contact.collider_prop")?;
        // The rest of the collider's static arrays, written once. Safety: each
        // pointer addresses its own array in the live collider mesh.
        let m = &data.constraint.mesh;
        stage_static(device, &mut self.collider_face,
                     m.face.data as *const u32, 3 * m.face.size as usize, "contact.collider_face")?;
        stage_static(device, &mut self.collider_edge,
                     m.edge.data as *const u32, 2 * m.edge.size as usize, "contact.collider_edge")?;
        stage_static(device, &mut self.collider_face_prop,
                     m.prop.face.data, m.prop.face.size as usize, "contact.collider_face_prop")?;
        stage_static(device, &mut self.collider_edge_prop,
                     m.prop.edge.data, m.prop.edge.size as usize, "contact.collider_edge_prop")?;
        stage_static(device, &mut self.collider_vertex_param,
                     m.param_arrays.vertex.data, m.param_arrays.vertex.size as usize,
                     "contact.collider_vertex_param")?;
        stage_static(device, &mut self.collider_face_param,
                     m.param_arrays.face.data, m.param_arrays.face.size as usize,
                     "contact.collider_face_param")?;
        stage_static(device, &mut self.collider_edge_param,
                     m.param_arrays.edge.data, m.param_arrays.edge.size as usize,
                     "contact.collider_edge_param")?;
        let vertex = self.collider_vertex.handle();
        let face = self.collider_face.handle();
        let edge = self.collider_edge.handle();
        if self.collider_faces > 0 {
            let count = self.collider_faces;
            let centroid = FaceCentroidArgs {
                vert: vertex,
                face: face,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                // The index space the element's slots may name, checked by the
                // entry before it reads a position. Metal returns 0.0 for an
                // out-of-bounds read rather than faulting, so a corrupt index
                // list would be a plausible centroid without this.
                vertex_count: self.collider_vertices as u32,
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.collider.face_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.collider_faces,
                &mut self.collider_face_tree,
            )?;
            let pose = vertex;
            lbvh::refresh_face_leaves(
                device,
                &mut self.collider_face_tree,
                pose,
                pose,
                1.0,
                face,
                self.collider_face_prop.handle(),
                self.collider_face_param.handle(),
            )?;
            lbvh::propagate(device, &mut self.collider_face_tree)?;
        }
        if self.collider_edges > 0 {
            let count = self.collider_edges;
            let centroid = EdgeCentroidArgs {
                vert: vertex,
                edge: edge,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                // The index space the element's slots may name, checked by the
                // entry before it reads a position. Metal returns 0.0 for an
                // out-of-bounds read rather than faulting, so a corrupt index
                // list would be a plausible centroid without this.
                vertex_count: self.collider_vertices as u32,
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.collider.edge_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.collider_edges,
                &mut self.collider_edge_tree,
            )?;
            let pose = vertex;
            lbvh::refresh_edge_leaves(
                device,
                &mut self.collider_edge_tree,
                pose,
                pose,
                1.0,
                edge,
                self.collider_edge_prop.handle(),
                self.collider_edge_param.handle(),
            )?;
            lbvh::propagate(device, &mut self.collider_edge_tree)?;
        }
        if self.collider_vertices > 0 {
            // A collider vertex walks the DYNAMIC face tree with the same
            // point box a dynamic vertex uses, read off the collider's own
            // materials. No collision window applies: a window masks a
            // primitive of the solved mesh, and the collider carries none.
            let count = self.collider_vertices;
            let query = AabbPointContactQueryArgs {
                x: vertex,
                prop: self.collider_prop.handle(),
                params: self.collider_vertex_param.handle(),
                out: self.collider_point_query.handle(),
                count: count as u32,
                seam_arena_count: 0,
            };
            device.launch("contact.collider.point_query", &query, count as u32)?;
        }
        Ok(())
    }

    /// Rebuild the three trees over the current pose.
    ///
    /// Called once per step: the Morton order is recomputed from the current
    /// positions, so the tree's topology tracks the geometry rather than the
    /// pose it was authored in.
    ///
    /// # Safety
    /// `data` must address a live `DataSet` and `positions` its `3 * vertices`
    /// position components.
    pub unsafe fn rebuild_trees<D: Device>(
        &mut self,
        device: &mut D,
        data: &DataSet,
        mesh: MeshRefs,
        positions: ppf_cts_compute::Handle,
        windows: Windows,
    ) -> FatalResult<()> {
        let face = mesh.face;
        let edge = mesh.edge;
        if self.faces > 0 {
            let count = self.faces;
            let centroid = FaceCentroidArgs {
                vert: positions,
                face: face,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                // The index space the element's slots may name, checked by the
                // entry before it reads a position. Metal returns 0.0 for an
                // out-of-bounds read rather than faulting, so a corrupt index
                // list would be a plausible centroid without this.
                vertex_count: self.vertices as u32,
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.face_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.faces,
                &mut self.face_tree,
            )?;
        }
        if self.edges > 0 {
            let count = self.edges;
            let centroid = EdgeCentroidArgs {
                vert: positions,
                edge: edge,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                // The index space the element's slots may name, checked by the
                // entry before it reads a position. Metal returns 0.0 for an
                // out-of-bounds read rather than faulting, so a corrupt index
                // list would be a plausible centroid without this.
                vertex_count: self.vertices as u32,
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.edge_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.edges,
                &mut self.edge_tree,
            )?;
        }
        if self.surface_vertices > 0 {
            let count = self.surface_vertices;
            let centroid = VertexCentroidArgs {
                vert: positions,
                cx: self.cx.span(0, count),
                cy: self.cy.span(0, count),
                cz: self.cz.span(0, count),
                count: count as u32,
                seam_arena_count: 0,
};
            device.launch("contact.vertex_centroid", &centroid, count as u32)?;
            // NO MIRRORS. `build_tree` reduces the bounds, forms the Morton
            // codes, sorts and builds ENTIRELY on the device, taking `cx`,
            // `cy` and `cz` by handle and span; nothing reads their host
            // copies. These three downloads outlived the host tree build they
            // were named for, and on `drape` at 40 frames they were 524 calls
            // and 486.1 MB EACH.
            build_tree(
                device,
                &mut self.cx,
                &mut self.cy,
                &mut self.cz,
                &mut self.morton,
                &mut self.tree_build,
                self.surface_vertices,
                &mut self.vertex_tree,
            )?;
        }
        self.refresh_leaves(device, data, mesh, positions, positions, 1.0, windows)
    }

    /// Scale-invariant SAH mass of the three trees:
    /// `sum(area(internal node)) / area(root)` averaged over the internal
    /// nodes of all non-trivial trees, weighted by each tree's internal-node
    /// count. A fresh Morton tree sits at its own baseline; a refit over a
    /// stale ordering lets sibling boxes overlap and grows this number.
    ///
    /// # Safety
    /// `device` must be the device owning the trees.
    pub unsafe fn tree_quality<D: Device>(&mut self, device: &mut D) -> FatalResult<f64> {
        let mut parts: Vec<(ppf_cts_compute::Handle, ppf_cts_compute::Handle, u32, u32, u32, u32, u32)> =
            Vec::new();
        let mut total: u32 = 0;
        for (leaves, tree) in [
            (self.faces, &mut self.face_tree),
            (self.edges, &mut self.edge_tree),
            (self.surface_vertices, &mut self.vertex_tree),
        ] {
            let leaves = leaves as u32;
            if leaves < 2 || tree.node_count <= leaves || tree.root >= tree.node_count {
                continue;
            }
            let internal = tree.node_count - leaves;
            parts.push((
                tree.node.handle(), tree.aabb.handle(), leaves, tree.node_count,
                tree.root, total, internal,
            ));
            total = total
                .checked_add(internal)
                .ok_or_else(|| Fatal::invariant("contact tree quality word count overflow"))?;
        }
        if total == 0 {
            return Ok(1.0);
        }
        self.quality_words
            .size(device, total as usize, AllocLabel("contact.tree_quality"))?;
        self.quality_fold.size_sum(device, total)?;
        let spans: Vec<(u32, ppf_cts_compute::Handle)> = parts
            .iter()
            .map(|&(_, _, _, _, _, offset, internal)| {
                (internal, self.quality_words.span(offset as usize, internal as usize))
            })
            .collect();
        let fold = &self.quality_fold;
        device.run("contact.tree_quality", |encoder| {
            for (&(nodes, aabb, leaf_count, node_count, root, _, internal), &(_, out)) in
                parts.iter().zip(spans.iter())
            {
                let args = AabbQualityArgs {
                    nodes,
                    aabb,
                    leaf_count,
                    node_count,
                    root,
                    out,
                    count: internal,
                    seam_arena_count: 0,
                };
                // Safety: the record names buffers owned by this Contact,
                // borrowed for the whole call; each thread writes its own word.
                unsafe { encoder.elements(&args, internal)? };
            }
            // Safety: the kernel above wrote every word of the span.
            unsafe { fold.encode_sum(encoder, self.quality_words.handle(), total) }
        })?;
        let sum = self.quality_fold.read_sum(device)?;
        Ok(sum as f64 / 1048576.0 / f64::from(total))
    }

    /// Keep the three trees useful across steps with the cheapest of refit and
    /// rebuild.
    ///
    /// A refit preserves the Morton order the tree was built with. Small
    /// deformation and rigid motion keep that order nearly optimal and a refit
    /// costs a fraction of a rebuild; once the geometry moves far enough, the
    /// fixed order leaves internal boxes enclosing unrelated primitives and
    /// every query pays for it. The policy measures the actual tree quality
    /// after the refit (normalized internal surface-area mass) and rebuilds
    /// when it exceeds the fresh-build baseline by the configured ratio.
    /// `PPF_BVH_REBUILD_EACH_STEP=1` forces rebuild every step (diagnostic),
    /// `PPF_BVH_ADAPTIVE=0` restores the unconditional refit, and
    /// `PPF_BVH_QUALITY_THRESHOLD` overrides the ratio (default 1.15).
    ///
    /// # Safety
    /// As [`Contact::refresh_leaves`].
    pub unsafe fn maintain_trees<D: Device>(
        &mut self,
        device: &mut D,
        data: &DataSet,
        mesh: MeshRefs,
        positions: ppf_cts_compute::Handle,
        windows: Windows,
    ) -> FatalResult<bool> {
        #[derive(Clone, Copy, PartialEq)]
        enum Policy {
            Adaptive,
            AlwaysRebuild,
            AlwaysRefit,
        }
        static CONFIG: std::sync::OnceLock<(Policy, f64, bool)> = std::sync::OnceLock::new();
        let (policy, threshold, receipt) = *CONFIG.get_or_init(|| {
            let always = std::env::var_os("PPF_BVH_REBUILD_EACH_STEP")
                .is_some_and(|value| value == "1");
            let off = std::env::var_os("PPF_BVH_ADAPTIVE")
                .is_some_and(|value| value == "0");
            let threshold = std::env::var("PPF_BVH_QUALITY_THRESHOLD")
                .ok()
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|value| value.is_finite() && *value > 1.0)
                .unwrap_or(1.15);
            let receipt = std::env::var_os("PPF_BVH_QUALITY_RECEIPT")
                .is_some_and(|value| value == "1");
            let policy = if always {
                Policy::AlwaysRebuild
            } else if off {
                Policy::AlwaysRefit
            } else {
                Policy::Adaptive
            };
            (policy, threshold, receipt)
        });
        if policy == Policy::AlwaysRebuild {
            self.rebuild_trees(device, data, mesh, positions, windows)?;
            self.quality_baseline = self.tree_quality(device)?;
            return Ok(true);
        }
        self.refresh_leaves(device, data, mesh, positions, positions, 1.0, windows)?;
        if policy == Policy::AlwaysRefit {
            return Ok(false);
        }
        let quality = self.tree_quality(device)?;
        let baseline = self.quality_baseline;
        if !(baseline > 0.0) {
            self.quality_baseline = quality;
            if receipt {
                eprintln!(
                    "BVH_QUALITY quality={quality:.6} baseline={quality:.6} ratio=1.000000 rebuild=false initial=true"
                );
            }
            return Ok(false);
        }
        let ratio = quality / baseline;
        if ratio > threshold {
            self.rebuild_trees(device, data, mesh, positions, windows)?;
            let fresh = self.tree_quality(device)?;
            self.quality_baseline = fresh;
            if receipt {
                eprintln!(
                    "BVH_QUALITY quality={quality:.6} baseline={baseline:.6} ratio={ratio:.6} rebuild=true fresh={fresh:.6}"
                );
            }
            return Ok(true);
        }
        if receipt {
            eprintln!(
                "BVH_QUALITY quality={quality:.6} baseline={baseline:.6} ratio={ratio:.6} rebuild=false"
            );
        }
        Ok(false)
    }

    /// Refresh every leaf box against a swept motion, re-merge, and apply the
    /// collision windows.
    ///
    /// # Safety
    /// `data` must be live and both position arrays `3 * vertices` long.
    pub unsafe fn refresh_leaves<D: Device>(
        &mut self,
        device: &mut D,
        _data: &DataSet,
        mesh: MeshRefs,
        x0: ppf_cts_compute::Handle,
        x1: ppf_cts_compute::Handle,
        extrapolate: f32,
        windows: Windows,
    ) -> FatalResult<()> {
        static MERGE_REFIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Wave 1 W1-D (AGG-04): the three-sibling refit kernel already exists
        // in the CPU kernel library; enable it on the host backend by default
        // (PPF_CPU_CONTACT_MERGE_REFIT=0 escapes). CUDA keeps its opt-in gate.
        let merge_requested = (device.info().backend == "host"
            && !std::env::var_os("PPF_CPU_CONTACT_MERGE_REFIT").is_some_and(|v| v == "0"))
            || (cfg!(cuda_backend)
                && *MERGE_REFIT.get_or_init(|| {
                    std::env::var_os("PPF_CUDA_CONTACT_MERGE_REFIT")
                        .is_some_and(|value| value == "1")
                }));
        let merge_refit = merge_requested
            && !device.missing().contains(&super::kernels::id::AABB_REFIT_MERGE_THREE);
        let mut ops: Vec<lbvh::RefitOp> = Vec::new();
        let face = mesh.face;
        let edge = mesh.edge;
        // The two poses are the same length for every leaf builder: three
        // position components per vertex over the whole solved array, which is
        // what the shared bodies index by the primitive's own vertex ids.
        let start = x0;
        let finish = x1;
        if self.faces > 0 {
            lbvh::plan_face_leaves(
                &mut ops,
                &mut self.face_tree,
                start,
                finish,
                extrapolate,
                face,
                mesh.face_prop,
                mesh.face_param,
            );
            plan_leaf_active(&mut ops, &mut self.face_tree, windows.face);
            if !merge_refit {
                lbvh::plan_propagate(&mut ops, &mut self.face_tree);
            }
        }
        if self.edges > 0 {
            lbvh::plan_edge_leaves(
                &mut ops,
                &mut self.edge_tree,
                start,
                finish,
                extrapolate,
                edge,
                mesh.edge_prop,
                mesh.edge_param,
            );
            plan_leaf_active(&mut ops, &mut self.edge_tree, windows.edge);
            if !merge_refit {
                lbvh::plan_propagate(&mut ops, &mut self.edge_tree);
            }
        }
        if self.surface_vertices > 0 {
            lbvh::plan_vertex_leaves(
                &mut ops,
                &mut self.vertex_tree,
                start,
                finish,
                extrapolate,
                mesh.vertex_prop,
                mesh.vertex_param,
            );
            plan_leaf_active(&mut ops, &mut self.vertex_tree, windows.vertex);
            if !merge_refit {
                lbvh::plan_propagate(&mut ops, &mut self.vertex_tree);
            }
        }
        if merge_refit {
            lbvh::plan_refit_merge_siblings(&mut ops, [
                &mut self.face_tree, &mut self.edge_tree, &mut self.vertex_tree,
            ]);
        }
        if !ops.is_empty() {
            let label = if merge_refit { "contact.refit.merged" } else { "contact.refit" };
            device.run(label, |encoder| {
                for op in ops { op(encoder)?; }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// One Newton iteration's contact assembly.
    ///
    /// `reference` is the ELASTIC SNAPSHOT the dynamic stiffness reads, which is
    /// `tmp_fixed` and never the matrix being written. `force` and `fixed` are
    /// the accumulators, and `self.matrix` takes every block the fixed pattern
    /// has no slot for.
    ///
    /// # Safety
    /// `data` and `param` must be live and every slice sized for the scene.
    #[allow(clippy::too_many_arguments)]
    /// Query boxes must be prepared for `x` and the current materials and
    /// windows. Neither assembly pass modifies those inputs or query boxes.
    pub unsafe fn assemble_prepared<D: Device>(
        &mut self,
        device: &mut D,
        data: &DataSet,
        mesh: MeshRefs,
        param: *const ParamSet,
        assembly_dt: f32,
        x0: ppf_cts_compute::Handle,
        x: ppf_cts_compute::Handle,
        reference: &mut FixedCsr<'_>,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        _staging: &mut super::state::PushStaging,
        grain_omega: ppf_cts_compute::Handle,
        // THE THREE PER-VERTEX FRICTION ACCUMULATORS, owned by `SolverState`.
        // Held here they did not exist under `disable-contact`, which is the
        // one thing that gate must not decide: the analytic colliders assemble
        // outside it, so a grain on a floor has spin to integrate either way.
        grain_torque: ppf_cts_compute::Handle,
        grain_stiffness: ppf_cts_compute::Handle,
        grain_normal: ppf_cts_compute::Handle,
        // A COPY OF THE FORCE VECTOR TAKEN BEFORE THIS PASS. See
        // `NarrowPhaseInputs::residual`.
        residual: ppf_cts_compute::Handle,
        statistics: StatisticsRefs,
        memory: Option<FrictionMemoryRefs>,
        diagonal: ppf_cts_compute::Handle,
    ) -> FatalResult<()> {
        self.rigid_batch_toi = None;
        self.matrix.start_rebuild();
        self.assembled = 0;
        self.assembled_device.size(device, 4, AllocLabel("contact.assembled"))?;
        device.fill_zero(self.assembled_device.handle(), 4 * std::mem::size_of::<u32>())?;
        // THE SAND ACCUMULATORS ARE ZEROED EACH ITERATION, not each step. A
        // grain's simultaneous contacts must SUM within one iteration, which is
        // what the fold below does, and the post-solve integrate consumes the
        // converged sums once. The clear is gated on the grain count, so a
        // scene with no grain launches nothing.
        if self.grains > 0 {
            // ZEROED ON THE DEVICE, each Newton iteration, because that is
            // where they are written now. A grain's simultaneous contacts must
            // SUM within one iteration and the post-solve integrate consumes
            // the converged sums once, which is why this is per iteration and
            // not per step.
            device.fill_zero(grain_torque, 3 * self.vertices * 4)?;
            device.fill_zero(grain_stiffness, self.vertices * 4)?;
            device.fill_zero(grain_normal, 3 * self.vertices * 4)?;
        }
        let inputs =
            self.narrow_phase_inputs(
                data, mesh, param, assembly_dt, x0, x, reference, grain_omega,
                grain_torque, grain_stiffness, grain_normal, residual, statistics, memory,
            );
        let queries = (self.point_query.handle(), self.edge_query.handle());
        #[cfg(feature = "cpu")]
        let queries = if super::rigid_query_cull::enabled() {
            let filtered = if mesh.start_link.present == 0 && self.grains == 0 {
                unsafe {
                    self.rigid_query_cull.prepare(
                        device, data, mesh, [&mut self.vertex_tree, &mut self.edge_tree, &mut self.face_tree],
                        &self.point_query, &self.edge_query,
                    )?
                }
            } else {
                None
            };
            filtered.unwrap_or_else(|| {
                super::rigid_query_cull::trace_fallback();
                queries
            })
        } else {
            queries
        };
        let profile = std::env::var_os("PPF_PROFILE_CONTACT_FAMILIES").is_some_and(|v| v == "1");
        let mut elapsed = [std::time::Duration::ZERO; Kind::ORDER.len()];
        // Settle every family before any embed. The cull and query boxes
        // are unchanged across retries, and no solver state needs restoring.
        let found = loop {
            self.pairs.start(device)?;
            for kind in Kind::ORDER {
                let started = profile.then(std::time::Instant::now);
                self.list_pairs(device, kind, &inputs, queries)?;
                if let Some(t) = started {
                    elapsed[kind as usize] += t.elapsed();
                }
            }
            if let Some(found) = self.pairs.settle(device, PairLists::MOST)? {
                break found;
            }
        };
        self.embed_pairs(device, &inputs, fixed, force, found, profile.then_some(&mut elapsed))?;
        if profile {
            super::log::mark("advance", "profile_self_pf", elapsed[Kind::PointFace as usize]);
            super::log::mark("advance", "profile_self_pe", elapsed[Kind::PointEdge as usize]);
            super::log::mark("advance", "profile_self_pp", elapsed[Kind::PointPoint as usize]);
            super::log::mark("advance", "profile_self_ee", elapsed[Kind::EdgeEdge as usize]);
        }
        if let Some(memory) = inputs.memory {
            self.embed_frozen_mesh_friction(device, &inputs, &memory, fixed, force, diagonal)?;
        }
        self.assembled_device.download(device)?;
        self.assembled = self.assembled_device.host().iter().map(|&count| u64::from(count)).sum();
        self.matrix.finalize();
        // BOTH FILL IN PLACE, reusing the allocations these two fields already
        // hold. This runs once per Newton step, so a form that returned fresh
        // values would allocate seven device buffers per step and, with no
        // `Drop` on a buffer, abandon the previous seven rather than free them.
        self.matrix.to_flat_into(device, &mut self.flat)?;
        self.flat.transpose_into(device, &mut self.transpose)?;
        Ok(())
    }

    /// Route the upstream frozen pairs into the same operator as Bone's
    /// pair embeds, including cross-element Hessian blocks outside fixed CSR.
    unsafe fn embed_frozen_mesh_friction<D: Device>(
        &mut self,
        device: &mut D,
        a: &NarrowPhaseInputs,
        memory: &FrictionMemoryRefs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        diagonal: ppf_cts_compute::Handle,
    ) -> FatalResult<()> {
        let entries = memory.frozen_capacity as usize;
        if entries == 0 {
            return Ok(());
        }
        let (_, _, values, _) = fixed.device_push_refs();
        let mut first = 0;
        while first < entries {
            let batch = self.matrix.staging_batch(entries - first, BLOCKS_PER_PAIR)?;
            let capacity = BLOCKS_PER_PAIR * batch;
            self.matrix.reserve_device_staging(device, capacity)?;
            let staging = self.matrix.device_staging(device, capacity)?;
            super::friction_memory::launch_frozen_batch(
                device, memory, a.x0, a.x, a.friction_eps,
                (a.fixed_index, a.fixed_offset, values, a.row_count), force, diagonal,
                &staging, first as u32, batch as u32,
            )?;
            self.matrix.take_device_staged(device, capacity)?;
            first += batch;
        }
        Ok(())
    }

    /// The vertex and edge query boxes at the Newton iterate.
    ///
    /// ONE DEFINITION FOR BOTH ASSEMBLIES, because the collision-mesh pass walks
    /// the same dynamic-side boxes the self-contact pass does. Built at the
    /// Newton iterate and inflated by the same margin the leaves carry.
    ///
    /// # Safety
    /// `data` must be live and `x` its `3 * vertices` position components.
    /// Prepare iterate boxes for both assembly passes. Swept CCD boxes are
    /// separate and cannot satisfy this preparation.
    pub unsafe fn refresh_contact_queries<D: Device>(
        &mut self,
        device: &mut D,
        _data: &DataSet,
        mesh: MeshRefs,
        x: ppf_cts_compute::Handle,
        windows: Windows,
    ) -> FatalResult<()> {
        if self.surface_vertices > 0 {
            let count = self.surface_vertices;
            // WHICH OF THE TWO ENTRIES, and it is the DRIVER's decision. A
            // scene that authored no collision window has no mask to read, and
            // a record field is a handle with no spelling for absent, so the
            // pair exists and this picks. The two share one body.
            let x = x;
            let prop = mesh.vertex_prop;
            let params = mesh.vertex_param;
            match windows.vertex {
                Some(mask) => {
                    let query = AabbPointContactQueryMaskedArgs {
                        x,
                        prop,
                        params,
                        active: mask,
                        out: self.point_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.point_query", &query, count as u32)?;
                }
                None => {
                    let query = AabbPointContactQueryArgs {
                        x,
                        prop,
                        params,
                        out: self.point_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.point_query", &query, count as u32)?;
                }
            }
        }
        if self.edges > 0 {
            let count = self.edges;
            let x = x;
            let edge = mesh.edge;
            let prop = mesh.edge_prop;
            let params = mesh.edge_param;
            match windows.edge {
                Some(mask) => {
                    let query = AabbEdgeContactQueryMaskedArgs {
                        x,
                        edge,
                        prop,
                        params,
                        active: mask,
                        out: self.edge_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.edge_query", &query, count as u32)?;
                }
                None => {
                    let query = AabbEdgeContactQueryArgs {
                        x,
                        edge,
                        prop,
                        params,
                        out: self.edge_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.edge_query", &query, count as u32)?;
                }
            }
        }
        Ok(())
    }

    /// List geometry only. Query handles may be the CPU rigid-cull masks.
    ///
    /// # Safety
    /// The handles and query boxes must stay live throughout the walk.
    unsafe fn list_pairs<D: Device>(
        &mut self,
        device: &mut D,
        kind: Kind,
        inputs: &NarrowPhaseInputs,
        queries: (ppf_cts_compute::Handle, ppf_cts_compute::Handle),
    ) -> FatalResult<()> {
        // Safety: the caller's.
        match kind {
            Kind::PointFace => unsafe { self.list_point_face(device, inputs, queries.0) },
            Kind::PointEdge => unsafe { self.list_point_edge(device, inputs, queries.0) },
            Kind::PointPoint => unsafe { self.list_point_point(device, inputs, queries.0) },
            Kind::EdgeEdge => unsafe { self.list_edge_edge(device, inputs, queries.1) },
        }
    }

    /// Embed the listed pairs of the four kinds, one thread a pair.
    ///
    /// ONE RESERVE FOR ALL OF THEM, read back once, unless it does not fit in
    /// one allocation (`DynCsrMat::staging_batch`): then a reserve serves the
    /// pairs it holds, is read back, and the next one opens. The blocks need
    /// real dynamic slots: a point-face or an edge-edge pair couples vertices
    /// of two elements, which the fixed pattern does not hold.
    ///
    /// # Safety
    /// Every handle `inputs` names must outlive the dispatches.
    unsafe fn embed_pairs<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        found: [usize; Kind::ORDER.len()],
        mut profile: Option<&mut [std::time::Duration; Kind::ORDER.len()]>,
    ) -> FatalResult<()> {
        let mut left: usize = found.iter().sum();
        // The open reserve and the pairs it still takes.
        let mut open: Option<(DeviceStaging, usize)> = None;
        for kind in Kind::ORDER {
            let started = profile.is_some().then(std::time::Instant::now);
            let found = found[kind as usize];
            let mut first = 0;
            while first < found {
                if open.as_ref().is_some_and(|(_, room)| *room == 0) {
                    self.close_reserve(device, open.take())?;
                }
                if open.is_none() {
                    let room = self.matrix.staging_batch(left, BLOCKS_PER_PAIR)?;
                    let capacity = BLOCKS_PER_PAIR * room;
                    self.matrix.reserve_device_staging(device, capacity)?;
                    open = Some((self.matrix.device_staging(device, capacity)?, room));
                }
                let Some((stage, room)) = open.as_mut() else { unreachable!("opened above") };
                let count = (*room).min(found - first);
                (*room, left) = (*room - count, left - count);
                let span = PairSpan { first, count, found };
                // Safety: the caller's.
                match kind {
                    Kind::PointFace => unsafe {
                        self.embed_point_face(device, inputs, fixed, force, stage, span)
                    }?,
                    Kind::PointEdge => unsafe {
                        self.embed_point_edge(device, inputs, fixed, force, stage, span)
                    }?,
                    Kind::PointPoint => unsafe {
                        self.embed_point_point(device, inputs, fixed, force, stage, span)
                    }?,
                    Kind::EdgeEdge => unsafe {
                        self.embed_edge_edge(device, inputs, fixed, force, stage, span)
                    }?,
                }
                first += count;
            }
            if let (Some(t), Some(times)) = (started, profile.as_deref_mut()) {
                times[kind as usize] += t.elapsed();
            }
        }
        self.close_reserve(device, open)
    }

    /// Read back what the embeds staged into a reserve, if one is open.
    fn close_reserve<D: Device>(
        &mut self,
        device: &mut D,
        open: Option<(DeviceStaging, usize)>,
    ) -> FatalResult<()> {
        match open {
            Some((stage, _)) => self.matrix.take_device_staged(device, stage.capacity as usize),
            None => Ok(()),
        }
    }

    unsafe fn list_point_face<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        query: ppf_cts_compute::Handle,
    ) -> FatalResult<()> {
        let queries = self.point_query.len();
        if queries == 0 || self.face_tree.node_count == 0 {
            return Ok(());
        }
        let a = inputs;
        let (claim, pair, capacity) = self.pairs.open(device, Kind::PointFace, queries)?;
        let args = ContactPointFaceListArgs {
            x: a.x,
            face: a.face,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            face_prop: a.face_prop,
            vertex_param: a.vertex_param,
            face_param: a.face_param,
            // Only the CPU probe and cache modes use these fields. Even
            // dormant scratch handles must resolve to a bound arena.
            friction_mode: a.friction_mode,
            dyn_capacity: 0,
            dyn_row: pair,
            barrier_id: 0,
            assembled: claim,
            statistics_contact_count_size: 0,
            statistics_object_index_size: 0,
            row_count: 0,
            friction_eps: 0.0,
            dt: 0.0,
            node: self.face_tree.node.handle(),
            node_count: self.face_tree.node_count,
            tree_aabb: self.face_tree.aabb.span(0, self.face_tree.aabb.len()),
            root: self.face_tree.root,
            query,
            claim,
            pair,
            capacity,
            count: queries as u32,
            seam_arena_count: 0,
        };
        #[cfg(feature = "cpu")]
        let mode = super::ordered_geom_cache::options().pf;
        #[cfg(feature = "cpu")]
        let ran_ordered = if matches!(mode.mode, super::ordered_geom_cache::PointMode::Cache
            | super::ordered_geom_cache::PointMode::Barrier) {
            let vertices = args.vertex_prop.size;
            let linked = args.has_start_link == 0 || (matches!(args.has_start_link, 1..=3)
                && args.start_link_offset.size > vertices);
            if linked && args.count <= vertices && args.query.size == args.count
                && args.query == query
                && self.grains == 0 && device.supports_empty_claim_probe()
                && generated_ccd_tree_layout(&self.face_tree, args.face_prop.size as usize)
            {
                if let Some(bounds) = PointProbeBounds::new(
                    args.count, args.x, args.vertex_prop, args.face, 3, args.face_prop,
                    args.vertex_param, args.face_param,
                ) {
                    unsafe { self.point_pair_cache.launch(
                        device, "contact.point_face.pair_cache", &args, args.count, mode,
                        |scratch, limit, packed_root| (
                            ContactPointFaceListArgs {
                                dyn_capacity: u32::MAX - 1, dyn_row: scratch,
                                barrier_id: limit, statistics_contact_count_size: args.count,
                                statistics_object_index_size: bounds.primitives,
                                row_count: bounds.primitive_params,
                                friction_eps: f32::from_bits(bounds.vertices),
                                dt: f32::from_bits(bounds.vertex_params),
                                ..args
                            },
                            ContactPointFaceListArgs { node: scratch, node_count: u32::MAX, root: packed_root, ..args },
                        ),
                    )? }
                } else { false }
            } else { false }
        } else if mode.mode == super::ordered_geom_cache::PointMode::Empty
            && query == self.point_query.handle() && args.query == query
            && self.grains == 0 && device.supports_empty_claim_probe()
        {
            if let Some(bounds) = PointProbeBounds::new(
                args.count, args.x, args.vertex_prop, args.face, 3, args.face_prop,
                args.vertex_param, args.face_param,
            ) {
                unsafe { self.point_query_probe.launch_point_ordered(
                    device, "contact.point_face.ordered", &args, args.count,
                    |assembled| ContactPointFaceListArgs {
                        dyn_capacity: u32::MAX,
                        statistics_contact_count_size: bounds.primitives,
                        statistics_object_index_size: bounds.vertices,
                        barrier_id: bounds.vertex_params,
                        row_count: bounds.primitive_params,
                        assembled,
                        ..args
                    },
                )? }
            } else { false }
        } else { false };
        #[cfg(not(feature = "cpu"))]
        let ran_ordered = false;
        #[cfg(feature = "cpu")]
        let args = {
            let mut args = args;
            if !ran_ordered {
                // The ordinary shell query may also use the read-only witness on CPU.
                static SHELL_PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let ordinary_shell = query == self.point_query.handle()
                    && *SHELL_PROBE.get_or_init(|| std::env::var_os("PPF_CPU_SHELL_POINT_QUERY_PROBE").is_some_and(|v| v == "1"));
                let dedicated_rigid = query != self.point_query.handle()
                    && self.rigid_query_cull.prepared_pure_rigid()
                    && cpu_point_query_probe_enabled();
                if (ordinary_shell || dedicated_rigid) && self.grains == 0
                    && device.supports_empty_claim_probe()
                {
                    if let Some(bounds) = PointProbeBounds::new(
                        args.count, args.x, args.vertex_prop,
                        args.face, 3, args.face_prop,
                        args.vertex_param, args.face_param,
                    ) {
                        if let Some(masked) = unsafe { self.point_query_probe.prepare_point(
                            device, "assembly.contact.point_face.query_probe", "contact.point_face.witness",
                            args.count, query, |assembled| ContactPointFaceListArgs {
                                dyn_capacity: u32::MAX,
                                statistics_contact_count_size: bounds.primitives,
                                statistics_object_index_size: bounds.vertices,
                                barrier_id: bounds.vertex_params,
                                row_count: bounds.primitive_params,
                                assembled,
                                ..args
                            },
                        )? } {
                            args.query = masked;
                        }
                    }
                }
            }
            args
        };
        // Safety: every buffer the record names is borrowed for the whole call.
        if !ran_ordered {
            let _phase = crate::driver::phase::start("assembly.contact.point_face.list");
            unsafe { device.launch("contact.point_face.list", &args, queries as u32) }?;
        }
        Ok(())
    }

    unsafe fn list_point_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        query: ppf_cts_compute::Handle,
    ) -> FatalResult<()> {
        let queries = self.point_query.len();
        if queries == 0 || self.edge_tree.node_count == 0 {
            return Ok(());
        }
        let a = inputs;
        let (claim, pair, capacity) = self.pairs.open(device, Kind::PointEdge, queries)?;
        let record = ContactPointEdgeListArgs {
            x: a.x,
            face: a.face,
            edge: a.edge,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            edge_prop: a.edge_prop,
            vertex_param: a.vertex_param,
            edge_param: a.edge_param,
            edge_face_index: a.edge_face_index,
            edge_face_offset: a.edge_face_offset,
            has_edge_face: a.has_edge_face,
            // Only the CPU probe and cache modes use these fields. Even
            // dormant scratch handles must resolve to a bound arena.
            friction_mode: a.friction_mode,
            dyn_capacity: 0,
            dyn_row: pair,
            barrier_id: 0,
            assembled: claim,
            statistics_contact_count_size: 0,
            statistics_object_index_size: 0,
            row_count: 0,
            friction_eps: 0.0,
            dt: 0.0,
            node: self.edge_tree.node.handle(),
            node_count: self.edge_tree.node_count,
            tree_aabb: self.edge_tree.aabb.span(0, self.edge_tree.aabb.len()),
            root: self.edge_tree.root,
            query,
            claim,
            pair,
            capacity,
            count: queries as u32,
            seam_arena_count: 0,
        };
        #[cfg(feature = "cpu")]
        let mode = super::ordered_geom_cache::options().pe;
        #[cfg(feature = "cpu")]
        let ran_ordered = if matches!(mode.mode, super::ordered_geom_cache::PointMode::Cache
            | super::ordered_geom_cache::PointMode::Barrier) {
            let vertices = record.vertex_prop.size;
            let linked = record.has_start_link == 0 || (matches!(record.has_start_link, 1..=3)
                && record.start_link_offset.size > vertices);
            if linked && record.count <= vertices && record.query.size == record.count
                && record.query == query
                && self.grains == 0 && device.supports_empty_claim_probe()
                && generated_ccd_tree_layout(&self.edge_tree, record.edge_prop.size as usize)
            {
                if let Some(bounds) = PointProbeBounds::new(
                    record.count, record.x, record.vertex_prop, record.edge, 2, record.edge_prop,
                    record.vertex_param, record.edge_param,
                ) {
                    unsafe { self.point_pair_cache.launch(
                        device, "contact.point_edge.pair_cache", &record, record.count, mode,
                        |scratch, limit, packed_root| (
                            ContactPointEdgeListArgs {
                                dyn_capacity: u32::MAX - 1, dyn_row: scratch,
                                barrier_id: limit, statistics_contact_count_size: record.count,
                                statistics_object_index_size: bounds.primitives,
                                row_count: bounds.primitive_params,
                                friction_eps: f32::from_bits(bounds.vertices),
                                dt: f32::from_bits(bounds.vertex_params),
                                ..record
                            },
                            ContactPointEdgeListArgs { node: scratch, node_count: u32::MAX, root: packed_root, ..record },
                        ),
                    )? }
                } else { false }
            } else { false }
        } else if mode.mode == super::ordered_geom_cache::PointMode::Empty
            && query == self.point_query.handle() && record.query == query
            && self.grains == 0 && device.supports_empty_claim_probe()
        {
            if let Some(bounds) = PointProbeBounds::new(
                record.count, record.x, record.vertex_prop, record.edge, 2, record.edge_prop,
                record.vertex_param, record.edge_param,
            ) {
                unsafe { self.point_query_probe.launch_point_ordered(
                    device, "contact.point_edge.ordered", &record, record.count,
                    |assembled| ContactPointEdgeListArgs {
                        dyn_capacity: u32::MAX,
                        statistics_contact_count_size: bounds.primitives,
                        statistics_object_index_size: bounds.vertices,
                        barrier_id: bounds.vertex_params,
                        row_count: bounds.primitive_params,
                        assembled,
                        ..record
                    },
                )? }
            } else { false }
        } else { false };
        #[cfg(not(feature = "cpu"))]
        let ran_ordered = false;
        #[cfg(feature = "cpu")]
        let record = {
            let mut record = record;
            if !ran_ordered {
                // The ordinary shell query may also use the read-only witness on CPU.
                static SHELL_PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let ordinary_shell = query == self.point_query.handle()
                    && *SHELL_PROBE.get_or_init(|| std::env::var_os("PPF_CPU_SHELL_POINT_QUERY_PROBE").is_some_and(|v| v == "1"));
                let dedicated_rigid = query != self.point_query.handle()
                    && self.rigid_query_cull.prepared_pure_rigid()
                    && cpu_point_query_probe_enabled();
                if (ordinary_shell || dedicated_rigid) && self.grains == 0
                    && device.supports_empty_claim_probe()
                {
                    if let Some(bounds) = PointProbeBounds::new(
                        record.count, record.x, record.vertex_prop,
                        record.edge, 2, record.edge_prop,
                        record.vertex_param, record.edge_param,
                    ) {
                        if let Some(masked) = unsafe { self.point_query_probe.prepare_point(
                            device, "assembly.contact.point_edge.query_probe", "contact.point_edge.witness",
                            record.count, query, |assembled| ContactPointEdgeListArgs {
                                dyn_capacity: u32::MAX,
                                statistics_contact_count_size: bounds.primitives,
                                statistics_object_index_size: bounds.vertices,
                                barrier_id: bounds.vertex_params,
                                row_count: bounds.primitive_params,
                                assembled,
                                ..record
                            },
                        )? } {
                            record.query = masked;
                        }
                    }
                }
            }
            record
        };
        // Safety: every buffer the record names is borrowed for the whole call.
        if !ran_ordered {
            let _phase = crate::driver::phase::start("assembly.contact.point_edge.list");
            unsafe { device.launch("contact.point_edge.list", &record, queries as u32) }?;
        }
        Ok(())
    }

    unsafe fn list_point_point<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        query: ppf_cts_compute::Handle,
    ) -> FatalResult<()> {
        let queries = self.point_query.len();
        if queries == 0 || self.vertex_tree.node_count == 0 {
            return Ok(());
        }
        let a = inputs;
        let (claim, pair, capacity) = self.pairs.open(device, Kind::PointPoint, queries)?;
        #[cfg_attr(not(feature = "cpu"), allow(unused_mut))]
        let mut record = ContactPointPointListArgs {
            x: a.x,
            face: a.face,
            edge: a.edge,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            vertex_param: a.vertex_param,
            vertex_edge_index: a.vertex_edge_index,
            vertex_edge_offset: a.vertex_edge_offset,
            has_vertex_edge: a.has_vertex_edge,
            vertex_face_index: a.vertex_face_index,
            vertex_face_offset: a.vertex_face_offset,
            has_vertex_face: a.has_vertex_face,
            node: self.vertex_tree.node.handle(),
            node_count: self.vertex_tree.node_count,
            tree_aabb: self.vertex_tree.aabb.span(0, self.vertex_tree.aabb.len()),
            root: self.vertex_tree.root,
            query,
            claim,
            pair,
            capacity,
            count: queries as u32,
            seam_arena_count: 0,
        };
        #[cfg(feature = "cpu")]
        {
            static PP_PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let pp_probe_on = *PP_PROBE.get_or_init(|| {
                !std::env::var_os("PPF_CPU_PP_QUERY_PROBE")
                    .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
            });
            if pp_probe_on && a.start_link.present == 0 && self.grains == 0 {
                if let Some(masked) = unsafe { self.probe_point_point_queries_cpu(device, &record, query)? } {
                    record.query = masked;
                }
            }
        }
        // Safety: every buffer the record names is borrowed for the whole call.
        {
            let _phase = crate::driver::phase::start("assembly.contact.point_point.list");
            unsafe { device.launch("contact.point_point.list", &record, queries as u32) }?;
        }
        Ok(())
    }

    unsafe fn list_edge_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        query: ppf_cts_compute::Handle,
    ) -> FatalResult<()> {
        let queries = self.edge_query.len();
        if queries == 0 || self.edge_tree.node_count == 0 {
            return Ok(());
        }
        let a = inputs;
        let (claim, pair, capacity) = self.pairs.open(device, Kind::EdgeEdge, queries)?;
        #[cfg_attr(not(feature = "cpu"), allow(unused_mut))]
        let mut record = ContactEdgeEdgeListArgs {
            x: a.x,
            edge: a.edge,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            edge_prop: a.edge_prop,
            edge_param: a.edge_param,
            // Only the CPU probe and cache modes use these fields. Even
            // dormant scratch handles must resolve to a bound arena.
            friction_mode: a.friction_mode,
            dyn_capacity: 0,
            dyn_row: pair,
            barrier_id: 0,
            assembled: claim,
            statistics_contact_count_size: 0,
            statistics_object_index_size: 0,
            row_count: 0,
            friction_eps: 0.0,
            dt: 0.0,
            node: self.edge_tree.node.handle(),
            node_count: self.edge_tree.node_count,
            tree_aabb: self.edge_tree.aabb.span(0, self.edge_tree.aabb.len()),
            root: self.edge_tree.root,
            query,
            claim,
            pair,
            capacity,
            count: queries as u32,
            seam_arena_count: 0,
        };
        #[cfg(feature = "cpu")]
        let ee_mode = super::ordered_geom_cache::options().ee;
        #[cfg(feature = "cpu")]
        let fused_enabled = matches!(ee_mode, super::ordered_geom_cache::EdgeMode::Fused
            | super::ordered_geom_cache::EdgeMode::Takeover);
        #[cfg(feature = "cpu")]
        let ran_fused = fused_enabled && unsafe {
            self.ee_pair_cache.launch_fused(device, &record,
                self.grains == 0 && record.query.size == record.count
                    && generated_ccd_tree_layout(&self.edge_tree, queries))?
        };
        #[cfg(not(feature = "cpu"))]
        let ran_fused = false;
        #[cfg(feature = "cpu")]
        let ran_ordered_probe = {
            !ran_fused
                && ee_mode == super::ordered_geom_cache::EdgeMode::Nowait
                && query == self.edge_query.handle()
                && a.start_link.present == 0 && self.grains == 0
                && device.supports_empty_claim_probe()
                && unsafe { self.ee_query_probe.launch_ordered(device, &record)? }
        };
        #[cfg(not(feature = "cpu"))]
        let ran_ordered_probe = false;
        // When fused pair-cache declines (e.g. small query count or budget),
        // still allow the proven pure-rigid EE witness probe instead of
        // silently falling all the way back to unprobed serial traversal.
        #[cfg(feature = "cpu")]
        if ran_fused || ran_ordered_probe {
        } else if ee_mode == super::ordered_geom_cache::EdgeMode::Pairs {
            let shell_layout = self.grains == 0 && record.query.size == record.count
                && generated_ccd_tree_layout(&self.edge_tree, queries);
            if unsafe {
                self.ee_pair_cache.gather(device, &record, shell_layout, EdgePairCache::configured_limit())?
            } {
                return Ok(());
            }
        } else {
            static EE_PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let existing_probe = *EE_PROBE.get_or_init(|| std::env::var_os("PPF_CPU_EE_QUERY_PROBE").is_some_and(|v| v == "1"))
                && query != self.edge_query.handle()
                && self.rigid_query_cull.prepared_pure_rigid()
                && a.start_link.present == 0;
            static SHELL_PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let shell_probe = !fused_enabled
                && *SHELL_PROBE.get_or_init(|| std::env::var_os("PPF_CPU_SHELL_EE_QUERY_PROBE").is_some_and(|v| v == "1"))
                && query == self.edge_query.handle() && a.start_link.present == 0;
            if (existing_probe || shell_probe) && self.grains == 0
                && device.supports_empty_claim_probe()
            {
                if let Some(masked) = unsafe { self.ee_query_probe.prepare(device, &record)? } {
                    record.query = masked;
                }
            }
        }
        if !ran_fused && !ran_ordered_probe {
            let _phase = crate::driver::phase::start("assembly.contact.edge_edge.list");
            unsafe { device.launch("contact.edge_edge.list", &record, queries as u32) }?;
        }
        Ok(())
    }

    /// The point-face embed over `pairs` of the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_point_face<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        dyn_stage: &DeviceStaging,
        pairs: PairSpan,
    ) -> FatalResult<()> {
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let count = pairs.count;
        let record = embed_record!(ContactPointFacePairsArgs, a, force, out_fixed_value, dyn_stage, count;
            face: a.face,
            face_prop: a.face_prop,
            vertex_param: a.vertex_param,
            face_param: a.face_param,
            barrier_id: a.barrier_id,
            assembled: self.assembled_device.span(0, 1),
            out_overlap: self.overlap_vertex.handle(),
            pair: self.pairs.pair[Kind::PointFace as usize].span(2 * pairs.first, 2 * count),
            claim: self.pairs.claim.span(Kind::PointFace as usize, 1),
            found: pairs.found as u32,
        );
        let _phase = crate::driver::phase::start("assembly.contact.point_face.pairs");
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("contact.point_face.pairs", &record, count as u32) }?;
        Ok(())
    }

    /// The point-edge embed over `pairs` of the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_point_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        dyn_stage: &DeviceStaging,
        pairs: PairSpan,
    ) -> FatalResult<()> {
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let count = pairs.count;
        let record = embed_record!(ContactPointEdgePairsArgs, a, force, out_fixed_value, dyn_stage, count;
            face: a.face,
            edge: a.edge,
            edge_prop: a.edge_prop,
            vertex_param: a.vertex_param,
            edge_param: a.edge_param,
            edge_face_index: a.edge_face_index,
            edge_face_offset: a.edge_face_offset,
            has_edge_face: a.has_edge_face,
            barrier_id: a.barrier_id,
            assembled: self.assembled_device.span(1, 1),
            out_overlap: self.overlap_vertex.handle(),
            pair: self.pairs.pair[Kind::PointEdge as usize].span(2 * pairs.first, 2 * count),
            claim: self.pairs.claim.span(Kind::PointEdge as usize, 1),
            found: pairs.found as u32,
        );
        let _phase = crate::driver::phase::start("assembly.contact.point_edge.pairs");
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("contact.point_edge.pairs", &record, count as u32) }?;
        Ok(())
    }

    /// The point-point embed over `pairs` of the kind's list.
    /// It adds each sand grain's torque, stiffness and normal to the per-vertex
    /// arrays with atomics.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_point_point<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        dyn_stage: &DeviceStaging,
        pairs: PairSpan,
    ) -> FatalResult<()> {
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let count = pairs.count;
        let record = embed_record!(ContactPointPointPairsArgs, a, force, out_fixed_value, dyn_stage, count;
            face: a.face,
            edge: a.edge,
            vertex_param: a.vertex_param,
            vertex_edge_index: a.vertex_edge_index,
            vertex_edge_offset: a.vertex_edge_offset,
            has_vertex_edge: a.has_vertex_edge,
            vertex_face_index: a.vertex_face_index,
            vertex_face_offset: a.vertex_face_offset,
            has_vertex_face: a.has_vertex_face,
            barrier_id: a.barrier_id,
            grain_inv_inertia: a.grain_inv_inertia,
            grain_omega: a.grain_omega,
            grain_torque_vertex: a.grain_torque,
            grain_stiffness_vertex: a.grain_stiffness,
            grain_normal_vertex: a.grain_normal,
            grains_present: u32::from(self.grains > 0),
            assembled: self.assembled_device.span(3, 1),
            out_overlap: self.overlap_vertex.handle(),
            pair: self.pairs.pair[Kind::PointPoint as usize].span(2 * pairs.first, 2 * count),
            claim: self.pairs.claim.span(Kind::PointPoint as usize, 1),
            found: pairs.found as u32,
        );
        let _phase = crate::driver::phase::start("assembly.contact.point_point.pairs");
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("contact.point_point.pairs", &record, count as u32) }?;
        Ok(())
    }

    /// The edge-edge embed over `pairs` of the kind's list.
    ///
    /// # Safety
    /// Every handle the record names must outlive the dispatch.
    unsafe fn embed_edge_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &NarrowPhaseInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        dyn_stage: &DeviceStaging,
        pairs: PairSpan,
    ) -> FatalResult<()> {
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let count = pairs.count;
        let record = embed_record!(ContactEdgeEdgePairsArgs, a, force, out_fixed_value, dyn_stage, count;
            edge: a.edge,
            edge_prop: a.edge_prop,
            edge_param: a.edge_param,
            barrier_id: a.barrier_id,
            assembled: self.assembled_device.span(2, 1),
            out_overlap: self.overlap_edge.handle(),
            pair: self.pairs.pair[Kind::EdgeEdge as usize].span(2 * pairs.first, 2 * count),
            claim: self.pairs.claim.span(Kind::EdgeEdge as usize, 1),
            found: pairs.found as u32,
        );
        let _phase = crate::driver::phase::start("assembly.contact.edge_edge.pairs");
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("contact.edge_edge.pairs", &record, count as u32) }?;
        Ok(())
    }

    /// The ACCD filter over this step's candidate sweeps.
    ///
    /// Ordered vertex-space sweeps produce the ceiling for the edge sweeps.
    /// The host reads each phase's minimum and only downloads overlap
    /// records if the final time has reached zero.
    ///
    /// Returns the per-primitive times of impact folded to one minimum, and the
    /// first pair that began the step already inside its contact offset. THE
    /// CALLER MUST ASK FOR THE OVERLAP BEFORE USING THE TIME: an overlapping
    /// start returns exactly zero, and reading that as "no progress, try again"
    /// spins forever on a state that cannot resolve.
    ///
    /// # Safety
    /// `data` and `param` must be live, both position arrays `3 * vertices`
    /// long, and the leaves refreshed against this same sweep.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn line_search<D: Device>(
        &mut self, device:&mut D, data:&DataSet, mesh:MeshRefs, param:&ParamSet,
        x0:ppf_cts_compute::Handle, x1:ppf_cts_compute::Handle, windows:Windows,
    ) -> FatalResult<Filter> {
        self.line_search_with_cuts(device,data,mesh,param,x0,x1,windows,CutCapture::Disabled)
    }

    /// Keep the ordinary path free of additional pair writes. Only recoverable
    /// rigid curve trials and eligible Newton samples request attribution.
    pub(super) unsafe fn line_search_with_cuts<D: Device>(
        &mut self,
        device: &mut D,
        // NAMED AND UNREAD, as `refresh_leaves` names it: every array the six
        // sweeps touch reaches them through `mesh` or through a buffer this
        // struct owns, and the `DataSet` stays in the signature because the two
        // call sites hand it to every phase and a phase that stopped taking it
        // would be the odd one out.
        _data: &DataSet,
        mesh: MeshRefs,
        param: &ParamSet,
        x0: ppf_cts_compute::Handle,
        x1: ppf_cts_compute::Handle,
        windows: Windows,
        capture: CutCapture,
    ) -> FatalResult<Filter> {
        self.rigid_batch_toi = None;
        // Dynamic and collider sweeps share slots. Rigid-only records have
        // no pool tags, so only primitive records may coexist with colliders.
        let capture_rigid = match capture {
            CutCapture::Rigid if self.collider_vertices == 0 => 1,
            CutCapture::Primitive => 2,
            _ => 0,
        };
        let capture_local = u32::from(capture == CutCapture::Primitive);
        let max_t = param.line_search_max_t;
        let ccd_eps = param.ccd_eps;
        let mut filter = Filter::new(max_t);
        // THE VERTEX-SPACE ARRAY SERVES TWO INDEX SPACES, which is why it is
        // this wide: the collider-to-mesh pass writes at the COLLIDER vertex
        // index into the same array the three dynamic vertex sweeps write, so
        // the allocation takes the larger of the two counts. Sizing it at the
        // surface count alone is an out-of-bounds write that CUDA traps and
        // Metal silently drops, which would leave a time of impact too large.
        let vertex_slots = self.surface_vertices.max(self.collider_vertices);
        if vertex_slots == 0 && self.edges == 0 {
            return Ok(filter);
        }
        // A SCENE WITH NO COLLISION WINDOW STILL NAMES A REAL ALLOCATION. A
        // generated entry resolves every buffer it is handed BEFORE the body
        // runs, so `Handle::NONE` would trip its arena assert; the flag beside
        // it is what the body reads.
        let no_mask = self.empty_mask.handle();
        let (vertex_mask, has_vertex_mask) = match windows.vertex {
            Some(mask) => (mask, 1u32),
            None => (no_mask, 0u32),
        };
        let (edge_mask, has_edge_mask) = match windows.edge {
            Some(mask) => (mask, 1u32),
            None => (no_mask, 0u32),
        };

        let skip_covered_point_edge = mesh.covered_point_edges
            && mesh.has_edge_face != 0
            && max_t.is_finite()
            && max_t > 0.0
            && self.surface_vertices > 0
            && self.surface_vertices <= self.vertices
            && self.edges > 0
            && mesh.edge.size as usize == 2 * self.edges
            && mesh.edge_face_offset.size as usize == self.edges + 1
            && generated_ccd_tree_layout(&self.vertex_tree, self.surface_vertices)
            && generated_ccd_tree_layout(&self.edge_tree, self.edges)
            && !device.missing().contains(&super::kernels::id::CCD_STANDALONE_POINT_EDGE);
        if skip_covered_point_edge && covered_point_edge::trace() {
            eprintln!("PPF_CCD_COVERED_POINT_EDGE skipped=true queries={} edges={}",
                self.surface_vertices, self.edges);
        }

        // All these writes target CCD scratch. Keep the sweep order, since
        // the overlap record at a slot is first-writer-wins.
        self.fold.prepare(device, vertex_slots as u32)?;
        device.run("contact.line_search.vertex", |encoder| {
            // THE SEEDS, on the device. Every sweep MIN-FOLDS into its slot rather
            // than writing it, so each slot has to open at the line-search ceiling,
            // and every overlap slot has to open unflagged or a later read would
            // decode whatever the arena handed out. Metal hands out allocations
            // without zeroing and never faults on an uninitialized read.
            if vertex_slots > 0 {
                let seed = VecFillArgs {
                    array: self.toi_vertex.handle(),
                    value: max_t,
                    count: vertex_slots as u32,
                    seam_arena_count: 0,
                };
                encoder.elements(&seed, vertex_slots as u32)?;
                let words = (ccd::OVERLAP_WORDS * vertex_slots) as u32;
                let clear = VecFillU32Args {
                    array: self.overlap_vertex.handle(),
                    value: 0,
                    count: words,
                    seam_arena_count: 0,
                };
                encoder.elements(&clear, words)?;
            }
            if self.edges > 0 {
                let seed = VecFillArgs {
                    array: self.toi_edge.handle(),
                    value: max_t,
                    count: self.edges as u32,
                    seam_arena_count: 0,
                };
                encoder.elements(&seed, self.edges as u32)?;
                let words = (ccd::OVERLAP_WORDS * self.edges) as u32;
                let clear = VecFillU32Args {
                    array: self.overlap_edge.handle(),
                    value: 0,
                    count: words,
                    seam_arena_count: 0,
                };
                encoder.elements(&clear, words)?;
            }

            // THE FOUR VERTEX-SPACE SWEEPS, in a fixed order. The order reaches
            // the answer only through the min-fold, which is order-free, so it is
            // held steady for a reader rather than for the arithmetic.
            //
            // EACH IS GATED ON ITS TREE EXISTING, and the gate is a handle
            // question rather than a node-count one. An unallocated buffer carries
            // `Handle::NONE`, whose arena is `u32::MAX`, and a generated entry
            // asserts every handle's arena BEFORE the body runs, so a sweep cannot
            // be dispatched with the intention of returning early inside it.
            // `rebuild_trees` builds a tree only for a
            // primitive the scene actually has, so a faceless SAND cloud has no
            // face tree at all and the point-face sweep must not be dispatched over
            // it. The tree count is what decides, not the query count.
            if self.surface_vertices > 0 && self.faces > 0 {
                let count = self.surface_vertices as u32;
                let args = CcdPointFaceArgs {
                    x0,
                    x1,
                    face: mesh.face,
                    face_count: self.faces as u32,
                    vertex_prop: mesh.vertex_prop,
                    start_link_index: mesh.start_link.index,
                    start_link_offset: mesh.start_link.offset,
                    has_start_link: mesh.start_link.present,
                    face_prop: mesh.face_prop,
                    vertex_param: mesh.vertex_param,
                    face_param: mesh.face_param,
                    // THE REMAP TREE IS THE VERTEX TREE AND THE TRAVERSAL TREE IS
                    // THE FACE TREE, which is why this record names two node
                    // arrays: the thread's own surface vertex is remapped through
                    // the vertex tree and the query walks the face tree.
                    vertex_node: self.vertex_tree.node.handle(),
                    node: self.face_tree.node.handle(),
                    node_count: self.face_tree.node_count,
                    aabb: self.face_tree.aabb.handle(),
                    root: self.face_tree.root,
                    active: vertex_mask,
                    has_active: has_vertex_mask,
                    max_t,
                    ccd_eps,
                    out_toi: self.toi_vertex.handle(),
                    out_overlap: self.overlap_vertex.handle(),
                    capture_rigid, query_count: count,
                    count,
                    seam_arena_count: 0,
                };
                encoder.elements(&args, count)?;
            }

            // Grain-grain, over the vertex tree. A faceless SAND cloud has no
            // point-face candidate among the mesh primitives, so without this
            // nothing bounds a step that drives two grains through each other, and
            // it is exactly the scene class the guard above skips the face sweep
            // for.
            if self.surface_vertices > 0 {
                let count = self.surface_vertices as u32;
                let args = CcdPointPointArgs {
                    x0,
                    x1,
                    vertex_prop: mesh.vertex_prop,
                    start_link_index: mesh.start_link.index,
                    start_link_offset: mesh.start_link.offset,
                    has_start_link: mesh.start_link.present,
                    vertex_param: mesh.vertex_param,
                    node: self.vertex_tree.node.handle(),
                    node_count: self.vertex_tree.node_count,
                    aabb: self.vertex_tree.aabb.handle(),
                    root: self.vertex_tree.root,
                    active: vertex_mask,
                    has_active: has_vertex_mask,
                    max_t,
                    ccd_eps,
                    out_toi: self.toi_vertex.handle(),
                    out_overlap: self.overlap_vertex.handle(),
                    capture_rigid, query_count: count,
                    count,
                    seam_arena_count: 0,
                };
                encoder.elements(&args, count)?;
            }

            // Independent faceless point-edge coverage, before the vertex fold.
            // All surface points query: no edge/face membership is required, so
            // grains/isolated points cannot disappear from this missing domain.
            // Every visited edge in a certified CSR takes the visitor's
            // face-adjacency rejection. The omitted commit would MIN-fold
            // max_t into the already seeded/PF/PP-folded value and write no
            // overlap record.
            if self.surface_vertices > 0 && self.edges > 0 && !skip_covered_point_edge {
                let count=self.surface_vertices as u32;
                let args=CcdStandalonePointEdgeArgs {
                    x0,x1,edge:mesh.edge,edge_count:self.edges as u32,
                    vertex_count:self.vertices as u32,vertex_prop:mesh.vertex_prop,
                    start_link_index:mesh.start_link.index,start_link_offset:mesh.start_link.offset,
                    has_start_link:mesh.start_link.present,edge_prop:mesh.edge_prop,
                    vertex_param:mesh.vertex_param,edge_param:mesh.edge_param,
                    edge_face_offset:mesh.edge_face_offset,has_edge_face:mesh.has_edge_face,
                    vertex_node:self.vertex_tree.node.handle(),node:self.edge_tree.node.handle(),
                    node_count:self.edge_tree.node_count,aabb:self.edge_tree.aabb.handle(),
                    root:self.edge_tree.root,active:vertex_mask,has_active:has_vertex_mask,
                    max_t,ccd_eps,out_toi:self.toi_vertex.handle(),out_overlap:self.overlap_vertex.handle(),
                    capture_rigid, query_count:count,count,seam_arena_count:0,
                };
                encoder.elements(&args, count)?;
            }

            // THE COLLISION-MESH SWEEPS, after the self-contact ones, as
            // `contact::line_search` runs them. The collider has one pose, so its
            // two trees were built at `initialize()` and never refreshed. Each is
            // gated on BOTH sides' trees for the reason the self-contact ones are:
            // `build_collider` builds a tree only for a primitive the collider
            // actually has.
            if self.has_collision_mesh() {
                if self.surface_vertices > 0 && self.collider_faces > 0 {
                    let count = self.surface_vertices as u32;
                    let args = CcdCollisionPointFaceM2cArgs {
                        capture_local,
                        x0,
                        x1,
                        collider_vertex_prop: self.collider_prop.handle(),
                        collider_vertex: self.collider_vertex.handle(),
                        collider_face: self.collider_face.handle(),
                        collider_face_count: self.collider_faces as u32,
                        vertex_prop: mesh.vertex_prop,
                        start_link_index: mesh.start_link.index,
                        start_link_offset: mesh.start_link.offset,
                        has_start_link: mesh.start_link.present,
                        collider_face_prop: self.collider_face_prop.handle(),
                        vertex_param: mesh.vertex_param,
                        collider_face_param: self.collider_face_param.handle(),
                        node: self.collider_face_tree.node.handle(),
                        node_count: self.collider_face_tree.node_count,
                        aabb: self.collider_face_tree.aabb.handle(),
                        root: self.collider_face_tree.root,
                        active: vertex_mask,
                        has_active: has_vertex_mask,
                        max_t,
                        ccd_eps,
                        out_toi: self.toi_vertex.handle(),
                        out_overlap: self.overlap_vertex.handle(),
                        count,
                        seam_arena_count: 0,
                    };
                    encoder.elements(&args, count)?;
                }
                if self.collider_vertices > 0 && self.faces > 0 {
                    let count = self.collider_vertices as u32;
                    let args = CcdCollisionPointFaceC2mArgs {
                        capture_local,
                        x0,
                        x1,
                        collider_vertex: self.collider_vertex.handle(),
                        face: mesh.face,
                        face_count: self.faces as u32,
                        vertex_prop: mesh.vertex_prop,
                        start_link_index: mesh.start_link.index,
                        start_link_offset: mesh.start_link.offset,
                        has_start_link: mesh.start_link.present,
                        face_prop: mesh.face_prop,
                        collider_vertex_prop: self.collider_prop.handle(),
                        face_param: mesh.face_param,
                        collider_vertex_param: self.collider_vertex_param.handle(),
                        node: self.face_tree.node.handle(),
                        node_count: self.face_tree.node_count,
                        aabb: self.face_tree.aabb.handle(),
                        root: self.face_tree.root,
                        max_t,
                        ccd_eps,
                        out_toi: self.toi_vertex.handle(),
                        out_overlap: self.overlap_vertex.handle(),
                        count,
                        seam_arena_count: 0,
                    };
                    encoder.elements(&args, count)?;
                }
            }
            self.fold.encode_min(encoder, self.toi_vertex.handle(), vertex_slots as u32)
        })?;

        // Edges only need to search up to the earliest vertex impact. The
        // host retains that same minimum for the final filter.
        let t_vf_seed = self.fold.read_min(device, vertex_slots as u32, max_t)?;

        if self.edges > 0 {
            let count = self.edges as u32;
            self.fold.prepare(device, count)?;
            device.run("contact.line_search.edge", |encoder| {
                let args = CcdEdgeEdgeArgs {
                    x0,
                    x1,
                    edge: mesh.edge,
                    vertex_prop: mesh.vertex_prop,
                    start_link_index: mesh.start_link.index,
                    start_link_offset: mesh.start_link.offset,
                    has_start_link: mesh.start_link.present,
                    edge_prop: mesh.edge_prop,
                    edge_param: mesh.edge_param,
                    node: self.edge_tree.node.handle(),
                    node_count: self.edge_tree.node_count,
                    aabb: self.edge_tree.aabb.handle(),
                    root: self.edge_tree.root,
                    active: edge_mask,
                    has_active: has_edge_mask,
                    t_vf_seed,
                    max_t,
                    ccd_eps,
                    out_toi_ee: self.toi_edge.handle(),
                    out_overlap_ee: self.overlap_edge.handle(),
                    capture_rigid, query_count: count,
                    count,
                    seam_arena_count: 0,
                };
                encoder.elements(&args, count)?;

                if self.has_collision_mesh() && self.collider_edges > 0 {
                    let args = CcdCollisionEdgeEdgeArgs {
                        capture_local,
                        x0,
                        x1,
                        edge: mesh.edge,
                        collider_vertex_prop: self.collider_prop.handle(),
                        collider_vertex: self.collider_vertex.handle(),
                        collider_edge: self.collider_edge.handle(),
                        collider_edge_count: self.collider_edges as u32,
                        vertex_prop: mesh.vertex_prop,
                        start_link_index: mesh.start_link.index,
                        start_link_offset: mesh.start_link.offset,
                        has_start_link: mesh.start_link.present,
                        edge_prop: mesh.edge_prop,
                        collider_edge_prop: self.collider_edge_prop.handle(),
                        edge_param: mesh.edge_param,
                        collider_edge_param: self.collider_edge_param.handle(),
                        node: self.collider_edge_tree.node.handle(),
                        node_count: self.collider_edge_tree.node_count,
                        aabb: self.collider_edge_tree.aabb.handle(),
                        root: self.collider_edge_tree.root,
                        active: edge_mask,
                        has_active: has_edge_mask,
                        t_vf_seed,
                        max_t,
                        ccd_eps,
                        out_toi_ee: self.toi_edge.handle(),
                        out_overlap_ee: self.overlap_edge.handle(),
                        count,
                        seam_arena_count: 0,
                    };
                    encoder.elements(&args, count)?;
                }
                self.fold.encode_min(encoder, self.toi_edge.handle(), count)
            })?;
        }

        filter.fold_time(t_vf_seed);
        let edge_toi = self.fold.read_min(device, self.edges as u32, max_t)?;
        filter.fold_time(edge_toi);

        // THE OVERLAP REPORT IS READ ONLY WHEN THE FOLD CAME OUT AT ZERO, which
        // is what makes a per-query record array free on a healthy step. Every
        // sweep that flags a pair returns exactly zero for it, so a folded time
        // above zero cannot hide a flagged slot; the converse does not hold,
        // which is why the RECORD's own flag decides and not the time.
        if filter.time_of_impact() <= 0.0 {
            self.collect_overlap(device, vertex_slots, &mut filter)?;
        }
        if capture == CutCapture::Rigid && self.collider_vertices == 0 && self.collider_edges == 0
            && self.collider_faces == 0 && filter.time_of_impact().is_finite()
            && filter.time_of_impact() > 0.0 {
            self.rigid_batch_toi = Some(filter.time_of_impact().to_bits());
        }
        Ok(filter)
    }

    /// First query slot backing the completed CCD minimum, in vertex then edge space.
    pub(super) fn curve_reject_query<D: Device>(
        &mut self,
        device: &mut D,
        toi: f32,
    ) -> Result<Option<(&'static str, usize)>, Fault> {
        for (kind, times) in [("vertex-space", &mut self.toi_vertex), ("edge-space", &mut self.toi_edge)] {
            if !times.is_empty() {
                times.download(device)?;
                if let Some(slot) = times.host().iter().position(|&time| time == toi) {
                    return Ok(Some((kind, slot)));
                }
            }
        }
        Ok(None)
    }

    /// Read one reducing pair from the *same dispatch* that supplied this
    /// slot. No second ACCD evaluation, no inferred winner from an inherited
    /// vertex seed and no download unless recovery is actually being probed.
    pub(super) fn cut_record<D: Device>(
        &mut self, device: &mut D, query: (&str, usize),
    ) -> Result<Option<[u32; ccd::OVERLAP_WORDS]>, Fault> {
        let reports = match query.0 {
            "vertex-space" => &mut self.overlap_vertex,
            "edge-space" => &mut self.overlap_edge,
            _ => return Ok(None),
        };
        if query.1 >= reports.len()/ccd::OVERLAP_WORDS { return Ok(None); }
        let mut words = [0u32; ccd::OVERLAP_WORDS];
        let n = std::mem::size_of_val(&words);
        // SAFETY: exactly one aligned, in-bounds flat six-word record.
        let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), n) };
        device.read(reports.handle(), n*query.1, bytes)?;
        Ok(Some(words))
    }

    /// Read independently attributable reductions from the most recent rigid
    /// sweep, before another sweep or assembly overwrites its scratch. The
    /// caller owns the pure-rigid finish-mode and per-pair protection checks.
    pub(super) fn rigid_batch_cuts<D: Device>(
        &mut self, device: &mut D, mesh_toi: f32, local_primary: Option<(u32,u32)>,
    ) -> Result<(Vec<((u32,u32),f32)>, bool), Fault> {
        if self.rigid_batch_toi != Some(mesh_toi.to_bits())
            || !mesh_toi.is_finite() || !(0.0..0.001).contains(&mesh_toi) || mesh_toi == 0.0 {
            return Ok((Vec::new(),false));
        }
        self.toi_vertex.download(device)?;
        self.toi_edge.download(device)?;
        self.overlap_vertex.download(device)?;
        self.overlap_edge.download(device)?;
        let complete=local_primary.is_some_and(|p| rigid_local_unique(mesh_toi,p,
            self.toi_vertex.host(), self.overlap_vertex.host(),
            self.toi_edge.host(), self.overlap_edge.host()));
        Ok((rigid_batch_witnesses(mesh_toi,
            self.toi_vertex.host(), self.overlap_vertex.host(),
            self.toi_edge.host(), self.overlap_edge.host()),complete))
    }

    /// Zero both overlap slot arrays. Shared by the assembly and the line
    /// search, which read them under different decoders.
    ///
    /// THE ASSEMBLY CLEARS ONCE, BEFORE ITS FIRST PASS, AND THE CALLER OWNS
    /// THAT because the caller is the only code that knows which pass runs
    /// first. Putting it at the top of [`Contact::assemble`] would be correct
    /// only if the self-contact pass ran before the collision-mesh one, and it
    /// runs the other way round (the analytic and collision-mesh contacts are
    /// assembled first, so a mesh contact's friction anchor reads a residual
    /// with the normal load removed), so a clear there erases every
    /// kind 7, 8 and 9 report the collision-mesh passes have just written,
    /// before the host reads it. Every pass writes its query's slot
    /// first-writer-wins, so a clear BETWEEN two passes silently drops the
    /// earlier one's report; `rig_collider_coincident_pair` is the gate that
    /// covers it.
    pub fn clear_overlap_slots<D: Device>(&mut self, device: &mut D) -> FatalResult<()> {
        self.rigid_batch_toi = None;
        let vertex_slots = self.overlap_vertex.len() / ccd::OVERLAP_WORDS;
        if vertex_slots > 0 {
            let words = (ccd::OVERLAP_WORDS * vertex_slots) as u32;
            let clear = VecFillU32Args {
                array: self.overlap_vertex.handle(),
                value: 0,
                count: words,
                seam_arena_count: 0,
            };
            // Safety: the record names one buffer this struct owns, borrowed
            // for the whole call.
            unsafe { device.launch("contact.assembly.overlap_vertex", &clear, words)? };
        }
        if self.edges > 0 {
            let words = (ccd::OVERLAP_WORDS * self.edges) as u32;
            let clear = VecFillU32Args {
                array: self.overlap_edge.handle(),
                value: 0,
                count: words,
                seam_arena_count: 0,
            };
            // Safety: as above.
            unsafe { device.launch("contact.assembly.overlap_edge", &clear, words)? };
        }
        Ok(())
    }

    /// The first pair the ASSEMBLY found already collapsed to its contact
    /// offset, or `None`. Read after both `assemble` and
    /// `assemble_collision_mesh`, since either may have written a slot.
    ///
    /// THE LOWEST-INDEXED FLAGGED SLOT, ascending and across the vertex array
    /// before the edge one, so two runs of one scene name the same pair. A
    /// single latch taken by whichever thread arrived first, under an
    /// `atomicCAS`, would not have that property; a per-query slot needs no
    /// atomic at all, because one thread owns it.
    ///
    /// ONE WORD CROSSES PER NEWTON STEP. The device reduces both report arrays
    /// to the selected slot, and that one record is read only when a slot was
    /// selected; see [`first_assembly_overlap`].
    pub fn collect_assembly_overlap<D: Device>(
        &mut self,
        device: &mut D,
    ) -> FatalResult<Option<ccd::AssemblyOverlap>> {
        let vertex_slots = self.overlap_vertex.len() / ccd::OVERLAP_WORDS;
        first_assembly_overlap(
            device,
            &mut self.overlap_fold,
            &mut self.overlap_vertex,
            vertex_slots,
            &mut self.overlap_edge,
            self.edges,
        )
    }

    fn collect_overlap<D: Device>(
        &mut self,
        device: &mut D,
        vertex_slots: usize,
        filter: &mut Filter,
    ) -> FatalResult<()> {
        if vertex_slots > 0 {
            self.overlap_vertex.download(device)?;
            let words = self.overlap_vertex.host();
            for slot in 0..vertex_slots {
                let base = ccd::OVERLAP_WORDS * slot;
                if let Some(start) = ccd::decode_overlap(&words[base..base + ccd::OVERLAP_WORDS]) {
                    filter.record_overlap(start);
                    return Ok(());
                }
            }
        }
        if self.edges > 0 {
            self.overlap_edge.download(device)?;
            let words = self.overlap_edge.host();
            for slot in 0..self.edges {
                let base = ccd::OVERLAP_WORDS * slot;
                if let Some(start) = ccd::decode_overlap(&words[base..base + ccd::OVERLAP_WORDS]) {
                    filter.record_overlap(start);
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// The final penetration gate.
    ///
    /// # Safety
    /// `data` must be live and `positions` its `3 * vertices` components.
    pub unsafe fn check_intersection<D: Device>(
        &mut self,
        device: &mut D,
        // DataSet gives the explicit rods prefix in native edge indexing.
        data: &DataSet,
        mesh: MeshRefs,
        positions: ppf_cts_compute::Handle,
        accepted_positions: ppf_cts_compute::Handle,
        // NAMED AND UNREAD. The four walks run on the device and read the pose
        // and the per-vertex properties by handle; these two host mirrors are
        // what the host walk they replaced needed. They stay in the signature
        // because both call sites hand them over and removing a parameter is a
        // change to files this one does not own.
        _positions_host: &[f32],
        _vertex_prop_host: &[crate::data::VertexProp],
        windows: Windows,
        allow_soft_static_fe: bool,
    ) -> FatalResult<Report> {
        let (skip_edge_edge, skip_point_point) = self.zero_offset_scan_skips(device, data, mesh, positions, windows);
        let scene = intersection::Scene {
            vert: positions,
            accepted_vert: accepted_positions,
            face: mesh.face,
            edge: mesh.edge,
            face_prop: mesh.face_prop,
            edge_prop: mesh.edge_prop,
            vert_prop: mesh.vertex_prop,
            edge_param: mesh.edge_param,
            vertex_param: mesh.vertex_param,
            start_link: mesh.start_link,
            faces: self.faces,
            allow_soft_static_fe,
            rod_count: data.rod_count,
            edges: self.edges,
            surface_vertices: self.surface_vertices,
        };
        if self.edges > 0 {
            let count = self.edges;
            let vert = positions;
            let edge = mesh.edge;
            match windows.edge {
                Some(mask) => {
                    let query = AabbEdgeScanQueryMaskedArgs {
                        vert, edge,
                        active: mask,
                        out: self.scan_edge_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.scan.edge_query", &query, count as u32)?;
                }
                None => {
                    let query = AabbEdgeScanQueryArgs {
                        vert, edge,
                        out: self.scan_edge_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.scan.edge_query", &query, count as u32)?;
                }
            }
        }
        if self.surface_vertices > 0 && !skip_point_point {
            let count = self.surface_vertices;
            let vert = positions;
            let prop = mesh.vertex_prop;
            let params = mesh.vertex_param;
            match windows.vertex {
                Some(mask) => {
                    let query = AabbVertexScanQueryMaskedArgs {
                        vert, prop, params,
                        active: mask,
                        out: self.scan_vertex_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.scan.vertex_query", &query, count as u32)?;
                }
                None => {
                    let query = AabbVertexScanQueryArgs {
                        vert, prop, params,
                        out: self.scan_vertex_query.handle(),
                        count: count as u32,
                        seam_arena_count: 0,
                    };
                    device.launch("contact.scan.vertex_query", &query, count as u32)?;
                }
            }
        }
        // NO READBACK ANYWHERE IN HERE. The query boxes stay on the device
        // and so does everything the four walks read; what comes back at the
        // end is a counter, at most `capacity` records and two flag arrays.
        self.scan
            .begin(device, self.edges, self.surface_vertices)?;
        // EACH WALK IS GATED ON ITS TREE EXISTING, and the gate is a handle
        // question rather than a node-count one. An unallocated buffer carries
        // `Handle::NONE`, whose arena is `u32::MAX`, and a generated entry
        // asserts every handle's arena BEFORE the body runs, so a walk cannot
        // be dispatched with the intention of returning early inside it.
        // `rebuild_trees`
        // builds a tree only for a primitive the scene actually has, so a
        // faceless SAND cloud has no face tree and the face-edge walk must not
        // be dispatched over it.
        let edge_query = self.scan_edge_query.handle();
        let vertex_query = self.scan_vertex_query.handle();
        self.scan
            .scan_face_edge(device, &scene, &mut self.face_tree, edge_query)?;
        if skip_edge_edge {
            let _phase = super::phase::start("intersection.edge_edge.zero_offset_skip");
        } else {
            self.scan.scan_edge_edge(device, &scene, &mut self.edge_tree, edge_query)?;
        }
        if skip_point_point {
            let _phase = super::phase::start("intersection.point_point.zero_offset_skip");
        } else {
            self.scan.scan_point_point(device, &scene, &mut self.vertex_tree, vertex_query)?;
        }
        // A DYNAMIC EDGE THROUGH THE STATIC COLLISION MESH. The collider is a
        // rest-pose pool outside the solved namespace, so the pair is
        // inter-object by construction and the dynamic edge alone decides
        // whether the crossing is tolerated.
        if self.collider_faces > 0 {
            let collider = intersection::Collider {
                vert_prop: self.collider_prop.handle(),
                    vert: self.collider_vertex.handle(),
                face: self.collider_face.handle(),
                faces: self.collider_faces,
            };
            self.scan.scan_collision_mesh(
                device,
                &scene,
                &collider,
                &mut self.collider_face_tree,
                edge_query,
            )?;
        }
        let report = self.scan.finish(device)?;
        Ok(report)
    }

    fn zero_offset_scan_skips<D: Device>(
        &self,
        device: &D,
        data: &DataSet,
        mesh: MeshRefs,
        positions: ppf_cts_compute::Handle,
        windows: Windows,
    ) -> (bool, bool) {
        use super::kernels::id;
        let Some(proof) = self.zero_offset_scan.as_ref() else { return (false, false); };
        // These readers are redundant only over the original staged topology
        // and material extents. Keep the original entry points on unknown
        // layouts, missing kernels, or an active start-link table.
        if self.vertices.checked_mul(3) != Some(positions.size as usize)
            || mesh.vertex_prop.size != data.prop.vertex.size
            || mesh.start_link.present != 0
            || mesh.start_link.index.is_none() || mesh.start_link.offset.is_none()
        {
            return (false, false);
        }
        let tree_ready = |tree: &Tree, count| {
            generated_ccd_tree_layout(tree, count)
                && tree.level_offset.last().copied() == Some(tree.node_count)
                && tree.level_offset.len() <= lbvh::max_query_depth() as usize + 1
        };
        let skip_edge_edge = proof.edges()
            && self.edges.checked_mul(2) == Some(mesh.edge.size as usize)
            && mesh.edge_prop.size == data.prop.edge.size
            && mesh.edge_param.size == data.param_arrays.edge.size
            && tree_ready(&self.edge_tree, self.edges)
            && !device.missing().contains(&id::INTERSECT_SCAN_EDGE_EDGE);
        let vertex_query = if windows.vertex.is_some() {
            id::AABB_VERTEX_SCAN_QUERY_MASKED
        } else {
            id::AABB_VERTEX_SCAN_QUERY
        };
        let skip_point_point = proof.points()
            && mesh.vertex_param.size == data.param_arrays.vertex.size
            && windows.vertex.is_none_or(|mask| !mask.is_none() && mask.size as usize == self.surface_vertices)
            && tree_ready(&self.vertex_tree, self.surface_vertices)
            && !device.missing().contains(&vertex_query)
            && !device.missing().contains(&id::INTERSECT_SCAN_POINT_POINT);
        (skip_edge_edge, skip_point_point)
    }

}

/// The three collision-mesh passes, in the order the constraint assembly
/// dispatches them.
///
/// The order is part of the answer: the force and the fixed matrix are fp32
/// running sums, so a permutation of the three is a different last bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColliderPass {
    /// A dynamic vertex against a collider triangle.
    PointFaceM2c,
    /// A collider vertex against a dynamic triangle.
    PointFaceC2m,
    /// A dynamic edge against a collider edge.
    EdgeEdge,
}

impl ColliderPass {
    fn slot(self) -> usize {
        match self {
            ColliderPass::PointFaceM2c => 0,
            ColliderPass::PointFaceC2m => 1,
            ColliderPass::EdgeEdge => 2,
        }
    }
}

impl Contact {
    /// Whether this scene carries a static collision mesh at all.
    pub fn has_collision_mesh(&self) -> bool {
        self.collider_vertices > 0
    }

    /// One Newton iteration's collision-mesh assembly.
    ///
    /// EVERY BLOCK LANDS IN THE FIXED PATTERN, which is why this runs after the
    /// dynamic matrix has been finalized rather than inside its rebuild window.
    /// A dynamic vertex against a collider triangle contributes to that vertex's
    /// own diagonal; a collider vertex against a dynamic triangle contributes
    /// over that triangle's three vertices; an edge pair contributes over the
    /// dynamic edge's two. `builder.rs` registers all three stencils, so a block
    /// with no slot is a scene the pattern does not describe and the step stops
    /// rather than assembling a Newton matrix missing a coupling.
    ///
    /// # Safety
    /// `data` and `param` must be live and every slice sized for the scene.
    #[allow(clippy::too_many_arguments)]
    /// Query boxes must be prepared for `x` and the current materials and
    /// windows before entering this pass.
    pub unsafe fn assemble_collision_mesh_prepared<D: Device>(
        &mut self,
        device: &mut D,
        data: &DataSet,
        mesh: MeshRefs,
        param: *const ParamSet,
        assembly_dt: f32,
        x0: ppf_cts_compute::Handle,
        x: ppf_cts_compute::Handle,
        reference: &mut FixedCsr<'_>,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
        _staging: &mut super::state::PushStaging,
        // A COPY OF THE FORCE VECTOR TAKEN BEFORE THIS PASS. See
        // `CollisionInputs::residual`.
        residual: ppf_cts_compute::Handle,
        statistics: StatisticsRefs,
        memory: Option<FrictionMemoryRefs>,
    ) -> FatalResult<()> {
        self.rigid_batch_toi = None;
        self.assembled_collision_mesh = 0;
        if !self.has_collision_mesh() {
            return Ok(());
        }
        let inputs =
            self.collision_inputs(data, mesh, param, assembly_dt, x0, x, reference, residual, statistics, memory);
        let mut counts = [0usize; 3];
        // THE THREE PASSES, IN THE ORDER `ColliderPass` DECLARES THEM, each
        // traversing and embedding in one dispatch. Written out rather than
        // looped because each names its own record, so a field missing from
        // one is a compile error.
        //
        // Safety: `inputs` names buffers that outlive these calls, and each
        // pass borrows the matrix and the force for the whole dispatch.
        counts[ColliderPass::PointFaceM2c.slot()] = unsafe {
            self.traverse_and_embed_collider_point_face_m2c(device, &inputs, fixed, force)
        }?;
        counts[ColliderPass::PointFaceC2m.slot()] = unsafe {
            self.traverse_and_embed_collider_point_face_c2m(device, &inputs, fixed, force)
        }?;
        counts[ColliderPass::EdgeEdge.slot()] = unsafe {
            self.traverse_and_embed_collider_edge_edge(device, &inputs, fixed, force)
        }?;
        // THE THREE COLLISION-MESH KINDS, COUNTED AS CANDIDATES. They are
        // separate passes over separate candidate lists, and a scene that meant
        // to contact a static collider one way and reached it another way, or
        // not at all, reads as a physics result rather than as a miswired pass.
        //
        // CANDIDATES, NOT ACTIVE PAIRS, and the distinction is why this does
        // not carry the second number the Metal orchestrator prints beside it.
        // That backend reads its compact Hessians back at `initialize()` as
        // part of a mirrored-scene self-check and can say how many pairs
        // survived narrowing and produced a non-zero block; this driver has no
        // such readback, and adding one would be a download per step. Reporting
        // a broad-phase count under the narrowed count's name would be the
        // quieter mistake of the two.
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static SAID: AtomicBool = AtomicBool::new(false);
            // ZERO IS THE INTERESTING CASE HERE, not a reason to stay quiet:
            // a collision window that closes a collider takes every count to
            // zero, and a diagnostic that only speaks when something was found
            // cannot tell that apart from a pass that never ran. The enclosing
            // early return already establishes that the scene HAS a collision
            // mesh, so reaching this line at all is the fact worth reporting.
            //
            // IT IS `debug!` BECAUSE IT IS INSTRUMENTATION, NOT SOLVER
            // BEHAVIOR. This driver's own diagnostics stay off the default
            // transcript, so a transcript diff between two runs shows what the
            // solver did rather than what it counted. The
            // zero-is-interesting argument above and the once-only gate both
            // still apply.
            if !SAID.swap(true, Ordering::Relaxed) {
                ::log::debug!(
                    "collision-mesh broad phase has dynamic-point/static-face {} \
                     candidate(s), static-point/dynamic-face {}, and \
                     dynamic-edge/static-edge {}",
                    counts[0], counts[1], counts[2]
                );
            }
        }
        Ok(())
    }




    /// A dynamic vertex against the collider's face tree.
    ///
    /// TRAVERSES AND EMBEDS IN ONE PASS, so no pair list is built and none is
    /// read back. A staged form would download the whole candidate buffer per
    /// chunk, then the active flag, the arity and the four indices.
    ///
    /// ZERO DYNAMIC SLOTS, WHICH IS THE COLLIDER PATH'S RULE RATHER THAN A
    /// SIZE. A collision-mesh stencil is a vertex's own diagonal, a face's
    /// three vertices or an edge's two, all of which `builder.rs` registers, so
    /// a block the fixed pattern cannot hold means the pattern does not
    /// describe this mesh. `take_device_staged` turns a non-zero claim into the
    /// fatal below, which is where that check has always lived.
    ///
    /// # Safety
    /// Every buffer the record names must outlive the dispatch.
    unsafe fn traverse_and_embed_collider_point_face_m2c<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &CollisionInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
    ) -> FatalResult<usize> {
        let queries = self.point_query.len();
        if queries == 0 || self.collider_face_tree.node_count == 0 {
            return Ok(0);
        }
        self.collider_tally
            .size(device, 2, AllocLabel("collision.tally"))?;
        { let h = self.collider_tally.handle(); device.fill_zero(h, 8)?; }
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let capacity = 0usize;
        self.matrix.reserve_device_staging(device, capacity)?;
        let dyn_stage = self.matrix.device_staging(device, capacity)?;
        // A live placeholder is required by the generated arena ABI. Its
        // slots are never accessed with the memory bridge disabled.
        let fallback = a.residual;
        let args = CollisionPointFaceM2cTraverseArgs {
            memory_word0: a.memory.map_or(fallback, |m| m.memory_word0),
            memory_word1: a.memory.map_or(fallback, |m| m.memory_word1),
            memory_slip: a.memory.map_or(fallback, |m| m.memory_slip),
            record_word0: a.memory.map_or(fallback, |m| m.record_word0),
            record_word1: a.memory.map_or(fallback, |m| m.record_word1),
            record_vertex: a.memory.map_or(fallback, |m| m.record_vertex),
            record_float: a.memory.map_or(fallback, |m| m.record_float),
            record_count: a.memory.map_or(fallback, |m| m.record_count),
            memory_count: a.memory.map_or(0, |m| m.memory_count),
            record_capacity: a.memory.map_or(0, |m| m.record_capacity),
            mesh_memory_active: u32::from(a.memory.is_some()),
            x0: a.x0,
            x: a.x,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            vertex_param: a.vertex_param,
            static_vertex_prop: a.static_vertex_prop,
                    static_x: a.static_x,
            static_face: a.static_face,
            static_face_prop: a.static_face_prop,
            static_face_param: a.static_face_param,
            fixed_index: a.fixed_index,
            fixed_offset: a.fixed_offset,
            fixed_value: a.fixed_value,
            row_count: a.row_count,
            friction_mode: a.friction_mode,
            friction_eps: a.friction_eps,
            residual: a.residual,
            dt: a.dt,
            out_vertex_force: force,
            out_fixed_value,
            dyn_claim: dyn_stage.claim,
            dyn_row: dyn_stage.row,
            dyn_column: dyn_stage.column,
            dyn_block: dyn_stage.block,
            dyn_capacity: dyn_stage.capacity,
            statistics_contact_count: a.statistics.contact_count,
            statistics_contact_count_size: a.statistics.contact_count_size,
            statistics_object_index: a.statistics.object_index,
            statistics_object_index_size: a.statistics.object_index_size,
            statistics_static_object_index: a.statistics.static_object_index,
            statistics_static_object_index_size: a.statistics.static_object_index_size,
            node: self.collider_face_tree.node.handle(),
            node_count: self.collider_face_tree.node_count,
            tree_aabb: self.collider_face_tree.aabb.span(0, self.collider_face_tree.aabb.len()),
            root: self.collider_face_tree.root,
            query: self.point_query.handle(),
            assembled: self.collider_tally.handle(),
            out_overlap: self.overlap_vertex.handle(),
            count: queries as u32,
            seam_arena_count: 0,
        };
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("collision.point_face_m2c.traverse", &args, queries as u32) }?;
        self.matrix.take_device_staged(device, capacity).map_err(|fault| {
            let _ = &fault;
            Fatal::invariant(
                "solver driver: the fixed sparsity has no slot for a block a collision-mesh \
                 contact contributes. That stencil is a vertex's own diagonal, a face's three \
                 vertices or an edge's two, all of which `builder.rs` registers, so the pattern \
                 does not describe this mesh and the coupling would be dropped"
                    .to_string(),
            )
        })?;
        self.collider_tally.download(device)?;
        self.assembled_collision_mesh += u64::from(self.collider_tally.host()[0]);
        Ok(self.collider_tally.host()[1] as usize)
    }

    /// A collider vertex against the DYNAMIC face tree, the one pass that queries the solved mesh.
    ///
    /// TRAVERSES AND EMBEDS IN ONE PASS, so no pair list is built and none is
    /// read back. A staged form would download the whole candidate buffer per
    /// chunk, then the active flag, the arity and the four indices.
    ///
    /// ZERO DYNAMIC SLOTS, WHICH IS THE COLLIDER PATH'S RULE RATHER THAN A
    /// SIZE. A collision-mesh stencil is a vertex's own diagonal, a face's
    /// three vertices or an edge's two, all of which `builder.rs` registers, so
    /// a block the fixed pattern cannot hold means the pattern does not
    /// describe this mesh. `take_device_staged` turns a non-zero claim into the
    /// fatal below, which is where that check has always lived.
    ///
    /// # Safety
    /// Every buffer the record names must outlive the dispatch.
    unsafe fn traverse_and_embed_collider_point_face_c2m<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &CollisionInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
    ) -> FatalResult<usize> {
        let queries = self.collider_point_query.len();
        if queries == 0 || self.face_tree.node_count == 0 {
            return Ok(0);
        }
        self.collider_tally
            .size(device, 2, AllocLabel("collision.tally"))?;
        { let h = self.collider_tally.handle(); device.fill_zero(h, 8)?; }
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let capacity = 0usize;
        self.matrix.reserve_device_staging(device, capacity)?;
        let dyn_stage = self.matrix.device_staging(device, capacity)?;
        // A live placeholder is required by the generated arena ABI. Its
        // slots are never accessed with the memory bridge disabled.
        let fallback = a.residual;
        let args = CollisionPointFaceC2mTraverseArgs {
            memory_word0: a.memory.map_or(fallback, |m| m.memory_word0),
            memory_word1: a.memory.map_or(fallback, |m| m.memory_word1),
            memory_slip: a.memory.map_or(fallback, |m| m.memory_slip),
            record_word0: a.memory.map_or(fallback, |m| m.record_word0),
            record_word1: a.memory.map_or(fallback, |m| m.record_word1),
            record_vertex: a.memory.map_or(fallback, |m| m.record_vertex),
            record_float: a.memory.map_or(fallback, |m| m.record_float),
            record_count: a.memory.map_or(fallback, |m| m.record_count),
            memory_count: a.memory.map_or(0, |m| m.memory_count),
            record_capacity: a.memory.map_or(0, |m| m.record_capacity),
            mesh_memory_active: u32::from(a.memory.is_some()),
            x0: a.x0,
            x: a.x,
            face: a.face,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            face_prop: a.face_prop,
            face_param: a.face_param,
            static_x: a.static_x,
            static_vertex_prop: a.static_vertex_prop,
            static_vertex_param: a.static_vertex_param,
            fixed_index: a.fixed_index,
            fixed_offset: a.fixed_offset,
            fixed_value: a.fixed_value,
            row_count: a.row_count,
            friction_mode: a.friction_mode,
            friction_eps: a.friction_eps,
            residual: a.residual,
            dt: a.dt,
            out_vertex_force: force,
            out_fixed_value,
            dyn_claim: dyn_stage.claim,
            dyn_row: dyn_stage.row,
            dyn_column: dyn_stage.column,
            dyn_block: dyn_stage.block,
            dyn_capacity: dyn_stage.capacity,
            statistics_contact_count: a.statistics.contact_count,
            statistics_contact_count_size: a.statistics.contact_count_size,
            statistics_object_index: a.statistics.object_index,
            statistics_object_index_size: a.statistics.object_index_size,
            statistics_static_object_index: a.statistics.static_object_index,
            statistics_static_object_index_size: a.statistics.static_object_index_size,
            node: self.face_tree.node.handle(),
            node_count: self.face_tree.node_count,
            tree_aabb: self.face_tree.aabb.span(0, self.face_tree.aabb.len()),
            root: self.face_tree.root,
            query: self.collider_point_query.handle(),
            assembled: self.collider_tally.handle(),
            out_overlap: self.overlap_vertex.handle(),
            count: queries as u32,
            seam_arena_count: 0,
        };
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("collision.point_face_c2m.traverse", &args, queries as u32) }?;
        self.matrix.take_device_staged(device, capacity).map_err(|fault| {
            let _ = &fault;
            Fatal::invariant(
                "solver driver: the fixed sparsity has no slot for a block a collision-mesh \
                 contact contributes. That stencil is a vertex's own diagonal, a face's three \
                 vertices or an edge's two, all of which `builder.rs` registers, so the pattern \
                 does not describe this mesh and the coupling would be dropped"
                    .to_string(),
            )
        })?;
        self.collider_tally.download(device)?;
        self.assembled_collision_mesh += u64::from(self.collider_tally.host()[0]);
        Ok(self.collider_tally.host()[1] as usize)
    }

    /// A dynamic edge against the collider's edge tree.
    ///
    /// TRAVERSES AND EMBEDS IN ONE PASS, so no pair list is built and none is
    /// read back. A staged form would download the whole candidate buffer per
    /// chunk, then the active flag, the arity and the four indices.
    ///
    /// ZERO DYNAMIC SLOTS, WHICH IS THE COLLIDER PATH'S RULE RATHER THAN A
    /// SIZE. A collision-mesh stencil is a vertex's own diagonal, a face's
    /// three vertices or an edge's two, all of which `builder.rs` registers, so
    /// a block the fixed pattern cannot hold means the pattern does not
    /// describe this mesh. `take_device_staged` turns a non-zero claim into the
    /// fatal below, which is where that check has always lived.
    ///
    /// # Safety
    /// Every buffer the record names must outlive the dispatch.
    unsafe fn traverse_and_embed_collider_edge_edge<D: Device>(
        &mut self,
        device: &mut D,
        inputs: &CollisionInputs,
        fixed: &mut FixedCsr<'_>,
        force: ppf_cts_compute::Handle,
    ) -> FatalResult<usize> {
        let queries = self.edge_query.len();
        if queries == 0 || self.collider_edge_tree.node_count == 0 {
            return Ok(0);
        }
        self.collider_tally
            .size(device, 2, AllocLabel("collision.tally"))?;
        { let h = self.collider_tally.handle(); device.fill_zero(h, 8)?; }
        let a = inputs;
        let (_fi, _fo, out_fixed_value, _rc) = fixed.device_push_refs();
        let capacity = 0usize;
        self.matrix.reserve_device_staging(device, capacity)?;
        let dyn_stage = self.matrix.device_staging(device, capacity)?;
        // A live placeholder is required by the generated arena ABI. Its
        // slots are never accessed with the memory bridge disabled.
        let fallback = a.residual;
        let args = CollisionEdgeEdgeTraverseArgs {
            memory_word0: a.memory.map_or(fallback, |m| m.memory_word0),
            memory_word1: a.memory.map_or(fallback, |m| m.memory_word1),
            memory_slip: a.memory.map_or(fallback, |m| m.memory_slip),
            record_word0: a.memory.map_or(fallback, |m| m.record_word0),
            record_word1: a.memory.map_or(fallback, |m| m.record_word1),
            record_vertex: a.memory.map_or(fallback, |m| m.record_vertex),
            record_float: a.memory.map_or(fallback, |m| m.record_float),
            record_count: a.memory.map_or(fallback, |m| m.record_count),
            memory_count: a.memory.map_or(0, |m| m.memory_count),
            record_capacity: a.memory.map_or(0, |m| m.record_capacity),
            mesh_memory_active: u32::from(a.memory.is_some()),
            x0: a.x0,
            x: a.x,
            edge: a.edge,
            vertex_prop: a.vertex_prop,
            start_link_index: a.start_link.index,
            start_link_offset: a.start_link.offset,
            has_start_link: a.start_link.present,
            edge_prop: a.edge_prop,
            edge_param: a.edge_param,
            static_vertex_prop: a.static_vertex_prop,
                    static_x: a.static_x,
            static_edge: a.static_edge,
            static_edge_prop: a.static_edge_prop,
            static_edge_param: a.static_edge_param,
            fixed_index: a.fixed_index,
            fixed_offset: a.fixed_offset,
            fixed_value: a.fixed_value,
            row_count: a.row_count,
            friction_mode: a.friction_mode,
            friction_eps: a.friction_eps,
            residual: a.residual,
            dt: a.dt,
            out_vertex_force: force,
            out_fixed_value,
            dyn_claim: dyn_stage.claim,
            dyn_row: dyn_stage.row,
            dyn_column: dyn_stage.column,
            dyn_block: dyn_stage.block,
            dyn_capacity: dyn_stage.capacity,
            statistics_contact_count: a.statistics.contact_count,
            statistics_contact_count_size: a.statistics.contact_count_size,
            statistics_object_index: a.statistics.object_index,
            statistics_object_index_size: a.statistics.object_index_size,
            statistics_static_object_index: a.statistics.static_object_index,
            statistics_static_object_index_size: a.statistics.static_object_index_size,
            node: self.collider_edge_tree.node.handle(),
            node_count: self.collider_edge_tree.node_count,
            tree_aabb: self.collider_edge_tree.aabb.span(0, self.collider_edge_tree.aabb.len()),
            root: self.collider_edge_tree.root,
            query: self.edge_query.handle(),
            assembled: self.collider_tally.handle(),
            out_overlap: self.overlap_edge.handle(),
            count: queries as u32,
            seam_arena_count: 0,
        };
        // Safety: every buffer the record names is borrowed for the whole call.
        unsafe { device.launch("collision.edge_edge.traverse", &args, queries as u32) }?;
        self.matrix.take_device_staged(device, capacity).map_err(|fault| {
            let _ = &fault;
            Fatal::invariant(
                "solver driver: the fixed sparsity has no slot for a block a collision-mesh \
                 contact contributes. That stencil is a vertex's own diagonal, a face's three \
                 vertices or an edge's two, all of which `builder.rs` registers, so the pattern \
                 does not describe this mesh and the coupling would be dropped"
                    .to_string(),
            )
        })?;
        self.collider_tally.download(device)?;
        self.assembled_collision_mesh += u64::from(self.collider_tally.host()[0]);
        Ok(self.collider_tally.host()[1] as usize)
    }

    /// The inputs half of the collision-mesh passes, which every chunk and all
    /// three passes share. See [`NarrowPhaseInputs`], which it mirrors.
    ///
    /// # Safety
    /// `data`, `param` and both position arrays must outlive the call.
    unsafe fn collision_inputs(
        &self,
        data: &DataSet,
        mesh: MeshRefs,
        param: *const ParamSet,
        assembly_dt: f32,
        x0: ppf_cts_compute::Handle,
        x: ppf_cts_compute::Handle,
        reference: &mut FixedCsr<'_>,
        residual: ppf_cts_compute::Handle,
        statistics: StatisticsRefs,
        memory: Option<FrictionMemoryRefs>,
    ) -> CollisionInputs {
        let pattern = reference.pattern();
        let _statics = &data.constraint.mesh;
        CollisionInputs {
            statistics,
            memory,
            x0: x0,
            x: x,
            face: mesh.face,
            edge: mesh.edge,
            vertex_prop: mesh.vertex_prop,
            face_prop: mesh.face_prop,
            edge_prop: mesh.edge_prop,
            vertex_param: mesh.vertex_param,
            face_param: mesh.face_param,
            edge_param: mesh.edge_param,
            start_link: mesh.start_link,
            static_x: self.collider_vertex.handle(),
            static_face: self.collider_face.handle(),
            static_edge: self.collider_edge.handle(),
            static_vertex_prop: self.collider_prop.handle(),
            static_face_prop: self.collider_face_prop.handle(),
            static_edge_prop: self.collider_edge_prop.handle(),
            static_vertex_param: self.collider_vertex_param.handle(),
            static_face_param: self.collider_face_param.handle(),
            static_edge_param: self.collider_edge_param.handle(),
            fixed_index: mesh.fixed_index,
            fixed_offset: mesh.fixed_offset,
            fixed_value: reference.value_handle(),
            row_count: pattern.rows,
            friction_mode: (*param).friction_mode as u32,
            friction_eps: (*param).friction_eps,
            residual,
            dt: assembly_dt,
        }
    }
}

/// The collision-window masks, or `None` where the scene authored none.
///
/// `None` is not the same as an all-true mask, and the difference is the whole
/// reason the option is carried: a scene that authored no window has no table
/// at all, so the shim is handed a null pointer and never reads one.
#[derive(Clone, Copy, Default)]
pub struct Windows {
    pub vertex: Option<ppf_cts_compute::Handle>,
    pub edge: Option<ppf_cts_compute::Handle>,
    pub face: Option<ppf_cts_compute::Handle>,
}

fn rigid_local_unique(minimum:f32, primary:(u32,u32), vt:&[f32], vw:&[u32], et:&[f32], ew:&[u32]) -> bool {
    if !minimum.is_finite() || minimum<=0.0 || minimum>=0.0005 {return false;}
    let mut found=false;
    for (times,words) in [(vt,vw),(et,ew)] {
        if words.len()!=times.len().saturating_mul(ccd::OVERLAP_WORDS) {return false;}
        for (&t,record) in times.iter().zip(words.chunks_exact(ccd::OVERLAP_WORDS)) {
            if !t.is_finite() || t<minimum || t>2.0*minimum {continue;}
            let Some((a,b))=super::escape_witness::decode_rigid_cut(record,t) else {return false;};
            if (a.min(b),a.max(b))!=primary {return false;}
            if t.to_bits()==minimum.to_bits() {found=true;}
        }
    }
    found
}

fn rigid_batch_witnesses(
    minimum:f32, vt:&[f32], vw:&[u32], et:&[f32], ew:&[u32],
) -> Vec<((u32,u32),f32)> {
    if !minimum.is_finite() || minimum<=0.0 || minimum>=0.001 { return Vec::new(); }
    let mut candidates=Vec::new();
    for (times,words) in [(vt,vw),(et,ew)] {
        if words.len()!=times.len().saturating_mul(ccd::OVERLAP_WORDS) { return Vec::new(); }
        for (&t,record) in times.iter().zip(words.chunks_exact(ccd::OVERLAP_WORDS)) {
            if !t.is_finite() || t<minimum || t<=0.0 || t>=0.001 { continue; }
            if let Some((a,b))=super::escape_witness::decode_rigid_cut(record,t) {
                candidates.push(((a.min(b),a.max(b)),t));
            }
        }
    }
    candidates.sort_unstable_by(|a,b|a.1.total_cmp(&b.1).then_with(||a.0.cmp(&b.0)));
    let mut seen=std::collections::BTreeSet::new();
    candidates.into_iter().filter(|(pair,_)|seen.insert(*pair)).take(8).collect()
}

#[derive(Default, PartialEq, Eq)]
struct RigidFilterPlan {
    vertex: Vec<u32>,
    edge: Vec<u32>,
    face: Vec<u32>,
}

#[derive(Default)]
struct RigidFilterPrune {
    plan: Option<RigidFilterPlan>,
    vertex: StagedBuffer<u32>,
    edge: StagedBuffer<u32>,
    face: StagedBuffer<u32>,
    applied: bool,
    receipt: bool,
}

fn filter_never_collides(filter: u32) -> bool {
    filter != 0 && (filter & 0xffff == 0 || filter >> 16 == 0)
}

// Mixed-filter primitives remain active even if their anchor is dead.
fn rigid_filter_plan(filters: &[u32], edges: &[u32], faces: &[u32]) -> Option<RigidFilterPlan> {
    if edges.len() % 2 != 0 || faces.len() % 3 != 0 { return None; }
    let primitive = |indices: &[u32], width: usize| -> Option<Vec<u32>> {
        indices.chunks_exact(width).map(|chunk| {
            let first = *filters.get(chunk[0] as usize)?;
            let mut same = true;
            for &index in &chunk[1..] { same &= *filters.get(index as usize)? == first; }
            Some(u32::from(!(same && filter_never_collides(first))))
        }).collect()
    };
    Some(RigidFilterPlan {
        vertex: filters.iter().map(|&f| u32::from(!filter_never_collides(f))).collect(),
        edge: primitive(edges, 2)?,
        face: primitive(faces, 3)?,
    })
}

fn filter_prune_eligible(enabled: bool, pure_rigid: bool, has_window: bool, windows: Windows, kernels: bool) -> bool {
    enabled && pure_rigid && !has_window && kernels
        && windows.vertex.is_none() && windows.edge.is_none() && windows.face.is_none()
}

#[cfg(test)]
mod rigid_filter_prune_tests {
    use super::*;

    #[test]
    fn filter_prune_boundaries_and_mixed_primitives() {
        assert!(!filter_never_collides(0));
        assert!(filter_never_collides(0x0000_0010));
        assert!(filter_never_collides(0x0010_0000));
        assert!(!filter_never_collides(0x0001_0001));
        assert!(!filter_never_collides(0xffff_ffff));
        let plan = rigid_filter_plan(&[0x10, 0x10, 0, 0x20], &[0, 1, 1, 2, 1, 3], &[0, 1, 0, 0, 1, 2]).unwrap();
        assert_eq!(plan.vertex, [0, 0, 1, 0]);
        assert_eq!(plan.edge, [0, 1, 1]);
        assert_eq!(plan.face, [0, 1]);
        assert!(rigid_filter_plan(&[0x10], &[0, 1], &[]).is_none());
        assert!(rigid_filter_plan(&[0x10], &[0], &[]).is_none());
    }

    #[test]
    fn filter_prune_window_kernel_and_scene_guards() {
        let plain = Windows::default();
        assert!(filter_prune_eligible(true, true, false, plain, true));
        for (enabled, rigid, window, kernels) in [(false, true, false, true), (true, false, false, true), (true, true, true, true), (true, true, false, false)] {
            assert!(!filter_prune_eligible(enabled, rigid, window, plain, kernels));
        }
        let a = rigid_filter_plan(&[0x10, 0x10], &[0, 1], &[]).unwrap();
        let b = rigid_filter_plan(&[0, 0], &[0, 1], &[]).unwrap();
        assert!(a != b, "same-sized replacement scenes need fresh masks");
        let c = rigid_filter_plan(&[0x10, 0], &[0, 1], &[]).unwrap();
        assert!(a != c, "changed filters need fresh masks");
    }
}

impl Contact {
    pub(super) fn rigid_filter_windows<D: Device>(
        &mut self, device: &mut D, enabled: bool, pure_rigid: bool, has_window: bool,
        windows: Windows, filters: &[crate::data::VertexProp], edges: &[u32], faces: &[u32],
    ) -> FatalResult<Windows> {
        use super::kernels::id;
        let kernels = [id::AABB_LEAF_ACTIVE, id::AABB_POINT_CONTACT_QUERY_MASKED,
            id::AABB_EDGE_CONTACT_QUERY_MASKED, id::AABB_EDGE_SCAN_QUERY_MASKED,
            id::AABB_VERTEX_SCAN_QUERY_MASKED].iter().all(|id| !device.missing().contains(id));
        let eligible = filter_prune_eligible(enabled, pure_rigid, has_window, windows, kernels)
            && self.surface_vertices == self.vertices && self.collider_vertices == 0
            && self.collider_edges == 0 && self.collider_faces == 0
            && filters.len() == self.vertices && edges.len() == self.edges * 2 && faces.len() == self.faces * 3;
        let has_dead = eligible && filters.iter().any(|v| filter_never_collides(v.collision_filter));
        let plan = if has_dead {
            let values: Vec<u32> = filters.iter().map(|v| v.collision_filter).collect();
            rigid_filter_plan(&values, edges, faces)
        } else { None };
        let Some(plan) = plan.filter(|p| p.vertex.contains(&0)) else {
            if self.rigid_filter_prune.applied { self.zero_offset_scan = None; }
            self.rigid_filter_prune.applied = false;
            self.rigid_filter_prune.plan = None;
            return Ok(windows);
        };
        let cache = &mut self.rigid_filter_prune;
        if cache.plan.as_ref() != Some(&plan) {
            cache.plan = None;
            let upload = |device: &mut D, buffer: &mut StagedBuffer<u32>, values: &[u32], label| {
                if !values.contains(&0) { return Ok(()); }
                buffer.size(device, values.len(), AllocLabel(label))?;
                buffer.at().copy_from_slice(values);
                buffer.upload(device)
            };
            cache.applied = false;
            self.zero_offset_scan = None;
            upload(device, &mut cache.vertex, &plan.vertex, "rigid_filter.vertex")?;
            upload(device, &mut cache.edge, &plan.edge, "rigid_filter.edge")?;
            upload(device, &mut cache.face, &plan.face, "rigid_filter.face")?;
            self.zero_offset_scan = None;
            if !cache.receipt && std::env::var_os("PPF_RIGID_FILTER_PRUNE_RECEIPT").as_deref() == Some(std::ffi::OsStr::new("1")) {
                eprintln!("rigid filter prune: vertex={} edge={} face={}", plan.vertex.iter().filter(|&&v| v == 0).count(), plan.edge.iter().filter(|&&v| v == 0).count(), plan.face.iter().filter(|&&v| v == 0).count());
                cache.receipt = true;
            }
            cache.plan = Some(plan);
        }
        cache.applied = true;
        let p = cache.plan.as_ref().unwrap();
        Ok(Windows {
            vertex: p.vertex.contains(&0).then(|| cache.vertex.handle()),
            edge: p.edge.contains(&0).then(|| cache.edge.handle()),
            face: p.face.contains(&0).then(|| cache.face.handle()),
        })
    }
}
/// Take a tree over one primitive's centroids, through the shared Morton
/// pipeline.
///
/// THE CENTROIDS STAY ON THE DEVICE. `scene_bounds` is a host fold and runs
/// against the mirrors BEFORE the handles are taken, because asking for a
/// handle stales them; `primitive_order` is a host sort and runs after the
/// codes come back. Both are driver bookkeeping between two dispatches.
///
/// # Safety
/// As [`bvh::morton_codes`].
/// Rebuild one tree IN PLACE.
///
/// The destination is a parameter rather than a return value because this runs
/// once per step per tree and a `Tree` holds device allocations that nothing
/// reclaims; see `lbvh::build`.
#[allow(clippy::too_many_arguments)]
unsafe fn build_tree<D: Device>(
    device: &mut D,
    cx: &mut ReadbackBuffer<f32>,
    cy: &mut ReadbackBuffer<f32>,
    cz: &mut ReadbackBuffer<f32>,
    codes: &mut ReadbackBuffer<u32>,
    build: &mut super::lbvh::BuildScratch,
    n: usize,
    tree: &mut Tree,
) -> FatalResult<()> {
    // THE BOUNDS ARE REDUCED ON THE DEVICE and stay there. A host reduction
    // would be three O(n) reads of the centroid arrays once per tree per step,
    // and the result is three floats either way.
    let bounds = build.bounds.reduce(device, cx.handle(), cy.handle(), cz.handle(), n as u32)?;
    bvh::morton_codes(
        device,
        cx.span(0, n),
        cy.span(0, n),
        cz.span(0, n),
        codes,
        n,
        bounds,
    )?;
    // THE SORT RUNS ON THE DEVICE. A host sort here would download the codes,
    // sort and gather on the host and upload two arrays back, once per tree per
    // step: the computation relocated rather than a readback.
    let (morton, sorted) = super::lbvh::sort_morton(device, codes, build, n)?;
    lbvh::build_presorted(device, build, morton, sorted, n, tree)
}

/// Which `CcdOverlapRecord::kind` values an ASSEMBLY report carries, as
/// `ccd::decode_assembly_overlap` decodes them: 6 for a self-contact pair, and 7
/// to 9 for the three collision-mesh passes.
const ASSEMBLY_OVERLAP_KINDS: (u32, u32) = (6, 9);

/// The first flagged ASSEMBLY report over the vertex and then the edge report
/// arrays, selected on the device. See [`Contact::collect_assembly_overlap`].
///
/// ONE SUBMIT FOR BOTH LEAF PASSES AND THE WHOLE LADDER, as `bvh.rs` encodes its
/// bounds ladder, then one word read back. A selected word at or past
/// `vertex_slots` is an edge slot, which is what the edge leaf's `base` encodes.
fn first_assembly_overlap<D: Device>(
    device: &mut D,
    fold: &mut super::reduce::DeviceWordFold,
    vertex_reports: &mut ReadbackBuffer<u32>,
    vertex_slots: usize,
    edge_reports: &mut ReadbackBuffer<u32>,
    edge_slots: usize,
) -> FatalResult<Option<ccd::AssemblyOverlap>> {
    if vertex_slots == 0 && edge_slots == 0 {
        return Ok(None);
    }
    if vertex_slots + edge_slots >= u32::MAX as usize {
        return Err(Fatal::invariant(format!(
            "solver driver: {vertex_slots} vertex and {edge_slots} edge overlap slots do not \
             fit below the u32 word that means no slot was flagged"
        )));
    }
    let width = super::reduce::DeviceWordFold::WIDTH;
    let vertex_blocks = (vertex_slots as u32).div_ceil(width);
    let edge_blocks = (edge_slots as u32).div_ceil(width);
    let blocks = vertex_blocks + edge_blocks;
    // SIZED BEFORE ANY SPAN IS TAKEN: a sizing may move the block, and nothing
    // can be allocated inside the region below.
    fold.size_min(device, blocks)?;
    let (kind_first, kind_last) = ASSEMBLY_OVERLAP_KINDS;
    // AN EMPTY ARRAY DISPATCHES NOTHING, because its zero-length allocation has
    // no arena for an entry to resolve.
    let vertex_leaf = (vertex_slots > 0).then(|| OverlapFirstFlaggedLeafArgs {
        overlap: vertex_reports.handle(),
        count: vertex_slots as u32,
        kind_first,
        kind_last,
        base: 0,
        block_size: width,
        out: fold.leaves(0, vertex_blocks),
        blocks: vertex_blocks,
        seam_arena_count: 0,
    });
    let edge_leaf = (edge_slots > 0).then(|| OverlapFirstFlaggedLeafArgs {
        overlap: edge_reports.handle(),
        count: edge_slots as u32,
        kind_first,
        kind_last,
        base: vertex_slots as u32,
        block_size: width,
        out: fold.leaves(vertex_blocks, edge_blocks),
        blocks: edge_blocks,
        seam_arena_count: 0,
    });
    let ladder: &super::reduce::DeviceWordFold = fold;
    device.run("contact.assembly.overlap_select", |encoder| {
        // Safety: both report arrays and the level outlive the region, and each
        // dispatch completes before the next.
        unsafe {
            if let Some(args) = &vertex_leaf {
                encoder.elements(args, vertex_blocks)?;
            }
            if let Some(args) = &edge_leaf {
                encoder.elements(args, edge_blocks)?;
            }
            ladder.encode_min(encoder, blocks)
        }
    })?;
    let selected = fold.read_min(device)?;
    if selected == u32::MAX {
        return Ok(None);
    }
    let selected = selected as usize;
    let (reports, slot, array) = if selected < vertex_slots {
        (vertex_reports, selected, "vertex")
    } else {
        (edge_reports, selected - vertex_slots, "edge")
    };
    let mut words = [0u32; ccd::OVERLAP_WORDS];
    let record_bytes = std::mem::size_of_val(&words);
    // Safety: `u32` is plain data, so the record's bytes are its six words.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), record_bytes) };
    let handle = reports.handle();
    device.read(handle, record_bytes * slot, bytes)?;
    match ccd::decode_assembly_overlap(&words) {
        Some(found) => Ok(Some(found)),
        None => Err(Fatal::invariant(format!(
            "solver driver: the device selected {array} overlap slot {slot}, and that record \
             does not decode as an assembly overlap (flag {}, kind {}). The selection and \
             `ccd::decode_assembly_overlap` disagree about which records count",
            words[0], words[1]
        ))),
    }
}

/// Clear the `active` flag of every leaf outside its collision window.
///
/// A scene that authored no window has nothing to apply and dispatches nothing,
/// which is why this kernel's mask is required rather than optional.
fn plan_leaf_active(ops: &mut Vec<lbvh::RefitOp>, tree: &mut Tree, mask: Option<ppf_cts_compute::Handle>) {
    let Some(mask) = mask else { return; };
    let leaves = tree.primitive_count() as usize;
    if leaves == 0 { return; }
    let args = AabbLeafActiveArgs { active: mask, nodes: tree.node.span(0, tree.node.len()), aabb: tree.aabb.span(0, tree.aabb.len()), count: leaves as u32, seam_arena_count: 0 };
    ops.push(Box::new(move |encoder| unsafe { encoder.elements(&args, leaves as u32) }));
}

fn set_leaf_active<D: Device>(
    device: &mut D,
    tree: &mut Tree,
    mask: Option<ppf_cts_compute::Handle>,
) -> FatalResult<()> {
    let Some(mask) = mask else {
        return Ok(());
    };
    let leaves = tree.primitive_count() as usize;
    if leaves == 0 {
        return Ok(());
    }
    let args = AabbLeafActiveArgs {
        active: mask,
        nodes: tree.node.span(0, tree.node.len()),
        aabb: tree.aabb.span(0, tree.aabb.len()),
        count: leaves as u32,
        seam_arena_count: 0,
    };
    // Safety: one leaf per thread, each writing its own box, reading a mask the
    // caller sized over the same primitives.
    unsafe { device.launch("contact.leaf_active", &args, leaves as u32) }?;
    // The caller propagates after all leaf changes, including this mask.
    Ok(())
}


/// The inputs half of the narrow phase, which every chunk and all four pair
/// kinds share.
///
/// A DRIVER-LOCAL struct rather than a kernel record. Each of the four
/// generated records names only the arrays its own pair kind reads, so there is
/// no one record left to share; what they still share is this list, which the
/// scene supplies once per step. Building it once and spreading it into four
/// literals keeps the resolution of each buffer in one place.
///
/// THE THREE ADJACENCY FLAGS ARE THE DRIVER'S DECISION, not a null test in a
/// body. A scene either has a vertex-edge table or it does not, which is known
/// here, so it crosses as a flag and the buffer beside it is a real
/// zero-length handle when the flag is zero.
/// The per-object statistics channel's three device arrays, carried together
/// because they are never useful apart.
///
/// THE TWO INDEX MAPS ARE THIS CHANNEL'S OWN AND ARE NOT
/// `VertexProp::object_index`: a different index space, so conflating the two
/// indexes one map with the other's indices. The dynamic
/// and static vertex spaces are separate again within them, which is why the
/// collision-mesh visitors take both and the self-contact visitors take one.
///
/// A scene that configures no statistics objects leaves all three zero-length,
/// `statistics_enabled` reads false on the device, and every recorder call is
/// an early return.
/// Allow Existing Intersections' vertex link table, as the contact, CCD and
/// intersection-scan passes read it through `pair_filter.kernel.cpp`'s
/// `pair_linked_at_start`.
///
/// A CSR over the dynamic vertices, built once by `builder.rs` and staged once
/// by `SolverState::allocate`: row `v` lists the vertices `v` is linked to, a
/// collision-mesh vertex carrying `START_LINK_COLLISION_VERTEX`. `present` is
/// zero for a scene that linked nothing, which is every scene that does not use
/// the option, and the body returns on it before reading either array. The two
/// handles are then REAL zero-length allocations, never `Handle::NONE`, for
/// the arena reason [`StatisticsRefs::none`] states.
#[derive(Clone, Copy)]
pub struct StartLinkRefs {
    pub index: ppf_cts_compute::Handle,
    pub offset: ppf_cts_compute::Handle,
    pub present: u32,
}

#[derive(Clone, Copy)]
pub struct StatisticsRefs {
    pub contact_count: ppf_cts_compute::Handle,
    pub contact_count_size: u32,
    pub object_index: ppf_cts_compute::Handle,
    pub object_index_size: u32,
    pub static_object_index: ppf_cts_compute::Handle,
    pub static_object_index_size: u32,
}

impl StatisticsRefs {
    /// The channel a scene that configures no statistics objects gets, and what
    /// a fixture with no interest in the channel passes.
    ///
    /// REAL ZERO-LENGTH HANDLES, NEVER `Handle::NONE`. A generated entry point
    /// resolves every buffer field against the arena table BEFORE the body
    /// runs, so an optional array must name a bound arena even where the body
    /// will not read it; `Handle::NONE` carries `u32::MAX` and is out of
    /// bounds. That is the arena rule arriving at the seam unchanged, and its
    /// symptom is the same: an assert naming a generated
    /// file nobody wrote, in exactly the scenes that omit the table, which
    /// reads like those scenes rather than like the field.
    ///
    /// It matches what `SolverState::allocate` produces for such a scene rather
    /// than approximating it, so a fixture and a live run take the same path.
    ///
    /// No PRODUCTION caller: a live run gets its channel from
    /// `SolverState::allocate`, whether or not the scene configures statistics
    /// objects. What reads this are three fixtures over scenes that configure
    /// none: `assemble_one` and
    /// `a_vertex_past_the_collider_surface_comes_back_through_the_diagnostic_channel`
    /// in `driver/collider.rs`, and `assemble_against_collider` in this file's
    /// test module.
    #[allow(dead_code)]
    pub fn absent(device: &mut impl Device) -> Result<Self, ppf_cts_compute::Fault> {
        let handle = device.alloc(0, size_of::<u32>(), align_of::<u32>(),
                                  AllocLabel("statistics.absent"))?;
        Ok(Self {
            contact_count: handle,
            contact_count_size: 0,
            object_index: handle,
            object_index_size: 0,
            static_object_index: handle,
            static_object_index_size: 0,
        })
    }
}

struct NarrowPhaseInputs {
    memory: Option<FrictionMemoryRefs>,
    /// The per-object statistics channel; see [`StatisticsRefs`].
    statistics: StatisticsRefs,
    /// The SAND grain inputs to the point-point embed. Inert for a scene with no grain: `grain_inv_inertia`
    /// is all zeros and every grain branch reads false.
    grain_inv_inertia: ppf_cts_compute::Handle,
    grain_omega: ppf_cts_compute::Handle,
    /// The three per-vertex friction accumulators, owned by `SolverState` for
    /// the same reason `grain_omega` is: they must exist in a scene this layer
    /// is not built for.
    grain_torque: ppf_cts_compute::Handle,
    grain_stiffness: ppf_cts_compute::Handle,
    grain_normal: ppf_cts_compute::Handle,
    dt: f32,
    x0: ppf_cts_compute::Handle,
    x: ppf_cts_compute::Handle,
    face: ppf_cts_compute::Handle,
    edge: ppf_cts_compute::Handle,
    vertex_prop: ppf_cts_compute::Handle,
    face_prop: ppf_cts_compute::Handle,
    edge_prop: ppf_cts_compute::Handle,
    vertex_param: ppf_cts_compute::Handle,
    face_param: ppf_cts_compute::Handle,
    edge_param: ppf_cts_compute::Handle,
    vertex_edge_index: ppf_cts_compute::Handle,
    vertex_edge_offset: ppf_cts_compute::Handle,
    has_vertex_edge: u32,
    vertex_face_index: ppf_cts_compute::Handle,
    vertex_face_offset: ppf_cts_compute::Handle,
    has_vertex_face: u32,
    edge_face_index: ppf_cts_compute::Handle,
    edge_face_offset: ppf_cts_compute::Handle,
    has_edge_face: u32,
    start_link: StartLinkRefs,
    /// The ELASTIC SNAPSHOT the dynamic stiffness reads, which is `tmp_fixed`
    /// and never the matrix being assembled into.
    fixed_index: ppf_cts_compute::Handle,
    fixed_offset: ppf_cts_compute::Handle,
    fixed_value: ppf_cts_compute::Handle,
    row_count: u32,
    /// The three `ParamSet` fields the visitors read, taken here rather than
    /// crossing as a pointer to the whole struct.
    friction_mode: u32,
    barrier_id: u32,
    friction_eps: f32,
    /// THE RESIDUAL EVERY FRICTION TERM ANCHORS ITSELF ON, a COPY of the force
    /// vector taken before this pass rather than the vector itself. Every
    /// contact here deposits into that vector through atomics, so a pair
    /// reading it directly would read a row another pair had already moved.
    residual: ppf_cts_compute::Handle,
}

/// The inputs half of the collision-mesh passes.
///
/// A DRIVER-LOCAL struct, as [`NarrowPhaseInputs`] is and for the same reason.
/// It carries no barrier selector: the collision-mesh passes assemble the
/// one-sided PUSH barrier at all three sites rather than the family the scene
/// selects, so `ParamSet::barrier` is not one of the fields they read.
struct CollisionInputs {
    memory: Option<FrictionMemoryRefs>,
    /// The per-object statistics channel; see [`StatisticsRefs`].
    statistics: StatisticsRefs,
    x0: ppf_cts_compute::Handle,
    x: ppf_cts_compute::Handle,
    face: ppf_cts_compute::Handle,
    edge: ppf_cts_compute::Handle,
    vertex_prop: ppf_cts_compute::Handle,
    face_prop: ppf_cts_compute::Handle,
    edge_prop: ppf_cts_compute::Handle,
    vertex_param: ppf_cts_compute::Handle,
    face_param: ppf_cts_compute::Handle,
    edge_param: ppf_cts_compute::Handle,
    start_link: StartLinkRefs,
    /// The static side, at ONE POSE: it has no start and no end.
    static_x: ppf_cts_compute::Handle,
    static_face: ppf_cts_compute::Handle,
    static_edge: ppf_cts_compute::Handle,
    static_vertex_prop: ppf_cts_compute::Handle,
    static_face_prop: ppf_cts_compute::Handle,
    static_edge_prop: ppf_cts_compute::Handle,
    static_vertex_param: ppf_cts_compute::Handle,
    static_face_param: ppf_cts_compute::Handle,
    static_edge_param: ppf_cts_compute::Handle,
    fixed_index: ppf_cts_compute::Handle,
    fixed_offset: ppf_cts_compute::Handle,
    fixed_value: ppf_cts_compute::Handle,
    row_count: u32,
    friction_mode: u32,
    friction_eps: f32,
    /// THE RESIDUAL EVERY FRICTION TERM ANCHORS ITSELF ON, a COPY of the force
    /// vector taken before this pass rather than the vector itself. Every
    /// contact here deposits into that vector through atomics, so a pair
    /// reading it directly would read a row another pair had already moved.
    residual: ppf_cts_compute::Handle,
    dt: f32,
}

/// # Safety
/// `data`, `param` and both position arrays must outlive the call.
impl Contact {
    unsafe fn narrow_phase_inputs(
        &self,
        _data: &DataSet,
        mesh: MeshRefs,
        param: *const ParamSet,
        assembly_dt: f32,
        x0: ppf_cts_compute::Handle,
        x: ppf_cts_compute::Handle,
        reference: &mut FixedCsr<'_>,
        // THE GRAIN SPIN COMES FROM THE CALLER, `SolverState` being its single
        // owner: the recover and the integrate write it, so a copy held here
        // would be seeded once and never see either.
        grain_omega: ppf_cts_compute::Handle,
        grain_torque: ppf_cts_compute::Handle,
        grain_stiffness: ppf_cts_compute::Handle,
        grain_normal: ppf_cts_compute::Handle,
        residual: ppf_cts_compute::Handle,
        statistics: StatisticsRefs,
        memory: Option<FrictionMemoryRefs>,
    ) -> NarrowPhaseInputs {
        let pattern = reference.pattern();
        NarrowPhaseInputs {
            statistics,
            memory,
            grain_inv_inertia: self.grain_inv_inertia.handle(),
            grain_omega,
            grain_torque,
            grain_stiffness,
            grain_normal,
            dt: assembly_dt,
            x0: x0,
            x: x,
            face: mesh.face,
            edge: mesh.edge,
            vertex_prop: mesh.vertex_prop,
            face_prop: mesh.face_prop,
            edge_prop: mesh.edge_prop,
            vertex_param: mesh.vertex_param,
            face_param: mesh.face_param,
            edge_param: mesh.edge_param,
            vertex_edge_index: mesh.vertex_edge_index,
            vertex_edge_offset: mesh.vertex_edge_offset,
            has_vertex_edge: mesh.has_vertex_edge,
            vertex_face_index: mesh.vertex_face_index,
            vertex_face_offset: mesh.vertex_face_offset,
            has_vertex_face: mesh.has_vertex_face,
            edge_face_index: mesh.edge_face_index,
            edge_face_offset: mesh.edge_face_offset,
            has_edge_face: mesh.has_edge_face,
            start_link: mesh.start_link,
            fixed_index: mesh.fixed_index,
            fixed_offset: mesh.fixed_offset,
            fixed_value: reference.value_handle(),
            row_count: pattern.rows,
            friction_mode: (*param).friction_mode as u32,
            barrier_id: (*param).barrier as u32,
            friction_eps: (*param).friction_eps,
            residual,
        }
    }
}
#[cfg(all(test, feature = "cpu"))]
#[path = "contact_twopass_tests.rs"]
mod twopass_tests;

#[cfg(test)]
mod tests {
    use super::*;
    // The four element records the fixtures build by hand. Production code here
    // names them only through a handle, so they are a test-only import.
    use crate::data::{FaceParam, FaceProp, VertexParam, VertexProp};
    use crate::driver::launch::host_device;

    #[test]
    fn rigid_batch_cuts_require_native_unambiguous_matching_slots() {
        fn row(a:u32,b:u32,t:f32)->[u32;ccd::OVERLAP_WORDS] {
            [0,0x5050_4631,a,b,t.to_bits(),0]
        }
        let times=[0.0001_f32,0.0002,0.0003,0.0004,0.001,0.0,f32::NAN];
        let mut words=Vec::new();
        for r in [row(4,2,times[0]),row(2,4,times[1]),row(8,7,times[2]),
            [0,0x5050_4632,1,2,times[3].to_bits(),0],row(3,4,times[4]),
            row(3,4,times[5]),row(3,4,times[6])] {words.extend(r);}
        // Reject an otherwise valid record whose time is from a different pass.
        words[2*ccd::OVERLAP_WORDS+4]=(0.00025_f32).to_bits();
        let result=rigid_batch_witnesses(times[0],&times,&words,&[],&[]);
        assert_eq!(result,vec![((1,3),times[0])]);
        assert!(rigid_batch_witnesses(times[0],&times,&words[..words.len()-1],&[],&[]).is_empty());
        assert!(rigid_batch_witnesses(0.0,&times,&words,&[],&[]).is_empty());
    }

    #[test]
    fn rigid_local_uniqueness_rejects_ambiguous_near_slots() {
        let a=0.0002_f32;
        let b=0.00022_f32;
        let times=[a,b];
        let mut records=Vec::new();
        records.extend([0,0x5050_4631,2,3,a.to_bits(),0]);
        records.extend([0,0x5050_4632,2,3,b.to_bits(),0]);
        assert!(!rigid_local_unique(a,(1,2),&times,&records,&[],&[]));
        records[ccd::OVERLAP_WORDS+1]=0x5050_4631;
        records[ccd::OVERLAP_WORDS+4]=a.to_bits();
        assert!(!rigid_local_unique(a,(1,2),&times,&records,&[],&[]));
        records[ccd::OVERLAP_WORDS+4]=b.to_bits();
        assert!(rigid_local_unique(a,(1,2),&times,&records,&[],&[]));
        records[ccd::OVERLAP_WORDS+3]=4;
        assert!(!rigid_local_unique(a,(1,2),&times,&records,&[],&[]));
    }

    #[test]
    fn rigid_batch_cuts_order_unique_pairs_and_limit_to_eight() {
        let times=vec![0.0002_f32;10];
        let mut words=Vec::new();
        for i in (0..10u32).rev() {
            words.extend([0,0x5050_4631,1,i+2,times[0].to_bits(),0]);
        }
        let result=rigid_batch_witnesses(times[0],&times,&words,&[],&[]);
        assert_eq!(result.len(),8);
        assert_eq!(result.first().unwrap().0,(0,1));
        assert_eq!(result.last().unwrap().0,(0,8));
    }

    #[test]
    fn after_release_capture_is_confined_to_rigid_schedule() {
        use CutCapture::*;
        assert!(Rigid.after_release_eligible(true, true));
        for (mode, finish, released) in [(Disabled, true, true), (Primitive, true, true),
            (Rigid, false, true), (Rigid, true, false), (Rigid, false, false)] {
            assert!(!mode.after_release_eligible(finish, released));
        }
        for step in 0..40 {
            for mode in [Disabled, Primitive] {
                assert_eq!(mode.on_step_after_release(step, 128, true), mode.on_step(step, 128));
            }
            assert_eq!(Rigid.on_step_after_release(step, 128, false), Rigid.on_step(step, 128));
            assert_eq!(Rigid.on_step_after_release(step, 128, true) == Rigid,
                step >= 4 && step % 4 == 0);
        }
        // Preserve the original end-of-budget capture even off schedule.
        assert_eq!(Rigid.on_step_after_release(18, 19, true), Rigid);
    }
    #[test]
    fn experimental_rigid_pressure_capture_keeps_other_paths_unchanged() {
        use CutCapture::*;
        assert!(Rigid.early_pressure_eligible(true, true));
        for (mode, enabled, finish) in [(Disabled,true,true),(Primitive,true,true),
            (Rigid,false,true),(Rigid,true,false)] {
            assert!(!mode.early_pressure_eligible(enabled,finish));
        }
        for step in 1..16 {
            assert_eq!(Rigid.for_early_mesh(Disabled,step,true)==Rigid, step>=4 && step%2==0);
            assert_eq!(Rigid.for_early_mesh(Disabled,step,false), Disabled);
            assert_eq!(Primitive.for_early_mesh(Primitive,step,true), Primitive);
            assert_eq!(Disabled.for_early_mesh(Disabled,step,true), Disabled);
        }
        assert_eq!(Rigid.for_early_mesh(Rigid,5,true),Rigid);
    }

    // Exercise the generated EE entry directly. Frontend validation rejects
    // unallowed coincident start geometry before the assembler can see it.
    #[cfg(feature = "cpu")]
    #[test]
    fn edge_pair_cache_preserves_native_order_and_overlap() {
        use crate::data::{Barrier, EdgeParam, EdgeProp, FrictionMode};
        use ppf_cts_compute::Buffer;
        fn buffer<T: Pod + Default>(device: &mut impl Device, cells: &[T]) -> Buffer<T> {
            let mut b = Buffer::default();
            b.size(device, cells.len(), AllocLabel("test.ee_pair_cache")).unwrap();
            b.write(device, 0, cells).unwrap();
            b
        }
        fn cells<T: Pod + Default>(device: &mut impl Device, b: &Buffer<T>) -> Vec<T> {
            let mut result = vec![T::default(); b.len()];
            b.read(device, 0, &mut result).unwrap();
            result
        }
        fn float_bits(device: &mut impl Device, b: &Buffer<f32>) -> Vec<u32> {
            cells(device, b).into_iter().map(f32::to_bits).collect()
        }
        rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
            let mut device = host_device();
            // Edge 0 is crossed by 1/2 at zero and approached by 3/4 at
            // positive gaps. The BVH visits 4,3,2,1,0, so 2's overlap must win
            // over 1's even though 1 has the lower primitive index.
            let positions: [f32; 30] = [
                -1.0, 0.0,  0.0, 1.0, 0.0, 0.0,
                 0.0, 0.0, -1.0, 0.0, 0.0, 1.0,
                 0.5, 0.0, -1.0, 0.5, 0.0, 1.0,
                -0.5, 0.05, -1.0, -0.5, 0.05, 1.0,
                -0.75, 0.08, -1.0, -0.75, 0.08, 1.0,
            ];
            let mut start = positions;
            start[20] -= 0.01;
            start[23] -= 0.01;
            let x0 = buffer(&mut device, &start);
            let x = buffer(&mut device, &positions);
            let edge = buffer(&mut device, &(0..10u32).collect::<Vec<_>>());
            let vertex = buffer(&mut device, &[VertexProp { mass: 1.0, ..Default::default() }; 10]);
            let edge_prop = buffer(&mut device, &[EdgeProp { mass: 1.0, ..Default::default() }; 5]);
            let param = buffer(&mut device, &[EdgeParam { ghat: 0.15, friction: 0.4, ..Default::default() }]);
            let indices = buffer(&mut device, &(0..10u32).collect::<Vec<_>>());
            let offsets = buffer(&mut device, &(0..=10u32).collect::<Vec<_>>());
            let reference = buffer(&mut device, &[0.0f32; 90]);
            let residual = buffer(&mut device, &[0.0f32; 30]);
            let object = buffer(&mut device, &[0u32, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
            let nodes = buffer(&mut device, &[1u32, 0, 2, 0, 3, 0, 4, 0, 5, 0, 1, 2, 3, 4, 7, 5, 6, 8]);
            let active = Aabb { min: [-2.0; 3], max: [2.0; 3], active: true };
            let aabbs = buffer(&mut device, &[active; 9]);
            let mut queries = [Aabb::default(); 5];
            queries[0] = active;
            let query = buffer(&mut device, &queries);
            let mut cache = EdgePairCache::default();
            let mut run = |limit: Option<usize>, expect_replay: bool| {
                let force = buffer(&mut device, &[0.0f32; 30]);
                let fixed = buffer(&mut device, &[0.0f32; 90]);
                let claim = buffer(&mut device, &[0u32]);
                let row = buffer(&mut device, &[0u32; 80]);
                let col = buffer(&mut device, &[0u32; 80]);
                let block = buffer(&mut device, &[0.0f32; 9 * 80]);
                let stats = buffer(&mut device, &[0u32; 5]);
                let overlap = buffer(&mut device, &[0u32; ccd::OVERLAP_WORDS * 5]);
                let assembled = buffer(&mut device, &[0u32]);
                let native = ContactEdgeEdgeTraverseArgs {
                    // Match the memory-disabled production dispatch: the
                    // generated ABI still resolves each handle to a live arena.
                    memory_word0: residual.handle(), memory_word1: residual.handle(),
                    memory_slip: residual.handle(), memory_count: 0,
                    record_word0: residual.handle(), record_word1: residual.handle(),
                    record_vertex: residual.handle(), record_float: residual.handle(),
                    record_count: residual.handle(), record_capacity: 0, mesh_memory_active: 0,
                    statistics_contact_count: stats.handle(), statistics_contact_count_size: 5,
                    statistics_object_index: object.handle(), statistics_object_index_size: 10,
                    x0: x0.handle(), x: x.handle(), edge: edge.handle(), vertex_prop: vertex.handle(),
                    start_link_index: indices.span(0, 0),
                    start_link_offset: offsets.span(0, 0), has_start_link: 0,
                    edge_prop: edge_prop.handle(), edge_param: param.handle(),
                    fixed_index: indices.handle(), fixed_offset: offsets.handle(),
                    fixed_value: reference.handle(), row_count: 10,
                    friction_mode: FrictionMode::Mean as u32, barrier_id: Barrier::Cubic as u32,
                    friction_eps: 1e-5, residual: residual.handle(), dt: 0.01,
                    out_vertex_force: force.handle(), out_fixed_value: fixed.handle(),
                    dyn_claim: claim.handle(), dyn_row: row.handle(), dyn_column: col.handle(),
                    dyn_block: block.handle(), dyn_capacity: 80,
                    node: nodes.handle(), node_count: 9, tree_aabb: aabbs.handle(), root: 8,
                    query: query.handle(), assembled: assembled.handle(), out_overlap: overlap.handle(),
                    count: 5, seam_arena_count: 0,
                };
                if let Some(n) = limit {
                    let pair_claim = buffer(&mut device, &[0u32]);
                    let pair = buffer(&mut device, &[0u32; 10]);
                    let list = ContactEdgeEdgeListArgs {
                        x: native.x, edge: native.edge, vertex_prop: native.vertex_prop,
                        start_link_index: native.start_link_index, start_link_offset: native.start_link_offset,
                        has_start_link: native.has_start_link, edge_prop: native.edge_prop,
                        edge_param: native.edge_param, friction_mode: native.friction_mode,
                        dyn_capacity: 0, dyn_row: pair.handle(), barrier_id: 0,
                        assembled: pair_claim.handle(), statistics_contact_count_size: 0,
                        statistics_object_index_size: 0, row_count: 0, friction_eps: 0.0, dt: 0.0,
                        node: native.node, node_count: native.node_count, tree_aabb: native.tree_aabb,
                        root: native.root, query: native.query, claim: pair_claim.handle(),
                        pair: pair.handle(), capacity: 5, count: 5, seam_arena_count: 0,
                    };
                    if expect_replay {
                        let (collect, replay, _) = unsafe {
                            cache.records(&mut device, &list, true, n).unwrap().unwrap()
                        };
                        unsafe { device.launch_disjoint_probe("test.ee_pair_cache.collect", &collect, 5).unwrap().unwrap(); }
                        let mut counts = [0; 5];
                        cache.words.read(&mut device, 0, &mut counts).unwrap();
                        assert_eq!(counts, [4, 0, 0, 0, 0]);
                        // An inactive query proves that replay uses the cached primitives.
                        let inactive = buffer(&mut device, &[Aabb::default(); 5]);
                        let replay = ContactEdgeEdgeListArgs { query: inactive.handle(), ..replay };
                        unsafe { device.launch("test.ee_pair_cache.replay", &replay, 5).unwrap(); }
                    } else if n == 0 {
                        unsafe { device.launch("test.ee_pair_cache.list", &list, 5).unwrap(); }
                    } else {
                        assert!(unsafe { cache.gather(&mut device, &list, true, n).unwrap() });
                    }
                    assert_eq!(cells(&mut device, &pair_claim), [4]);
                    assert_eq!(&cells(&mut device, &pair)[..8], &[0, 4, 0, 3, 0, 2, 0, 1]);
                    // The two overlaps straddle the batch boundary. Only the first may report.
                    for (first, count) in [(0, 3), (3, 1)] {
                        let embed = ContactEdgeEdgePairsArgs {
                            memory_word0: native.memory_word0,
                            memory_word1: native.memory_word1,
                            memory_slip: native.memory_slip,
                            memory_count: native.memory_count,
                            record_word0: native.record_word0,
                            record_word1: native.record_word1,
                            record_vertex: native.record_vertex,
                            record_float: native.record_float,
                            record_count: native.record_count,
                            record_capacity: native.record_capacity,
                            mesh_memory_active: native.mesh_memory_active,
                            statistics_contact_count: native.statistics_contact_count,
                            statistics_contact_count_size: native.statistics_contact_count_size,
                            statistics_object_index: native.statistics_object_index,
                            statistics_object_index_size: native.statistics_object_index_size,
                            x0: native.x0,
                            x: native.x,
                            edge: native.edge,
                            vertex_prop: native.vertex_prop,
                            start_link_index: native.start_link_index,
                            start_link_offset: native.start_link_offset,
                            has_start_link: native.has_start_link,
                            edge_prop: native.edge_prop,
                            edge_param: native.edge_param,
                            fixed_index: native.fixed_index,
                            fixed_offset: native.fixed_offset,
                            fixed_value: native.fixed_value,
                            row_count: native.row_count,
                            friction_mode: native.friction_mode,
                            barrier_id: native.barrier_id,
                            friction_eps: native.friction_eps,
                            residual: native.residual,
                            dt: native.dt,
                            out_vertex_force: native.out_vertex_force,
                            out_fixed_value: native.out_fixed_value,
                            dyn_claim: native.dyn_claim,
                            dyn_row: native.dyn_row,
                            dyn_column: native.dyn_column,
                            dyn_block: native.dyn_block,
                            dyn_capacity: native.dyn_capacity,
                            assembled: native.assembled,
                            out_overlap: native.out_overlap,
                            pair: pair.span(2 * first, 2 * count),
                            claim: pair_claim.handle(), found: 4, count: count as u32, seam_arena_count: 0,
                        };
                        unsafe { device.launch("test.ee_pair_cache.pairs", &embed, count as u32).unwrap(); }
                    }
                } else {
                    unsafe { device.launch("test.ee_pair_cache.native", &native, 5).unwrap(); }
                }
                let overlap = cells(&mut device, &overlap);
                assert_eq!(&overlap[..6], &[1, 6, 0, 5, 0, 0]);
                let assembled = cells(&mut device, &assembled);
                assert_eq!(assembled, [2]);
                let stats = cells(&mut device, &stats);
                assert_eq!(stats, [2, 0, 0, 1, 1]);
                let claim = cells(&mut device, &claim);
                assert!(claim[0] > 0);
                let force = float_bits(&mut device, &force);
                assert!(force.iter().any(|&bits| bits & 0x7fff_ffff != 0));
                [force, float_bits(&mut device, &fixed), claim, stats, overlap, assembled,
                 cells(&mut device, &row), cells(&mut device, &col), float_bits(&mut device, &block)]
            };
            let expected = run(None, false);
            assert_eq!(run(Some(0), false), expected);
            assert_eq!(run(Some(16), true), expected);
            assert_eq!(run(Some(16), false), expected);
            assert_eq!(run(Some(1), false), expected);
        });
    }

    /// The oracle for [`first_assembly_overlap`]: every vertex report in
    /// ascending slot order, then every edge report, each read through the one
    /// decoder the host reads an assembly report with.
    fn host_first_assembly_overlap(vertex: &[u32], edge: &[u32]) -> Option<ccd::AssemblyOverlap> {
        vertex
            .chunks(ccd::OVERLAP_WORDS)
            .chain(edge.chunks(ccd::OVERLAP_WORDS))
            .find_map(ccd::decode_assembly_overlap)
    }

    /// Report arrays for the given slot counts, each flag written as
    /// `(on the vertex array, slot, kind)` with a record that names its slot.
    fn overlap_reports(
        vertex_slots: usize,
        edge_slots: usize,
        flags: &[(bool, usize, u32)],
    ) -> (Vec<u32>, Vec<u32>) {
        let mut vertex = vec![0u32; ccd::OVERLAP_WORDS * vertex_slots];
        let mut edge = vec![0u32; ccd::OVERLAP_WORDS * edge_slots];
        for &(on_vertex, slot, kind) in flags {
            let words = if on_vertex { &mut vertex } else { &mut edge };
            let record = [
                1u32,
                kind,
                slot as u32,
                slot as u32 + 1,
                (0.25f32 + slot as f32).to_bits(),
                0.5f32.to_bits(),
            ];
            words[ccd::OVERLAP_WORDS * slot..ccd::OVERLAP_WORDS * (slot + 1)]
                .copy_from_slice(&record);
        }
        (vertex, edge)
    }

    fn select_on_device(
        device: &mut impl Device,
        fold: &mut crate::driver::reduce::DeviceWordFold,
        vertex_words: &[u32],
        edge_words: &[u32],
    ) -> Option<ccd::AssemblyOverlap> {
        let mut vertex = readback::<u32>(device, vertex_words.len(), "test.overlap_vertex")
            .expect("the vertex reports size");
        vertex.seed(device, vertex_words).expect("the vertex reports seed");
        let mut edge = readback::<u32>(device, edge_words.len(), "test.overlap_edge")
            .expect("the edge reports size");
        edge.seed(device, edge_words).expect("the edge reports seed");
        first_assembly_overlap(
            device,
            fold,
            &mut vertex,
            vertex_words.len() / ccd::OVERLAP_WORDS,
            &mut edge,
            edge_words.len() / ccd::OVERLAP_WORDS,
        )
        .expect("the selection runs")
    }

    #[test]
    fn the_device_overlap_selection_names_the_pair_the_host_scan_names() {
        let mut device = host_device();
        let mut fold = crate::driver::reduce::DeviceWordFold::default();
        let cases: &[(usize, usize, &[(bool, usize, u32)])] = &[
            // Nothing to reduce, and the healthy case over both arrays.
            (0, 0, &[]),
            (1, 0, &[]),
            (300, 700, &[]),
            // Slot zero, and the last vertex slot in the second leaf block.
            (5, 0, &[(true, 0, 6), (true, 4, 6)]),
            (300, 700, &[(true, 299, 6)]),
            // A vertex report outranks an edge report at a lower slot.
            (300, 700, &[(false, 0, 9), (true, 299, 7)]),
            // Two edge reports straddling a leaf block boundary: the lower wins.
            (300, 700, &[(false, 513, 8), (false, 512, 9)]),
            // A sweep kind, an unknown kind and a kind just below the assembly's
            // are flagged and skipped, as the decoder skips them.
            (300, 700, &[(true, 5, 3), (true, 6, 10), (true, 7, 5), (false, 40, 6)]),
            // Every assembly kind at once: the lowest vertex slot names kind 9.
            (8, 8, &[(true, 3, 9), (true, 4, 6), (false, 0, 7), (false, 1, 8)]),
            // Three rungs over the vertex leaves.
            (65_537, 3, &[(true, 65_536, 6), (false, 2, 7)]),
            // No vertex report array at all.
            (0, 70_000, &[(false, 69_999, 8)]),
        ];
        for &(vertex_slots, edge_slots, flags) in cases {
            let (vertex, edge) = overlap_reports(vertex_slots, edge_slots, flags);
            assert_eq!(
                select_on_device(&mut device, &mut fold, &vertex, &edge),
                host_first_assembly_overlap(&vertex, &edge),
                "vertex_slots={vertex_slots} edge_slots={edge_slots} flags={flags:?}"
            );
        }
    }

    #[test]
    fn the_device_overlap_selection_agrees_with_the_host_scan_on_scattered_flags() {
        let mut device = host_device();
        let mut fold = crate::driver::reduce::DeviceWordFold::default();
        let mut state = 0x9e37_79b9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for trial in 0..40 {
            let vertex_slots = (next() % 3000) as usize;
            let edge_slots = (next() % 3000) as usize;
            let wanted = next() % 6;
            let mut flags = Vec::new();
            for _ in 0..wanted {
                let on_vertex = next() % 2 == 0;
                let slots = if on_vertex { vertex_slots } else { edge_slots };
                if slots > 0 {
                    flags.push((on_vertex, next() as usize % slots, next() % 12));
                }
            }
            let (vertex, edge) = overlap_reports(vertex_slots, edge_slots, &flags);
            assert_eq!(
                select_on_device(&mut device, &mut fold, &vertex, &edge),
                host_first_assembly_overlap(&vertex, &edge),
                "trial {trial}: vertex_slots={vertex_slots} edge_slots={edge_slots} flags={flags:?}"
            );
        }
    }

    #[test]
    #[ignore = "release timing experiment"]
    fn benchmark_contact_overlap_selection() {
        let mut device = host_device();
        let mut fold = crate::driver::reduce::DeviceWordFold::default();
        for vertex_slots in [16_384usize, 262_144, 1_048_576] {
            // About three edges per vertex, and a healthy step flags nothing,
            // so the host scan runs to the end of both arrays.
            let edge_slots = 3 * vertex_slots;
            let (vertex_words, edge_words) = overlap_reports(vertex_slots, edge_slots, &[]);
            let mut vertex = readback::<u32>(&mut device, vertex_words.len(), "bench.vertex")
                .expect("sizes");
            vertex.seed(&mut device, &vertex_words).expect("seeds");
            let mut edge =
                readback::<u32>(&mut device, edge_words.len(), "bench.edge").expect("sizes");
            edge.seed(&mut device, &edge_words).expect("seeds");
            let mut samples = [Vec::new(), Vec::new()];
            for repetition in 0..10 {
                for mode in [repetition % 2, 1 - repetition % 2] {
                    let start = std::time::Instant::now();
                    let found = if mode == 0 {
                        let _ = vertex.handle();
                        let _ = edge.handle();
                        vertex.download(&mut device).expect("downloads");
                        edge.download(&mut device).expect("downloads");
                        host_first_assembly_overlap(vertex.host(), edge.host())
                    } else {
                        first_assembly_overlap(
                            &mut device,
                            &mut fold,
                            &mut vertex,
                            vertex_slots,
                            &mut edge,
                            edge_slots,
                        )
                        .expect("selects")
                    };
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    assert!(found.is_none());
                    if repetition > 1 {
                        samples[mode].push(elapsed);
                    }
                }
            }
            for (mode, times) in samples.iter_mut().enumerate() {
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "overlap-select vertex_slots={vertex_slots} edge_slots={edge_slots} path={} \
                     median_ms={:.6} min_ms={:.6} max_ms={:.6}",
                    if mode == 0 { "host" } else { "device" },
                    times[4],
                    times[0],
                    times[7]
                );
            }
        }
    }

    // WHAT REMAINS A DIRECT CALL IN THIS FILE, AND WHY. Nothing in the driver
    // above: every dispatch the contact subsystem makes goes through
    // `Device::launch`. The three below are ORACLES, reached only from the test
    // that follows them, and a test calling a shared body directly is a test
    // rather than a driver reaching around the seam. What that test compares is
    // arithmetic no shared body checks, so the oracle has to be the body itself.
    //
    // Each takes a thread range, so each IS a dispatch by the property that
    // defines one, which is why it may be named here and nowhere above. None
    // has a production caller on any backend: the body they wrap,
    // `extend_contact_force_hessian`, is reached in production from INSIDE
    // the narrow-phase visitors `entrypoints/shim_contact.cpp` and
    // `entrypoints/shim_collider.cpp` dispatch, so these three launchers exist for
    // the arity the test wants to call one at a time.
    extern "C" {
        fn extend_contact2_entry(
            weight: *const f32,
            force: *const f32,
            hessian: *const f32,
            extended_force: *mut f32,
            extended_hessian: *mut f32,
            begin: u32,
            end: u32,
        );
        fn extend_contact3_entry(
            weight: *const f32,
            force: *const f32,
            hessian: *const f32,
            extended_force: *mut f32,
            extended_hessian: *mut f32,
            begin: u32,
            end: u32,
        );
        fn extend_contact4_entry(
            weight: *const f32,
            force: *const f32,
            hessian: *const f32,
            extended_force: *mut f32,
            extended_hessian: *mut f32,
            begin: u32,
            end: u32,
        );
    }

    /// One contact's extended force and Hessian, from the shared body.
    fn extend(arity: usize, weight: &[f32], force: [f32; 3], hessian: [f32; 9]) -> (Vec<f32>, Vec<f32>) {
        let n = arity;
        let mut extended_force = vec![0.0f32; 3 * n];
        let mut extended_hessian = vec![0.0f32; 9 * n * n];
        // Safety: every buffer is sized for one element of this arity, which is
        // what the entry point writes over the range [0, 1).
        unsafe {
            let (w, f, h) = (weight.as_ptr(), force.as_ptr(), hessian.as_ptr());
            let (ef, eh) = (extended_force.as_mut_ptr(), extended_hessian.as_mut_ptr());
            match arity {
                2 => extend_contact2_entry(w, f, h, ef, eh, 0, 1),
                3 => extend_contact3_entry(w, f, h, ef, eh, 0, 1),
                _ => extend_contact4_entry(w, f, h, ef, eh, 0, 1),
            }
        }
        (extended_force, extended_hessian)
    }

    /// THE INDEXING THE SCATTER PERFORMS BY HAND, at every arity.
    ///
    /// `Contact::scatter` reads one 3x3 block out of a `3N x 3N` column-major
    /// matrix staged in a fixed 144-float slot, and the stride it uses is `3 *
    /// arity` rather than 12. That arithmetic is the one piece of the contact
    /// walk that no shared body checks: a wrong stride still produces a
    /// symmetric, plausible matrix, so the only symptom is a trajectory that is
    /// subtly wrong. This compares the extraction against the congruence the
    /// shared body is defined by, `w_i w_j H`.
    #[test]
    fn a_contacts_hessian_blocks_are_read_at_the_stride_its_arity_gives() {
        // Asymmetric on purpose: a symmetric H and equal weights hide a
        // transposed read and a swapped (i, j).
        let hessian = [1.0f32, 2.0, 3.0, 40.0, 50.0, 60.0, 700.0, 800.0, 900.0];
        let force = [7.0f32, -11.0, 13.0];
        for arity in [2usize, 3, 4] {
            let weight: Vec<f32> = (0..arity).map(|i| 1.0 + i as f32).collect();
            let (extended_force, extended_hessian) = extend(arity, &weight, force, hessian);
            let stride = 3 * arity;
            for i in 0..arity {
                for d in 0..3 {
                    let got = extended_force[3 * i + d];
                    let want = weight[i] * force[d];
                    assert_eq!(
                        got, want,
                        "arity {arity}: the force on vertex {i}, component {d}, reads {got} \
                         where the congruence gives {want}"
                    );
                }
            }
            for i in 0..arity {
                for j in 0..arity {
                    for c in 0..3usize {
                        for r in 0..3usize {
                            let got = extended_hessian[stride * (3 * j + c) + 3 * i + r];
                            let want = weight[i] * weight[j] * hessian[3 * c + r];
                            assert_eq!(
                                got, want,
                                "arity {arity}: block ({i}, {j}) element ({r}, {c}) reads \
                                 {got} where the congruence gives {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A 144-float slot holds every arity's matrix in its head, so the same
    /// extraction expression must reach the same numbers when the staging is
    /// the fixed-width buffer the walk actually uses.
    #[test]
    fn the_fixed_width_staging_slot_holds_each_arity_in_its_head() {
        let hessian = [1.0f32, 2.0, 3.0, 40.0, 50.0, 60.0, 700.0, 800.0, 900.0];
        let force = [7.0f32, -11.0, 13.0];
        for arity in [2usize, 3, 4] {
            let weight: Vec<f32> = (0..arity).map(|i| 1.0 + i as f32).collect();
            let (extended_force, extended_hessian) = extend(arity, &weight, force, hessian);
            let mut slot_force = [0.0f32; 12];
            let mut slot_hessian = [0.0f32; 144];
            slot_force[..3 * arity].copy_from_slice(&extended_force);
            slot_hessian[..9 * arity * arity].copy_from_slice(&extended_hessian);
            let stride = 3 * arity;
            for i in 0..arity {
                for j in 0..arity {
                    for c in 0..3usize {
                        for r in 0..3usize {
                            assert_eq!(
                                slot_hessian[stride * (3 * j + c) + 3 * i + r],
                                weight[i] * weight[j] * hessian[3 * c + r],
                                "arity {arity}: the fixed-width slot does not hold block \
                                 ({i}, {j}) where the stride says it does"
                            );
                        }
                    }
                }
            }
            assert_eq!(slot_force[3 * arity..], [0.0f32; 12][3 * arity..]);
        }
    }

    /// A dynamic vertex a millimetre above a static collider triangle, with the
    /// diagonal-only sparsity `builder.rs` registers for every vertex.
    ///
    /// Safety: `DataSet` is a `repr(C)` aggregate of `CVec` handles, plain
    /// integers and nested aggregates of the same, so an all-zero bit pattern is
    /// a valid inhabitant, and a zeroed `CVec` is the null handle `Drop` no-ops
    /// on. This is the fixture pattern `test_scene.rs` established.
    fn scene_over_a_collider(height: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::driver::test_scene::position;
        use crate::data::{Vec2u, Vec3u};

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![position(0.0, height, 0.0)];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 1;
        let rows: Vec<Vec<u32>> = vec![vec![0]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);

        // The collider: one triangle in the y = 0 plane, wide enough that the
        // vertex projects into its interior.
        let collider = vec![
            position(-1.0, 0.0, -1.0),
            position(1.0, 0.0, -1.0),
            position(0.0, 0.0, 1.0),
        ];
        data.constraint.mesh.vertex = CVec::from(&collider[..]);
        data.constraint.mesh.face = CVec::from(&[Vec3u::new(0, 1, 2)][..]);
        data.constraint.mesh.prop.vertex = CVec::from(&[VertexProp::default(); 3][..]);
        data.constraint.mesh.prop.face = CVec::from(&[FaceProp::default()][..]);
        data.constraint.mesh.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        let mut face_param = FaceParam::default();
        face_param.ghat = 0.01;
        face_param.offset = 0.0;
        face_param.friction = 0.0;
        data.constraint.mesh.param_arrays.face = CVec::from(&[face_param][..]);
        data
    }

    /// Two free grains on the x axis, `gap` apart, and NOTHING else.
    ///
    /// No faces, no edges and no collider, which is the shape of a faceless
    /// SAND cloud: the point-POINT sweep is the only one that can bound a step
    /// driving these two through each other, every other sweep needing a face
    /// or an edge to query against.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_of_two_grains(gap: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::Vec2u;
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-0.5 * gap, 0.0, 0.0),
            position(0.5 * gap, 0.0, 0.0),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop, prop][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 2;
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
        data
    }

    #[test]
    fn zero_offset_scan_tracks_current_grain_params_and_failed_updates() {
        use crate::driver::state::SolverState;

        let data = scene_of_two_grains(0.001);
        let mut device = host_device();
        let mut state = SolverState::default();
        unsafe {
            state.allocate(&mut device, &data).unwrap();
            let mesh = state.refs();
            let pose = state.positions.handle();
            let windows = Windows::default();
            let mut contact = Contact::allocate(&mut device, &data).unwrap();
            contact.zero_offset_scan = Some(intersection::ZeroOffsetProof::from_scene(&data));
            contact.rebuild_trees(&mut device, &data, mesh, pose, windows).unwrap();
            assert_eq!(contact.zero_offset_scan_skips(&device, &data, mesh, pose, windows), (false, true));
            state.contact = Some(contact);

            let scan = |state: &mut SolverState, device: &mut crate::driver::launch::HostDevice| {
                let mesh = state.refs();
                let contact = state.contact.as_mut().unwrap();
                contact.refresh_leaves(device, &data, mesh, pose, pose, 1.0, windows).unwrap();
                contact.check_intersection(device, &data, mesh, pose, pose, &[], &[], windows, false).unwrap()
            };
            assert!(scan(&mut state, &mut device).is_clean());

            let initial = data.param_arrays.vertex.as_slice()[0];
            let active = VertexParam { offset: 0.01, ..initial };
            assert!(state.restage_material_params(&mut device, &[], &[active, active], &[], &[]).is_err());
            let contact = state.contact.as_ref().unwrap();
            assert_eq!(contact.zero_offset_scan_skips(&device, &data, mesh, pose, windows), (false, false));
            assert!(scan(&mut state, &mut device).is_clean());

            state.restage_material_params(&mut device, &[], &[active], &[], &[]).unwrap();
            let report = scan(&mut state, &mut device);
            assert_eq!(report.found, 1);
            assert_eq!(report.records[0].itype, intersection::RECORD_POINT_POINT);
            state.restage_material_params(&mut device, &[], &[], &[], &[]).unwrap();
            assert_eq!(scan(&mut state, &mut device).found, 1, "an empty update keeps the live materials");

            state.restage_material_params(&mut device, &[], &[initial], &[], &[]).unwrap();
            let contact = state.contact.as_ref().unwrap();
            assert_eq!(contact.zero_offset_scan_skips(&device, &data, mesh, pose, windows), (false, true));
            assert!(scan(&mut state, &mut device).is_clean());
        }
    }

    /// Drive the two grains to `end_gap` and run the CCD line search.
    fn sweep_two_grains(gap: f32, end_gap: f32) -> f32 {
        let data = scene_of_two_grains(gap);
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.grain.x0");
            let a = crate::driver::test_scene::position(-0.5 * end_gap, 0.0, 0.0);
            let b = crate::driver::test_scene::position(0.5 * end_gap, 0.0, 0.0);
            let finish_host: [f32; 6] = [a[0], a[1], a[2], b[0], b[1], b[2]];
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.grain.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, &data, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device,
                    &data,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(
                filter.overlapping_start().is_none(),
                "a pair {gap} apart did not begin the step overlapping"
            );
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_two_grains_driven_through_each_other() {
        // 0.5 apart, commanded to swap places, so the separation closes by 1.0
        // over the step. The advance parks them at `park_floor(0.01) = 1e-4`,
        // so the answer is just under 0.5.
        //
        // THIS IS THE SWEEP A FACELESS CLOUD DEPENDS ON, and it is also the
        // scene shape that has no face tree at all: the point-face and both
        // collision-mesh sweeps must be SKIPPED here rather than dispatched
        // over a tree `rebuild_trees` never built.
        let toi = sweep_two_grains(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the grain sweep returned {toi}, not the ~0.4999 that stops two \
             grains at their contact offsets"
        );
    }

    #[test]
    fn two_grains_moving_apart_keep_the_whole_step() {
        let toi = sweep_two_grains(0.5, 1.5);
        assert_eq!(toi, 1.0, "two grains moving APART had their step cut to {toi}");
    }

    /// Two perpendicular edges, `separation` apart in z, and no faces.
    ///
    /// The only sweep that can bound a step driving these through each other is
    /// the edge-edge one; the four endpoints stay about 1.5 apart throughout, so
    /// the point-point sweep finds nothing and the answer is the edge pass's
    /// alone.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_of_two_edges(separation: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{EdgeParam, EdgeProp, Vec2u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-1.0, 0.0, 0.0),
            position(1.0, 0.0, 0.0),
            position(0.0, -1.0, separation),
            position(0.0, 1.0, separation),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 4][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 4;
        data.mesh.mesh.edge = CVec::from(&[Vec2u::new(0, 1), Vec2u::new(2, 3)][..]);
        let mut edge_prop = EdgeProp::default();
        edge_prop.mass = 1.0;
        edge_prop.fixed = false;
        edge_prop.param_index = 0;
        data.prop.edge = CVec::from(&[edge_prop; 2][..]);
        let mut edge_param = EdgeParam::default();
        edge_param.ghat = 0.01;
        edge_param.offset = 0.0;
        data.param_arrays.edge = CVec::from(&[edge_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1], vec![2], vec![3]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
        data
    }

    /// Drive the second edge from `separation` to `end_separation` in z.
    fn sweep_two_edges(separation: f32, end_separation: f32) -> f32 {
        sweep_edge_scene(scene_of_two_edges(separation), end_separation)
    }

    fn sweep_edge_scene(data: Box<crate::data::DataSet>, end_separation: f32) -> f32 {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.edge.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, 0.0, 0.0),
                crate::driver::test_scene::position(1.0, 0.0, 0.0),
                crate::driver::test_scene::position(0.0, -1.0, end_separation),
                crate::driver::test_scene::position(0.0, 1.0, end_separation),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.edge.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, &data, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device,
                    &data,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_two_edges_swept_across_each_other() {
        // Half a metre apart in z and commanded a full metre down, so an
        // unfiltered step crosses. The advance parks them at
        // `park_floor(0.01) = 1e-4`, so the answer is just under 0.5.
        //
        // IT ALSO EXERCISES THE `T_vf` SEED: the edge sweep opens its register
        // at the point-face minimum rather than at the ceiling, and here that
        // minimum is the whole step, so a seed wired to the wrong value would
        // show as a step cut to something other than this.
        let toi = sweep_two_edges(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the edge-edge sweep returned {toi}, not the ~0.4999 that stops two \
             edges at their contact offsets"
        );
    }

    #[test]
    fn two_edges_moving_apart_keep_the_whole_step() {
        let toi = sweep_two_edges(0.5, 1.5);
        assert_eq!(toi, 1.0, "two edges moving APART had their step cut to {toi}");
    }

    /// One free vertex `height` above a dynamic triangle, and no edges.
    ///
    /// The triangle's own vertices sit at least 1.1 away from the free one, so
    /// the point-POINT sweep finds nothing and the answer is the point-FACE
    /// pass's alone.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_over_a_dynamic_face(height: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{Vec2u, Vec3u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-1.0, 0.0, -1.0),
            position(1.0, 0.0, -1.0),
            position(0.0, 0.0, 1.0),
            position(0.0, height, 0.0),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 4][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam {
                ghat: 0.01,
                offset: 0.0,
                friction: 0.0,
            }][..],
        );
        data.surface_vert_count = 4;
        data.mesh.mesh.face = CVec::from(&[Vec3u::new(0, 1, 2)][..]);
        let mut face_prop = FaceProp::default();
        face_prop.mass = 1.0;
        face_prop.fixed = false;
        face_prop.param_index = 0;
        data.prop.face = CVec::from(&[face_prop][..]);
        let mut face_param = FaceParam::default();
        face_param.ghat = 0.01;
        face_param.offset = 0.0;
        data.param_arrays.face = CVec::from(&[face_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1], vec![2], vec![3]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);
        data
    }

    #[test]
    fn rigid_filter_prune_same_contact_restores_ccd_after_switches() {
        // Keep one Contact, device and tree for every transition. The point
        // crosses the triangle; a stale inactive face makes CCD miss it.
        let data = scene_over_a_dynamic_face(0.5);
        let mut device = host_device();
        let param = collision_param();
        unsafe {
            let mut contact = Contact::allocate(&mut device, &data).unwrap();
            let mut mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let refs = mesh.refs();
            let start = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32, 3 * data.vertex.curr.size as usize);
            let mut end = start.to_vec();
            end[10] = -0.5;
            let from = crate::driver::state::position_block(&mut device, start, "test.prune.from");
            let to = crate::driver::state::position_block(&mut device, &end, "test.prune.to");
            let (x0, x1) = (from.handle(), to.handle());
            contact.rebuild_trees(&mut device, &data, refs, x0, Windows::default()).unwrap();

            let mut user_vertices = StagedBuffer::<u32>::default();
            user_vertices.size(&mut device, 4, AllocLabel("test.prune.user_vertices")).unwrap();
            user_vertices.at().copy_from_slice(&[1; 4]);
            user_vertices.upload(&mut device).unwrap();
            let mut user_face = StagedBuffer::<u32>::default();
            user_face.size(&mut device, 1, AllocLabel("test.prune.user_face")).unwrap();
            user_face.at().copy_from_slice(&[1]);
            user_face.upload(&mut device).unwrap();
            let user_windows = Windows { vertex: Some(user_vertices.handle()), edge: None, face: Some(user_face.handle()) };
            let mut props = data.prop.vertex.as_slice().to_vec();
            let faces = [0, 1, 2];
            for (dead, user_window, expect_hit) in [
                (true, false, false),
                (false, false, true), // same-size filter replacement
                (true, false, false),
                (false, true, true), // private inactive -> user's active mask
                (false, false, true), // back to private selection, no dead items
            ] {
                for (i, prop) in props.iter_mut().enumerate() {
                    prop.collision_filter = if dead && i < 3 { 0x10 } else { 0 };
                }
                mesh.prop.write(&mut device, 0, &props).unwrap();
                let supplied = if user_window { user_windows } else { Windows::default() };
                let windows = contact.rigid_filter_windows(&mut device, true, true, user_window,
                    supplied, &props, &[], &faces).unwrap();
                if dead { assert!(windows.face.is_some()); }
                if user_window { assert_eq!(windows.face, user_windows.face); }
                contact.refresh_leaves(&mut device, &data, refs, x0, x1,
                    param.line_search_max_t, windows).unwrap();
                let hit = contact.line_search(&mut device, &data, refs, &param, x0, x1, windows)
                    .unwrap().time_of_impact();
                if expect_hit { assert!(hit > 0.49 && hit < 0.5, "expected CCD hit, got {hit}"); }
                else { assert_eq!(hit, 1.0, "excluded face stopped the point"); }
            }
        }
    }

    #[test]
    fn zero_offset_scan_preserves_a_face_edge_crossing() {
        use crate::cvec::CVec;
        use crate::data::{EdgeParam, EdgeProp, Vec2u};
        use crate::driver::state::{position_block, test_mesh_of};
        use crate::driver::test_scene::position;

        let mut data = scene_over_a_dynamic_face(0.5);
        let mut vertices = data.vertex.curr.as_slice().to_vec();
        vertices.push(position(0.0, -0.5, 0.0));
        data.vertex.curr = CVec::from(vertices.as_slice());
        data.vertex.prev = CVec::from(vertices.as_slice());
        let vertex_prop = data.prop.vertex.as_slice()[0];
        data.prop.vertex = CVec::from(&[vertex_prop; 5][..]);
        data.surface_vert_count = 5;
        data.mesh.mesh.edge = CVec::from(&[Vec2u::new(3, 4)][..]);
        data.prop.edge = CVec::from(&[EdgeProp { mass: 1.0, ..Default::default() }][..]);
        data.param_arrays.edge = CVec::from(&[EdgeParam { ghat: 0.01, ..Default::default() }][..]);
        let xyz: Vec<f32> = vertices.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();

        let mut device = host_device();
        unsafe {
            let mut contact = Contact::allocate(&mut device, &data).unwrap();
            let test_mesh = test_mesh_of(&mut device, &data);
            let mesh = test_mesh.refs();
            let points = position_block(&mut device, &xyz, "test.zero_offset.positions");
            let pose = points.handle();
            let windows = Windows::default();
            contact.rebuild_trees(&mut device, &data, mesh, pose, windows).unwrap();
            contact.zero_offset_scan = None;
            let ordinary = contact.check_intersection(&mut device, &data, mesh, pose, pose, &[], &[], windows, false).unwrap();
            contact.zero_offset_scan = Some(intersection::ZeroOffsetProof::from_scene(&data));
            assert_eq!(contact.zero_offset_scan_skips(&device, &data, mesh, pose, windows), (true, true));
            let skipped = contact.check_intersection(&mut device, &data, mesh, pose, pose, &[], &[], windows, false).unwrap();
            assert_eq!(ordinary.found, 1);
            assert_eq!(skipped.found, ordinary.found);
            assert_eq!(skipped.records[0].itype, intersection::RECORD_FACE_EDGE);
            assert_eq!((skipped.records[0].elem0, skipped.records[0].elem1),
                       (ordinary.records[0].elem0, ordinary.records[0].elem1));
        }
    }

    /// Drive the free vertex from `height` to `end_height` over the triangle.
    fn sweep_over_a_dynamic_face(height: f32, end_height: f32) -> f32 {
        sweep_scene_over_a_dynamic_face(scene_over_a_dynamic_face(height), end_height)
    }

    /// The same sweep over a scene the caller has already built, so a test can
    /// install Allow Existing Intersections' links on it first.
    fn sweep_scene_over_a_dynamic_face(
        data: Box<crate::data::DataSet>,
        end_height: f32,
    ) -> f32 {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.face.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, 0.0, -1.0),
                crate::driver::test_scene::position(1.0, 0.0, -1.0),
                crate::driver::test_scene::position(0.0, 0.0, 1.0),
                crate::driver::test_scene::position(0.0, end_height, 0.0),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.face.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, &data, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device,
                    &data,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_a_vertex_at_the_dynamic_face_it_is_driven_through() {
        // THE POINT-FACE SWEEP, which is the one the Morton remap is applied
        // at: it walks the FACE tree while remapping the thread through the
        // VERTEX tree, so the record carries two node arrays and a remap taken
        // from the wrong one would query the wrong primitive.
        let toi = sweep_over_a_dynamic_face(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the point-face sweep returned {toi}, not the ~0.4999 that stops the \
             vertex at the triangle it is driven through"
        );
    }

    #[test]
    fn a_vertex_moving_away_from_a_dynamic_face_keeps_the_whole_step() {
        let toi = sweep_over_a_dynamic_face(0.5, 1.5);
        assert_eq!(toi, 1.0, "a vertex moving AWAY had its step cut to {toi}");
    }

    #[test]
    fn a_vertex_linked_at_start_to_the_face_is_not_stopped_by_it() {
        // Allow Existing Intersections: the vertex is linked to ONE vertex of
        // the face, which is enough, so the pair is a neighbor and the sweep
        // does not filter the step against it. The unlinked twin above stops
        // at ~0.5, which is what makes this a result rather than a no-op.
        let mut data = scene_over_a_dynamic_face(0.5);
        data.start_link = crate::cvecvec::CVecVec::from(
            &crate::builder::start_link_table(&[0, 3], 4, 0)[..],
        );
        let toi = sweep_scene_over_a_dynamic_face(data, -0.5);
        assert_eq!(
            toi, 1.0,
            "a vertex linked at start to the face it crosses had its step cut to {toi}"
        );
    }

    #[test]
    fn a_link_elsewhere_does_not_free_the_vertex() {
        // The negative control: a table is present, but it links two vertices
        // of the face to each other and nothing to the swept vertex.
        let mut data = scene_over_a_dynamic_face(0.5);
        data.start_link = crate::cvecvec::CVecVec::from(
            &crate::builder::start_link_table(&[0, 1], 4, 0)[..],
        );
        let toi = sweep_scene_over_a_dynamic_face(data, -0.5);
        assert!(toi > 0.49 && toi < 0.5, "the sweep returned {toi}");
    }

    /// One dynamic edge `height` above a collider edge crossing it, and no faces.
    ///
    /// The collider carries an EDGE and no face, so `build_collider` builds
    /// only its edge tree and the two point-face collision sweeps must be
    /// skipped rather than dispatched over a tree that does not exist.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_over_a_collider_edge(height: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{EdgeParam, EdgeProp, Vec2u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![position(-1.0, height, 0.0), position(1.0, height, 0.0)];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 2][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam { ghat: 0.01, offset: 0.0, friction: 0.0 }][..],
        );
        data.surface_vert_count = 2;
        data.mesh.mesh.edge = CVec::from(&[Vec2u::new(0, 1)][..]);
        let mut edge_prop = EdgeProp::default();
        edge_prop.mass = 1.0;
        edge_prop.fixed = false;
        edge_prop.param_index = 0;
        data.prop.edge = CVec::from(&[edge_prop][..]);
        let mut edge_param = EdgeParam::default();
        edge_param.ghat = 0.01;
        edge_param.offset = 0.0;
        data.param_arrays.edge = CVec::from(&[edge_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);

        // The collider: one edge along z through the origin, crossing under the
        // dynamic edge.
        let collider = vec![position(0.0, 0.0, -1.0), position(0.0, 0.0, 1.0)];
        data.constraint.mesh.vertex = CVec::from(&collider[..]);
        data.constraint.mesh.prop.vertex = CVec::from(&[VertexProp::default(); 2][..]);
        data.constraint.mesh.param_arrays.vertex = CVec::from(
            &[VertexParam { ghat: 0.01, offset: 0.0, friction: 0.0 }][..],
        );
        data.constraint.mesh.edge = CVec::from(&[Vec2u::new(0, 1)][..]);
        data.constraint.mesh.prop.edge = CVec::from(&[EdgeProp::default()][..]);
        data.constraint.mesh.param_arrays.edge = CVec::from(&[edge_param][..]);
        data
    }

    /// Drive the dynamic edge from `height` to `end_height`.
    fn sweep_over_a_collider_edge(height: f32, end_height: f32) -> f32 {
        sweep_scene_over_a_collider_edge(scene_over_a_collider_edge(height),end_height)
    }
    fn sweep_scene_over_a_collider_edge(data: Box<crate::data::DataSet>, end_height:f32) -> f32 {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block = crate::driver::state::position_block(
                &mut device, start_host, "test.collider_edge.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, end_height, 0.0),
                crate::driver::test_scene::position(1.0, end_height, 0.0),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block = crate::driver::state::position_block(
                &mut device, &finish_host, "test.collider_edge.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, &data, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device, &data, mesh_refs, x0, x1,
                    param.line_search_max_t, Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_a_dynamic_edge_at_the_collider_edge_it_crosses() {
        // THE COLLIDER EDGE-EDGE SWEEP, which is also seeded from `T_vf` rather
        // than from the ceiling: the point-face pass finds nothing here, so the
        // seed is the whole step and a seed wired to the wrong value would show
        // as a step cut to something other than this.
        let toi = sweep_over_a_collider_edge(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the collider edge sweep returned {toi}, not the ~0.4999 that stops \
             the dynamic edge at the collider edge it crosses"
        );
    }

    #[test]
    fn a_dynamic_edge_moving_away_from_a_collider_edge_keeps_the_whole_step() {
        let toi = sweep_over_a_collider_edge(0.5, 1.5);
        assert_eq!(toi, 1.0, "a dynamic edge moving AWAY had its step cut to {toi}");
    }

    /// A dynamic triangle `height` above a single collider VERTEX.
    ///
    /// The collider carries one vertex and neither a face nor an edge, so the
    /// only collision sweep with anything to do is the collider-to-mesh one,
    /// which dispatches over COLLIDER vertices and walks the DYNAMIC face tree.
    /// It is also the one pass whose query box is UNSWEPT, the collider having
    /// one pose.
    ///
    /// Safety: as [`scene_over_a_collider`].
    fn scene_under_a_collider_vertex(height: f32) -> Box<crate::data::DataSet> {
        use crate::cvec::CVec;
        use crate::cvecvec::CVecVec;
        use crate::data::{Vec2u, Vec3u};
        use crate::driver::test_scene::position;

        let mut data: Box<crate::data::DataSet> = Box::new(unsafe { std::mem::zeroed() });
        let positions = vec![
            position(-1.0, height, -1.0),
            position(1.0, height, -1.0),
            position(0.0, height, 1.0),
        ];
        data.vertex.curr = CVec::from(&positions[..]);
        data.vertex.prev = CVec::from(&positions[..]);
        let mut prop = VertexProp::default();
        prop.mass = 1.0;
        prop.param_index = 0;
        data.prop.vertex = CVec::from(&[prop; 3][..]);
        data.param_arrays.vertex = CVec::from(
            &[VertexParam { ghat: 0.01, offset: 0.0, friction: 0.0 }][..],
        );
        data.surface_vert_count = 3;
        data.mesh.mesh.face = CVec::from(&[Vec3u::new(0, 1, 2)][..]);
        let mut face_prop = FaceProp::default();
        face_prop.mass = 1.0;
        face_prop.fixed = false;
        face_prop.param_index = 0;
        data.prop.face = CVec::from(&[face_prop][..]);
        let mut face_param = FaceParam::default();
        face_param.ghat = 0.01;
        face_param.offset = 0.0;
        data.param_arrays.face = CVec::from(&[face_param][..]);
        let rows: Vec<Vec<u32>> = vec![vec![0], vec![1], vec![2]];
        let transpose: Vec<Vec<Vec2u>> = vec![Vec::new(), Vec::new(), Vec::new()];
        data.fixed_index_table = CVecVec::from(&rows[..]);
        data.transpose_table = CVecVec::from(&transpose[..]);

        data.constraint.mesh.vertex = CVec::from(&[position(0.0, 0.0, 0.0)][..]);
        data.constraint.mesh.prop.vertex = CVec::from(&[VertexProp::default()][..]);
        data.constraint.mesh.param_arrays.vertex = CVec::from(
            &[VertexParam { ghat: 0.01, offset: 0.0, friction: 0.0 }][..],
        );
        data
    }

    /// Drive the dynamic triangle from `height` to `end_height`.
    fn sweep_onto_a_collider_vertex(height: f32, end_height: f32) -> f32 {
        sweep_scene_onto_a_collider_vertex(scene_under_a_collider_vertex(height),end_height)
    }
    fn sweep_scene_onto_a_collider_vertex(data: Box<crate::data::DataSet>, end_height:f32) -> f32 {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block = crate::driver::state::position_block(
                &mut device, start_host, "test.c2m.x0");
            let end = [
                crate::driver::test_scene::position(-1.0, end_height, -1.0),
                crate::driver::test_scene::position(1.0, end_height, -1.0),
                crate::driver::test_scene::position(0.0, end_height, 1.0),
            ];
            let finish_host: Vec<f32> = end
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let finish_block = crate::driver::state::position_block(
                &mut device, &finish_host, "test.c2m.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            contact
                .rebuild_trees(&mut device, &data, mesh_refs, x0, Windows::default())
                .expect("the trees build");
            contact
                .refresh_leaves(
                    &mut device, &data, mesh_refs, x0, x1,
                    param.line_search_max_t, Windows::default(),
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, Windows::default())
                .expect("the line search runs");
            assert!(filter.overlapping_start().is_none());
            filter.time_of_impact()
        }
    }

    #[test]
    fn the_line_search_stops_a_dynamic_face_at_the_collider_vertex_it_is_driven_onto() {
        // THE COLLIDER-TO-MESH SWEEP, and it is the one whose OUTPUT SLOT is in
        // a foreign index space: it writes at the COLLIDER vertex index into
        // the same array the three dynamic vertex sweeps write, which is why
        // that array is as wide as the wider of the two spaces.
        let toi = sweep_onto_a_collider_vertex(0.5, -0.5);
        assert!(
            toi > 0.49 && toi < 0.5,
            "the collider-to-mesh sweep returned {toi}, not the ~0.4999 that \
             stops the triangle at the collider vertex it is driven onto"
        );
    }

    #[test]
    fn a_dynamic_face_moving_away_from_a_collider_vertex_keeps_the_whole_step() {
        let toi = sweep_onto_a_collider_vertex(0.5, 1.5);
        assert_eq!(toi, 1.0, "a triangle moving AWAY had its step cut to {toi}");
    }

    /// A `ParamSet` with only the fields the collision-mesh pass reads set.
    ///
    /// Safety: as the fixture above.
    fn collision_param() -> ParamSet {
        let mut out: ParamSet = unsafe { std::mem::zeroed() };
        out.line_search_max_t = 1.0;
        out.friction_eps = 1e-5;
        out
    }

    fn assemble_against_collider(height: f32) -> (Vec<f32>, [f32; 9], u64) {
        assemble_scene_against_collider(scene_over_a_collider(height))
    }

    /// The same assembly over a scene the caller has already built.
    fn assemble_scene_against_collider(
        mut data: Box<crate::data::DataSet>,
    ) -> (Vec<f32>, [f32; 9], u64) {
        // Face/edge contact needs the real full stencil, even in this tiny CPU fixture.
        let n=data.vertex.curr.size as usize;
        let rows:Vec<Vec<u32>>=(0..n).map(|i|(i as u32..n as u32).collect()).collect();
        let mut transpose=vec![Vec::new();n];let mut slot=0u32;
        for (i,row) in rows.iter().enumerate(){for j in row {if *j!=i as u32{transpose[*j as usize].push(crate::data::Vec2u::new(i as u32,slot));}slot+=1;}}
        data.fixed_index_table=crate::cvecvec::CVecVec::from(&rows[..]);
        data.transpose_table=crate::cvecvec::CVecVec::from(&transpose[..]);
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            // ONE DEVICE FOR BOTH CALLS. The contact state's buffers are
            // handles into the arena that allocated them, and a handle means
            // nothing to a second backend instance: a throwaway device here and
            // another below would dispatch against an arena that was never
            // opened.
            let mut device = host_device();
            // The matrix owns its pattern handles, so the fixture stages the
            // scene's pattern once and hands the same image to both matrices.
            let pattern = super::super::fixedcsr::borrow_pattern(
                &data.fixed_index_table,
                &data.transpose_table,
            )
            .expect("the fixture's pattern is valid");
            let pattern_dev = super::super::state::PatternDevice::of(&mut device, &pattern);
            let mut staging = super::super::state::PushStaging::default();
            let mut reference =
                FixedCsr::from_dataset(&mut device, pattern_dev.refs(), &data).expect("the fixture builds a pattern");
            let mut fixed = FixedCsr::from_dataset(&mut device, pattern_dev.refs(), &data).expect("the fixture builds a pattern");
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let mut force = readback::<f32>(&mut device, 3*data.vertex.curr.size as usize, "test.force")
                .expect("the test allocation succeeds");
            // The positions are device-resident, so a test needs an
            // allocation for the handle to name.
            let positions_host = unsafe {
                crate::driver::state::slice_or_empty(
                    data.vertex.curr.data as *const f32,
                    3 * data.vertex.curr.size as usize,
                )
            };
            let positions_block = crate::driver::state::position_block(
                &mut device,
                positions_host,
                "test.positions",
            );
            let positions = positions_block.handle();
            // The topology as handles, seeded the same way the state seeds it.
            let face_block = crate::driver::state::position_block_u32(
                &mut device,
                unsafe {
                    crate::driver::state::slice_or_empty(
                        data.mesh.mesh.face.data as *const u32,
                        3 * data.mesh.mesh.face.size as usize,
                    )
                },
                "test.face",
            );
            let edge_block = crate::driver::state::position_block_u32(
                &mut device,
                unsafe {
                    crate::driver::state::slice_or_empty(
                        data.mesh.mesh.edge.data as *const u32,
                        2 * data.mesh.mesh.edge.size as usize,
                    )
                },
                "test.edge",
            );
            let prop_block = crate::driver::state::position_block_prop(
                &mut device,
                unsafe {
                    crate::driver::state::slice_or_empty(data.prop.vertex.data, data.prop.vertex.size as usize)
                },
                "test.prop",
            );
            let test_mesh = unsafe { crate::driver::state::test_mesh_of(&mut device, &data) };
            let mesh_refs = test_mesh.refs();
            let statistics =
                crate::driver::contact::StatisticsRefs::absent(&mut device).unwrap();
            let mut residual = readback::<f32>(&mut device, 3*data.vertex.curr.size as usize, "test.residual")
                .expect("the test allocation succeeds");
            contact.rebuild_trees(&mut device,&data,mesh_refs,positions,Windows::default()).expect("all fixture trees build");
            contact.refresh_contact_queries(
                &mut device, &data, mesh_refs, positions, Windows::default(),
            ).expect("the query boxes are prepared");
            contact
                .assemble_collision_mesh_prepared(
                    &mut device,
                    &data,
                    mesh_refs,
                    &param,
                    param.dt,
                    positions,
                    positions,
                    &mut reference,
                    &mut fixed,
                    force.handle(),
                    &mut staging,
                    // THE RESIDUAL SNAPSHOT. In production it is a copy of the
                    // force vector taken before this pass; this fixture starts
                    // that vector at zero, so a zeroed allocation is the
                    // snapshot it would have made, and a zero residual has no
                    // tangential part, so the friction falls back to the lagged
                    // surrogate. The anchor's own coverage is
                    // `tests/kernels/friction_branches.cpp`.
                    residual.handle(),
                    statistics,
                    None,
                )
                .expect("the assembly runs");
            {
                force.download(&mut device).expect("the force mirror refreshes");
                // The matrix is device-resident too, and the assembly dispatch
                // above invalidated its mirror.
                fixed.download(&mut device).expect("the matrix reads back");
                (force.host().to_vec(), fixed.read(0, 0), contact.assembled_collision_mesh)
            }
        }
    }

    /// Drive the collider fixture's one vertex from `from` to `to` and run the
    /// CCD line search over it.
    ///
    /// THE POINT OF THE FIXTURE IS WHAT IT DOES NOT HAVE. It carries one
    /// dynamic vertex, NO faces and NO edges, so `rebuild_trees` builds only
    /// the vertex tree and the point-face, collider-to-mesh and both edge
    /// sweeps must be skipped rather than dispatched over a tree that was never
    /// allocated. An unallocated buffer is `Handle::NONE`, whose arena is
    /// `u32::MAX`, and a generated entry asserts every handle's arena BEFORE the
    /// body runs, so a missing guard here is a trapped dispatch rather than a
    /// wrong number. This is also the shape of a faceless SAND cloud.
    fn sweep_against_collider(from: f32, to: f32) -> (f32, bool) {
        sweep_against_collider_windowed(from, to, None)
    }

    /// As [`sweep_against_collider`], with an optional per-vertex collision
    /// window.
    ///
    /// NO EXAMPLE SCENE AUTHORS A WINDOW, so the 23-scene sweep exercises only
    /// the unmasked path and the mask is a driver-side flag the six bodies read.
    /// What is untested without this is the `has_active` branch itself: the
    /// `active[element] == 0` test, the flag's pairing with a REAL zero-length
    /// allocation when there is no mask, and the fact that the index it reads is
    /// the query's own.
    fn sweep_against_collider_windowed(
        from: f32,
        to: f32,
        window: Option<&[u32]>,
    ) -> (f32, bool) {
        sweep_scene_against_collider(scene_over_a_collider(from), to, window)
    }

    /// The same sweep over a scene the caller has already built, so a test can
    /// install Allow Existing Intersections' links on it first.
    fn sweep_scene_against_collider(
        data: Box<crate::data::DataSet>,
        to: f32,
        window: Option<&[u32]>,
    ) -> (f32, bool) {
        let param = collision_param();
        // Safety: the boxed scene outlives every borrow below.
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data)
                .expect("a scene with vertices allocates");
            let test_mesh = crate::driver::state::test_mesh_of(&mut device, &data);
            let mesh_refs = test_mesh.refs();
            let start_host = crate::driver::state::slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            );
            let start_block =
                crate::driver::state::position_block(&mut device, start_host, "test.x0");
            // THE END POSE AS POSITION COMPONENTS, which is what a device block
            // of positions holds.
            let finish = crate::driver::test_scene::position(0.0, to, 0.0);
            let finish_host: [f32; 3] = [finish[0], finish[1], finish[2]];
            let finish_block =
                crate::driver::state::position_block(&mut device, &finish_host, "test.x1");
            let (x0, x1) = (start_block.handle(), finish_block.handle());
            let mut mask = StagedBuffer::<u32>::default();
            let windows = match window {
                Some(bits) => {
                    mask.size(&mut device, bits.len(), AllocLabel("test.window"))
                        .expect("the mask allocation succeeds");
                    mask.at().copy_from_slice(bits);
                    mask.upload(&mut device).expect("the mask uploads");
                    Windows {
                        vertex: Some(mask.handle()),
                        edge: None,
                        face: None,
                    }
                }
                None => Windows::default(),
            };
            contact
                .rebuild_trees(&mut device, &data, mesh_refs, x0, windows)
                .expect("the trees build");
            // THE LEAVES ARE REFRESHED AGAINST THIS SWEEP, exactly as `advance`
            // refreshes them before the line search: a leaf box bounding only
            // the start pose would prune the very pair the sweep is for.
            contact
                .refresh_leaves(
                    &mut device,
                    &data,
                    mesh_refs,
                    x0,
                    x1,
                    param.line_search_max_t,
                    windows,
                )
                .expect("the leaves refresh");
            let filter = contact
                .line_search(&mut device, &data, mesh_refs, &param, x0, x1, windows)
                .expect("the line search runs");
            (
                filter.time_of_impact(),
                filter.overlapping_start().is_some(),
            )
        }
    }

    #[test]
    fn the_line_search_stops_a_vertex_at_the_collider_it_is_driven_through() {
        // The vertex starts half a metre above the triangle and is commanded a
        // full metre down, so an unfiltered step would put it half a metre
        // BELOW. The sweep must return the fraction that stops it short: the
        // gap is 0.5, the travel is 1.0, and `park_floor(ghat) = 1e-2 * 0.01`
        // is the clearance the advance leaves, so the answer is just under 0.5.
        let (toi, overlapping) = sweep_against_collider(0.5, -0.5);
        assert!(!overlapping, "a pair half a metre apart did not begin overlapping");
        assert!(
            toi > 0.49 && toi < 0.5,
            "the collider sweep returned {toi}, not the ~0.4999 that stops the \
             vertex at the triangle it is driven through"
        );
    }

    #[test]
    fn a_windowed_out_vertex_is_not_swept_at_all() {
        // THE SAME GEOMETRY AS THE TEST ABOVE, with the one vertex silenced by
        // a collision window. The sweep must grant the whole step: the query
        // box is inactive, so the traversal prunes at the root and the ACCD
        // advance is never reached. Paired with the unmasked case, which cuts
        // the step to ~0.4999, so a mask read at the wrong index or ignored
        // altogether cannot pass either test.
        let (toi, overlapping) = sweep_against_collider_windowed(0.5, -0.5, Some(&[0]));
        assert!(!overlapping);
        assert_eq!(
            toi, 1.0,
            "a vertex the collision window silences had its step cut to {toi}"
        );
        // AND THE WINDOW ADMITS WHAT IT NAMES, which is the half that fails if
        // the body inverted the test.
        let (toi, _) = sweep_against_collider_windowed(0.5, -0.5, Some(&[1]));
        assert!(
            toi > 0.49 && toi < 0.5,
            "a vertex the window admits was not swept: {toi}"
        );
    }

    #[test]
    fn the_line_search_grants_the_whole_step_to_a_vertex_moving_away() {
        // THE NEGATIVE CASE THE TEST ABOVE NEEDS BESIDE IT: a sweep that
        // returned a filtered time for every pair would pass without it, and so
        // would one whose seed never reached the output array.
        let (toi, overlapping) = sweep_against_collider(0.5, 1.5);
        assert!(!overlapping);
        assert_eq!(
            toi, 1.0,
            "a vertex moving AWAY from the collider had its step cut to {toi}"
        );
    }

    #[test]
    fn a_vertex_over_a_collider_triangle_is_pushed_off_it() {
        // THE VALUE, NOT MERELY THE SIGN. This site assembles the ONE-SIDED
        // PUSH barrier, not the barrier family the self-contact path selects,
        // and the two differ by a factor of two, so the magnitude is what
        // distinguishes them.
        //
        // gap  = 0.001, ghat = 0.01, offset = 0, mass = 1
        // k    = 0 + 1 / 0.001^2         = 1e6
        // d    = 0.001 - 0.01            = -0.009
        // f    = k * -(d^2) / ghat * n   = -8100 * n
        // H    = k * -2 d / ghat * nn^T  = 1.8e6 * nn^T
        let (force, block, count) = assemble_against_collider(0.001);
        assert_eq!(count, 1, "the collider contact was not counted");
        assert!(
            (force[1] + 8100.0).abs() < 1.0,
            "the collider's barrier force is {force:?}, not the -8100 along +y the \
             push barrier gives at a 1 mm gap under a 10 mm contact gap"
        );
        assert!(force[0].abs() < 1e-3 && force[2].abs() < 1e-3, "got {force:?}");
        // Column-major: element (1, 1) is index 3 * 1 + 1.
        assert!(
            (block[4] - 1.8e6).abs() < 1.0e3,
            "the barrier's curvature landed as {} rather than 1.8e6",
            block[4]
        );
    }

    /// The collider fixture with its one dynamic vertex linked at start to the
    /// collider's first vertex, which is combined index 1: the dynamic pool
    /// holds one vertex and the collision mesh follows it.
    fn scene_over_a_collider_linked(height: f32) -> Box<crate::data::DataSet> {
        let mut data = scene_over_a_collider(height);
        data.start_link = crate::cvecvec::CVecVec::from(
            &crate::builder::start_link_table(&[0, 1], 1, 3)[..],
        );
        data
    }

    #[test]
    fn a_vertex_linked_at_start_to_the_collider_is_not_pushed() {
        // The twin of `a_vertex_over_a_collider_triangle_is_pushed_off_it`,
        // which assembles -8100 at this gap: a pair linked at start is a
        // neighbor, so the barrier assembles nothing for it.
        let (force, block, count) =
            assemble_scene_against_collider(scene_over_a_collider_linked(0.001));
        assert_eq!(count, 0, "a linked collider pair was assembled");
        assert!(force.iter().all(|&f| f == 0.0), "got {force:?}");
        assert!(block.iter().all(|&h| h == 0.0), "got {block:?}");
    }

    #[test]
    fn a_vertex_linked_at_start_to_the_collider_is_not_stopped_by_it() {
        // The sweep half of the same pair, which must agree with the assembly
        // above: a pair the barrier does not assemble and the sweep still
        // filtered would stall the vertex at a surface nothing pushes it off.
        let (toi, overlapping) =
            sweep_scene_against_collider(scene_over_a_collider_linked(0.5), -0.5, None);
        assert_eq!(toi, 1.0, "a linked vertex had its step cut to {toi}");
        assert!(!overlapping);
        // And unlinked, the same motion stops at the collider.
        let (toi, _) = sweep_against_collider(0.5, -0.5);
        assert!(toi < 0.5, "the unlinked control returned {toi}");
    }

    #[test]
    fn a_vertex_clear_of_the_collider_contributes_nothing() {
        // The negative case the test above needs beside it: without it, an
        // assembly that pushed on EVERY candidate would pass.
        let (force, block, count) = assemble_against_collider(0.5);
        assert_eq!(count, 0, "a vertex half a metre up was counted as a contact");
        assert!(force.iter().all(|v| *v == 0.0), "got {force:?}");
        assert!(block.iter().all(|v| *v == 0.0), "got {block:?}");
    }
    /// THE MASKED QUERY CLEARS EXACTLY THE PRIMITIVES ITS MASK SILENCES, and
    /// nothing in the notebook sweep reaches this path.
    ///
    /// A collision window is authorable from the frontend and NO example
    /// scene authors one, so the 23-scene sweep exercises only the unmasked
    /// entry. The two share a body, so what is untested without this is the
    /// masked wrapper itself: the `active[element] == 0` test and the record's
    /// field layout. Both are exactly what the deleted shim did, and "exactly
    /// what it did" is a claim worth a test rather than a comment.
    ///
    /// It also pins the PAIRING. The two entries hold two kernel ids and the
    /// launch table is a dense index, so a mis-ordered table would dispatch the
    /// unmasked body for a masked record and silently ignore the window.
    #[test]
    fn the_masked_point_query_clears_only_what_the_mask_silences() {
        use crate::driver::launch::host_device;
        let mut device = host_device();
        let count = 4usize;
        let x: Vec<f32> = (0..count).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
        let prop = vec![VertexProp::default(); count];
        let params = vec![VertexParam::default(); count];
        // Two silenced, two left alone, so a mask read at the wrong index or
        // ignored altogether cannot pass. STAGED, because the record's `active`
        // is a handle now: the production table stages it the same way.
        let mut mask = StagedBuffer::<u32>::default();
        mask.size(&mut device, count, AllocLabel("test.window_mask"))
            .expect("the mask allocation succeeds");
        mask.at().copy_from_slice(&[1, 0, 1, 0]);
        mask.upload(&mut device).expect("the mask uploads");

        // A DEVICE ALLOCATION, because the record's `out` is a handle now.
        let mut masked_out = ReadbackBuffer::<Aabb>::default();
        masked_out
            .size(&mut device, count, AllocLabel("test.masked_query"))
            .expect("the query allocation succeeds");
        let args = AabbPointContactQueryMaskedArgs {
            // Safety: `x` outlives both dispatches below.
            x: crate::driver::state::position_block(&mut device, &x, "test.x").handle(),
            prop: crate::driver::state::record_block(&mut device, &prop, "test.prop").handle(),
            params: crate::driver::state::record_block(&mut device, &params, "test.params").handle(),
            active: mask.handle(),
            out: masked_out.handle(),
            count: count as u32,
            seam_arena_count: 0,
        };
        unsafe { device.launch("test.point_query.masked", &args, count as u32) }
            .expect("the masked query dispatches");

        // A DEVICE ALLOCATION, because the record's `out` is a handle now.
        let mut plain_out = ReadbackBuffer::<Aabb>::default();
        plain_out
            .size(&mut device, count, AllocLabel("test.plain_query"))
            .expect("the query allocation succeeds");
        let args = AabbPointContactQueryArgs {
            // Safety: `x` outlives both dispatches below.
            x: crate::driver::state::position_block(&mut device, &x, "test.x").handle(),
            prop: crate::driver::state::record_block(&mut device, &prop, "test.prop").handle(),
            params: crate::driver::state::record_block(&mut device, &params, "test.params").handle(),
            out: plain_out.handle(),
            count: count as u32,
            seam_arena_count: 0,
        };
        unsafe { device.launch("test.point_query", &args, count as u32) }
            .expect("the unmasked query dispatches");

        masked_out
            .download(&mut device)
            .expect("the masked mirror refreshes");
        plain_out
            .download(&mut device)
            .expect("the plain mirror refreshes");
        let masked = masked_out.host();
        let plain = plain_out.host();
        for i in 0..count {
            assert!(plain[i].active, "the unmasked entry leaves every box in");
            assert_eq!(
                masked[i].active,
                mask.host()[i] != 0,
                "box {i} must follow its own mask entry"
            );
            // The BOX is the same either way: the mask decides participation
            // and nothing else, so a wrapper that perturbed the bounds would
            // fail here rather than in a scene weeks later.
            assert_eq!(masked[i].min, plain[i].min, "box {i} bounds must match");
            assert_eq!(masked[i].max, plain[i].max, "box {i} bounds must match");
        }
    }

    #[test]
    fn mixed_weld_ccd_is_cyclic_and_keeps_only_true_body_self_exclusions() {
        use crate::data::{Vec2u, Vec3u};
        // A rigid vertex is driven through the interior of a shell. This
        // fixture has no edges, so the face CCD visit alone stops the step.
        // The old first-vertex shortcut skipped every row starting at a weld.
        for tri in [[0,1,2], [1,2,0], [2,0,1]] {
            for members in [[1,0,0], [1,1,0], [1,2,1], [1,1,1]] {
                let mut data = scene_over_a_dynamic_face(0.5);
                data.mesh.mesh.face = crate::cvec::CVec::from(
                    &[Vec3u::new(tri[0], tri[1], tri[2])][..]);
                let props = data.prop.vertex.as_mut_slice();
                for j in 0..3 { props[j].pdrd_body_index = members[j]; }
                props[3].pdrd_body_index = 1;
                let toi = sweep_scene_over_a_dynamic_face(data, -0.5);
                if members == [1,1,1] {
                    assert_eq!(toi, 1.0);
                } else {
                    assert!(toi > 0.49 && toi < 0.5, "face={tri:?} owners={members:?} toi={toi}");
                }
            }
        }
        // Neither endpoint reaches the other edge: only EE can cut this.
        for edge in [[0,1], [1,0]] {
            for other in [0,1,2] {
                let mut data = scene_of_two_edges(0.5);
                data.mesh.mesh.edge = crate::cvec::CVec::from(
                    &[Vec2u::new(edge[0],edge[1]), Vec2u::new(2,3)][..]);
                let props = data.prop.vertex.as_mut_slice();
                for (p,id) in props.iter_mut().zip([1,other,1,1]) { p.pdrd_body_index=id; }
                let toi = sweep_edge_scene(data, -0.5);
                if other == 1 { assert_eq!(toi, 1.0); }
                else { assert!(toi > 0.49 && toi < 0.5, "edge={edge:?} owner={other} toi={toi}"); }
            }
        }
    }

    #[test]
    fn collision_filter_controls_dynamic_face_ccd() {
        for (a, b, admitted) in [
            (0, 0, true),
            (0x00010001, 0x00010001, true),
            (0x00010001, 0x00020002, false),
            (0x00020001, 0x00010002, true),
            (0x00030001, 0x00020002, false),
        ] {
            let mut data = scene_over_a_dynamic_face(0.5);
            let mut props = [VertexProp::default(); 4];
            for (i, p) in props.iter_mut().enumerate() {
                p.mass = 1.0;
                p.param_index = 0;
                p.object_index = if i < 3 { 0 } else { 1 };
                p.collision_filter = if i < 3 { a } else { b };
            }
            data.prop.vertex = crate::cvec::CVec::from(&props[..]);
            let toi = sweep_scene_over_a_dynamic_face(data, -0.5);
            if admitted {
                assert!(toi > 0.49 && toi < 0.5, "packed filters {a:#x}, {b:#x}: toi {toi}");
            } else {
                assert_eq!(toi, 1.0, "excluded pair had its step cut");
            }
        }
        // An explicit connected-body exclusion independently overrides masks.
        let mut data = scene_over_a_dynamic_face(0.5);
        let mut props = [VertexProp::default(); 4];
        for p in &mut props { p.mass=1.0; p.param_index=0; p.collision_filter=0x00010001; }
        data.prop.vertex = crate::cvec::CVec::from(&props[..]);
        data.start_link = crate::cvecvec::CVecVec::from(
            &crate::builder::start_link_table(&[0,3],4,0)[..]);
        assert_eq!(sweep_scene_over_a_dynamic_face(data,-0.5),1.0);
    }

    #[test]
    fn collision_filter_zero_mask_skips_static_mesh_contact_and_ccd() {
        let (force, _, count) = assemble_against_collider(0.001);
        assert_eq!(count, 1);
        assert!(force[1].abs() > 1.0);
        let mut data = scene_over_a_collider(0.001);
        unsafe { (*data.prop.vertex.data).collision_filter = 1; }
        let (force, block, count) = assemble_scene_against_collider(data);
        assert_eq!(count,0);
        assert!(force.iter().all(|x| *x == 0.0));
        assert!(block.iter().all(|x| *x == 0.0));
        let mut data = scene_over_a_collider(0.5);
        unsafe { (*data.prop.vertex.data).collision_filter = 1; }
        let (toi, overlapping) = sweep_scene_against_collider(data,-0.5,None);
        assert_eq!(toi,1.0);
        assert!(!overlapping);
    }

    fn stamped_collision_scene(mut data:Box<crate::data::DataSet>,dynamic:u32,static_mask:u32)->Box<crate::data::DataSet> {
        unsafe {
            for i in 0..data.prop.vertex.size as usize {(*data.prop.vertex.data.add(i)).collision_filter=dynamic;}
            for i in 0..data.constraint.mesh.prop.vertex.size as usize {(*data.constraint.mesh.prop.vertex.data.add(i)).collision_filter=static_mask;}
        }
        data
    }
    #[test]
    fn primitive_records_follow_static_pool_and_clear_between_sweeps() {
        use crate::data::START_LINK_COLLISION_VERTEX as STATIC;
        for k in 0..3 {
            let data = match k {
                0 => scene_over_a_collider(0.5),
                1 => scene_under_a_collider_vertex(0.5),
                _ => scene_over_a_collider_edge(0.5),
            };
            let param = collision_param();
            // All test streams and dataset buffers live for the complete pass.
            unsafe {
                let mut device = host_device();
                let mut contact = Contact::allocate(&mut device, &data).unwrap();
                let mesh = crate::driver::state::test_mesh_of(&mut device, &data);
                let refs = mesh.refs();
                let start = crate::driver::state::slice_or_empty(
                    data.vertex.curr.data as *const f32, 3 * data.vertex.curr.size as usize,
                );
                let mut end = start.to_vec();
                for v in end.chunks_exact_mut(3) { v[1] -= 1.0; }
                let from = crate::driver::state::position_block(&mut device, start, "test.cut.x0");
                let to = crate::driver::state::position_block(&mut device, &end, "test.cut.x1");
                let (x0,x1) = (from.handle(),to.handle());
                let windows = Windows::default();
                contact.rebuild_trees(&mut device,&data,refs,x0,windows).unwrap();
                contact.refresh_leaves(&mut device,&data,refs,x0,x1,param.line_search_max_t,windows).unwrap();
                let mut saved = None;
                for mode in [CutCapture::Primitive, CutCapture::Disabled] {
                    let filter = contact.line_search_with_cuts(
                        &mut device,&data,refs,&param,x0,x1,windows,mode,
                    ).unwrap();
                    let t = filter.time_of_impact();
                    assert!(t>0.49 && t<0.5 && filter.overlapping_start().is_none());
                    let query = contact.curve_reject_query(&mut device,t).unwrap().unwrap();
                    let slot = contact.cut_record(&mut device,query).unwrap().unwrap();
                    if mode == CutCapture::Disabled {
                        assert_eq!(saved,Some(t.to_bits()));
                        assert_eq!(slot,[0; ccd::OVERLAP_WORDS]);
                        continue;
                    }
                    saved = Some(t.to_bits());
                    assert_eq!(slot[1],0x5050_4708+k);
                    let w = crate::driver::escape_witness::primitive(
                        &mut device,&mut contact,mode,&data,&param,x0,x1,refs,windows,query,t,
                    ).unwrap().unwrap();
                    assert_eq!(w.toi.to_bits(),t.to_bits());
                    assert!(w.a[..w.na].iter().all(|v| (v&STATIC!=0)==(k==1)));
                    assert!(w.b[..w.nb].iter().all(|v| (v&STATIC!=0)==(k!=1)));
                    let (moving,fixed) = if k==1 {(w.db,w.da)} else {(w.da,w.db)};
                    assert_eq!(fixed,[0.0;3]);
                    assert_eq!(moving,[0.0,-1.0,0.0]);
                }
            }
        }
    }

    #[test]
    fn collision_filter_static_truth_table_controls_all_contact_and_ccd_orientations() {
        for (a,b,admitted) in [(0,0,true),(0x00010001,0x00010001,true),
            (0x00010001,0x00020002,false),(0x00020001,0x00010002,true),
            (0x00030001,0x00020002,false),(1,0x00010001,false),
            (0x00010000,0x00010001,false),(0x00010001,1,false)] {
            for orientation in 0..3 {
                let make=|height|stamped_collision_scene(match orientation {
                    0=>scene_over_a_collider(height),1=>scene_under_a_collider_vertex(height),_=>scene_over_a_collider_edge(height)
                },a,b);
                let (force,_,count)=assemble_scene_against_collider(make(0.001));
                if admitted {
                    assert!(count>0,"orientation {orientation} {a:#x}/{b:#x} contact");
                    assert!(force.iter().all(|v|v.is_finite())&&force.iter().any(|v|v.abs()>1.0));
                } else {assert_eq!(count,0);assert!(force.iter().all(|v|*v==0.0));}
                let toi=match orientation {
                    0=>sweep_scene_against_collider(make(0.5),-0.5,None).0,
                    1=>sweep_scene_onto_a_collider_vertex(make(0.5),-0.5),
                    _=>sweep_scene_over_a_collider_edge(make(0.5),-0.5)
                };
                if admitted {assert!(toi>0.49&&toi<0.5,"orientation {orientation} toi {toi}");}
                else {assert_eq!(toi,1.0,"orientation {orientation} excluded pair cuts step");}
            }
        }
    }


    // Captured B17 natural rows [4,0,5,8], remapped to this one-face fixture.
    // This is a native HostDevice entry-path regression, not local-helper-only.
    #[test]
    fn refit_existing_tree_detects_translated_dynamic_face_sweep() {
        let data=scene_over_a_dynamic_face(0.5);
        let param=collision_param();
        unsafe {
            let mut device=host_device();
            let mut contact=Contact::allocate(&mut device,&data).unwrap();
            let test_mesh=crate::driver::state::test_mesh_of(&mut device,&data);
            let mesh=test_mesh.refs();
            let original=std::slice::from_raw_parts(data.vertex.curr.data, data.vertex.curr.size as usize);
            let xyz:Vec<f32>=original.iter().flat_map(|p|[p[0],p[1],p[2]]).collect();
            let mut moved=xyz.clone();
            for p in moved.chunks_exact_mut(3) {p[0]+=10.0;}
            let start=crate::driver::state::position_block(&mut device,&xyz,"test.refit.original");
            let translated=crate::driver::state::position_block(&mut device,&moved,"test.refit.translated");
            let mut endpoint=moved.clone();
            endpoint[3*3+1]-=1.0;
            let end=crate::driver::state::position_block(&mut device,&endpoint,"test.refit.end");
            contact.rebuild_trees(&mut device,&data,mesh,start.handle(),Windows::default()).unwrap();
            contact.refresh_leaves(&mut device,&data,mesh,translated.handle(),translated.handle(),1.0,Windows::default()).unwrap();
            let refitted=contact.certify_rounded_candidate(&mut device,&data,mesh,&param,translated.handle(),end.handle(),Windows::default()).unwrap();
            contact.rebuild_trees(&mut device,&data,mesh,translated.handle(),Windows::default()).unwrap();
            let rebuilt=contact.certify_rounded_candidate(&mut device,&data,mesh,&param,translated.handle(),end.handle(),Windows::default()).unwrap();
            assert!(!rebuilt,"the translated sweep must encounter the dynamic face");
            assert_eq!(refitted,rebuilt,"refit must retain the swept collision");
        }
    }

    #[test]
    fn rounded_candidate_recertifies_actual_coplanar_vf_endpoint() {
        let endpoint=[crate::data::Vec3f::new(f32::from_bits(1026176870),f32::from_bits(1037167492),f32::from_bits(1016028727)),crate::data::Vec3f::new(f32::from_bits(3174166711),f32::from_bits(1037167492),f32::from_bits(3163512377)),crate::data::Vec3f::new(f32::from_bits(1026177086),f32::from_bits(1037167492),f32::from_bits(3163511323)),crate::data::Vec3f::new(f32::from_bits(1023079573),f32::from_bits(1037167492),f32::from_bits(3158232567))];
        let mut origin=endpoint;origin[3][1]+=0.001;
        let mut data=scene_over_a_dynamic_face(0.1);
        data.vertex.curr=crate::cvec::CVec::from(&origin[..]);
        data.vertex.prev=crate::cvec::CVec::from(&origin[..]);
        let mut param=collision_param();param.line_search_max_t=1.25;
        unsafe {
            let mut device=host_device();
            let mut contact=Contact::allocate(&mut device,&data).unwrap();
            let test_mesh=crate::driver::state::test_mesh_of(&mut device,&data);
            let mesh=test_mesh.refs();
            let origin_f:Vec<f32>=origin.iter().flat_map(|p|[p[0],p[1],p[2]]).collect();
            let end_f:Vec<f32>=endpoint.iter().flat_map(|p|[p[0],p[1],p[2]]).collect();
            let start=crate::driver::state::position_block(&mut device,&origin_f,"test.rounded_vf.origin");
            let mut trial=crate::driver::state::position_block(&mut device,&end_f,"test.rounded_vf.candidate");
            contact.rebuild_trees(&mut device,&data,mesh,start.handle(),Windows::default()).unwrap();
            let full=crate::driver::kernels::PositionAcceptArgs {origin:start.handle(),proposed:trial.handle(),fraction:1.0,count:4,seam_arena_count:0};
            device.launch("test.rounded_vf.actual_accept",&full,4).unwrap();
            assert!(!contact.certify_rounded_candidate(&mut device,&data,mesh,&param,start.handle(),trial.handle(),Windows::default()).unwrap(),
                "a positive partial TOI must not certify the exact coplanar endpoint");
            // The original endpoints are restored, rather than lerping a failed trial.
            trial.write(&mut device,0,&end_f).unwrap();
            let half=crate::driver::kernels::PositionAcceptArgs {fraction:0.5,..full};
            device.launch("test.rounded_vf.actual_half",&half,4).unwrap();
            assert!(contact.certify_rounded_candidate(&mut device,&data,mesh,&param,start.handle(),trial.handle(),Windows::default()).unwrap());
            trial.write(&mut device,0,&end_f).unwrap();
            assert!(contact.certify_rounded_candidate(&mut device,&data,mesh,&param,trial.handle(),trial.handle(),Windows::default()).is_err(),
                "zero-motion exact touching origin must enter the original overlap domain");
        }
    }

    #[test]
    fn aabb_quality_kernel_reports_normalized_sah_mass() {
        use ppf_cts_compute::Buffer;
        let mut device = host_device();
        // A three-leaf tree whose non-root internal node covers a quarter of
        // the root's surface area: node 3 boxes [0,1]x[0,1] (area 2) under the
        // root [0,2]x[0,2] (area 8), node 4 is the root. Children are stored
        // one-based and leaves are the zero second child.
        let nodes: [u32; 10] = [0, 0, 0, 0, 0, 0, 1, 2, 4, 3];
        let mut node_buf = Buffer::<u32>::default();
        node_buf.size(&mut device, nodes.len(), AllocLabel("test.aabb_quality.nodes")).unwrap();
        node_buf.write(&mut device, 0, &nodes).unwrap();
        let aabbs: [Aabb; 5] = [
            Aabb { min: [0.0; 3], max: [1.0, 1.0, 0.0], active: true },
            Aabb { min: [0.0; 3], max: [1.0, 1.0, 0.0], active: true },
            Aabb { min: [0.0; 3], max: [2.0, 2.0, 0.0], active: true },
            Aabb { min: [0.0; 3], max: [1.0, 1.0, 0.0], active: true },
            Aabb { min: [0.0; 3], max: [2.0, 2.0, 0.0], active: true },
        ];
        let mut aabb_buf = Buffer::<Aabb>::default();
        aabb_buf.size(&mut device, aabbs.len(), AllocLabel("test.aabb_quality.aabb")).unwrap();
        aabb_buf.write(&mut device, 0, &aabbs).unwrap();
        let mut out = Buffer::<u32>::default();
        out.size(&mut device, 2, AllocLabel("test.aabb_quality.out")).unwrap();
        let args = AabbQualityArgs {
            nodes: node_buf.handle(),
            aabb: aabb_buf.handle(),
            leaf_count: 3,
            node_count: 5,
            root: 4,
            out: out.handle(),
            count: 2,
            seam_arena_count: 0,
        };
        device
            .run("test.aabb_quality", |encoder| unsafe { encoder.elements(&args, 2u32) })
            .unwrap();
        let mut got = [0u32; 2];
        out.read(&mut device, 0, &mut got).unwrap();
        assert_eq!(got[0], 262_144, "a quarter-area internal node must carry 2^20 / 4");
        assert_eq!(got[1], 1_048_576, "the root must carry the full 2^20 unit");
    }

    #[test]
    fn maintain_trees_refits_keeps_quality_bounded_and_rebuilds_above_threshold() {
        use crate::driver::state::{position_block, slice_or_empty, test_mesh_of};
        let data = scene_over_a_dynamic_face(0.5);
        unsafe {
            let mut device = host_device();
            let mut contact = Contact::allocate(&mut device, &data).unwrap();
            let test_mesh = test_mesh_of(&mut device, &data);
            let mesh = test_mesh.refs();
            let start_host = slice_or_empty(
                data.vertex.curr.data as *const f32,
                3 * data.vertex.curr.size as usize,
            )
            .to_vec();
            let x0 = position_block(&mut device, &start_host, "test.maintain_trees.x0");
            contact
                .rebuild_trees(&mut device, &data, mesh, x0.handle(), Windows::default())
                .unwrap();
            assert!(
                !contact
                    .maintain_trees(&mut device, &data, mesh, x0.handle(), Windows::default())
                    .unwrap(),
                "the first call only records the fresh refit as its baseline"
            );
            let baseline = contact.tree_quality(&mut device).unwrap();
            assert!(baseline.is_finite() && baseline > 0.0);
            let mut moved = start_host.clone();
            moved[9] = 60.0;
            moved[10] = 0.5;
            moved[11] = 60.0;
            let x1 = position_block(&mut device, &moved, "test.maintain_trees.x1");
            let updated = contact
                .maintain_trees(&mut device, &data, mesh, x1.handle(), Windows::default())
                .unwrap();
            let after = contact.tree_quality(&mut device).unwrap();
            assert!(after.is_finite() && after > 0.0);
            assert!(
                after <= baseline * 1.15 + 1e-6,
                "maintain_trees left quality {after} above 1.15x baseline {baseline} (rebuilt={updated})"
            );
            // Force the rebuild branch by lowering the recorded baseline.
            contact.quality_baseline = after * 0.5;
            assert!(
                contact
                    .maintain_trees(&mut device, &data, mesh, x1.handle(), Windows::default())
                    .unwrap(),
                "a refit whose quality exceeds the threshold must rebuild"
            );
            let fresh = contact.tree_quality(&mut device).unwrap();
            assert!(fresh.is_finite() && fresh > 0.0);
        }
    }

}

// Rust-only optional diagnostic readback. No dispatch, offset or filter change.
impl Contact {
    pub fn sand_offset_diagnostic_toi<D:Device>(&mut self,device:&mut D)->Option<Vec<f32>> {
        let mut values=vec![0.0_f32;self.toi_vertex.len()];
        let bytes=unsafe {std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(),values.len()*4)};
        device.read(self.toi_vertex.handle(),0,bytes).ok()?;Some(values)
    }
}


impl Contact {
    /// Sweep the original iterate to the actual rounded acceptance scratch.
    /// A positive partial TOI is not a certificate of the complete endpoint.
    ///
    /// # Safety
    /// `data`, `mesh`, `param` and window handles must satisfy the same contracts
    /// as refresh_leaves/line_search. Both immutable position handles must be
    /// initialized same-device Vec3f arrays covering the whole scene vertices.
    /// Contact trees must already be built; this method updates only their
    /// leaves and original CCD query TOI/overlap slots. It does not write either
    /// position array or any physical force/matrix/P/J/root/history buffer.
    pub(super) unsafe fn certify_rounded_candidate<D:Device>(
        &mut self,device:&mut D,data:&DataSet,mesh:MeshRefs,param:&ParamSet,
        origin:ppf_cts_compute::Handle,candidate:ppf_cts_compute::Handle,windows:Windows,
    )->FatalResult<bool> {
        let ceiling=param.line_search_max_t;
        if !ceiling.is_finite() || ceiling<1.0 {
            return Err(Fatal::invariant("MESH_ROUNDED_ACCEPT_UNRESOLVED: CCD ceiling cannot certify full endpoint"));
        }
        self.refresh_leaves(device,data,mesh,origin,candidate,ceiling,windows)?;
        let filter=self.line_search(device,data,mesh,param,origin,candidate,windows)?;
        if let Some(overlap)=filter.overlapping_start() {
            return Err(Fatal::invariant(format!("MESH_ROUNDED_ACCEPT_UNRESOLVED: overlapping origin: {}",overlap.describe())));
        }
        // line_search returns raw t in origin+t*(candidate-origin), not t/max_t.
        // The actual scratch endpoint is t=1 regardless of the CCD ceiling.
        let time=filter.time_of_impact();
        if !time.is_finite() || time<0.0 || time>ceiling {
            return Err(Fatal::invariant("MESH_ROUNDED_ACCEPT_UNRESOLVED: invalid swept time"));
        }
        Ok(time>=1.0)
    }

    /// Variant for B31 `trial == 0` right after B28's `refresh_leaves`.
    /// On the host backend, verifies componentwise via zero-copy views that
    /// every swept coordinate of `[origin, origin + ceiling*(candidate-origin)]`
    /// lies strictly within B28's leaf bounds `[origin, origin + ceiling*(proposed-origin)]`
    /// under both mul-add and FMA rounding. If so, skips the redundant `refresh_leaves`
    /// while still executing the exact `line_search` over the superset BVH.
    /// Returns `(pass, skipped_refit)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn certify_rounded_candidate_reuse_b28<D:Device>(
        &mut self,device:&mut D,data:&DataSet,mesh:MeshRefs,param:&ParamSet,
        origin:ppf_cts_compute::Handle,proposed:ppf_cts_compute::Handle,
        candidate:ppf_cts_compute::Handle,windows:Windows,
    )->FatalResult<(bool,bool)> {
        let ceiling=param.line_search_max_t;
        if !ceiling.is_finite() || ceiling<1.0 {
            return Err(Fatal::invariant("MESH_ROUNDED_ACCEPT_UNRESOLVED: CCD ceiling cannot certify full endpoint"));
        }
        let skip_refit = self.b28_encloses_candidate_host(device, origin, proposed, candidate, ceiling);
        if !skip_refit {
            self.refresh_leaves(device,data,mesh,origin,candidate,ceiling,windows)?;
        }
        let filter=self.line_search(device,data,mesh,param,origin,candidate,windows)?;
        if let Some(overlap)=filter.overlapping_start() {
            return Err(Fatal::invariant(format!("MESH_ROUNDED_ACCEPT_UNRESOLVED: overlapping origin: {}",overlap.describe())));
        }
        let time=filter.time_of_impact();
        if !time.is_finite() || time<0.0 || time>ceiling {
            return Err(Fatal::invariant("MESH_ROUNDED_ACCEPT_UNRESOLVED: invalid swept time"));
        }
        Ok((time>=1.0, skip_refit))
    }

    fn b28_encloses_candidate_host<D:Device>(
        &self, device: &D, origin: ppf_cts_compute::Handle,
        proposed: ppf_cts_compute::Handle, candidate: ppf_cts_compute::Handle, ceiling: f32,
    ) -> bool {
        if device.info().backend != "host" || self.vertices == 0 {
            return false;
        }
        let Some(n) = self.vertices.checked_mul(3) else { return false; };
        let Some(bytes) = n.checked_mul(std::mem::size_of::<f32>()) else { return false; };
        if origin.size < n as u32 || proposed.size < n as u32 || candidate.size < n as u32 {
            return false;
        }
        let (Ok(Some(op)), Ok(Some(pp)), Ok(Some(cp))) = (
            unsafe { device.cpu_host_view(origin, 0, bytes) },
            unsafe { device.cpu_host_view(proposed, 0, bytes) },
            unsafe { device.cpu_host_view(candidate, 0, bytes) },
        ) else {
            return false;
        };
        let orig = unsafe { std::slice::from_raw_parts(op.as_ptr().cast::<f32>(), n) };
        let prop = unsafe { std::slice::from_raw_parts(pp.as_ptr().cast::<f32>(), n) };
        let cand = unsafe { std::slice::from_raw_parts(cp.as_ptr().cast::<f32>(), n) };
        b28_encloses_swept_candidate_slice(orig, prop, cand, ceiling)
    }

    #[cfg(feature = "cpu")]
    unsafe fn probe_point_point_queries_cpu<D: Device>(
        &mut self,
        device: &mut D,
        record: &ContactPointPointListArgs,
        query: ppf_cts_compute::Handle,
    ) -> Result<Option<ppf_cts_compute::Handle>, Fault> {
        use rayon::prelude::*;
        if device.info().backend != "host" {
            return Ok(None);
        }
        let queries = record.count as usize;
        let vertices = self.vertices;
        let node_count = self.vertex_tree.node_count as usize;
        let root = self.vertex_tree.root;
        let param_count = record.vertex_param.size as usize;
        if queries == 0 || queries > vertices || node_count == 0 || root as usize >= node_count
            || param_count == 0
            || self.vertex_tree.node.len() < node_count.saturating_mul(2)
            || self.vertex_tree.aabb.len() < node_count
            || record.x.size < (vertices as u32).saturating_mul(3)
            || record.vertex_prop.size < vertices as u32
            || query.size < queries as u32
        {
            return Ok(None);
        }
        let _phase = crate::driver::phase::start("assembly.contact.pp_query_probe");
        let kept_count = {
            let Some(x_ptr) = device.cpu_host_view(record.x, 0, vertices * 3 * std::mem::size_of::<f32>())? else { return Ok(None); };
            let Some(vp_ptr) = device.cpu_host_view(record.vertex_prop, 0, vertices * std::mem::size_of::<crate::data::VertexProp>())? else { return Ok(None); };
            let Some(pa_ptr) = device.cpu_host_view(record.vertex_param, 0, param_count * std::mem::size_of::<crate::data::VertexParam>())? else { return Ok(None); };
            let Some(nd_ptr) = device.cpu_host_view(self.vertex_tree.node.handle(), 0, node_count * 2 * std::mem::size_of::<u32>())? else { return Ok(None); };
            let Some(ab_ptr) = device.cpu_host_view(self.vertex_tree.aabb.handle(), 0, node_count * std::mem::size_of::<Aabb>())? else { return Ok(None); };
            let Some(qr_ptr) = device.cpu_host_view(query, 0, queries * std::mem::size_of::<Aabb>())? else { return Ok(None); };

            let x = std::slice::from_raw_parts(x_ptr.as_ptr().cast::<f32>(), vertices * 3);
            let props = std::slice::from_raw_parts(vp_ptr.as_ptr().cast::<crate::data::VertexProp>(), vertices);
            let params = std::slice::from_raw_parts(pa_ptr.as_ptr().cast::<crate::data::VertexParam>(), param_count);
            let nodes = std::slice::from_raw_parts(nd_ptr.as_ptr().cast::<u32>(), node_count * 2);
            let aabbs = std::slice::from_raw_parts(ab_ptr.as_ptr().cast::<Aabb>(), node_count);
            let src_queries = std::slice::from_raw_parts(qr_ptr.as_ptr().cast::<Aabb>(), queries);

            self.pp_query_host.resize(queries, Aabb::default());
            let dst_queries = &mut self.pp_query_host[..queries];
            let kept = std::sync::atomic::AtomicUsize::new(0);
            let overlap = |a: &Aabb, b: &Aabb| -> bool {
                a.active && b.active
                    && a.min[0] <= b.max[0] && a.max[0] >= b.min[0]
                    && a.min[1] <= b.max[1] && a.max[1] >= b.min[1]
                    && a.min[2] <= b.max[2] && a.max[2] >= b.min[2]
            };
            dst_queries.par_iter_mut().enumerate().for_each(|(i, out)| {
                let mut qb = src_queries[i];
                if !qb.active {
                    *out = qb;
                    return;
                }
                let prop_a = props[i];
                let Some(&pa) = params.get(prop_a.param_index as usize) else {
                    *out = qb;
                    kept.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return;
                };
                if !pa.ghat.is_finite() || !pa.offset.is_finite() {
                    *out = qb;
                    kept.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                let px = x[3 * i];
                let py = x[3 * i + 1];
                let pz = x[3 * i + 2];
                let mut stack = [0_u32; 128];
                let mut head = 1_usize;
                stack[0] = root;
                let mut hit = false;
                while head > 0 {
                    head -= 1;
                    let idx = stack[head] as usize;
                    if idx >= node_count {
                        hit = true;
                        break;
                    }
                    if !overlap(&aabbs[idx], &qb) {
                        continue;
                    }
                    let first = nodes[2 * idx];
                    let second = nodes[2 * idx + 1];
                    if second == 0 {
                        if first == 0 {
                            hit = true;
                            break;
                        }
                        let other = (first - 1) as usize;
                        if other >= i {
                            continue;
                        }
                        if other >= vertices {
                            hit = true;
                            break;
                        }
                        let prop_b = props[other];
                        let either_dyn = prop_a.fix_index == 0 || prop_b.fix_index == 0;
                        if !either_dyn
                            || (prop_a.pdrd_body_index != 0 && prop_a.pdrd_body_index == prop_b.pdrd_body_index)
                            || (prop_a.collider && prop_b.collider)
                        {
                            continue;
                        }
                        let Some(&pb) = params.get(prop_b.param_index as usize) else {
                            hit = true;
                            break;
                        };
                        let reach = 0.5_f32 * (pa.ghat + pb.ghat) + (pa.offset + pb.offset);
                        let reach_hi = reach * (1.0_f32 + 1.0e-5_f32) + 1.0e-30_f32;
                        let reach_hi2 = reach_hi * reach_hi;
                        if !pb.ghat.is_finite() || !pb.offset.is_finite() || !reach_hi2.is_finite() {
                            hit = true;
                            break;
                        }
                        let dx = px - x[3 * other];
                        let dy = py - x[3 * other + 1];
                        let dz = pz - x[3 * other + 2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if !(d2 > reach_hi2) {
                            hit = true;
                            break;
                        }
                    } else {
                        if head + 2 >= 128 || first == 0 || second == 0 {
                            hit = true;
                            break;
                        }
                        stack[head] = first - 1;
                        stack[head + 1] = second - 1;
                        head += 2;
                    }
                }
                if hit {
                    kept.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    qb.active = false;
                }
                *out = qb;
            });
            kept.load(std::sync::atomic::Ordering::Relaxed)
        };
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("PPF_CPU_PP_QUERY_PROBE_TRACE").is_some_and(|v| v == "1")) {
            eprintln!("PPF_CPU_PP_QUERY_PROBE queries={queries} kept={kept_count}");
        }
        if kept_count == queries {
            return Ok(None);
        }
        self.pp_query_probe.size(device, queries, AllocLabel("contact.pp_query_probe"))?;
        self.pp_query_probe.write(device, 0, &self.pp_query_host[..queries])?;
        Ok(Some(self.pp_query_probe.handle()))
    }
}

pub(super) fn parse_intersection_skip_zero_offset(value: Option<&std::ffi::OsStr>) -> bool {
    value.map_or(true, |v| v == "1")
}

/// Exact IEEE-754 enclosure check proving every vertex's extrapolated segment
/// `[origin, origin + ceiling * (candidate - origin)]` sits inside the B28
/// leaf bounds `[origin, origin + ceiling * (proposed - origin)]` under both
/// mul-add and FMA rounding modes.
pub(super) fn b28_encloses_swept_candidate_slice(
    orig: &[f32], prop: &[f32], cand: &[f32], ceiling: f32,
) -> bool {
    if !ceiling.is_finite() || ceiling < 1.0 || orig.is_empty()
        || orig.len() != prop.len() || orig.len() != cand.len()
    {
        return false;
    }
    for ((&x0, &x1), &q) in orig.iter().zip(prop).zip(cand) {
        if !x0.is_finite() || !x1.is_finite() || !q.is_finite() {
            return false;
        }
        let d_prop = x1 - x0;
        let d_cand = q - x0;
        let z1_ma = x0 + ceiling * d_prop;
        let z1_fma = ceiling.mul_add(d_prop, x0);
        let zq_ma = x0 + ceiling * d_cand;
        let zq_fma = ceiling.mul_add(d_cand, x0);
        if !z1_ma.is_finite() || !z1_fma.is_finite() || !zq_ma.is_finite() || !zq_fma.is_finite() {
            return false;
        }
        // Conservative intersection of the mul-add and FMA B28 intervals.
        let lo = x0.min(z1_ma).max(x0.min(z1_fma));
        let hi = x0.max(z1_ma).min(x0.max(z1_fma));
        if q < lo || q > hi || zq_ma < lo || zq_ma > hi || zq_fma < lo || zq_fma > hi {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod wave6b_contact_tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn intersection_skip_zero_offset_defaults_on_with_escape_hatch() {
        assert!(parse_intersection_skip_zero_offset(None));
        assert!(parse_intersection_skip_zero_offset(Some(OsStr::new("1"))));
        assert!(!parse_intersection_skip_zero_offset(Some(OsStr::new("0"))));
        assert!(!parse_intersection_skip_zero_offset(Some(OsStr::new("off"))));
    }

    #[test]
    fn b28_enclosure_accepts_interior_and_rejects_overshoot_or_nonfinite() {
        assert!(b28_encloses_swept_candidate_slice(&[0.0, 2.0], &[1.0, -2.0], &[0.5, 0.0], 1.0));
        assert!(b28_encloses_swept_candidate_slice(&[0.0], &[1.0], &[1.0], 1.5));
        assert!(!b28_encloses_swept_candidate_slice(&[0.0], &[1.0], &[1.0001], 1.0));
        assert!(!b28_encloses_swept_candidate_slice(&[0.0], &[1.0], &[-0.0001], 1.0));
        assert!(!b28_encloses_swept_candidate_slice(&[0.0], &[1.0], &[f32::NAN], 1.0));
        assert!(!b28_encloses_swept_candidate_slice(&[0.0], &[1.0], &[0.5], 0.99));
        assert!(!b28_encloses_swept_candidate_slice(&[], &[], &[], 1.0));
    }
}
