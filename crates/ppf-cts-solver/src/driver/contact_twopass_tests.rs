// CPU integration fixtures for two-pass contact assembly.
// Adapted from st-tech/ppf-contact-solver edec7b389f (Apache-2.0).
use super::*;
use crate::cvec::CVec;
use crate::cvecvec::CVecVec;
use crate::data::{
    EdgeParam, EdgeProp, FaceParam, FaceProp, Vec2u, Vec3u, VertexParam, VertexProp,
};
use crate::driver::{
    dyncsr::StagingLimits, fixedcsr, friction_memory::FrictionMemory, launch::host_device, state,
    test_scene::position,
};

#[test]
fn short_lists_rewalk_only_after_growing_and_reset_all_counters() {
    let mut device = host_device();
    let mut lists = PairLists::default();
    let mut counts = [0u32; 4];
    counts[Kind::PointPoint as usize] = 7;
    counts[Kind::EdgeEdge as usize] = 2;
    let bytes = counts.map(u32::to_ne_bytes).concat();
    for round in 0..2 {
        lists.start(&mut device).unwrap();
        for kind in Kind::ORDER {
            let (_, _, capacity) = lists.open(&mut device, kind, 2).unwrap();
            assert_eq!(capacity >= 7, round == 1 && kind == Kind::PointPoint);
        }
        device.write(lists.claim.handle(), 0, &bytes).unwrap();
        assert_eq!(
            lists.settle(&mut device, PairLists::MOST).unwrap(),
            (round == 1).then_some(counts.map(|n| n as usize))
        );
    }
    lists.start(&mut device).unwrap();
    assert_eq!(
        lists.settle(&mut device, PairLists::MOST).unwrap(),
        Some([0; 4])
    );
}

#[test]
fn pair_limit_is_fatal_with_actual_claim_and_capacity() {
    let mut device = host_device();
    let mut lists = PairLists::default();
    lists.start(&mut device).unwrap();
    let (claim, _, cap) = lists.open(&mut device, Kind::PointFace, 2).unwrap();
    device.write(claim, 0, &7u32.to_ne_bytes()).unwrap();
    let err = lists.settle(&mut device, 6).unwrap_err();
    assert_eq!(err.code, ppf_cts_formats::status::error_code::OOM);
    for field in [
        "claimed=7".to_owned(),
        format!("capacity={cap}"),
        "most=6".to_owned(),
    ] {
        assert!(err.detail.contains(&field), "{err:?}");
    }
    assert_eq!(lists.pair[Kind::PointFace as usize].len(), 2 * cap as usize);
}

// Diagonal-only fixed CSR makes every off-diagonal coupling observable.
fn fixture(kind: Kind, friction: f32, grid: usize, copies: usize) -> Box<DataSet> {
    let mut data: Box<DataSet> = Box::new(unsafe { std::mem::zeroed() });
    let mut points = Vec::new();
    let mut edges = Vec::new();
    match kind {
        Kind::EdgeEdge => {
            // 64 crossings produce 384 dynamic blocks for only 16 queries.
            for group in 0..copies {
                let x = group as f32 * 6.;
                for axis in [false, true] {
                    for i in 0..grid {
                        let v = points.len() as u32;
                        edges.push(Vec2u::new(v, v + 1));
                        let a = 0.3 * (i as f32 - 3.5);
                        for b in [-2.0, 2.0] {
                            points.push(if axis {
                                position(a + x, b, 0.005)
                            } else {
                                position(b + x, a, 0.0)
                            });
                        }
                    }
                }
            }
        }
        Kind::PointPoint => {
            for i in 0..48 {
                let a = |j: usize| 0.002 * j as f32;
                points.push(position(a(i % 4), a(i / 4 % 4), a(i / 16)));
            }
            data.grain_inv_inertia = CVec::from(&[1.0f32; 48][..]);
        }
        Kind::PointFace => {
            points.extend([
                position(-1., 0., -1.),
                position(1., 0., -1.),
                position(0., 0., 1.),
                position(0., 0.005, 0.),
                position(0.2, 0.005, -0.2),
            ]);
            data.mesh.mesh.face = CVec::from(&[Vec3u::new(0, 1, 2)][..]);
            data.prop.face = CVec::from(
                &[FaceProp {
                    mass: 1.,
                    ..Default::default()
                }][..],
            );
            data.param_arrays.face = CVec::from(
                &[FaceParam {
                    ghat: 0.01,
                    friction,
                    ..Default::default()
                }][..],
            );
        }
        Kind::PointEdge => {
            points.extend([
                position(-1., 0., 0.),
                position(1., 0., 0.),
                position(0., 0.005, 0.),
                position(0.5, 0.005, 0.),
            ]);
            edges.push(Vec2u::new(0, 1));
        }
    }
    let n = points.len();
    data.vertex.curr = CVec::from(&points[..]);
    data.vertex.prev = CVec::from(&points[..]);
    data.surface_vert_count = n as u32;
    data.prop.vertex = CVec::from(
        &vec![
            VertexProp {
                mass: 1.,
                ..Default::default()
            };
            n
        ][..],
    );
    let offset = if kind == Kind::PointPoint { 0.0005 } else { 0. };
    data.param_arrays.vertex = CVec::from(
        &[VertexParam {
            ghat: 0.01,
            offset,
            friction,
        }][..],
    );
    if !edges.is_empty() {
        data.mesh.mesh.edge = CVec::from(&edges[..]);
        data.prop.edge = CVec::from(
            &vec![
                EdgeProp {
                    mass: 1.,
                    ..Default::default()
                };
                edges.len()
            ][..],
        );
        data.param_arrays.edge = CVec::from(
            &[EdgeParam {
                ghat: 0.01,
                friction,
                ..Default::default()
            }][..],
        );
    }
    let rows: Vec<_> = (0..n as u32).map(|i| vec![i]).collect();
    data.fixed_index_table = CVecVec::from(&rows[..]);
    data.transpose_table = CVecVec::from(&vec![Vec::<Vec2u>::new(); n][..]);
    data
}

#[derive(Debug, PartialEq)]
struct System {
    force: Vec<f32>,
    fixed: Vec<[f32; 9]>,
    dynamic: Vec<(Vec<u32>, Vec<f32>)>,
    diagonal: Vec<f32>,
    grain: Vec<f32>,
    staged: usize,
    assembled: u64,
    recorded: u32,
    stats: Vec<u32>,
}

fn assemble(
    kind: Kind,
    limits: StagingLimits,
    prefill: usize,
    records: usize,
    friction: f32,
) -> System {
    run_fixture(kind, limits, prefill, records, friction, 8, 1, 1)
}

fn run_fixture(
    kind: Kind,
    limits: StagingLimits,
    prefill: usize,
    records: usize,
    friction: f32,
    grid: usize,
    copies: usize,
    repeats: usize,
) -> System {
    let data = fixture(kind, friction, grid, copies);
    let n = data.vertex.curr.size as usize;
    let mut device = host_device();
    // The dataset owns every source array for the lifetime of the handles.
    unsafe {
        let mut param: ParamSet = std::mem::zeroed();
        param.dt = 0.01;
        param.friction_eps = 1e-5;
        let pattern =
            fixedcsr::borrow_pattern(&data.fixed_index_table, &data.transpose_table).unwrap();
        let p = state::PatternDevice::of(&mut device, &pattern);
        let mut reference = FixedCsr::from_dataset(&mut device, p.refs(), &data).unwrap();
        let mut fixed = FixedCsr::from_dataset(&mut device, p.refs(), &data).unwrap();
        let mut contact = Contact::allocate(&mut device, &data).unwrap();
        contact.matrix.staging_limits = limits;
        if prefill > 0 {
            contact.pairs.start(&mut device).unwrap();
            contact.pairs.open(&mut device, kind, prefill).unwrap();
            contact
                .matrix
                .reserve_device_staging(&mut device, 10 * prefill)
                .unwrap();
        }
        let mut staging = state::PushStaging::default();
        let mut force = readback::<f32>(&mut device, 3 * n, "test.force").unwrap();
        let mut residual = readback::<f32>(&mut device, 3 * n, "test.residual").unwrap();
        let mut diagonal = readback::<f32>(&mut device, 9 * n, "test.diagonal").unwrap();
        let spin = state::position_block(&mut device, &vec![30.; 3 * n], "test.spin");
        let mut grain =
            [3, 1, 3].map(|w| readback::<f32>(&mut device, n * w, "test.grain").unwrap());
        let xyz = state::slice_or_empty(data.vertex.curr.data as *const f32, 3 * n);
        let pos = state::position_block(&mut device, xyz, "test.xyz");
        let x = pos.handle();
        let mesh = state::test_mesh_of(&mut device, &data);
        let refs = mesh.refs();
        let mut stats = StatisticsRefs::absent(&mut device).unwrap();
        let objects =
            state::position_block_u32(&mut device, &(0..n as u32).collect::<Vec<_>>(), "test.ids");
        let mut totals = readback::<u32>(&mut device, n, "test.stats").unwrap();
        stats.object_index = objects.handle();
        stats.object_index_size = n as u32;
        stats.contact_count = totals.handle();
        stats.contact_count_size = n as u32;
        contact
            .rebuild_trees(&mut device, &data, refs, x, Windows::default())
            .unwrap();
        contact
            .refresh_contact_queries(&mut device, &data, refs, x, Windows::default())
            .unwrap();
        let mut memory = FrictionMemory::allocate(&mut device, records, n).unwrap();
        let mut timings = Vec::new();
        let mut mem = None;
        for trial in 0..repeats {
            device.fill_zero(force.handle(), 12 * n).unwrap();
            device.fill_zero(totals.handle(), 4 * n).unwrap();
            device.fill_zero(diagonal.handle(), 36 * n).unwrap();
            fixed.clear(&mut device).unwrap();
            contact.clear_overlap_slots(&mut device).unwrap();
            let started = std::time::Instant::now();
            mem = (records > 0).then(|| memory.open(&mut device, residual.handle(), true).unwrap());
            contact
                .assemble_prepared(
                    &mut device,
                    &data,
                    refs,
                    &param,
                    param.dt,
                    x,
                    x,
                    &mut reference,
                    &mut fixed,
                    force.handle(),
                    &mut staging,
                    spin.handle(),
                    grain[0].handle(),
                    grain[1].handle(),
                    grain[2].handle(),
                    residual.handle(),
                    stats,
                    mem,
                    diagonal.handle(),
                )
                .unwrap();
            if trial >= 5 {
                timings.push(started.elapsed().as_nanos());
            }
        }
        if !timings.is_empty() {
            timings.sort_unstable();
            eprintln!(
                "CONTACT_CPU grid={grid} copies={copies} samples={} median_ns={} contacts={}",
                timings.len(),
                timings[timings.len() / 2],
                contact.assembled
            );
        }
        force.download(&mut device).unwrap();
        fixed.download(&mut device).unwrap();
        totals.download(&mut device).unwrap();
        diagonal.download(&mut device).unwrap();
        let mut recorded = [0; 4];
        if let Some(m) = mem {
            device.read(m.record_count, 0, &mut recorded).unwrap();
        }
        let mut sums = Vec::new();
        for g in &mut grain {
            g.download(&mut device).unwrap();
            sums.extend_from_slice(g.host());
        }
        System {
            force: force.host().to_vec(),
            fixed: (0..n as u32).map(|i| fixed.read(i, i)).collect(),
            dynamic: (0..n)
                .map(|i| {
                    contact
                        .matrix
                        .read_row(&mut device, &contact.flat, i)
                        .unwrap()
                })
                .collect(),
            diagonal: diagonal.host().to_vec(),
            grain: sums,
            staged: contact.matrix.staged(),
            assembled: contact.assembled,
            recorded: u32::from_ne_bytes(recorded),
            stats: totals.host().to_vec(),
        }
    }
}

#[test]
fn dense_crossings_grow_without_duplicate_forces_or_lost_blocks() {
    let run = |limits, prefill| assemble(Kind::EdgeEdge, limits, prefill, 0, 0.);
    let full = run(StagingLimits::default(), 128);
    assert_eq!(full.assembled, 64);
    // Six off-diagonal pushes per crossing. The two couplings within
    // the crossed edges reduce to one per edge, four cross terms stay unique.
    assert_eq!(full.staged, 64 * 6);
    assert_eq!(
        full.dynamic.iter().map(|r| r.0.len()).sum::<usize>(),
        64 * 4 + 16
    );
    assert!(full.force.iter().any(|&v| v != 0.));
    assert!(full.stats.iter().any(|&v| v != 0));
    assert_eq!(run(StagingLimits::default(), 0), full);
    assert_eq!(
        run(
            StagingLimits {
                blocks: 600,
                batch: 8
            },
            0
        ),
        full
    );
}

#[test]
fn split_frozen_friction_preserves_records_and_coupling() {
    let run = |limits, f| assemble(Kind::EdgeEdge, limits, 0, 128, f);
    let full = run(StagingLimits::default(), 0.5);
    assert_eq!(full.recorded, 64);
    assert_ne!(full.dynamic, run(StagingLimits::default(), 0.).dynamic);
    assert_eq!(
        run(
            StagingLimits {
                blocks: 1100,
                batch: 8
            },
            0.5
        ),
        full
    );
}

#[test]
fn small_batches_preserve_point_face_and_point_edge() {
    for kind in [Kind::PointFace, Kind::PointEdge] {
        let full = assemble(kind, StagingLimits::default(), 0, 0, 0.);
        assert_eq!(full.assembled, 2, "{kind:?}");
        assert!(full.dynamic.iter().any(|r| !r.0.is_empty()));
        assert_eq!(
            assemble(
                kind,
                StagingLimits {
                    blocks: 21,
                    batch: 1
                },
                0,
                0,
                0.
            ),
            full
        );
    }
}

#[test]
fn crowded_point_pairs_keep_grain_spin_and_every_coupling() {
    let run = |limits, prefill| assemble(Kind::PointPoint, limits, prefill, 0, 0.5);
    let full = run(StagingLimits::default(), 1200);
    assert_eq!(full.assembled, 1128);
    assert!(full.grain[..3 * 48].iter().any(|&v| v != 0.));
    assert_eq!(
        run(
            StagingLimits {
                blocks: 2000,
                batch: 32
            },
            0
        ),
        full
    );
}

#[test]
#[ignore = "timing fixture, run alone on an idle CPU"]
fn benchmark_crossing_layers() {
    for grid in [1, 4] {
        let system = run_fixture(
            Kind::EdgeEdge,
            StagingLimits::default(),
            0,
            0,
            0.,
            grid,
            128,
            36,
        );
        assert_eq!(system.assembled, (grid * grid * 128) as u64);
        assert_eq!(
            system.dynamic.iter().map(|r| r.0.len()).sum::<usize>(),
            (4 * grid * grid + 2 * grid) * 128
        );
        let mut hash = 0xcbf29ce484222325u64;
        for byte in format!("{system:?}").bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
        eprintln!("CONTACT_CPU grid={grid} result={hash:016x}");
    }
}
