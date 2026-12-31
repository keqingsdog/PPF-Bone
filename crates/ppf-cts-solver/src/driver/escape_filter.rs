use ppf_cts_compute::{AllocLabel, Buffer, Device, Fault};

use crate::data::{DataSet, START_LINK_COLLISION_VERTEX};

use super::contact::StartLinkRefs;
use super::state::adjacency_handle;

/// The device tables for one temporary collision policy. The baseline tables
/// remain owned by SolverState, so dropping the policy is a handle selection.
pub(super) struct Overlay {
    index: Buffer<u32>,
    offset: Buffer<u32>,
    mode: u32,
}

impl Overlay {
    pub(super) fn refs(&self) -> StartLinkRefs {
        StartLinkRefs {
            index: adjacency_handle(&self.index),
            offset: adjacency_handle(&self.offset),
            present: self.mode,
        }
    }

    pub(super) fn free(&mut self, device: &mut impl Device) -> Result<(), Fault> {
        let index = if self.index.handle().is_none() {
            Ok(())
        } else {
            self.index.free(device)
        };
        let offset = if self.offset.handle().is_none() {
            Ok(())
        } else {
            self.offset.free(device)
        };
        index.and(offset)
    }
}

fn invalid(detail: impl Into<String>) -> Fault {
    Fault::Platform {
        call: "PPF escape collision overlay",
        detail: detail.into(),
    }
}

fn reserve<T>(items: &mut Vec<T>, additional: usize) -> Result<(), Fault> {
    items
        .try_reserve(additional)
        .map_err(|error| invalid(format!("host allocation: {error}")))
}

/// Start links exempt an entire primitive when one of its vertices matches.
/// Bodies touching a mixed-owner face or edge cannot use that representation
/// without affecting contact on the attached surface.
pub(super) fn supported_bodies(data: &DataSet) -> Vec<bool> {
    let props = data.prop.vertex.as_slice();
    let mut supported = vec![true; data.prop.pdrd_body.size as usize];
    let mut mark_mixed = |vertices: &[u32]| {
        let body = |vertex: u32| props.get(vertex as usize).map(|v| v.pdrd_body_index);
        let first = body(vertices[0]);
        if first.is_none() || vertices[1..].iter().any(|&v| body(v) != first) {
            for &vertex in vertices {
                if let Some(supported) = body(vertex)
                    .and_then(|id| id.checked_sub(1))
                    .and_then(|index| supported.get_mut(index as usize))
                {
                    *supported = false;
                }
            }
        }
    };
    for edge in data.mesh.mesh.edge.as_slice() {
        mark_mixed(edge.as_slice());
    }
    for face in data.mesh.mesh.face.as_slice() {
        mark_mixed(face.as_slice());
    }
    supported
}

/// Sorted, disjoint inclusive intervals. This is the existing mode-3
/// start-link encoding, built without materializing a body-pair product.
fn union(ranges: &mut Vec<(u32, u32)>) {
    ranges.sort_unstable();
    let mut written: usize = 0;
    for read in 0..ranges.len() {
        let (lo, hi) = ranges[read];
        if written > 0 && lo <= ranges[written - 1].1.saturating_add(1) {
            ranges[written - 1].1 = ranges[written - 1].1.max(hi);
        } else {
            ranges[written] = (lo, hi);
            written += 1;
        }
    }
    ranges.truncate(written);
}

fn stage_rows(
    owner: &[Option<usize>],
    excluded_targets: &[Vec<(u32, u32)>],
    links: &[(u32, u32)],
    baseline_index: &[u32],
    baseline_offset: &[u32],
    compressed: bool,
) -> Result<(Vec<u32>, Vec<u32>), Fault> {
    let mut index = Vec::new();
    let mut offset = Vec::new();
    let mut merged = Vec::new();
    let mut links = links;
    reserve(&mut offset, owner.len() + 1)?;
    offset.push(0);
    for (v, &body) in owner.iter().enumerate() {
        let original = if baseline_offset.is_empty() {
            &[][..]
        } else {
            &baseline_index[baseline_offset[v] as usize..baseline_offset[v + 1] as usize]
        };
        let extra = body.map_or(&[][..], |body| excluded_targets[body].as_slice());
        let row_end = links.iter().take_while(|&&(from, _)| from as usize == v).count();
        let (local, remaining) = links.split_at(row_end);
        links = remaining;
        merged.clear();
        reserve(&mut merged, original.len() + extra.len() + local.len())?;
        merged.extend(original.iter().map(|&vertex| (vertex, vertex)));
        merged.extend_from_slice(extra);
        merged.extend(local.iter().map(|&(_, vertex)| (vertex, vertex)));
        if !original.is_empty() || !local.is_empty() {
            union(&mut merged);
        }
        let words = if compressed {
            (merged.len() as u64) * 2
        } else {
            merged
                .iter()
                .map(|&(lo, hi)| u64::from(hi) - u64::from(lo) + 1)
                .sum()
        };
        // Buffer::size adds 25% allocation headroom before storing the capacity
        // in the device's u32 handle. Check the same bound before expanding.
        let total = index.len() as u64 + words;
        if total + total / 4 > u64::from(u32::MAX) {
            return Err(invalid("start-link index exceeds device capacity"));
        }
        reserve(&mut index, words as usize)?;
        for &(lo, hi) in &merged {
            if compressed {
                index.extend([lo, hi]);
            } else {
                index.extend(lo..=hi);
            }
        }
        let row_end = if compressed {
            index.len() / 2
        } else {
            index.len()
        };
        offset.push(row_end as u32);
    }
    Ok((index, offset))
}

fn normalize_links(
    links: &[(u32, u32)],
    vertices: usize,
    static_vertices: usize,
) -> Result<Vec<(u32, u32)>, Fault> {
    let mut directed = Vec::new();
    let count = links.len().checked_mul(2).ok_or_else(|| invalid("vertex link count overflow"))?;
    reserve(&mut directed, count)?;
    for &(from, to) in links {
        let static_target = to & START_LINK_COLLISION_VERTEX != 0;
        let target_index = (to & !START_LINK_COLLISION_VERTEX) as usize;
        let target_size = if static_target { static_vertices } else { vertices };
        if from & START_LINK_COLLISION_VERTEX != 0 || from as usize >= vertices
            || target_index >= target_size || from == to
        {
            return Err(invalid(format!("invalid vertex link ({from}, {to})")));
        }
        directed.push((from, to));
        if !static_target {
            directed.push((to, from));
        }
    }
    directed.sort_unstable();
    directed.dedup();
    Ok(directed)
}

/// Upload the union of the original start links and the requested zero-based
/// PDRD body pairs. The caller verifies the kinematic/dynamic eligibility and
/// changes the live handle selection only after this function returns success.
pub(super) fn upload(
    device: &mut impl Device,
    data: &DataSet,
    pairs: &[(u32, u32)],
) -> Result<Option<Overlay>, Fault> {
    upload_with_links(device, data, pairs, &[])
}

/// Adds temporary vertex links to the same isolated overlay. Every source is a
/// native dynamic vertex. Targets with `START_LINK_COLLISION_VERTEX` set are
/// in the collision pool and require no reverse CSR row.
pub(super) fn upload_with_links(
    device: &mut impl Device,
    data: &DataSet,
    pairs: &[(u32, u32)],
    links: &[(u32, u32)],
) -> Result<Option<Overlay>, Fault> {
    if pairs.is_empty() && links.is_empty() {
        return Ok(None);
    }
    let vertices = data.vertex.curr.size as usize;
    if vertices >= START_LINK_COLLISION_VERTEX as usize {
        return Err(invalid(
            "dynamic vertices overlap the collision-mesh namespace",
        ));
    }
    let links = normalize_links(links, vertices, data.constraint.mesh.vertex.size as usize)?;
    let body_props = data.prop.pdrd_body.as_slice();
    let vertex_props = data.prop.vertex.as_slice();
    let membership = data.pdrd_vert_list.as_slice();
    let (baseline_index, baseline_offset) = crate::connected_collision::slices(&data.start_link)
        .map_err(|error| invalid(format!("invalid start-link baseline: {error}")))?;
    if !baseline_offset.is_empty() && baseline_offset.len() != vertices + 1 {
        return Err(invalid(
            "start-link baseline row count differs from vertex count",
        ));
    }
    if vertex_props.len() != vertices {
        return Err(invalid("vertex property count differs from vertex count"));
    }

    let mut partners = vec![Vec::<usize>::new(); body_props.len()];
    for &(a, b) in pairs {
        let (a, b) = (a as usize, b as usize);
        if a == b || a >= partners.len() || b >= partners.len() {
            return Err(invalid(format!("invalid PDRD body pair ({a}, {b})")));
        }
        partners[a].push(b);
        partners[b].push(a);
    }
    let mut owner = Vec::new();
    reserve(&mut owner, vertices)?;
    owner.resize(vertices, None);
    let mut body_ranges = vec![Vec::new(); body_props.len()];
    for (body, neighbors) in partners.iter_mut().enumerate() {
        if neighbors.is_empty() {
            continue;
        }
        neighbors.sort_unstable();
        neighbors.dedup();
        let prop = &body_props[body];
        let start = prop.vertex_start as usize;
        let count = prop.vertex_count as usize;
        let members = start
            .checked_add(count)
            .and_then(|end| membership.get(start..end))
            .filter(|members| !members.is_empty())
            .ok_or_else(|| invalid(format!("invalid PDRD membership for body {body}")))?;
        let ranges = &mut body_ranges[body];
        reserve(ranges, count)?;
        for &vertex in members {
            let v = vertex as usize;
            if v >= vertices
                || vertex_props[v].pdrd_body_index as usize != body + 1
                || owner[v].replace(body).is_some()
            {
                return Err(invalid(format!(
                    "invalid PDRD vertex {vertex} for body {body}"
                )));
            }
            ranges.push((vertex, vertex));
        }
        union(ranges);
    }
    for (v, prop) in vertex_props.iter().enumerate() {
        if let Some(body) = prop.pdrd_body_index.checked_sub(1).map(|id| id as usize) {
            if partners
                .get(body)
                .is_some_and(|neighbors| !neighbors.is_empty())
                && owner[v] != Some(body)
            {
                return Err(invalid(format!("missing PDRD vertex {v} for body {body}")));
            }
        }
    }
    let mut targets = vec![Vec::new(); body_props.len()];
    for (body, neighbors) in partners.iter().enumerate() {
        for &neighbor in neighbors {
            reserve(&mut targets[body], body_ranges[neighbor].len())?;
            targets[body].extend_from_slice(&body_ranges[neighbor]);
        }
        union(&mut targets[body]);
    }

    // Old backends use the baseline linear table. Only a backend that passes
    // the existing codec probe receives interval rows.
    let compressed = if super::start_link_staging::codec_enabled()
        && !device
            .missing()
            .contains(&super::kernels::id::START_LINK_CODEC_PROBE)
    {
        match super::start_link_staging::verify_device(device) {
            Ok(()) => true,
            Err(Fault::Alloc { .. }) => false,
            Err(error) => return Err(error),
        }
    } else {
        false
    };
    let (index, offset) = stage_rows(
        &owner,
        &targets,
        &links,
        baseline_index,
        baseline_offset,
        compressed,
    )?;
    let mut overlay = Overlay {
        index: Buffer::none(),
        offset: Buffer::none(),
        mode: if compressed { 3 } else { 1 },
    };
    let result = (|| {
        overlay
            .index
            .size(device, index.len(), AllocLabel("escape.start_link.index"))?;
        overlay
            .offset
            .size(device, offset.len(), AllocLabel("escape.start_link.offset"))?;
        overlay.index.write(device, 0, &index)?;
        overlay.offset.write(device, 0, &offset)
    })();
    if let Err(error) = result {
        overlay.free(device)?;
        return Err(error);
    }
    Ok(Some(overlay))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_link_overlay_unions_original_links_and_symmetric_body_targets() {
        let owner = [Some(0), Some(1), None, Some(1), Some(0)];
        let targets = [vec![(1, 1), (3, 3)], vec![(0, 0), (4, 4)]];
        let static_vertex = START_LINK_COLLISION_VERTEX + 2;
        let original_index = [static_vertex, 2, 0];
        let original_offset = [0, 2, 2, 3, 3, 3];
        let (index, offset) =
            stage_rows(&owner, &targets, &[], &original_index, &original_offset, false).unwrap();
        assert_eq!(offset, [0, 4, 6, 7, 9, 11]);
        assert_eq!(index, [1, 2, 3, static_vertex, 0, 4, 0, 0, 4, 1, 3]);
        let (index, offset) =
            stage_rows(&owner, &targets, &[], &original_index, &original_offset, true).unwrap();
        assert_eq!(offset, [0, 2, 4, 5, 7, 9]);
        assert_eq!(
            index,
            [
                1,
                3,
                static_vertex,
                static_vertex,
                0,
                0,
                4,
                4,
                0,
                0,
                0,
                0,
                4,
                4,
                1,
                1,
                3,
                3
            ]
        );
        assert_eq!(original_index, [static_vertex, 2, 0]);
    }

    #[test]
    fn explicit_links_keep_collision_pool_and_dynamic_pairs_isolated() {
        let hand = START_LINK_COLLISION_VERTEX;
        let leg = START_LINK_COLLISION_VERTEX | 1;
        let links = normalize_links(&[(0, hand), (3, 1), (1, 3), (0, hand)], 5, 3).unwrap();
        assert_eq!(links, [(0, hand), (1, 3), (3, 1)]);
        let owner = [None; 5];
        let (index, offset) = stage_rows(&owner, &[], &links, &[], &[], false).unwrap();
        assert_eq!(offset, [0, 1, 2, 2, 3, 3]);
        assert_eq!(index, [hand, 3, 1]);
        assert!(!index.contains(&leg));
        let (index, offset) = stage_rows(&owner, &[], &links, &[], &[], true).unwrap();
        assert_eq!(offset, [0, 1, 2, 2, 3, 3]);
        assert_eq!(index, [hand, hand, 3, 3, 1, 1]);
        assert!(normalize_links(&[(0, 0)], 5, 3).is_err());
        assert!(normalize_links(&[(hand, 0)], 5, 3).is_err());
        assert!(normalize_links(&[(0, hand | 3)], 5, 3).is_err());
        assert!(normalize_links(&[(0, 5)], 5, 3).is_err());
    }
}
