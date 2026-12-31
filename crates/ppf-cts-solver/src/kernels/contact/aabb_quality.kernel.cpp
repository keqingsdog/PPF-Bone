// File: crates/ppf-cts-solver/src/kernels/contact/aabb_quality.kernel.cpp
// License: Apache v2.0
//
// Per-internal-node tree-quality word. Each internal node contributes
// floor(surface_area(node) / surface_area(root) * 2^20) to a u32 slot, so a
// sum over all internal nodes divided by 2^20 is the scale-invariant SAH
// mass sum(area(node))/area(root) of the tree. The driver compares that sum
// with the value recorded when the tree was last built (Morton order fresh)
// to decide whether a refit has degraded the tree enough to justify a rebuild.
//
// The kernel only READS the tree; it never modifies a box. One thread per
// internal node, element = node - leaf_count.
#pragma once
#include "aabb.kernel.cpp"

[[seam::device_fn]] inline float aabb_quality_surface_area(const AABB &box) {
    const float dx = aabb_max(0.0f, box.max[0] - box.min[0]);
    const float dy = aabb_max(0.0f, box.max[1] - box.min[1]);
    const float dz = aabb_max(0.0f, box.max[2] - box.min[2]);
    return 2.0f * (dx * dy + dy * dz + dz * dx);
}

[[seam::entry(element)]]
[[seam::device_fn]] inline void aabb_quality(
    const unsigned *nodes, const AABB *aabb,
    unsigned leaf_count, unsigned node_count, unsigned root,
    unsigned *out, unsigned element) {
    const unsigned node = leaf_count + element;
    if (node >= node_count) {
        out[element] = 0u;
        return;
    }
    const unsigned second = nodes[2u * node + 1u];
    if (second == 0u) {
        out[element] = 0u;
        return;
    }
    const float root_area = aabb_quality_surface_area(aabb[root]);
    if (!(root_area > 0.0f)) {
        out[element] = 0u;
        return;
    }
    const float node_area = aabb_quality_surface_area(aabb[node]);
    const float scaled = node_area / root_area * 1048576.0f;
    if (!(scaled > 0.0f)) {
        out[element] = 0u;
        return;
    }
    if (scaled >= 4294967040.0f) {
        out[element] = 4294967295u;
        return;
    }
    out[element] = static_cast<unsigned>(scaled);
}
