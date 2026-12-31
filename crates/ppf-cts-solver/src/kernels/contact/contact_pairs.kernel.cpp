// Two-pass narrow-phase entries. The legacy entries remain in contact_narrow.
#pragma once

#include "contact_narrow.kernel.cpp"

// Pass 1 classifies the same pairs as the assembly kernels. A full list still
// claims each hit so the driver can resize once to the actual demand.
struct ContactPairListOutput {
    compute::atomic_uint_t *claim;
    unsigned *pair;
    unsigned capacity;
    unsigned query_index;
    DiagHandle diag;

    [[seam::device_fn]] void append(unsigned primitive) const {
        const unsigned slot = compute::atomic_add(claim, 1u);
        DIAG_ASSERT4(diag, slot != 0xffffffffu, float(slot), 1.0f,
                     float(capacity), float(query_index));
        if (slot < capacity) {
            pair[2u * slot] = query_index;
            pair[2u * slot + 1u] = primitive;
        }
    }

    [[seam::device_fn]] void append_cached(
        const unsigned *scratch, unsigned base, unsigned count,
        unsigned stride) const {
        if (count == 0u) return;
        const unsigned first = compute::atomic_add(claim, count);
        DIAG_ASSERT4(diag, count <= 0xffffffffu - first, float(first),
                     float(count), float(capacity), float(query_index));
        if (first >= capacity) return;
        for (unsigned k = 0u; k < count && k < capacity - first; ++k) {
            pair[2u * (first + k)] = query_index;
            pair[2u * (first + k) + 1u] = scratch[base + k * stride];
        }
    }
};

struct ContactPointFaceList {
    const Vec3f *x;
    const Vec3u *face;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const FaceProp *face_prop;
    const VertexParam *vertex_param;
    const FaceParam *face_param;
    unsigned friction_mode;
    ContactPairListOutput output;
    DiagHandle diag;
    bool witness_only;
    unsigned primitive_count;
    unsigned vertex_count;
    unsigned vertex_param_count;
    unsigned param_count;

    [[seam::device_fn]] bool test(const AABB &box, const AABB &query) const {
        return aabb_overlap(box, query);
    }

    [[seam::device_fn]] bool accepted(unsigned primitive) const {
        ContactPointFacePair pair;
        return contact_point_face_classify(
            x, face, vertex_prop, start_link_index, start_link_offset,
            has_start_link, face_prop, vertex_param, face_param, friction_mode,
            output.query_index, primitive, witness_only, witness_only,
            vertex_count, primitive_count, vertex_param_count, param_count,
            pair, diag);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        if (!accepted(primitive)) return false;
        if (!witness_only) output.append(primitive);
        return true;
    }
};

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_face_list(
    const Vec3f *x,
    const Vec3u *face,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const FaceProp *face_prop,
    const VertexParam *vertex_param,
    const FaceParam *face_param,
    unsigned friction_mode,
    unsigned dyn_capacity, unsigned *dyn_row, unsigned barrier_id,
    compute::atomic_uint_t *assembled,
    unsigned statistics_contact_count_size,
    unsigned statistics_object_index_size,
    unsigned row_count, float friction_eps, float dt,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    compute::atomic_uint_t *claim, unsigned *pair, unsigned capacity,
    DiagHandle diag, unsigned element) {
    const ContactPairListOutput output{claim, pair, capacity, element, diag};
    if (compute::has_contact_query_witness && dyn_capacity == 0xfffffffeu) {
        ContactPointFaceCollect collect{
            x, face, vertex_prop, start_link_index, start_link_offset, has_start_link,
            face_prop, vertex_param, face_param, friction_mode,
            fmath::float_bits(friction_eps), statistics_object_index_size,
            fmath::float_bits(dt), row_count, dyn_row, statistics_contact_count_size,
            barrier_id, element, diag, 0u};
        const AABB box = query[element];
        if (box.active) aabb_query(node, node_count, tree_aabb, root, collect, box, diag);
        dyn_row[element] = collect.count;
        return;
    }
    if (compute::has_contact_query_witness && node_count == 0xffffffffu) {
        const unsigned limit = root & ((1u << PF_CACHE_LIMIT_BITS) - 1u);
        const unsigned query_count = root >> PF_CACHE_LIMIT_BITS;
        const unsigned base = query_count + element * limit * PF_CACHE_PAIR_WORDS;
        output.append_cached(node, base, node[element], PF_CACHE_PAIR_WORDS);
        return;
    }
    const bool witness_only = contact_query_witness_mode(dyn_capacity);
    ContactPointFaceList list{
        x, face, vertex_prop, start_link_index, start_link_offset, has_start_link, face_prop,
        vertex_param, face_param, friction_mode, output, diag, witness_only,
        statistics_contact_count_size, statistics_object_index_size, barrier_id, row_count};
    const AABB box = query[element];
    const unsigned count = box.active
        ? aabb_query(node, node_count, tree_aabb, root, list, box, diag) : 0u;
    if (witness_only) compute::atomic_store(assembled + element, count != 0u ? 1u : 0u);
}

struct ContactPointEdgeList {
    const Vec3f *x;
    const Vec3u *face;
    const Vec2u *edge;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const EdgeProp *edge_prop;
    const VertexParam *vertex_param;
    const EdgeParam *edge_param;
    const unsigned *edge_face_index;
    const unsigned *edge_face_offset;
    unsigned has_edge_face;
    unsigned friction_mode;
    ContactPairListOutput output;
    DiagHandle diag;
    bool witness_only;
    unsigned primitive_count;
    unsigned vertex_count;
    unsigned vertex_param_count;
    unsigned param_count;

    [[seam::device_fn]] bool test(const AABB &box, const AABB &query) const {
        return aabb_overlap(box, query);
    }

    [[seam::device_fn]] bool accepted(unsigned primitive) const {
        ContactPointEdgePair pair;
        return contact_point_edge_classify(
            x, face, edge, vertex_prop, start_link_index, start_link_offset,
            has_start_link, edge_prop, vertex_param, edge_param, edge_face_index,
            edge_face_offset, has_edge_face, friction_mode, vertex_param_count,
            param_count, output.query_index, primitive, witness_only,
            primitive_count, vertex_count, pair, diag);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        if (!accepted(primitive)) return false;
        if (!witness_only) output.append(primitive);
        return true;
    }
};

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_edge_list(
    const Vec3f *x,
    const Vec3u *face,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const VertexParam *vertex_param,
    const EdgeParam *edge_param,
    const unsigned *edge_face_index,
    const unsigned *edge_face_offset,
    unsigned has_edge_face,
    unsigned friction_mode,
    unsigned dyn_capacity, unsigned *dyn_row, unsigned barrier_id,
    compute::atomic_uint_t *assembled,
    unsigned statistics_contact_count_size,
    unsigned statistics_object_index_size,
    unsigned row_count, float friction_eps, float dt,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    compute::atomic_uint_t *claim, unsigned *pair, unsigned capacity,
    DiagHandle diag, unsigned element) {
    const ContactPairListOutput output{claim, pair, capacity, element, diag};
    if (compute::has_contact_query_witness && dyn_capacity == 0xfffffffeu) {
        ContactPointEdgeCollect collect{
            x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link,
            edge_prop, vertex_param, edge_param, edge_face_index, edge_face_offset,
            has_edge_face, friction_mode, statistics_contact_count_size,
            statistics_object_index_size, dyn_row, barrier_id, element, diag, 0u};
        const AABB box = query[element];
        if (box.active) aabb_query(node, node_count, tree_aabb, root, collect, box, diag);
        dyn_row[element] = collect.count;
        return;
    }
    if (compute::has_contact_query_witness && node_count == 0xffffffffu) {
        const unsigned limit = root & ((1u << PE_CACHE_LIMIT_BITS) - 1u);
        const unsigned query_count = root >> PE_CACHE_LIMIT_BITS;
        const unsigned base = query_count + element * limit * PE_CACHE_PAIR_WORDS;
        output.append_cached(node, base, node[element], PE_CACHE_PAIR_WORDS);
        return;
    }
    const bool witness_only = contact_query_witness_mode(dyn_capacity);
    ContactPointEdgeList list{
        x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link,
        edge_prop, vertex_param, edge_param, edge_face_index, edge_face_offset, has_edge_face,
        friction_mode, output, diag, witness_only, statistics_contact_count_size,
        statistics_object_index_size, barrier_id, row_count};
    const AABB box = query[element];
    const unsigned count = box.active
        ? aabb_query(node, node_count, tree_aabb, root, list, box, diag) : 0u;
    if (witness_only) compute::atomic_store(assembled + element, count != 0u ? 1u : 0u);
}

struct ContactEdgeEdgeList {
    const Vec3f *x;
    const Vec2u *edge;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const EdgeProp *edge_prop;
    const EdgeParam *edge_param;
    unsigned friction_mode;
    ContactPairListOutput output;
    DiagHandle diag;
    bool witness_only;
    unsigned primitive_count;
    unsigned vertex_count;
    unsigned param_count;

    [[seam::device_fn]] bool test(const AABB &box, const AABB &query) const {
        return aabb_overlap(box, query);
    }

    [[seam::device_fn]] bool accepted(unsigned primitive) const {
        ContactEdgeEdgePair pair;
        return contact_edge_edge_classify(
            x, edge, vertex_prop, start_link_index, start_link_offset,
            has_start_link, edge_prop, edge_param, friction_mode,
            output.query_index, primitive, witness_only, primitive_count,
            vertex_count, param_count, pair, diag);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        if (!accepted(primitive)) return false;
        if (!witness_only) output.append(primitive);
        return true;
    }
};

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_edge_edge_list(
    const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    unsigned friction_mode,
    unsigned dyn_capacity, unsigned *dyn_row, unsigned barrier_id,
    compute::atomic_uint_t *assembled,
    unsigned statistics_contact_count_size,
    unsigned statistics_object_index_size,
    unsigned row_count, float friction_eps, float dt,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    compute::atomic_uint_t *claim, unsigned *pair, unsigned capacity,
    DiagHandle diag, unsigned element) {
    const ContactPairListOutput output{claim, pair, capacity, element, diag};
    if (compute::has_contact_query_witness && dyn_capacity == 0xfffffffeu) {
        ContactEdgeEdgeCollect collect{
            x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link,
            edge_prop, edge_param, friction_mode, statistics_contact_count_size,
            statistics_object_index_size, row_count, dyn_row, barrier_id, element, diag, 0u};
        const AABB box = query[element];
        if (box.active) aabb_query(node, node_count, tree_aabb, root, collect, box, diag);
        dyn_row[element] = collect.count;
        return;
    }
    if (compute::has_contact_query_witness && node_count == 0xffffffffu) {
        const unsigned limit = root & ((1u << EE_CACHE_LIMIT_BITS) - 1u);
        const unsigned query_count = root >> EE_CACHE_LIMIT_BITS;
        const unsigned base = query_count + element * limit * EE_CACHE_PAIR_WORDS;
        output.append_cached(node, base, node[element], EE_CACHE_PAIR_WORDS);
        return;
    }
    const bool witness_only = contact_query_witness_mode(dyn_capacity);
    ContactEdgeEdgeList list{
        x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop,
        edge_param, friction_mode, output, diag, witness_only, statistics_contact_count_size,
        statistics_object_index_size, row_count};
    const AABB box = query[element];
    const unsigned count = box.active
        ? aabb_query(node, node_count, tree_aabb, root, list, box, diag) : 0u;
    if (witness_only) compute::atomic_store(assembled + element, count != 0u ? 1u : 0u);
}

struct ContactPointPointList {
    const Vec3f *x;
    const Vec3u *face;
    const Vec2u *edge;
    const VertexProp *vertex_prop;
    const unsigned *start_link_index;
    const unsigned *start_link_offset;
    unsigned has_start_link;
    const VertexParam *vertex_param;
    const unsigned *vertex_edge_index;
    const unsigned *vertex_edge_offset;
    unsigned has_vertex_edge;
    const unsigned *vertex_face_index;
    const unsigned *vertex_face_offset;
    unsigned has_vertex_face;
    ContactPairListOutput output;

    [[seam::device_fn]] bool test(const AABB &box, const AABB &query) const {
        return aabb_overlap(box, query);
    }

    [[seam::device_fn]] bool accepted(unsigned primitive) const {
        ContactPointPointPair pair;
        return contact_point_point_classify(
            x, face, edge, vertex_prop, start_link_index, start_link_offset,
            has_start_link, vertex_param, vertex_edge_index, vertex_edge_offset,
            has_vertex_edge, vertex_face_index, vertex_face_offset,
            has_vertex_face, output.query_index, primitive, pair);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        if (!accepted(primitive)) return false;
        output.append(primitive);
        return true;
    }
};

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_point_list(
    const Vec3f *x,
    const Vec3u *face,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const VertexParam *vertex_param,
    const unsigned *vertex_edge_index,
    const unsigned *vertex_edge_offset,
    unsigned has_vertex_edge,
    const unsigned *vertex_face_index,
    const unsigned *vertex_face_offset,
    unsigned has_vertex_face,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    compute::atomic_uint_t *claim, unsigned *pair, unsigned capacity,
    DiagHandle diag, unsigned element) {
    const ContactPairListOutput output{claim, pair, capacity, element, diag};
    ContactPointPointList list{
        x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link,
        vertex_param, vertex_edge_index, vertex_edge_offset, has_vertex_edge,
        vertex_face_index, vertex_face_offset, has_vertex_face, output};
    const AABB box = query[element];
    if (box.active) aabb_query(node, node_count, tree_aabb, root, list, box, diag);
}

// The ordered CPU backend can parallelize the EE walks and compact their
// disjoint scratch lanes in traversal order. A query above its scratch
// capacity is walked again by gather, so no admitted pairs are dropped.
struct ContactEdgeEdgeListCollect {
    ContactEdgeEdgeList list;
    unsigned *cache_other;
    unsigned base;
    unsigned capacity;
    unsigned count;

    [[seam::device_fn]] bool test(const AABB &box, const AABB &query) const {
        return aabb_overlap(box, query);
    }

    [[seam::device_fn]] bool operator()(unsigned primitive) {
        if (!list.accepted(primitive)) return false;
        if (count < capacity) cache_other[base + count] = primitive;
        ++count;
        return true;
    }
};

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_edge_edge_collect(
    const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    unsigned friction_mode,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    unsigned query_base,
    unsigned *cache_count, unsigned *cache_other, unsigned cache_capacity,
    DiagHandle diag, unsigned element) {
    const unsigned query_index = query_base + element;
    const AABB box = query[query_index];
    const ContactPairListOutput output{nullptr, nullptr, 0u, query_index, diag};
    const ContactEdgeEdgeList list{
        x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop,
        edge_param, friction_mode, output, diag, false, 0u, 0u, 0u};
    ContactEdgeEdgeListCollect collect{
        list, cache_other, element * cache_capacity, cache_capacity, 0u};
    if (box.active) aabb_query(node, node_count, tree_aabb, root, collect, box, diag);
    cache_count[element] = collect.count;
}

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_edge_edge_gather(
    const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    unsigned friction_mode,
    const unsigned *node, unsigned node_count,
    const AABB *tree_aabb, unsigned root,
    const AABB *query,
    unsigned query_base,
    const unsigned *cache_count, const unsigned *cache_other, unsigned cache_capacity,
    compute::atomic_uint_t *claim, unsigned *pair, unsigned capacity,
    DiagHandle diag, unsigned element) {
    const unsigned query_index = query_base + element;
    const unsigned found = cache_count[element];
    const ContactPairListOutput output{claim, pair, capacity, query_index, diag};
    if (found <= cache_capacity) {
        output.append_cached(cache_other, element * cache_capacity, found, 1u);
        return;
    }
    const AABB box = query[query_index];
    ContactEdgeEdgeList list{
        x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link, edge_prop,
        edge_param, friction_mode, output, diag, false, 0u, 0u, 0u};
    if (box.active) aabb_query(node, node_count, tree_aabb, root, list, box, diag);
}

// Pass 2 may have many threads for the same query. The list claim (initially
// "found") elects one overlapping pair per channel to report. Batches keep
// sharing that claim. Earlier channels may already have filled the slot.
[[seam::device_fn]] inline void contact_report_list_overlap(
    const CcdOverlapRecord &overlap, compute::atomic_uint_t *claim,
    unsigned found, CcdOverlapRecord *out_overlap, unsigned query_index) {
    if (overlap.flagged != 0u && compute::atomic_add(claim, 1u) == found &&
        out_overlap[query_index].flagged == 0u) {
        out_overlap[query_index] = overlap;
    }
}

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_face_pairs(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec3u *face,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const FaceProp *face_prop,
    const VertexParam *vertex_param,
    const FaceParam *face_param,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    // THE RESIDUAL THE FRICTION ANCHOR IS READ OFF, a copy of the force vector
    // taken before this pass, and the substep it is divided by.
    const float *residual,
    unsigned mesh_memory_active,
    const unsigned *memory_word0,
    const unsigned *memory_word1,
    const float *memory_slip,
    unsigned memory_count,
    unsigned *record_word0,
    unsigned *record_word1,
    unsigned *record_vertex,
    float *record_float,
    compute::atomic_uint_t *record_count,
    unsigned record_capacity,
    float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    const unsigned *pair, compute::atomic_uint_t *claim, unsigned found,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const unsigned query_index = pair[2u * element];
    const unsigned primitive = pair[2u * element + 1u];
    unsigned slot[4];
    CcdOverlapRecord overlap{0u, 0u, 0u, 0u, 0.0f, 0.0f};
    const bool accepted = contact_point_face_at(
        x0, x, face, vertex_prop, start_link_index, start_link_offset, has_start_link,
        face_prop, vertex_param, face_param, fixed_index, fixed_offset, fixed_value, row_count,
        friction_mode, barrier_id, friction_eps, residual, mesh_memory_active, memory_word0,
        memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex,
        record_float, record_count, record_capacity, dt, query_index, primitive, slot,
        out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block,
        dyn_capacity, statistics_contact_count, statistics_contact_count_size,
        statistics_object_index, statistics_object_index_size, overlap, diag, false);
    contact_report_list_overlap(overlap, claim, found, out_overlap, query_index);
    if (!accepted) return;
    compute::atomic_add(assembled, 1u);
}

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_edge_pairs(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec3u *face,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const VertexParam *vertex_param,
    const EdgeParam *edge_param,
    const unsigned *edge_face_index,
    const unsigned *edge_face_offset,
    unsigned has_edge_face,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    // THE RESIDUAL THE FRICTION ANCHOR IS READ OFF, a copy of the force vector
    // taken before this pass, and the substep it is divided by.
    const float *residual,
    unsigned mesh_memory_active,
    const unsigned *memory_word0,
    const unsigned *memory_word1,
    const float *memory_slip,
    unsigned memory_count,
    unsigned *record_word0,
    unsigned *record_word1,
    unsigned *record_vertex,
    float *record_float,
    compute::atomic_uint_t *record_count,
    unsigned record_capacity,
    float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    const unsigned *pair, compute::atomic_uint_t *claim, unsigned found,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const unsigned query_index = pair[2u * element];
    const unsigned primitive = pair[2u * element + 1u];
    unsigned slot[4];
    CcdOverlapRecord overlap{0u, 0u, 0u, 0u, 0.0f, 0.0f};
    const bool accepted = contact_point_edge_at(
        x0, x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link,
        edge_prop, vertex_param, edge_param, edge_face_index, edge_face_offset, has_edge_face,
        fixed_index, fixed_offset, fixed_value, row_count, friction_mode, barrier_id,
        friction_eps, residual, mesh_memory_active, memory_word0, memory_word1, memory_slip,
        memory_count, record_word0, record_word1, record_vertex, record_float, record_count,
        record_capacity, dt, query_index, primitive, slot, out_vertex_force, out_fixed_value,
        dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, statistics_contact_count,
        statistics_contact_count_size, statistics_object_index, statistics_object_index_size,
        overlap, diag, false);
    contact_report_list_overlap(overlap, claim, found, out_overlap, query_index);
    if (!accepted) return;
    compute::atomic_add(assembled, 1u);
}

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_edge_edge_pairs(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const EdgeProp *edge_prop,
    const EdgeParam *edge_param,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    // THE RESIDUAL THE FRICTION ANCHOR IS READ OFF, a copy of the force vector
    // taken before this pass, and the substep it is divided by.
    const float *residual,
    unsigned mesh_memory_active,
    const unsigned *memory_word0,
    const unsigned *memory_word1,
    const float *memory_slip,
    unsigned memory_count,
    unsigned *record_word0,
    unsigned *record_word1,
    unsigned *record_vertex,
    float *record_float,
    compute::atomic_uint_t *record_count,
    unsigned record_capacity,
    float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    const unsigned *pair, compute::atomic_uint_t *claim, unsigned found,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const unsigned query_index = pair[2u * element];
    const unsigned primitive = pair[2u * element + 1u];
    unsigned slot[4];
    CcdOverlapRecord overlap{0u, 0u, 0u, 0u, 0.0f, 0.0f};
    const bool accepted = contact_edge_edge_at(
        x0, x, edge, vertex_prop, start_link_index, start_link_offset, has_start_link,
        edge_prop, edge_param, fixed_index, fixed_offset, fixed_value, row_count,
        friction_mode, barrier_id, friction_eps, residual, mesh_memory_active, memory_word0,
        memory_word1, memory_slip, memory_count, record_word0, record_word1, record_vertex,
        record_float, record_count, record_capacity, dt, query_index, primitive, slot,
        out_vertex_force, out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block,
        dyn_capacity, statistics_contact_count, statistics_contact_count_size,
        statistics_object_index, statistics_object_index_size, overlap, diag);
    contact_report_list_overlap(overlap, claim, found, out_overlap, query_index);
    if (!accepted) return;
    compute::atomic_add(assembled, 1u);
}

[[seam::entry(element)]]
[[seam::device_fn]] inline void contact_point_point_pairs(
    const Vec3f *x0,
    const Vec3f *x,
    const Vec3u *face,
    const Vec2u *edge,
    const VertexProp *vertex_prop,
    const unsigned *start_link_index,
    const unsigned *start_link_offset,
    unsigned has_start_link,
    const VertexParam *vertex_param,
    const unsigned *vertex_edge_index,
    const unsigned *vertex_edge_offset,
    unsigned has_vertex_edge,
    const unsigned *vertex_face_index,
    const unsigned *vertex_face_offset,
    unsigned has_vertex_face,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    const float *fixed_value,
    unsigned row_count,
    unsigned friction_mode,
    unsigned barrier_id,
    float friction_eps,
    // THE RESIDUAL THE FRICTION ANCHOR IS READ OFF, a copy of the force vector
    // taken before this pass, and the substep it is divided by.
    const float *residual,
    unsigned mesh_memory_active,
    const unsigned *memory_word0,
    const unsigned *memory_word1,
    const float *memory_slip,
    unsigned memory_count,
    unsigned *record_word0,
    unsigned *record_word1,
    unsigned *record_vertex,
    float *record_float,
    compute::atomic_uint_t *record_count,
    unsigned record_capacity,
    const float *grain_inv_inertia,
    const Vec3f *grain_omega,
    float dt,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim,
    unsigned *dyn_row,
    unsigned *dyn_column,
    float *dyn_block,
    unsigned dyn_capacity,
    compute::atomic_uint_t *statistics_contact_count,
    unsigned statistics_contact_count_size,
    const unsigned *statistics_object_index,
    unsigned statistics_object_index_size,
    compute::atomic_float_t *grain_torque_vertex,
    compute::atomic_float_t *grain_stiffness_vertex,
    compute::atomic_float_t *grain_normal_vertex,
    unsigned grains_present,
    const unsigned *pair, compute::atomic_uint_t *claim, unsigned found,
    compute::atomic_uint_t *assembled,
    CcdOverlapRecord *out_overlap, DiagHandle diag,
    unsigned element) {
    const unsigned query_index = pair[2u * element];
    const unsigned primitive = pair[2u * element + 1u];
    unsigned slot[4];
    CcdOverlapRecord overlap{0u, 0u, 0u, 0u, 0.0f, 0.0f};
    float torque[6];
    float stiffness[2];
    float normal[6];
    const bool accepted = contact_point_point_at(
        x0, x, face, edge, vertex_prop, start_link_index, start_link_offset, has_start_link,
        vertex_param, vertex_edge_index, vertex_edge_offset, has_vertex_edge,
        vertex_face_index, vertex_face_offset, has_vertex_face, fixed_index, fixed_offset,
        fixed_value, row_count, friction_mode, barrier_id, friction_eps, residual,
        mesh_memory_active, memory_word0, memory_word1, memory_slip, memory_count,
        record_word0, record_word1, record_vertex, record_float, record_count, record_capacity,
        query_index, primitive, grain_inv_inertia, grain_omega, dt, slot, out_vertex_force,
        out_fixed_value, dyn_claim, dyn_row, dyn_column, dyn_block, dyn_capacity, torque,
        stiffness, normal, statistics_contact_count, statistics_contact_count_size,
        statistics_object_index, statistics_object_index_size, overlap, diag);
    contact_report_list_overlap(overlap, claim, found, out_overlap, query_index);
    if (!accepted) return;
    compute::atomic_add(assembled, 1u);
    if (grains_present == 0u) return;
    for (unsigned e = 0; e < 2u; ++e) {
        // `vert`, not `vertex`: MSL reserves that as a shader-stage
        // qualifier and the generator refuses it in a neutral body.
        const unsigned vert = slot[e];
        for (unsigned c = 0; c < 3u; ++c) {
            compute::atomic_add(grain_torque_vertex + 3u * vert + c,
                                torque[3u * e + c]);
            compute::atomic_add(grain_normal_vertex + 3u * vert + c,
                                normal[3u * e + c]);
        }
        compute::atomic_add(grain_stiffness_vertex + vert, stiffness[e]);
    }
}
