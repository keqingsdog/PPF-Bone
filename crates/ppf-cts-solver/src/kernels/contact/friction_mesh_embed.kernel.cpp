// Upstream mesh friction embedding, Apache-2.0; source 8ad5e9a.
#pragma once
#include "distance.hpp"
#include "friction_memory.kernel.cpp"
#include "contact_narrow.kernel.cpp"

[[seam::entry(entry)]]
[[seam::device_fn]] inline void friction_frozen_embed(
    const Vec3f *x0, const Vec3f *x, const unsigned *record_word0,
    const unsigned *record_vertex, const float *record_float,
    const unsigned *record_count, unsigned record_capacity, float friction_eps,
    const unsigned *fixed_index, const unsigned *fixed_offset,
    unsigned row_count,
    compute::atomic_float_t *out_vertex_force,
    compute::atomic_float_t *out_diagonal,
    compute::atomic_float_t *out_fixed_value,
    compute::atomic_uint_t *dyn_claim, unsigned *dyn_row,
    unsigned *dyn_column, float *dyn_block, unsigned dyn_capacity,
    const float *quat, const float *quat_start,
    compute::atomic_float_t *frame_gradient,
    compute::atomic_float_t *frame_self_block, float *frozen_stiffness,
    unsigned first, unsigned entry) {
    entry += first;
    if (entry >= record_count[0] || entry >= record_capacity) {
        return;
    }
    // The matrix-free frame coupling (`friction_frame_apply`) reads this
    // entry's tangential stiffness; zero is no coupling.
    frozen_stiffness[entry] = 0.0f;
    const float *in = record_float + FRICTION_MEMORY_FLOATS * entry;
    const float normal_force = in[10];
    const float friction = in[11];
    const float multiplicity = in[12];
    const bool held = in[13] != 0.0f;
    if (!held || !(friction * normal_force > 0.0f)) {
        return;
    }
    unsigned v[FRICTION_MEMORY_VERTICES];
    float w[FRICTION_MEMORY_VERTICES];
    for (unsigned k = 0; k < FRICTION_MEMORY_VERTICES; ++k) {
        v[k] = record_vertex[FRICTION_RECORD_WORDS * entry + k];
        w[k] = in[6u + k];
    }
    const Vec3f normal(in[3], in[4], in[5]);
    const unsigned slot[2] = {record_vertex[FRICTION_RECORD_WORDS * entry + 4u],
                              record_vertex[FRICTION_RECORD_WORDS * entry + 5u]};
    const float radius[2] = {in[14], in[15]};
    // THE SLIP IS THE RECORD'S RULE, the one the commit evaluates
    // (`friction_entry_step`): for a pair without a frame its relative step
    // less its turn read from the primitives at x0 ("A PAIR THAT TURNS AS ONE
    // BODY DOES NOT SLIP"), for a framed pair its surfaces' relative step ("A
    // SIDE WITH A FRAME SLIPS BY ITS SURFACE"). Linear in the step, with the
    // same Jacobian at every iteration of the step.
    const unsigned frame = friction_frame_of(
        record_word0[entry] >> FRICTION_KIND_SHIFT, friction_record_arity(v));
    const Vec3f carried(in[0], in[1], in[2]);
    Mat3x3f jacobian[FRICTION_MEMORY_VERTICES];
    Mat3x3f frame_jacobian[2];
    const Vec3f moved =
        friction_entry_step(frame, x0, x, v, w, slot, radius, normal, carried,
                            quat, quat_start, jacobian, frame_jacobian);
    const Vec3f slip = carried + moved;
    Vec3f gradient;
    Mat3x3f hessian;
    float lambda;
    float stiffness;
    Vec3f tangent;
    Mat3x3f projection;
    float contact;
    // No anchor: within a step the surrogate is tight at the current slip,
    // the lagged choice, whose Hessian is consistent with the frozen force.
    friction_evaluate(-normal_force * normal, slip, normal, friction,
                      friction_eps, Vec3f::Zero(), 0.0f, gradient, hessian,
                      lambda, stiffness, tangent, projection, contact);
    // THE FORCE REACHES EACH VERTEX THROUGH THE SLIP'S JACOBIAN, `J_k^T g`. A
    // vertex the weights skip can still carry the turn's part (an edge's far
    // end), so the test is on the whole Jacobian, not on the weight.
    for (unsigned k = 0; k < FRICTION_MEMORY_VERTICES; ++k) {
        if (v[k] == FRICTION_MEMORY_UNUSED) {
            continue;
        }
        const Vec3f force = jacobian[k].transpose() * gradient;
        for (unsigned d = 0; d < 3u; ++d) {
            const float term = multiplicity * force[d];
            if (term != 0.0f) {
                compute::atomic_add(out_vertex_force + 3u * v[k] + d, term);
            }
        }
    }
    // A FRAME'S SHARE: the torque `G_s^T g` on its gradient row, and its own
    // block `G_s^T H G_s` on its diagonal, which the augmented operator and its
    // Schwarz preconditioner both read. The couplings of a frame to the other
    // side and to the vertices are applied matrix free (`friction_frame_apply`)
    // from the stiffness kept here, the Hessian being `stiffness * P`.
    if (slot[0] != FRICTION_MEMORY_UNUSED || slot[1] != FRICTION_MEMORY_UNUSED) {
        frozen_stiffness[entry] = multiplicity * stiffness;
    }
    for (unsigned s = 0; s < 2u; ++s) {
        if (slot[s] == FRICTION_MEMORY_UNUSED) {
            continue;
        }
        const Vec3f torque = frame_jacobian[s].transpose() * gradient;
        const Mat3x3f block =
            frame_jacobian[s].transpose() * hessian * frame_jacobian[s];
        for (unsigned d = 0; d < 3u; ++d) {
            compute::atomic_add(frame_gradient + 3u * slot[s] + d,
                                multiplicity * torque[d]);
        }
        for (unsigned e = 0; e < 9u; ++e) {
            compute::atomic_add(frame_self_block + 9u * slot[s] + e,
                                multiplicity * block.m[e]);
        }
    }
    // A VERTEX'S OWN BLOCK GOES TO THE OPERATOR'S BLOCK DIAGONAL, where the
    // analytic colliders deposit theirs, so it has a slot whether or not the
    // vertex belongs to an element of the fixed pattern; a coupling between two
    // vertices goes to the fixed pattern, or to the dynamic matrix past it.
    // Only the upper triangle, as `embed_contact` offers it. Each block is
    // `J_a^T H J_b`, a congruence of the PSD friction Hessian, so the
    // assembled friction stays PSD.
    for (unsigned a = 0; a < FRICTION_MEMORY_VERTICES; ++a) {
        if (v[a] == FRICTION_MEMORY_UNUSED) {
            continue;
        }
        for (unsigned b = 0; b < FRICTION_MEMORY_VERTICES; ++b) {
            const unsigned row = v[a];
            const unsigned column = v[b];
            if (column == FRICTION_MEMORY_UNUSED || row > column) {
                continue;
            }
            const Mat3x3f product =
                jacobian[a].transpose() * hessian * jacobian[b];
            Mat3x3f block;
            bool any = false;
            for (unsigned e = 0; e < 9u; ++e) {
                block.m[e] = multiplicity * product.m[e];
                any = any || block.m[e] != 0.0f;
            }
            if (!any) {
                continue;
            }
            if (row == column) {
                for (unsigned e = 0; e < 9u; ++e) {
                    compute::atomic_add(out_diagonal + 9u * row + e, block.m[e]);
                }
                continue;
            }
            if (fixed_csr_atomic_push(fixed_index, fixed_offset,
                                      out_fixed_value, row_count, row, column,
                                      block)) {
                continue;
            }
            const unsigned slot = compute::atomic_add(dyn_claim, 1u);
            if (slot >= dyn_capacity) {
                continue;
            }
            dyn_row[slot] = row;
            dyn_column[slot] = column;
            for (unsigned e = 0; e < 9u; ++e) {
                dyn_block[9u * slot + e] = block.m[e];
            }
        }
    }
}
