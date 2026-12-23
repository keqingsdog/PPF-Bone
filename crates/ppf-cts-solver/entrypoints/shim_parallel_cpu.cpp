// File: entrypoints/shim_parallel_cpu.cpp
//
// Two-phase bit-exact CPU parallel helpers for shell membrane (`asm_elastic`)
// and shell strain-limit (`asm_strainlimit`).
//
// Phase 1 evaluates independent faces in parallel across disjoint chunks
// into per-face scratch records (including read-only CSR slot lookups).
// Phase 2 scatters serially in ascending face index `0..faces` using the
// exact same floating-point addition order as `face_elastic_embed_from_records`
// and `shell_strain_embed`, guaranteeing bit-exact (`maxDiff == 0.0`) results.
//
// Compiled with the same `cc::Build` instance and FP-contraction flags as
// `entries.cpp`. Contains NO `[[seam::entry]]` declarations.

#include "../src/kernels/data.hpp"
#include "../src/kernels/linalg/eigsolve.hpp"
#include "energy/face_force.kernel.cpp"
#include "energy/model/shell_bend.kernel.cpp"
#include "energy/tet_force.kernel.cpp"
#include "strainlimiting/shell_strain.kernel.cpp"

// Forward declaration to `entries.o`'s exact compiled `ftt_embed` body so the
// parallel CPU wrapper guarantees 0-ULP bitwise equality across every MSVC
// optimization and FMA contraction decision (no duplicate body compilation).
void ftt_embed(
    const Vec3f *x,
    const Vec3f *current,
    const unsigned *tet,
    const Mat3x3f *inverse_rest,
    const unsigned *model,
    const float *mu,
    const float *lambda,
    const float *mass,
    const float *damping,
    float dt,
    float eigenanalysis_eps,
    compute::atomic_float_t *force,
    const unsigned *index,
    const unsigned *offset,
    compute::atomic_float_t *value,
    float *factor,
    float *weight,
    unsigned *fault,
    unsigned row_count,
    unsigned element,
    unsigned extent);

#include <cstdint>
#include <cstring>

extern "C" {

struct FaceElasticEvalRec {
    float grad[9];      // column-major Mat3x3f
    float hess[81];     // column-major Mat9x9f
    uint32_t slots[9];  // 0xFFFFFFFF = row > col, 0xFFFFFFFE = missing row <= col
    uint32_t face_v[3]; // vertex indices
    uint32_t flags;     // bit0=elastic, bit1=pressure, bit2=diag_or_slot_err
};

struct FacePressureEvalRec {
    float pgrad[9];
    float phess[81];
};

struct ShellStrainEvalRec {
    float grad[9];      // column-major Mat3x3f
    float hess[81];     // column-major Mat9x9f
    uint32_t slots[9];  // 0xFFFFFFFF = row > col, 0xFFFFFFFE = missing row <= col
    uint32_t face_v[3]; // vertex indices
    uint32_t flags;     // bit0=active, bit2=vertex_oob
};

static_assert(sizeof(FaceElasticEvalRec) == 412, "FaceElasticEvalRec size");
static_assert(sizeof(FacePressureEvalRec) == 360, "FacePressureEvalRec size");
static_assert(sizeof(ShellStrainEvalRec) == 412, "ShellStrainEvalRec size");

struct HingeEvalRec {
    float grad[12];      // column-major Mat3x4f
    float hess[144];     // column-major Mat12x12f
    uint32_t slots[16];  // 0xFFFFFFFF = skip, 0xFFFFFFFE = missing upper block
    uint32_t quad[4];    // remapped (2,1,0,3) vertex indices
    uint32_t flags;      // bit0=active, bit2=diag_or_oob_fallback
};

static_assert(sizeof(HingeEvalRec) == 708, "HingeEvalRec size");

struct TetElasticEvalRec {
    float grad[12];      // column-major Mat3x4f
    float hess[144];     // column-major Mat12x12f
    uint32_t slots[16];  // 0xFFFFFFFF = row > col, 0xFFFFFFFE = missing row <= col
    uint32_t tet_v[4];   // vertex indices
    uint32_t flags;      // bit0=active, bit2=diag_or_slot_err_or_oob
};

static_assert(sizeof(TetElasticEvalRec) == 708, "TetElasticEvalRec size");

static inline void lookup_face_slots(
    const unsigned *index,
    const unsigned *offset,
    unsigned row_count,
    const uint32_t fv[3],
    uint32_t out_slots[9],
    bool *missing_upper) {
    for (unsigned ii = 0; ii < 3u; ++ii) {
        const unsigned row = fv[ii];
        for (unsigned jj = 0; jj < 3u; ++jj) {
            const unsigned col = fv[jj];
            if (row > col) {
                out_slots[3u * ii + jj] = 0xFFFFFFFFu;
            } else {
                const FixedCsrLookup lk =
                    fixed_csr_find(index, offset, row_count, row, col);
                if (lk.slot == 0xFFFFFFFFu) {
                    out_slots[3u * ii + jj] = 0xFFFFFFFEu;
                    if (missing_upper != nullptr) {
                        *missing_upper = true;
                    }
                } else {
                    out_slots[3u * ii + jj] = lk.slot;
                }
            }
        }
    }
}

void ppf_cpu_face_elastic_eval_range(
    uint32_t begin,
    uint32_t end,
    const Vec3f *x,
    const Vec3f *current,
    const unsigned *face,
    uint32_t vertex_count,
    const Mat2x2f *inverse_rest,
    const FaceProp *prop,
    const FaceParam *face_param,
    float dt,
    float eigenanalysis_eps,
    const unsigned *index,
    const unsigned *offset,
    uint32_t row_count,
    FaceElasticEvalRec *out,
    FacePressureEvalRec *pressure_out) {
    for (uint32_t e = begin; e < end; ++e) {
        FaceElasticEvalRec &rec = out[e - begin];
        const FaceProp p = prop[e];
        if (p.fixed || p.rest_excluded || p.collider) {
            rec.flags = 0u;
            continue;
        }
        const uint32_t v0 = face[3u * e + 0u];
        const uint32_t v1 = face[3u * e + 1u];
        const uint32_t v2 = face[3u * e + 2u];
        if (v0 >= vertex_count || v1 >= vertex_count || v2 >= vertex_count) {
            rec.flags = 4u;
            continue;
        }
        const FaceParam fp = face_param[p.param_index];
        const bool has_elastic = (fp.mu > 0.0f);
        const bool has_pressure = (fp.pressure > 0.0f);
        if (!has_elastic && !has_pressure) {
            rec.flags = 0u;
            continue;
        }
        if (has_pressure && pressure_out == nullptr) {
            rec.flags = 4u;
            continue;
        }
        const Vec3f x0 = x[v0];
        const Vec3f x1 = x[v1];
        const Vec3f x2 = x[v2];
        const Vec3f c0 = current[v0];
        const Vec3f c1 = current[v1];
        const Vec3f c2 = current[v2];
        const Mat2x2f ir = inverse_rest[e];
        rec.face_v[0] = v0;
        rec.face_v[1] = v1;
        rec.face_v[2] = v2;
        uint32_t flags = 0u;
        if (has_elastic) {
            Mat3x3f gradient = Mat3x3f::Zero();
            Mat9x9f hessian = Mat9x9f::Zero();
            ChunkDiag local_diag = {};
            const bool ok = face_elastic_force_hessian(
                x0, x1, x2, c0, c1, c2, ir, static_cast<unsigned>(fp.model),
                fp.mu, fp.lambda, p.mass, fp.deform_damping, dt,
                eigenanalysis_eps, e, gradient, hessian, &local_diag);
            if (!ok || local_diag.fail_count != 0u || local_diag.claimed != 0u) {
                rec.flags = 4u;
                continue;
            }
            static_assert(sizeof(gradient.m) == 9u * sizeof(float), "Mat3x3f");
            static_assert(sizeof(hessian.m) == 81u * sizeof(float), "Mat9x9f");
            std::memcpy(rec.grad, gradient.m, sizeof(gradient.m));
            std::memcpy(rec.hess, hessian.m, sizeof(hessian.m));
            flags |= 1u;
        }
        bool missing_upper = false;
        lookup_face_slots(index, offset, row_count, rec.face_v, rec.slots,
                          &missing_upper);
        if (missing_upper) {
            rec.flags = 4u;
            continue;
        }
        if (has_pressure) {
            Mat3x3f pgrad = Mat3x3f::Zero();
            Mat9x9f phess = Mat9x9f::Zero();
            face_pressure_force_hessian(x0, x1, x2, fp.pressure, pgrad, phess);
            FacePressureEvalRec &pr = pressure_out[e - begin];
            std::memcpy(pr.pgrad, pgrad.m, sizeof(pgrad.m));
            std::memcpy(pr.phess, phess.m, sizeof(phess.m));
            flags |= 2u;
        }
        rec.flags = flags;
    }
}

uint32_t ppf_cpu_face_elastic_scatter(
    const FaceElasticEvalRec *recs,
    const FacePressureEvalRec *pressure_recs,
    uint32_t faces,
    float *force,
    float *value) {
    for (uint32_t e = 0; e < faces; ++e) {
        if ((recs[e].flags & 4u) != 0u) {
            return 1u;
        }
    }
    for (uint32_t e = 0; e < faces; ++e) {
        const FaceElasticEvalRec &r = recs[e];
        const uint32_t f = r.flags;
        if (f == 0u) {
            continue;
        }
        if ((f & 1u) != 0u) {
            for (unsigned vi = 0; vi < 3u; ++vi) {
                const unsigned base = 3u * r.face_v[vi];
                for (unsigned d = 0; d < 3u; ++d) {
                    force[base + d] += r.grad[3u * vi + d];
                }
            }
            for (unsigned ii = 0; ii < 3u; ++ii) {
                for (unsigned jj = 0; jj < 3u; ++jj) {
                    const uint32_t slot = r.slots[3u * ii + jj];
                    if (slot == 0xFFFFFFFFu) {
                        continue;
                    }
                    float *dst = value + 9u * slot;
                    for (unsigned c = 0; c < 3u; ++c) {
                        for (unsigned row = 0; row < 3u; ++row) {
                            const float val =
                                r.hess[9u * (3u * jj + c) + 3u * ii + row];
                            if (val != 0.0f) {
                                dst[3u * c + row] += val;
                            }
                        }
                    }
                }
            }
        }
        if ((f & 2u) != 0u) {
            const FacePressureEvalRec &pr = pressure_recs[e];
            for (unsigned vi = 0; vi < 3u; ++vi) {
                const unsigned base = 3u * r.face_v[vi];
                for (unsigned d = 0; d < 3u; ++d) {
                    force[base + d] += pr.pgrad[3u * vi + d];
                }
            }
            for (unsigned ii = 0; ii < 3u; ++ii) {
                for (unsigned jj = 0; jj < 3u; ++jj) {
                    const uint32_t slot = r.slots[3u * ii + jj];
                    if (slot == 0xFFFFFFFFu) {
                        continue;
                    }
                    float *dst = value + 9u * slot;
                    for (unsigned c = 0; c < 3u; ++c) {
                        for (unsigned row = 0; row < 3u; ++row) {
                            const float val =
                                pr.phess[9u * (3u * jj + c) + 3u * ii + row];
                            if (val != 0.0f) {
                                dst[3u * c + row] += val;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0u;
}

#ifdef _MSC_VER
#define PPF_CPU_NOINLINE __declspec(noinline)
#else
#define PPF_CPU_NOINLINE __attribute__((noinline))
#endif

// Out-of-line per-face helper matching `shell_strain_embed`'s exact call
// boundary so `/fp:contract` fuses the same 42 FMA instructions (in
// `face_deformation_gradient`, `face_spectral_force`, and `face_convert_force`)
// as `entries.o`'s `shell_strain_embed` instead of losing contraction inside
// the range loop.
PPF_CPU_NOINLINE static bool shell_strain_eval_one(
    const Vec3f &x0,
    const Vec3f &x1,
    const Vec3f &x2,
    const Vec3f &c0,
    const Vec3f &c1,
    const Vec3f &c2,
    const unsigned *face_slots,
    const Mat2x2f &ir,
    const FaceProp &p,
    const FaceParam *face_param,
    unsigned barrier,
    float eiganalysis_eps,
    const unsigned *reference_index,
    const unsigned *reference_offset,
    const float *reference_value,
    unsigned reference_rows,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    unsigned row_count,
    unsigned e,
    Mat3x3f &gradient_x,
    Mat9x9f &hessian_x,
    uint32_t out_slots[9]) {
    if (p.fixed || p.rest_excluded) {
        return false;
    }
    const FaceParam fp = face_param[p.param_index];
    if (!(fp.strainlimit > 0.0f)) {
        return false;
    }
    const Mat3x2f gradient_f = face_deformation_gradient(x0, x1, x2, ir);
    Mat3x2f u;
    Vec2f shifted_sigma;
    Mat2x2f vt;
    float largest_shifted = 0.0f;
    svd3x2_shifted(gradient_f, u, shifted_sigma, vt, largest_shifted);
    if (!(largest_shifted > 0.0f)) {
        return false;
    }
    Vec2f deda;
    Mat2x2f d2ed2a;
    shell_strain_diff_table_gated(shifted_sigma, fp.strainlimit, barrier,
                                  deda, d2ed2a);
    const float limit = shell_effective_strain_limit(
        fp.strainlimit, fp.shrink_x, fp.shrink_y);
    const float stiffness = shell_strain_stiffness_gated(
        c0, c1, c2, face_slots, e, reference_index, reference_offset,
        reference_value, reference_rows, p.mass, shifted_sigma, limit);
    const Vec2f restored_sigma = shell_strain_restore_sigma(shifted_sigma);
    const Mat3x2f force_f = face_spectral_force(deda, u, vt);
    const Mat6x6f hessian_f = face_spectral_hessian(
        deda, d2ed2a, u, restored_sigma, vt, eiganalysis_eps);
    gradient_x = face_convert_force(force_f, ir);
    hessian_x = face_convert_hessian(hessian_f, ir);
    gradient_x *= stiffness;
    hessian_x *= stiffness;
    uint32_t fv[3] = {
        face_slots[3u * e + 0u],
        face_slots[3u * e + 1u],
        face_slots[3u * e + 2u],
    };
    lookup_face_slots(fixed_index, fixed_offset, row_count, fv, out_slots,
                      nullptr);
    return true;
}

void ppf_cpu_shell_strain_eval_range(
    uint32_t begin,
    uint32_t end,
    const Vec3f *x,
    const Vec3f *current,
    const unsigned *face,
    uint32_t vertex_count,
    const Mat2x2f *inverse_rest,
    const FaceProp *prop,
    const FaceParam *face_param,
    uint32_t barrier,
    float eiganalysis_eps,
    const unsigned *reference_index,
    const unsigned *reference_offset,
    const float *reference_value,
    uint32_t reference_rows,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    uint32_t row_count,
    ShellStrainEvalRec *out) {
    for (uint32_t e = begin; e < end; ++e) {
        ShellStrainEvalRec &rec = out[e - begin];
        const FaceProp p = prop[e];
        if (p.fixed || p.rest_excluded) {
            rec.flags = 0u;
            continue;
        }
        const FaceParam fp = face_param[p.param_index];
        if (!(fp.strainlimit > 0.0f)) {
            rec.flags = 0u;
            continue;
        }
        const uint32_t v0 = face[3u * e + 0u];
        const uint32_t v1 = face[3u * e + 1u];
        const uint32_t v2 = face[3u * e + 2u];
        if (v0 >= vertex_count || v1 >= vertex_count || v2 >= vertex_count) {
            rec.flags = 4u;
            continue;
        }
        Mat3x3f gradient_x;
        Mat9x9f hessian_x;
        if (!shell_strain_eval_one(
                x[v0], x[v1], x[v2], current[v0], current[v1], current[v2],
                face, inverse_rest[e], p, face_param, barrier, eiganalysis_eps,
                reference_index, reference_offset, reference_value,
                reference_rows, fixed_index, fixed_offset, row_count, e,
                gradient_x, hessian_x, rec.slots)) {
            rec.flags = 0u;
            continue;
        }
        std::memcpy(rec.grad, gradient_x.m, sizeof(gradient_x.m));
        std::memcpy(rec.hess, hessian_x.m, sizeof(hessian_x.m));
        rec.face_v[0] = v0;
        rec.face_v[1] = v1;
        rec.face_v[2] = v2;
        rec.flags = 1u;
    }
}

uint32_t ppf_cpu_shell_strain_scatter(
    const ShellStrainEvalRec *recs,
    uint32_t faces,
    float *force,
    float *fixed_value,
    unsigned *refused,
    unsigned *witness) {
    for (uint32_t e = 0; e < faces; ++e) {
        if ((recs[e].flags & 4u) != 0u) {
            return 1u;
        }
    }
    for (uint32_t e = 0; e < faces; ++e) {
        const ShellStrainEvalRec &r = recs[e];
        if ((r.flags & 1u) == 0u) {
            continue;
        }
        for (unsigned vi = 0; vi < 3u; ++vi) {
            const unsigned base = 3u * r.face_v[vi];
            for (unsigned d = 0; d < 3u; ++d) {
                force[base + d] += r.grad[3u * vi + d];
            }
        }
        for (unsigned ii = 0; ii < 3u; ++ii) {
            for (unsigned jj = 0; jj < 3u; ++jj) {
                const uint32_t slot = r.slots[3u * ii + jj];
                if (slot == 0xFFFFFFFFu) {
                    continue;
                }
                if (slot == 0xFFFFFFFEu) {
                    *refused += 1u;
                    witness[0] = r.face_v[ii];
                    witness[1] = r.face_v[jj];
                    continue;
                }
                float *dst = fixed_value + 9u * slot;
                for (unsigned c = 0; c < 3u; ++c) {
                    for (unsigned row = 0; row < 3u; ++row) {
                        const float val =
                            r.hess[9u * (3u * jj + c) + 3u * ii + row];
                        if (val != 0.0f) {
                            dst[3u * c + row] += val;
                        }
                    }
                }
            }
        }
    }
    return 0u;
}

// Out-of-line per-hinge helper matching `shell_bend_embed`'s exact call
// boundary so `/fp:contract` matches `entries.o`'s FMA contraction.
PPF_CPU_NOINLINE static bool shell_bend_eval_one(
    const Vec3f &x0,
    const Vec3f &x1,
    const Vec3f &x2,
    const Vec3f &x3,
    const Vec3f &c0,
    const Vec3f &c1,
    const Vec3f &c2,
    const Vec3f &c3,
    const uint32_t q[4],
    const HingeProp &prop,
    const HingeParam *hinge_param,
    float stiffness,
    float dt,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    unsigned row_count,
    const unsigned *hess_slots,
    unsigned has_hess_slots,
    unsigned e,
    Mat3x4f &gradient,
    Mat12x12f &hessian,
    uint32_t out_slots[16]) {
    const float damping = hinge_param[prop.param_index].bend_damping;
    ChunkDiag local_diag = {};
    shell_bend_force_hessian_checked(
        x0, x1, x2, x3, prop, stiffness, stiffness, gradient, hessian,
        &local_diag, e);
    if (damping > 0.0f) {
        Mat3x4f lagged_gradient;
        Mat12x12f lagged;
        shell_bend_force_hessian_checked(
            c0, c1, c2, c3, prop, damping, stiffness, lagged_gradient, lagged,
            &local_diag, e);
        const Vec3f x_arr[4] = {x0, x1, x2, x3};
        const Vec3f curr_arr[4] = {c0, c1, c2, c3};
        hinge_add_stiffness_damping_lagged(
            x_arr, curr_arr, damping, dt, gradient, hessian, lagged);
    }
    if (local_diag.fail_count != 0u || local_diag.claimed != 0u) {
        return false;
    }
    if (has_hess_slots != 0u) {
        const unsigned base = 16u * e;
        for (unsigned k = 0; k < 16u; ++k) {
            out_slots[k] = hess_slots[base + k];
        }
    } else {
        for (unsigned ii = 0; ii < 4u; ++ii) {
            const unsigned row = q[ii];
            for (unsigned jj = 0; jj < 4u; ++jj) {
                const unsigned col = q[jj];
                if (row > col) {
                    out_slots[4u * ii + jj] = 0xFFFFFFFFu;
                } else {
                    const FixedCsrLookup lk = fixed_csr_find(
                        fixed_index, fixed_offset, row_count, row, col);
                    out_slots[4u * ii + jj] =
                        (lk.slot == 0xFFFFFFFFu) ? 0xFFFFFFFEu : lk.slot;
                }
            }
        }
    }
    return true;
}

void ppf_cpu_hinge_eval_range(
    uint32_t begin,
    uint32_t end,
    const Vec3f *x,
    const Vec3f *current,
    const unsigned *quad,
    uint32_t vertex_count,
    const HingeProp *prop,
    const HingeParam *hinge_param,
    const VertexProp *vertex_prop,
    const unsigned *kind,
    float dt,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    uint32_t row_count,
    const unsigned *hess_slots,
    uint32_t has_hess_slots,
    HingeEvalRec *out) {
    for (uint32_t e = begin; e < end; ++e) {
        HingeEvalRec &rec = out[e - begin];
        const uint32_t q0 = quad[4u * e + 0u];
        const uint32_t q1 = quad[4u * e + 1u];
        const uint32_t q2 = quad[4u * e + 2u];
        const uint32_t q3 = quad[4u * e + 3u];
        if (q0 >= vertex_count || q1 >= vertex_count || q2 >= vertex_count ||
            q3 >= vertex_count) {
            rec.flags = 4u;
            continue;
        }
        // Recover mesh order via (2,1,0,3) involution for fp32 areal density sum.
        const unsigned mesh_order[4] = {q2, q1, q0, q3};
        float vertex_mass[4];
        float vertex_area[4];
        for (unsigned k = 0; k < 4u; ++k) {
            const VertexProp vert = vertex_prop[mesh_order[k]];
            vertex_mass[k] = vert.mass;
            vertex_area[k] = vert.area;
        }
        const float areal_density =
            shell_bend_areal_density(vertex_mass, vertex_area);
        const HingeProp p = prop[e];
        const float stiffness = shell_bend_stiffness_from_records(
            p, hinge_param, kind[e], areal_density);
        if (stiffness <= 0.0f) {
            rec.flags = 0u;
            continue;
        }
        const uint32_t q[4] = {q0, q1, q2, q3};
        Mat3x4f gradient;
        Mat12x12f hessian;
        if (!shell_bend_eval_one(
                x[q0], x[q1], x[q2], x[q3], current[q0], current[q1],
                current[q2], current[q3], q, p, hinge_param, stiffness, dt,
                fixed_index, fixed_offset, row_count, hess_slots,
                has_hess_slots, e, gradient, hessian, rec.slots)) {
            rec.flags = 4u;
            continue;
        }
        static_assert(sizeof(gradient.m) == 12u * sizeof(float), "Mat3x4f");
        static_assert(sizeof(hessian.m) == 144u * sizeof(float), "Mat12x12f");
        std::memcpy(rec.grad, gradient.m, sizeof(gradient.m));
        std::memcpy(rec.hess, hessian.m, sizeof(hessian.m));
        rec.quad[0] = q0;
        rec.quad[1] = q1;
        rec.quad[2] = q2;
        rec.quad[3] = q3;
        rec.flags = 1u;
    }
}

uint32_t ppf_cpu_hinge_scatter(
    const HingeEvalRec *recs,
    uint32_t hinges,
    float *force,
    float *fixed_value,
    unsigned *refused,
    unsigned *witness) {
    for (uint32_t e = 0; e < hinges; ++e) {
        if ((recs[e].flags & 4u) != 0u) {
            return 1u;
        }
    }
    for (uint32_t e = 0; e < hinges; ++e) {
        const HingeEvalRec &r = recs[e];
        if ((r.flags & 1u) == 0u) {
            continue;
        }
        for (unsigned v = 0; v < 4u; ++v) {
            const unsigned base = 3u * r.quad[v];
            for (unsigned d = 0; d < 3u; ++d) {
                force[base + d] += r.grad[3u * v + d];
            }
        }
        for (unsigned ii = 0; ii < 4u; ++ii) {
            for (unsigned jj = 0; jj < 4u; ++jj) {
                const uint32_t slot = r.slots[4u * ii + jj];
                if (slot == 0xFFFFFFFFu) {
                    continue;
                }
                if (slot == 0xFFFFFFFEu) {
                    *refused += 1u;
                    witness[0] = r.quad[ii];
                    witness[1] = r.quad[jj];
                    continue;
                }
                float *dst = fixed_value + 9u * slot;
                for (unsigned c = 0; c < 3u; ++c) {
                    for (unsigned row = 0; row < 3u; ++row) {
                        const float val =
                            r.hess[12u * (3u * jj + c) + 3u * ii + row];
                        if (val != 0.0f) {
                            dst[3u * c + row] += val;
                        }
                    }
                }
            }
        }
    }
    return 0u;
}

// Out-of-line per-tet helper matching `tet_elastic_embed`'s exact call
// boundary so `/fp:contract` produces identical FMA contraction to
// `entries.o`'s `tet_elastic_embed`.
PPF_CPU_NOINLINE static bool tet_elastic_eval_one(
    const Vec3f &x0,
    const Vec3f &x1,
    const Vec3f &x2,
    const Vec3f &x3,
    const Vec3f &c0,
    const Vec3f &c1,
    const Vec3f &c2,
    const Vec3f &c3,
    const uint32_t tet_v[4],
    const Mat3x3f &ir,
    unsigned model,
    float mu,
    float lambda,
    float mass,
    float deform_damping,
    float dt,
    float eigenanalysis_eps,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    unsigned row_count,
    unsigned e,
    Mat3x4f &gradient,
    Mat12x12f &hessian,
    uint32_t out_slots[16]) {
    const Vec3f x_arr[4] = {x0, x1, x2, x3};
    const Vec3f curr_arr[4] = {c0, c1, c2, c3};
    gradient = Mat3x4f::Zero();
    hessian = Mat12x12f::Zero();
    ChunkDiag local_diag = {};
    if (!tet_elastic_force_hessian(
            x_arr, curr_arr, ir, model, mu, lambda, mass, deform_damping, dt,
            eigenanalysis_eps, e, gradient, hessian, &local_diag)) {
        return false;
    }
    if (local_diag.fail_count != 0u || local_diag.claimed != 0u) {
        return false;
    }
    for (unsigned ii = 0; ii < 4u; ++ii) {
        const unsigned row = tet_v[ii];
        for (unsigned jj = 0; jj < 4u; ++jj) {
            const unsigned col = tet_v[jj];
            if (row > col) {
                out_slots[4u * ii + jj] = 0xFFFFFFFFu;
            } else {
                const FixedCsrLookup lk = fixed_csr_find(
                    fixed_index, fixed_offset, row_count, row, col);
                if (lk.slot == 0xFFFFFFFFu) {
                    out_slots[4u * ii + jj] = 0xFFFFFFFEu;
                    return false;
                }
                out_slots[4u * ii + jj] = lk.slot;
            }
        }
    }
    return true;
}

void ppf_cpu_tet_elastic_eval_range(
    uint32_t begin,
    uint32_t end,
    const Vec3f *x,
    const Vec3f *current,
    const unsigned *tet,
    uint32_t vertex_count,
    const Mat3x3f *inverse_rest,
    const unsigned *model,
    const float *mu,
    const float *lambda,
    const float *mass,
    const float *deform_damping,
    float dt,
    float eigenanalysis_eps,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    uint32_t row_count,
    TetElasticEvalRec *out) {
    for (uint32_t e = begin; e < end; ++e) {
        TetElasticEvalRec &rec = out[e - begin];
        const float mu_e = mu[e];
        if (mu_e <= 0.0f) {
            rec.flags = 0u;
            continue;
        }
        if (mu_e != mu_e) {
            rec.flags = 4u;
            continue;
        }
        const uint32_t v0 = tet[4u * e + 0u];
        const uint32_t v1 = tet[4u * e + 1u];
        const uint32_t v2 = tet[4u * e + 2u];
        const uint32_t v3 = tet[4u * e + 3u];
        if (v0 >= vertex_count || v1 >= vertex_count || v2 >= vertex_count ||
            v3 >= vertex_count) {
            rec.flags = 4u;
            continue;
        }
        const uint32_t tv[4] = {v0, v1, v2, v3};
        Mat3x4f gradient;
        Mat12x12f hessian;
        if (!tet_elastic_eval_one(
                x[v0], x[v1], x[v2], x[v3], current[v0], current[v1],
                current[v2], current[v3], tv, inverse_rest[e], model[e], mu_e,
                lambda[e], mass[e], deform_damping[e], dt, eigenanalysis_eps,
                fixed_index, fixed_offset, row_count, e, gradient, hessian,
                rec.slots)) {
            rec.flags = 4u;
            continue;
        }
        static_assert(sizeof(gradient.m) == 12u * sizeof(float), "Mat3x4f");
        static_assert(sizeof(hessian.m) == 144u * sizeof(float), "Mat12x12f");
        std::memcpy(rec.grad, gradient.m, sizeof(gradient.m));
        std::memcpy(rec.hess, hessian.m, sizeof(hessian.m));
        rec.tet_v[0] = v0;
        rec.tet_v[1] = v1;
        rec.tet_v[2] = v2;
        rec.tet_v[3] = v3;
        rec.flags = 1u;
    }
}

uint32_t ppf_cpu_tet_elastic_scatter(
    const TetElasticEvalRec *recs,
    uint32_t tets,
    float *force,
    float *fixed_value) {
    for (uint32_t e = 0; e < tets; ++e) {
        if ((recs[e].flags & 4u) != 0u) {
            return 1u;
        }
    }
    for (uint32_t e = 0; e < tets; ++e) {
        const TetElasticEvalRec &r = recs[e];
        if ((r.flags & 1u) == 0u) {
            continue;
        }
        for (unsigned vi = 0; vi < 4u; ++vi) {
            const unsigned base = 3u * r.tet_v[vi];
            for (unsigned d = 0; d < 3u; ++d) {
                force[base + d] += r.grad[3u * vi + d];
            }
        }
        for (unsigned ii = 0; ii < 4u; ++ii) {
            for (unsigned jj = 0; jj < 4u; ++jj) {
                const uint32_t slot = r.slots[4u * ii + jj];
                if (slot == 0xFFFFFFFFu) {
                    continue;
                }
                float *dst = fixed_value + 9u * slot;
                for (unsigned c = 0; c < 3u; ++c) {
                    for (unsigned row = 0; row < 3u; ++row) {
                        const float val =
                            r.hess[12u * (3u * jj + c) + 3u * ii + row];
                        if (val != 0.0f) {
                            dst[3u * c + row] += val;
                        }
                    }
                }
            }
        }
    }
    return 0u;
}

// Delegates per-tet evaluation directly to `entries.o`'s compiled `ftt_embed`
// on a tiny order-preserving 4-vertex local CSR (zero heap allocation, exact
// same machine instructions -> guaranteed 0-ULP bitwise equality). Writes
// `factor[81*e..81*(e+1)]` and `weight[9*e..9*(e+1)]` directly (disjoint per
// element). Never touches `fault[]`, `force[]`, or `value[]` in Phase 1; any
// degenerate/duplicate-vertex/missing-slot/fault sets `rec.flags = 4u` so
// Phase 2 returns 1 and the caller falls back to exact serial `ftt_embed`.
static bool ftt_eval_one(
    const Vec3f *x,
    const Vec3f *current,
    const unsigned *tet,
    const Mat3x3f *inverse_rest,
    const unsigned *model,
    const float *mu,
    const float *lambda,
    const float *mass,
    const float *damping,
    float dt,
    float eigenanalysis_eps,
    const unsigned *index,
    const unsigned *offset,
    float *factor,
    float *weight,
    unsigned row_count,
    unsigned element,
    uint32_t out_ids[4],
    Mat3x4f &gradient,
    Mat12x12f &hessian,
    uint32_t out_slots[16]) {
    static_assert(sizeof(compute::atomic_float_t) == sizeof(float),
                  "compute::atomic_float_t must match float size");
    static_assert(alignof(compute::atomic_float_t) == alignof(float),
                  "compute::atomic_float_t must match float alignment");
    uint32_t v[4];
    for (unsigned a = 0u; a < 4u; ++a) {
        const uint32_t id = tet[4u * element + a];
        if (id >= row_count) {
            return false;
        }
        v[a] = id;
        out_ids[a] = id;
    }
    // Order-preserving rank in 0..3; fall back to serial on duplicate vertices.
    unsigned rank[4];
    for (unsigned a = 0u; a < 4u; ++a) {
        unsigned r = 0u;
        for (unsigned b = 0u; b < 4u; ++b) {
            if (b != a) {
                if (v[b] == v[a]) {
                    return false;
                }
                if (v[b] < v[a]) {
                    ++r;
                }
            }
        }
        rank[a] = r;
    }
    Vec3f x_local[4];
    Vec3f curr_local[4];
    unsigned tet_local[4];
    for (unsigned a = 0u; a < 4u; ++a) {
        const unsigned r = rank[a];
        x_local[r] = x[v[a]];
        curr_local[r] = current[v[a]];
        tet_local[a] = r;
    }
    static constexpr unsigned idx_local[10] = {0u, 1u, 2u, 3u, 1u, 2u, 3u, 2u, 3u, 3u};
    static constexpr unsigned off_local[5] = {0u, 4u, 7u, 9u, 10u};
    alignas(alignof(compute::atomic_float_t)) float force_local[12] = {};
    alignas(alignof(compute::atomic_float_t)) float val_local[90] = {};
    unsigned fault_local = 0u;

    ftt_embed(
        x_local,
        curr_local,
        tet_local,
        inverse_rest + element,
        model + element,
        mu + element,
        lambda + element,
        mass + element,
        damping + element,
        dt,
        eigenanalysis_eps,
        reinterpret_cast<compute::atomic_float_t *>(force_local),
        idx_local,
        off_local,
        reinterpret_cast<compute::atomic_float_t *>(val_local),
        factor + 81u * element,
        weight + 9u * element,
        &fault_local,
        4u,
        0u,
        1u);
    if (fault_local != 0u) {
        return false;
    }
    for (unsigned a = 0u; a < 4u; ++a) {
        const unsigned r = rank[a];
        for (unsigned d = 0u; d < 3u; ++d) {
            gradient(d, a) = force_local[3u * r + d];
        }
    }
    for (unsigned a = 0u; a < 4u; ++a) {
        const unsigned row = v[a];
        const unsigned ra = rank[a];
        for (unsigned b = 0u; b < 4u; ++b) {
            const unsigned col = v[b];
            if (row > col) {
                out_slots[4u * a + b] = 0xFFFFFFFFu;
                continue;
            }
            const FixedCsrLookup lk =
                fixed_csr_find(index, offset, row_count, row, col);
            if (lk.slot == 0xFFFFFFFFu) {
                out_slots[4u * a + b] = 0xFFFFFFFEu;
                return false;
            }
            out_slots[4u * a + b] = lk.slot;
            const unsigned rb = rank[b];
            const unsigned lslot = off_local[ra] + (rb - ra);
            const float *src = val_local + 9u * lslot;
            for (unsigned c = 0u; c < 3u; ++c) {
                for (unsigned r_i = 0u; r_i < 3u; ++r_i) {
                    hessian.m[12u * (3u * b + c) + 3u * a + r_i] = src[3u * c + r_i];
                }
            }
        }
    }
    return true;
}

void ppf_cpu_ftt_eval_range(
    uint32_t begin,
    uint32_t end,
    const Vec3f *x,
    const Vec3f *current,
    const unsigned *tet,
    const Mat3x3f *inverse_rest,
    const unsigned *model,
    const float *mu,
    const float *lambda,
    const float *mass,
    const float *deform_damping,
    float dt,
    float eigenanalysis_eps,
    const unsigned *fixed_index,
    const unsigned *fixed_offset,
    float *factor,
    float *weight,
    uint32_t row_count,
    TetElasticEvalRec *out) {
    for (uint32_t e = begin; e < end; ++e) {
        TetElasticEvalRec &rec = out[e - begin];
        const float mu_e = mu[e];
        if (mu_e != mu_e) {
            rec.flags = 4u;
            continue;
        }
        if (mu_e <= 0.0f) {
            for (unsigned k = 0u; k < 81u; ++k) {
                factor[81u * e + k] = 0.0f;
            }
            for (unsigned k = 0u; k < 9u; ++k) {
                weight[9u * e + k] = 0.0f;
            }
            rec.flags = 0u;
            continue;
        }
        Mat3x4f gradient;
        Mat12x12f hessian;
        if (!ftt_eval_one(
                x, current, tet, inverse_rest, model, mu, lambda, mass,
                deform_damping, dt, eigenanalysis_eps, fixed_index,
                fixed_offset, factor, weight, row_count, e, rec.tet_v,
                gradient, hessian, rec.slots)) {
            rec.flags = 4u;
            continue;
        }
        std::memcpy(rec.grad, gradient.m, sizeof(gradient.m));
        std::memcpy(rec.hess, hessian.m, sizeof(hessian.m));
        rec.flags = 1u;
    }
}

uint32_t ppf_cpu_ftt_scatter(
    const TetElasticEvalRec *recs,
    uint32_t tets,
    float *force,
    float *fixed_value) {
    return ppf_cpu_tet_elastic_scatter(recs, tets, force, fixed_value);
}

} // extern "C"
