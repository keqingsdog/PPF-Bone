// Experimental, default-off balanced rank-three mesh preconditioner.
#pragma once
#include "../solver/pcg.kernel.cpp"

// Row i contains [S_0, S_1, S_2, Y_0, Y_1, Y_2] for each component.
// This optional path preserves the native FMA with x/r and does not touch
// the pAp computation or latch. Seed/restart call with update=0.
[[seam::device_fn]] inline void mesh_rank3_project(
    const float *direction, const float *product_direction,
    const float *alpha, const float *basis,
    float *iterate, float *residual, float *partials,
    float *scratch, unsigned rows, unsigned groups, unsigned update,
    unsigned lane, unsigned threads, unsigned block) {
    const unsigned row = block * threads + lane;
    float accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (row < rows) {
        for (unsigned c = 0; c < 3u; ++c) {
            const unsigned i = 3u * row + c;
            float r = residual[i];
            if (update != 0u) {
                const float a = alpha[0];
                iterate[i] = fmath::fma(a, direction[i], iterate[i]);
                r = fmath::fma(-a, product_direction[i], r);
                residual[i] = r;
            }
            for (unsigned k = 0; k < 6u; ++k) {
                accum[k] = fmath::fma(basis[6u * i + k], r, accum[k]);
            }
        }
    }
    for (unsigned k = 0; k < 6u; ++k) {
        const float total = compute::block_sum(accum[k], scratch + 32u * k, lane, threads);
        if (compute::is_block_writer(lane, threads)) {
            partials[groups * k + block] = total;
        }
    }
}

[[seam::entry(count, block)]] [[seam::group]] void mesh_rank3_project(
    const float *direction, const float *product_direction,
    const float *alpha, const float *basis,
    float *iterate, float *residual, float *partials,
    [[seam::scratch(192)]] float *scratch,
    unsigned rows, unsigned groups, unsigned update, [[seam::lane]] unsigned lane,
    [[seam::width]] unsigned threads, unsigned block, unsigned count);

[[seam::device_fn]] inline void mesh_rank3_coefficients(
    const float *partials, const float *gram, float *coefficients,
    float *scratch, unsigned groups, unsigned lane, unsigned threads,
    unsigned block) {
    float h[6];
    for (unsigned k = 0; k < 6u; ++k) {
        float sum = 0.0f;
        for (unsigned i = lane; i < groups; i += threads) {
            sum += partials[groups * k + i];
        }
        h[k] = compute::block_sum(sum, scratch + 32u * k, lane, threads);
    }
    if (compute::is_block_writer(lane, threads)) {
        for (unsigned j = 0; j < 3u; ++j) {
            float c = -h[3u + j];
            for (unsigned k = 0; k < 3u; ++k) {
                c = fmath::fma(gram[3u * j + k], h[k], c);
            }
            // Fixed strength: (3/4) BJ + (1/4) balanced rank-3 BJ.
            coefficients[j] = 0.25f * c;
            coefficients[j + 3u] = -0.25f * h[j];
        }
    }
}

[[seam::entry(count, block)]] [[seam::group]] void mesh_rank3_coefficients(
    const float *partials, const float *gram, float *coefficients,
    [[seam::scratch(192)]] float *scratch, unsigned groups,
    [[seam::lane]] unsigned lane, [[seam::width]] unsigned threads,
    unsigned block, unsigned count);

[[seam::device_fn]] inline void mesh_rank3_apply(
    const float *residual, const float *inverse_diagonal, const float *basis,
    const float *coefficients, float *preconditioned, float *product_total,
    float *residual_total, float *scratch, unsigned rows,
    unsigned lane, unsigned threads, unsigned block) {
    const unsigned row = block * threads + lane;
    float dot = 0.0f;
    float norm = 0.0f;
    if (row < rows) {
        const unsigned rb = 3u * row;
        const unsigned db = 9u * row;
        for (unsigned c = 0; c < 3u; ++c) {
            const unsigned i = rb + c;
            float t = 0.0f;
            for (unsigned k = 0; k < 6u; ++k) {
                t = fmath::fma(basis[6u * i + k], coefficients[k], t);
            }
            // Same BJ block layout and association as pcg_update_row_folded.
            const float bj = inverse_diagonal[db + c] * residual[rb] +
                             inverse_diagonal[db + c + 3u] * residual[rb + 1u] +
                             inverse_diagonal[db + c + 6u] * residual[rb + 2u];
            const float z = bj + t;
            // Recompute the scalar from the ACTUAL corrected z, not from
            // stale BJ partials or from a separately rounded delta dot.
            preconditioned[i] = z;
            dot += residual[i] * z;
            norm += fmath::abs(residual[i]);
        }
    }
    const float pd = compute::block_sum(dot, scratch, lane, threads);
    const float rn = compute::block_sum(norm, scratch + 32, lane, threads);
    if (compute::is_block_writer(lane, threads)) {
        product_total[block] = pd;
        residual_total[block] = rn;
    }
}

[[seam::entry(count, block)]] [[seam::group]] void mesh_rank3_apply(
    const float *residual, const float *inverse_diagonal, const float *basis,
    const float *coefficients, float *preconditioned, float *product_total,
    float *residual_total, [[seam::scratch(64)]] float *scratch, unsigned rows,
    [[seam::lane]] unsigned lane, [[seam::width]] unsigned threads,
    unsigned block, unsigned count);


// 6B dispatch-only prototype; assumes the existing project entry has completed.
// This is the same coefficient arithmetic and same corrected-vector product as
// the original split kernels, with the six coefficients staged per workgroup.
[[seam::device_fn]] inline void mesh_rank3_apply_weights6(
    const float *residual, const float *inverse_diagonal, const float *basis,
    float c0, float c1, float c2, float c3, float c4, float c5,
    float *preconditioned, float *product_total, float *residual_total,
    [[seam::threadgroup]] float *scratch, unsigned rows,
    unsigned lane, unsigned threads, unsigned block) {
    const unsigned row = block * threads + lane;
    float dot = 0.0f;
    float norm = 0.0f;
    if (row < rows) {
        const unsigned rb = 3u * row;
        const unsigned db = 9u * row;
        const float coeff[6] = {c0,c1,c2,c3,c4,c5};
        for (unsigned c = 0; c < 3u; ++c) {
            const unsigned i = rb + c;
            float t = 0.0f;
            for (unsigned k = 0; k < 6u; ++k) {
                t = fmath::fma(basis[6u * i + k], coeff[k], t);
            }
            const float bj = inverse_diagonal[db + c] * residual[rb] +
                             inverse_diagonal[db + c + 3u] * residual[rb + 1u] +
                             inverse_diagonal[db + c + 6u] * residual[rb + 2u];
            const float z = bj + t;
            preconditioned[i] = z;
            dot += residual[i] * z;
            norm += fmath::abs(residual[i]);
        }
    }
    const float pd = compute::block_sum(dot, scratch, lane, threads);
    const float rn = compute::block_sum(norm, scratch + 32, lane, threads);
    if (compute::is_block_writer(lane, threads)) {
        product_total[block] = pd;
        residual_total[block] = rn;
    }
}

[[seam::device_fn]] [[seam::cooperative]] inline void mesh_rank3_apply_fused(
    const float *residual, const float *inverse_diagonal, const float *basis,
    const float *partials, const float *gram, float *preconditioned,
    float *product_total, float *residual_total, [[seam::threadgroup]] float *scratch,
    unsigned rows, unsigned groups, unsigned lane, unsigned threads, unsigned block) {
    float h[6];
    for (unsigned k = 0; k < 6u; ++k) {
        float sum = 0.0f;
        for (unsigned i = lane; i < groups; i += threads) {
            sum += partials[groups * k + i];
        }
        h[k] = compute::block_sum(sum, scratch + 32u * k, lane, threads);
    }
    if (compute::is_block_writer(lane, threads)) {
        for (unsigned j = 0; j < 3u; ++j) {
            float c = -h[3u + j];
            for (unsigned k = 0; k < 3u; ++k) {
                c = fmath::fma(gram[3u * j + k], h[k], c);
            }
            scratch[192u + j] = 0.25f * c;
            scratch[195u + j] = -0.25f * h[j];
        }
    }
    compute::threadgroup_barrier();
    mesh_rank3_apply_weights6(residual, inverse_diagonal, basis,
        scratch[192u], scratch[193u], scratch[194u], scratch[195u], scratch[196u], scratch[197u],
        preconditioned, product_total, residual_total, scratch, rows, lane, threads, block);
}

// Host groups run lanes 0 through width-1 serially. Build the exact old host
// fold once in lane 0; do not invent a fake threadgroup barrier on this target.
[[seam::device_fn]] [[seam::serial]] inline void mesh_rank3_apply_fused(
    const float *residual, const float *inverse_diagonal, const float *basis,
    const float *partials, const float *gram, float *preconditioned,
    float *product_total, float *residual_total, [[seam::threadgroup]] float *scratch,
    unsigned rows, unsigned groups, unsigned lane, unsigned threads, unsigned block) {
    if (lane == 0u) {
        float h[6];
        for (unsigned k = 0; k < 6u; ++k) {
            for (unsigned l = 0; l < threads; ++l) {
                float sum = 0.0f;
                for (unsigned i = l; i < groups; i += threads) {
                    sum += partials[groups * k + i];
                }
                h[k] = l == 0u ? sum : h[k] + sum;
            }
        }
        for (unsigned j = 0; j < 3u; ++j) {
            float c = -h[3u + j];
            for (unsigned k = 0; k < 3u; ++k) {
                c = fmath::fma(gram[3u * j + k], h[k], c);
            }
            scratch[192u + j] = 0.25f * c;
            scratch[195u + j] = -0.25f * h[j];
        }
    }
    mesh_rank3_apply_weights6(residual, inverse_diagonal, basis,
        scratch[192u], scratch[193u], scratch[194u], scratch[195u], scratch[196u], scratch[197u],
        preconditioned, product_total, residual_total, scratch, rows, lane, threads, block);
}

[[seam::entry(count, block)]] [[seam::group]] void mesh_rank3_apply_fused(
    const float *residual, const float *inverse_diagonal, const float *basis,
    const float *partials, const float *gram, float *preconditioned, float *product_total,
    float *residual_total, [[seam::scratch(198)]] float *scratch, unsigned rows,
    unsigned groups, [[seam::lane]] unsigned lane, [[seam::width]] unsigned threads,
    unsigned block, unsigned count);
