#pragma once
#include "../solver/pcg.kernel.cpp"

[[seam::device_fn]] inline void mesh_rank3_xcomp_project(
    const float *direction, const float *product_direction,
    const float *alpha, const float *basis,
    float *iterate, float *compensation, float *residual, float *partials,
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
            // Scale=0 is the sticky curvature/stop latch. Its nominal no-op
            // must NOT apply compensation left by a previous live update.
            const float x0 = iterate[i];
            if (a == 0.0f) {
                iterate[i] = fmath::fma(a, direction[i], x0);
            } else {
                // Four separately rounded RN operations, even on a contracting
                // compiler. FMA with -0 implements the signed product.
                const float d = fmath::fma(a, direction[i], -0.0f);
                const float add = fmath::fma(-1.0f, compensation[i], d);
                const float next = fmath::fma(1.0f, add, x0);
                const float applied = fmath::fma(-1.0f, x0, next);
                compensation[i] = fmath::fma(-1.0f, add, applied);
                iterate[i] = next;
            }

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

[[seam::entry(count, block)]] [[seam::group]] void mesh_rank3_xcomp_project(
    const float *direction, const float *product_direction,
    const float *alpha, const float *basis,
    float *iterate, float *compensation, float *residual, float *partials,
    [[seam::scratch(192)]] float *scratch,
    unsigned rows, unsigned groups, unsigned update, [[seam::lane]] unsigned lane,
    [[seam::width]] unsigned threads, unsigned block, unsigned count);
