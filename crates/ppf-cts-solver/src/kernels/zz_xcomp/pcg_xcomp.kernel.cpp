#pragma once

[[seam::device_fn]] inline void pcg_xcomp_row_folded(
    const float *direction,
    const float *product_direction,
    const float *alpha,
    const float *inverse_diagonal,
    float *iterate, float *compensation, float *residual,
    float *preconditioned,
    float *scratch,
    float *product_total,
    float *residual_total, unsigned rows, unsigned lane,
    unsigned threads, unsigned block) {
    const unsigned row = block * threads + lane;
    float dot = 0.0f;
    float norm = 0.0f;
    if (row < rows) {
        const float scale = *alpha;
        float updated[3];
        for (unsigned c = 0; c < 3u; ++c) {
            const unsigned i = 3u * row + c;
            // Scale=0 is the sticky curvature/stop latch. Its nominal no-op
            // must NOT apply compensation left by a previous live update.
            const float x0 = iterate[i];
            if (scale == 0.0f) {
                iterate[i] = fmath::fma(scale, direction[i], x0);
            } else {
                // Four separately rounded RN operations, even on a contracting
                // compiler. FMA with -0 implements the signed product.
                const float d = fmath::fma(scale, direction[i], -0.0f);
                const float add = fmath::fma(-1.0f, compensation[i], d);
                const float next = fmath::fma(1.0f, add, x0);
                const float applied = fmath::fma(-1.0f, x0, next);
                compensation[i] = fmath::fma(-1.0f, add, applied);
                iterate[i] = next;
            }
            updated[c] = fmath::fma(-scale, product_direction[i], residual[i]);
            residual[i] = updated[c];
            norm += fmath::abs(updated[c]);
        }
        const unsigned diagonal_block = 9u * row;
        float applied[3];
        applied[0] = inverse_diagonal[diagonal_block + 0] * updated[0] +
                     inverse_diagonal[diagonal_block + 3] * updated[1] +
                     inverse_diagonal[diagonal_block + 6] * updated[2];
        applied[1] = inverse_diagonal[diagonal_block + 1] * updated[0] +
                     inverse_diagonal[diagonal_block + 4] * updated[1] +
                     inverse_diagonal[diagonal_block + 7] * updated[2];
        applied[2] = inverse_diagonal[diagonal_block + 2] * updated[0] +
                     inverse_diagonal[diagonal_block + 5] * updated[1] +
                     inverse_diagonal[diagonal_block + 8] * updated[2];
        for (unsigned c = 0; c < 3u; ++c) {
            preconditioned[3u * row + c] = applied[c];
            dot += updated[c] * applied[c];
        }
    }
    const float product_folded =
        compute::block_sum(dot, scratch, lane, threads);
    const float residual_folded =
        compute::block_sum(norm, scratch + 32, lane, threads);
    if (compute::is_block_writer(lane, threads)) {
        product_total[block] = product_folded;
        residual_total[block] = residual_folded;
    }
}

[[seam::entry(count, block)]] [[seam::group]] void pcg_xcomp_row_folded(
    const float *direction,
    const float *product_direction,
    const float *alpha,
    const float *inverse_diagonal,
    float *iterate, float *compensation, float *residual,
    float *preconditioned,
    [[seam::scratch(64)]] float *scratch,
    float *product_total,
    float *residual_total,
    unsigned rows,
    [[seam::lane]] unsigned lane,
    [[seam::width]] unsigned threads,
    unsigned block,
    unsigned count);
