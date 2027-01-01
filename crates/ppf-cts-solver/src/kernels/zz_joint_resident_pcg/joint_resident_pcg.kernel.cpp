#pragma once
#include "../solver/pcg.kernel.cpp"

[[seam::entry(count, index)]] void joint_pcg_group_stop_beta(
    const float *norm, const float *initial, float initial_all,
    unsigned groups, unsigned cloth_present, const float *rz_next,
    float *rz_previous, float *beta, float *relative, float *status,
    float tolerance, unsigned iteration, unsigned max_iterations,
    unsigned extent, unsigned count, unsigned index);

[[seam::device_fn]] inline void joint_pcg_group_stop_beta(
    const float *norm, const float *initial, float initial_all,
    unsigned groups, unsigned cloth_present, const float *rz_next,
    float *rz_previous, float *beta, float *relative, float *status,
    float tolerance, unsigned iteration, unsigned max_iterations,
    unsigned extent, unsigned index) {
    if (index >= extent || *status != 0.0f) return;
    float worst = 0.0f;
    for (unsigned i = 0; i < groups; ++i) {
        const float now = (i == 0 && !cloth_present) ? 0.0f : norm[i];
        const float ratio = pcg_group_relative_residual(now, initial[i], initial_all);
        if (ratio > worst) worst = ratio;
    }
    *relative = worst;
    if (worst < tolerance) {
        *status = 1.0f;
        return;
    }
    if (iteration >= max_iterations || fmath::isnan(worst) || fmath::isinf(worst)) {
        *status = 2.0f;
        return;
    }
    const float rz_n = *rz_next;
    const float rz_p = *rz_previous;
    if (fmath::isnan(rz_n) || fmath::isinf(rz_n) || rz_n <= 0.0f
        || fmath::isnan(rz_p) || fmath::isinf(rz_p) || rz_p <= 0.0f) {
        *status = 2.0f;
        return;
    }
    const float next_beta = fmath::div(rz_n, rz_p);
    if (fmath::isnan(next_beta) || fmath::isinf(next_beta)) {
        *status = 2.0f;
        return;
    }
    *beta = next_beta;
    *rz_previous = rz_n;
}
