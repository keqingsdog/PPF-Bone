#pragma once
#include "../zzzz_root/root_motion.kernel.cpp"

// A separate record keeps the full-root ABI and elimination semantics intact.
// Q is symmetric, stored in rows, and p is the subtractive Newton particular.
struct ObjectMotionConstraintGpu {
    unsigned body;
    float projector[36];
    float particular[6];
};

[[seam::entry(i)]]
[[seam::device_fn]] inline void object_motion_project(const ObjectMotionConstraintGpu* constraints,
    float* vector, unsigned base, unsigned dim, unsigned i) {
    const ObjectMotionConstraintGpu row = constraints[i];
    unsigned first = 0;
    if (!root_motion::offset(base, row.body, dim, &first)) return;
    float value[6];
    for (unsigned a = 0; a < 6; ++a) value[a] = vector[first+a];
    for (unsigned a = 0; a < 6; ++a) {
        float sum = 0.f;
        for (unsigned b = 0; b < 6; ++b) sum += row.projector[6*a+b] * value[b];
        vector[first+a] = sum;
    }
}

[[seam::entry(i)]]
[[seam::device_fn]] inline void object_motion_add_particular(const ObjectMotionConstraintGpu* constraints,
    float* vector, unsigned base, unsigned dim, unsigned i) {
    const ObjectMotionConstraintGpu row = constraints[i];
    unsigned first = 0;
    if (!root_motion::offset(base, row.body, dim, &first)) return;
    float value[6];
    for (unsigned a = 0; a < 6; ++a) value[a] = vector[first+a];
    for (unsigned a = 0; a < 6; ++a) {
        float sum = row.particular[a];
        for (unsigned b = 0; b < 6; ++b) sum += row.projector[6*a+b] * value[b];
        vector[first+a] = sum;
    }
}
