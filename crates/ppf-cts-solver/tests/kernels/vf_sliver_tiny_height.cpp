// Regression for finite, almost horizontal collider faces whose coordinates
// span too many exponents for a single common scale.
#include "data.hpp"
#include "contact/accd.hpp"
#include <cmath>
#include <cstdio>
#include <initializer_list>

struct Face {
    Vec3f a, b, c;
};

static double reference_height(const Vec3f &p, const Face &face) {
    const auto a = face.a.cast<double>();
    const auto normal = (face.b.cast<double>() - a).cross(face.c.cast<double>() - a);
    return (p.cast<double>() - a).dot(normal) / normal.norm();
}

// A permutation and a reflection also exercise the other two scale factors
// and reverse the signed-distance orientation while preserving distances.
static Vec3f permuted(const Vec3f &v) {
    return {-v[1], v[2], v[0]};
}

static bool check_height(const Vec3f &p, const Face &face) {
    const double expected = reference_height(p, face);
    float height = 0.0f;
    const bool supported = proximity::vf_signed_height(p, face.a, face.b, face.c, height);
    Vec3f separation;
    bool interior = false;
    const auto weights = proximity::point_triangle_distance_choice<float, float, true>(
        p, face.a, face.b, face.c, separation, interior);
    const double tolerance = std::abs(expected) * 1e-5;
    const bool ok = supported && interior && weights.minCoeff() > 0.0f &&
        std::abs(height - expected) <= tolerance &&
        std::abs(separation.norm() - std::abs(expected)) <= tolerance;
    if (!ok) {
        std::printf("interior=%d supported=%d height=%g expected=%.17g\n",
                    interior, supported, height, expected);
    }
    return ok;
}

static bool check_crossing(const Face &face, const Vec3f &start, const Vec3f &end,
                           float offset, float first_contact) {
    accd::OverlapInfo overlap{0, 0, 0};
    const float toi = accd::point_triangle_ccd(
        start, end, face.a, face.b, face.c, face.a, face.b, face.c,
        offset, .0016f, 1.0f, 1.0f, 1e-7f, &overlap);
    std::printf("crossing toi=%.9g first_contact=%.9g\n", toi, first_contact);
    return !overlap.flagged && toi > 0.0f && toi <= first_contact;
}

static bool check_unsupported_interior() {
    const float tiny = std::ldexp(1.0f, -126);
    const Face face{{tiny, 0, 0}, {1, tiny, 0}, {0, 1, tiny}};
    const Vec3f p(.25f, .25f, .01f);
    float height;
    const bool supported = proximity::vf_signed_height(p, face.a, face.b, face.c, height);
    Vec3f stored, recomputed;
    bool retained = false;
    const auto weights = proximity::point_triangle_distance_choice<float, float, true>(
        p, face.a, face.b, face.c, stored, retained);
    const auto plain_weights = proximity::point_triangle_distance_coeff_unclassified<float, float>(
        p, face.a, face.b, face.c);
    const bool interior = proximity::point_triangle_interior_separation<float, float>(
        p, face.a, face.b, face.c, plain_weights, recomputed);
    const bool valid_failure = !supported && retained && interior &&
        weights.minCoeff() > 0.0f && plain_weights.minCoeff() > 0.0f &&
        std::isnan(stored[0]) && std::isnan(recomputed[0]);
    // CCD centers the sweep; this input becomes representable in that frame.
    return valid_failure && check_crossing(face, p, {.25f, .25f, -.01f}, 0.0f, .5f);
}

int main() {
    const Face wheel{{.370000005f, 3.59942340e-34f, .219999999f},
                     {12.0f, 0, .140000001f}, {.370000005f, 3.59942340e-34f, .140000001f}};
    const Face platform{{.959999979f, 2.16331383e-32f, -.140000001f},
                        {12.0f, 0, -.219999999f}, {.959999979f, 2.16331383e-32f, -.219999999f}};
    for (const Face &face : {wheel, platform}) {
        for (float h : {1e-3f, 1e-5f, 1e-8f, -1e-3f, -1e-5f, -1e-8f}) {
            Vec3f p = .3f * face.a + .3f * face.b + .4f * face.c;
            p[1] += h;
            if (!check_height(p, face)) return 1;
            if (!check_height(permuted(p), {permuted(face.a), permuted(face.b), permuted(face.c)})) return 1;
        }
    }
    // Actual point from the last Newton iteration of the platform reproducer.
    if (!check_height({.968209922f, .000400000048f, -.154754713f}, platform)) return 1;
    if (!check_crossing(platform, {.968209922f, .001f, -.154754713f},
                        {.968209922f, -.001f, -.154754713f}, .0004f, .3f)) return 1;
    if (!check_unsupported_interior()) return 1;

    const auto edge = proximity::point_triangle_distance_coeff_unclassified<float, float>(
        {.5f, -.1f, .01f}, {0, 0, 0}, {1, 0, 0}, {0, 1, 0});
    const auto collapsed = proximity::point_triangle_distance_coeff_unclassified<float, float>(
        {.5f, .1f, 0}, {0, 0, 0}, {1, 0, 0}, {2, 0, 0});
    return edge.minCoeff() == 0 && collapsed.minCoeff() == 0 &&
           std::isfinite(collapsed[0]) ? 0 : 1;
}
