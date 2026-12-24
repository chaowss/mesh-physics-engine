// Procedural models: building blocks, a robot (one mesh per body part), an arcaded courtyard, a gear, a brick, a plank.
#pragma once
#include <cfloat>
#include "mesh.h"
using Poly = std::vector<std::pair<float, float>>;
const vec3 DARK(0.045f, 0.05f, 0.06f), METAL(0.34f, 0.36f, 0.40f);

// Box with rounded edges: r = radius, k = segments per quarter circle.
inline Mesh makeRoundBox(vec3 h, float r, int k = 4) {
    r = std::min(r, std::min(h.x, std::min(h.y, h.z)) * 0.999f);
    vec3 in = h - vec3(r);
    std::vector<float> g[3];
    for (int a = 0; a < 3; a++) {
        for (int i = 0; i <= k; i++) g[a].push_back(-in[a] - r * std::tan((1 - float(i) / k) * float(M_PI) / 4));
        for (int i = 0; i <= k; i++) g[a].push_back(in[a] + r * std::tan(float(i) / k * float(M_PI) / 4));
    }
    Mesh m;
    int n = 2 * k + 2;
    for (int ax = 0; ax < 3; ax++)
        for (int s = -1; s <= 1; s += 2) {
            int u = (ax + 1) % 3, w = (ax + 2) % 3;
            uint32_t o = uint32_t(m.v.size());
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) {
                    vec3 q;
                    q[ax] = s * h[ax];
                    q[u] = g[u][i];
                    q[w] = g[w][j];
                    vec3 c(clampf(q.x, -in.x, in.x), clampf(q.y, -in.y, in.y), clampf(q.z, -in.z, in.z));
                    m.v.push_back(c + normalize(q - c) * r);
                }
            for (int i = 0; i + 1 < n; i++)
                for (int j = 0; j + 1 < n; j++) {
                    uint32_t a = o + i * n + j, b = a + n, c = b + 1, d = a + 1;
                    if (s > 0) {
                        m.t.push_back({a, b, c});
                        m.t.push_back({a, c, d});
                    } else {
                        m.t.push_back({a, c, b});
                        m.t.push_back({a, d, c});
                    }
                }
        }
    return weld(m, 1e-6f);
}

// Solid of revolution about y from a silhouette (radius, height) listed from bottom to top; ends are closed.
inline Mesh makeTurned(const Poly& p, int nu) {
    Poly q;
    if (p.front().first > 0) q.push_back({0, p.front().second});
    for (auto& e : p) q.push_back(e);
    if (p.back().first > 0) q.push_back({0, p.back().second});
    return weld(makeLathe(q, nu), 1e-7f);
}

inline Mesh makeCapsule(float r, float half, int nu = 32, int k = 8) {
    Poly p;
    for (int i = 0; i <= k; i++) {
        float a = float(M_PI) / 2 * i / k;
        p.push_back({r * std::sin(a), -half - r * std::cos(a)});
    }
    for (int i = 0; i <= k; i++) {
        float a = float(M_PI) / 2 * i / k;
        p.push_back({r * std::cos(a), half + r * std::sin(a)});
    }
    p.front().first = p.back().first = 0;
    return makeTurned(p, nu);
}

// Triangles of a simple polygon given counter-clockwise (ear clipping).
inline std::vector<Tri> triangulate(const Poly& p) {
    std::vector<uint32_t> id(p.size());
    for (uint32_t i = 0; i < id.size(); i++) id[i] = i;
    std::vector<Tri> out;
    auto cr = [&](uint32_t a, uint32_t b, uint32_t c) {
        return (double(p[b].first) - p[a].first) * (double(p[c].second) - p[a].second) -
               (double(p[b].second) - p[a].second) * (double(p[c].first) - p[a].first);
    };
    while (id.size() > 3) {
        size_t n = id.size(), best = n, thin = 0;
        double bq = -1, least = DBL_MAX;
        for (size_t i = 0; i < n; i++) {
            uint32_t a = id[(i + n - 1) % n], b = id[i], c = id[(i + 1) % n];
            double ar = cr(a, b, c);
            if (std::fabs(ar) < least) {
                least = std::fabs(ar);
                thin = i;
            }
            if (ar <= 1e-13) continue;
            bool ok = true;
            for (uint32_t q : id) {
                if (p[q] == p[a] || p[q] == p[b] || p[q] == p[c]) continue;
                if (cr(a, b, q) >= -1e-14 && cr(b, c, q) >= -1e-14 && cr(c, a, q) >= -1e-14) {
                    ok = false;
                    break;
                }
            }  // the ends of a bridge to a hole are there twice
            if (!ok) continue;
            auto L = [&](uint32_t s, uint32_t t) {
                double x = double(p[s].first) - p[t].first, y = double(p[s].second) - p[t].second;
                return x * x + y * y;
            };
            double q = ar / std::max(L(a, b), std::max(L(b, c), L(c, a)));
            if (q > bq) {
                bq = q;
                best = i;
            }
        }
        size_t i = best < n ? best : thin;  // points on a line leave no ear: cut the thinnest corner off, for a missing
                                            // triangle would be a hole in the body
        out.push_back({id[(i + n - 1) % n], id[i], id[(i + 1) % n]});
        id.erase(id.begin() + long(i));
    }
    if (id.size() == 3) out.push_back({id[0], id[1], id[2]});
    return out;
}

// Polygon in the xy plane pushed out along z from -h to h.
inline Mesh makeExtrude(const Poly& p, float h) {
    Mesh m;
    uint32_t n = uint32_t(p.size());
    for (float z : {-h, h})
        for (auto& q : p) m.v.push_back({q.first, q.second, z});
    for (Tri t : triangulate(p)) {
        m.t.push_back({t.a, t.c, t.b});
        m.t.push_back({t.a + n, t.b + n, t.c + n});
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = (i + 1) % n;
        m.t.push_back({i, j, j + n});
        m.t.push_back({i, j + n, i + n});
    }
    return m;
}

// Spur gear about z with a round hole.
inline Mesh makeGear(int teeth, float r0, float r1, float hole, float h) {
    Mesh m;
    int n = teeth * 8;
    auto R = [&](int i) {
        static const float k[8] = {0, 0, 0.55f, 1, 1, 1, 0.55f, 0};
        return r0 + (r1 - r0) * k[i % 8];
    };
    for (float z : {-h, h})
        for (int i = 0; i < n; i++) {
            float a = 2 * float(M_PI) * i / n;
            m.v.push_back({R(i) * std::cos(a), R(i) * std::sin(a), z});
            m.v.push_back({hole * std::cos(a), hole * std::sin(a), z});
        }
    for (uint32_t i = 0; i < uint32_t(n); i++) {
        uint32_t j = (i + 1) % n, a = 2 * i, b = 2 * j, u = 2 * n;
        auto q = [&](uint32_t w, uint32_t x, uint32_t y, uint32_t z) {
            m.t.push_back({w, x, y});
            m.t.push_back({w, y, z});
        };
        q(a + u, b + u, b + 1 + u, a + 1 + u);
        q(a, a + 1, b + 1, b);
        q(a, b, b + u, a + u);
        q(a + 1, a + 1 + u, b + 1 + u, b + 1);
    }
    return m;
}

// ---- robot ----
// Parts in standing pose, y up, facing +z, feet at y = 0, 1.8 m tall. Joint pivots are listed next to the parts.
enum RobotPart {
    PELVIS,
    CHEST,
    HEAD,
    ARM_UL,
    ARM_UR,
    ARM_LL,
    ARM_LR,
    HAND_L,
    HAND_R,
    LEG_UL,
    LEG_UR,
    LEG_LL,
    LEG_LR,
    FOOT_L,
    FOOT_R,
    ROBOT_PARTS
};

struct RobotJoint {
    int a, b;
    vec3 at, axis;
    bool hinge;
    float cone, lo, hi;
};

inline const std::vector<RobotJoint>& robotJoints() {
    static const vec3 D(0, -1, 0), U(0, 1, 0), X(1, 0, 0);
    static const std::vector<RobotJoint> j = {{PELVIS, CHEST, {0, 1.10f, 0}, U, false, 0.55f, -0.5f, 0.5f},
        {CHEST, HEAD, {0, 1.53f, 0}, U, false, 0.6f, -0.9f, 0.9f},
        {CHEST, ARM_UL, {-0.225f, 1.45f, 0}, normalize(vec3(-1, -1, 0.3f)), false, 1.35f, -0.9f, 0.9f},
        {CHEST, ARM_UR, {0.225f, 1.45f, 0}, normalize(vec3(1, -1, 0.3f)), false, 1.35f, -0.9f, 0.9f},
        {ARM_UL, ARM_LL, {-0.225f, 1.17f, 0}, X, true, 4, -2.3f, 0.05f},
        {ARM_UR, ARM_LR, {0.225f, 1.17f, 0}, X, true, 4, -2.3f, 0.05f},
        {ARM_LL, HAND_L, {-0.225f, 0.905f, 0}, D, false, 0.8f, -0.6f, 0.6f},
        {ARM_LR, HAND_R, {0.225f, 0.905f, 0}, D, false, 0.8f, -0.6f, 0.6f},
        {PELVIS, LEG_UL, {-0.10f, 0.95f, 0}, normalize(vec3(-0.25f, -1, 0.5f)), false, 0.95f, -0.5f, 0.5f},
        {PELVIS, LEG_UR, {0.10f, 0.95f, 0}, normalize(vec3(0.25f, -1, 0.5f)), false, 0.95f, -0.5f, 0.5f},
        {LEG_UL, LEG_LL, {-0.10f, 0.52f, 0}, X, true, 4, -0.05f, 2.3f},
        {LEG_UR, LEG_LR, {0.10f, 0.52f, 0}, X, true, 4, -0.05f, 2.3f},
        {LEG_LL, FOOT_L, {-0.10f, 0.10f, 0}, X, true, 4, -0.6f, 0.6f},
        {LEG_LR, FOOT_R, {0.10f, 0.10f, 0}, X, true, 4, -0.6f, 0.6f}};
    return j;
}

// q: tessellation level; q = 3 gives about 230,000 triangles for the whole robot.
inline Mesh robotPart(int part, int q = 2, const Mesh* head = nullptr) {
    Mesh m;
    int nu = 16 * q, k = 2 * q;
    mat3 I, sideX = toMat(axisAngle({0, 1, 0}, float(M_PI) / 2)), lieX = toMat(axisAngle({0, 0, 1}, float(M_PI) / 2));
    const vec3 ACC(0.80f, 0.79f, 0.76f), JOINT(0.10f, 0.11f, 0.125f), white(1.0f);
    auto put = [&](const Mesh& a, vec3 at, vec3 col, const mat3& R = mat3()) {
        append(m, a, at, R, &col, col.x > 0.99f ? 1.f : 0.f);
    };  // the shell takes the robot's colour, the rest keeps its own
    auto bolts = [&](vec3 at, float r, int n, const mat3& R, float s = 0.007f) {
        for (int i = 0; i < n; i++) {
            float a = 2 * float(M_PI) * i / n;
            put(makeTurned({{s, -0.004f}, {s, 0.003f}, {s * 0.7f, 0.005f}}, 6 + 2 * q),
                at + R * vec3(r * std::cos(a), 0, r * std::sin(a)), METAL, R);
        }
    };
    auto drum = [&](vec3 at, float r, float half) {
        put(makeTurned({{r * 0.8f, -half}, {r, -half * 0.8f}, {r, -half * 0.25f}, {r * 0.86f, -half * 0.18f},
                           {r * 0.86f, half * 0.18f}, {r, half * 0.25f}, {r, half * 0.8f}, {r * 0.8f, half}},
                nu * 2),
            at, JOINT, lieX);
    };  // hinge drum along x
    auto gears = [&](vec3 at, float r, float x) {
        for (float s : {-1.f, 1.f})
            put(makeGear(10 + 2 * q, r * 0.82f, r, r * 0.3f, 0.006f), at + vec3(s * x, 0, 0), METAL, sideX);
    };
    auto limb = [&](vec3 top, float len, float r0, float r1,
                    float gap) {  // tapered shell with grooves around a dark core, along -y
        put(makeTurned({{r1 * 0.55f, -len + gap * 0.6f}, {r0 * 0.55f, -gap * 0.6f}}, nu), top, JOINT);
        Poly p;
        int n = 6 * q;
        float a = gap, b = len - gap;
        for (int i = 0; i <= n; i++) {
            float t = float(i) / n, y = -b + (b - a) * t, r = r1 + (r0 - r1) * t;
            r *= 0.80f + 0.20f * std::pow(std::sin(float(M_PI) * (0.12f + 0.76f * t)), 0.7f) / 1.0f;
            if (std::fabs(t - 0.68f) < 0.5f / n) r *= 0.90f;
            p.push_back({r, y});
        }
        put(makeTurned(p, nu * 2), top, white);
        put(makeRoundBox({r0 * 0.52f, len * 0.22f, 0.008f}, 0.006f, k), top + vec3(0, -len * 0.48f, r0 * 0.80f), ACC);
    };
    bool left = part == ARM_UL || part == ARM_LL || part == HAND_L || part == LEG_UL || part == LEG_LL ||
                part == FOOT_L;
    float s = left ? -1.f : 1.f;
    switch (part) {
        case PELVIS:
            put(makeRoundBox({0.105f, 0.060f, 0.080f}, 0.03f, k), {0, 0.985f, 0}, white);
            put(makeTurned({{0.085f, -0.02f}, {0.095f, -0.012f}, {0.095f, 0.012f}, {0.085f, 0.02f}}, nu * 2),
                {0, 1.055f, 0}, JOINT);
            put(makeRoundBox({0.045f, 0.03f, 0.012f}, 0.008f, k), {0, 0.99f, 0.078f}, ACC);
            for (float x : {-0.10f, 0.10f}) put(makeSphere(0.055f, nu * 2, nu), {x, 0.95f, 0}, JOINT);
            break;
        case CHEST: {
            Poly bel;
            int n = 5;
            for (int i = 0; i < n; i++) {
                float y = 1.085f + 0.022f * i;
                bel.push_back({0.068f, y});
                bel.push_back({0.084f, y + 0.006f});
                bel.push_back({0.084f, y + 0.014f});
            }
            bel.push_back({0.068f, 1.085f + 0.022f * n});
            put(makeTurned(bel, nu * 2), {0, 0, 0}, JOINT);
            put(makeRoundBox({0.150f, 0.135f, 0.095f}, 0.05f, k + 2), {0, 1.335f, 0}, white);
            put(makeRoundBox({0.060f, 0.075f, 0.02f}, 0.014f, k), {-0.068f, 1.365f, 0.088f}, ACC);
            put(makeRoundBox({0.060f, 0.075f, 0.02f}, 0.014f, k), {0.068f, 1.365f, 0.088f}, ACC);
            put(makeTorus(0.026f, 0.008f, nu * 2, nu / 2), {0, 1.26f, 0.095f}, METAL,
                toMat(axisAngle({1, 0, 0}, float(M_PI) / 2)));
            put(makeRoundBox({0.085f, 0.10f, 0.035f}, 0.02f, k), {0, 1.34f, -0.105f}, JOINT);
            for (float x : {-0.045f, 0.045f})
                put(makeTurned({{0.022f, 0}, {0.026f, -0.012f}, {0.026f, -0.045f}, {0.016f, -0.03f}}, nu),
                    {x, 1.235f, -0.115f}, METAL);
            for (float x : {-0.17f, 0.17f}) put(makeSphere(0.05f, nu * 2, nu), {x, 1.45f, 0}, JOINT);
            put(makeTurned({{0.045f, 0}, {0.038f, 0.05f}, {0.042f, 0.065f}}, nu), {0, 1.46f, 0}, JOINT);
            break;
        }
        case HEAD:
            if (head) {
                put(*head, {0, 1.665f, 0.02f}, white);
                put(makeTurned({{0.036f, 0}, {0.036f, 0.05f}}, nu), {0, 1.53f, 0}, JOINT);
            } else {
                put(makeRoundBox({0.085f, 0.105f, 0.095f}, 0.05f, k + 2), {0, 1.665f, 0}, white);
                put(makeRoundBox({0.070f, 0.030f, 0.02f}, 0.016f, k), {0, 1.685f, 0.088f}, DARK);
                put(makeTurned({{0.036f, 0}, {0.036f, 0.04f}}, nu), {0, 1.53f, 0}, JOINT);
                for (float x : {-1.f, 1.f}) {
                    put(makeTurned({{0.035f, -0.012f}, {0.035f, 0.008f}, {0.022f, 0.016f}}, nu), {x * 0.09f, 1.67f, 0},
                        ACC, x > 0 ? toMat(axisAngle({0, 0, 1}, -float(M_PI) / 2)) : lieX);
                    put(makeCapsule(0.004f, 0.05f, nu / 2, q + 1), {x * 0.10f, 1.75f, -0.01f}, METAL);
                }
            }
            break;
        case ARM_UL:
        case ARM_UR:
            put(makeSphere(0.056f, nu * 2, nu), {s * 0.225f, 1.45f, 0}, white);
            limb({s * 0.225f, 1.45f, 0}, 0.28f, 0.048f, 0.042f, 0.045f);
            gears({s * 0.225f, 1.17f, 0}, 0.040f, 0.030f);
            break;
        case ARM_LL:
        case ARM_LR:
            drum({s * 0.225f, 1.17f, 0}, 0.034f, 0.022f);
            limb({s * 0.225f, 1.17f, 0}, 0.265f, 0.046f, 0.032f, 0.035f);
            bolts({s * 0.225f, 1.115f, 0}, 0.040f, 8, I, 0.005f);
            break;
        case HAND_L:
        case HAND_R: {
            put(makeSphere(0.026f, nu, nu / 2), {s * 0.225f, 0.905f, 0}, JOINT);
            put(makeRoundBox({0.016f, 0.042f, 0.040f}, 0.012f, k), {s * 0.225f, 0.845f, 0}, white);
            for (int f = 0; f < 4; f++) {
                put(makeCapsule(0.0088f, 0.020f, nu / 2, q + 1), {s * 0.225f, 0.785f, -0.030f + 0.020f * f}, JOINT);
                put(makeCapsule(0.0082f, 0.016f, nu / 2, q + 1), {s * 0.217f, 0.750f, -0.030f + 0.020f * f}, JOINT,
                    toMat(axisAngle({0, 0, 1}, s * 0.35f)));
            }
            put(makeCapsule(0.0095f, 0.022f, nu / 2, q + 1), {s * 0.215f, 0.835f, 0.052f}, JOINT,
                toMat(axisAngle({1, 0, 0}, -0.6f)));
            break;
        }
        case LEG_UL:
        case LEG_UR:
            limb({s * 0.10f, 0.95f, 0}, 0.43f, 0.072f, 0.056f, 0.055f);
            gears({s * 0.10f, 0.52f, 0}, 0.052f, 0.040f);
            bolts({s * 0.10f, 0.875f, 0}, 0.063f, 10, I, 0.006f);
            break;
        case LEG_LL:
        case LEG_LR:
            drum({s * 0.10f, 0.52f, 0}, 0.045f, 0.031f);
            limb({s * 0.10f, 0.52f, 0}, 0.42f, 0.060f, 0.040f, 0.050f);
            put(makeRoundBox({0.032f, 0.045f, 0.012f}, 0.01f, k), {s * 0.10f, 0.52f, 0.050f}, ACC);
            break;
        default:
            drum({s * 0.10f, 0.10f, 0}, 0.034f, 0.036f);
            put(makeRoundBox({0.046f, 0.028f, 0.115f}, 0.02f, k), {s * 0.10f, 0.046f, 0.045f}, white);
            put(makeRoundBox({0.050f, 0.012f, 0.120f}, 0.008f, k), {s * 0.10f, 0.014f, 0.045f}, JOINT);
            put(makeRoundBox({0.034f, 0.02f, 0.03f}, 0.012f, k), {s * 0.10f, 0.074f, 0.085f}, ACC);
            break;
    }
    return m;
}

// ---- courtyard ----
// Two storeys of round-arched arcades around an open court. hx, hz: half size of the court between the columns.
inline Mesh makeCourtyard(float hx, float hz, int q = 2, bool detail = true) {  // detail: windows and roof tiles
    Mesh m;
    const vec3 STONE(0.56f, 0.50f, 0.41f), PALE(0.70f, 0.65f, 0.56f), WALL(0.60f, 0.47f, 0.35f),
        FLOOR(0.33f, 0.29f, 0.25f), ROOF(0.42f, 0.17f, 0.10f);
    const float bay = 2.4f, H1 = 4.6f, H2 = 4.0f, T = 0.35f, walk = 2.6f;
    const int nu = 16 * q, na = 8 * q;
    auto put = [&](const Mesh& a, vec3 at, vec3 col, const mat3& R = mat3()) { append(m, a, at, R, &col); };
    auto column = [&](vec3 at, float h, const mat3& R) {
        put(makeBox({0.36f, 0.10f, 0.36f}), at + vec3(0, 0.10f, 0), PALE, R);
        Poly p = {{0.33f, 0.20f}, {0.34f, 0.24f}, {0.33f, 0.29f}, {0.27f, 0.31f}, {0.26f, 0.35f}, {0.29f, 0.38f},
            {0.28f, 0.42f}, {0.24f, 0.44f}};
        for (int i = 0; i <= 6; i++) {
            float t = i / 6.f;
            p.push_back({0.235f - 0.035f * t * t, 0.48f + (h - 0.98f) * t});
        }
        for (auto e : Poly{{0.23f, h - 0.48f}, {0.23f, h - 0.45f}, {0.20f, h - 0.43f}, {0.21f, h - 0.36f},
                 {0.25f, h - 0.28f}, {0.32f, h - 0.22f}, {0.34f, h - 0.18f}})
            p.push_back(e);
        put(makeTurned(p, nu), at, STONE);
        put(makeBox({0.38f, 0.09f, 0.38f}), at + vec3(0, h - 0.09f, 0), PALE, R);
    };
    auto side = [&](vec3 o, vec3 dir, float len, bool corners) {  // arcade wall running along dir, court on its left
        int n = std::max(1, int(std::lround(len / bay)));
        float b = len / n;
        vec3 out = cross(dir, vec3(0, 1, 0));
        mat3 R(dir, vec3(0, 1, 0), out);
        for (int fl = 0; fl < 2; fl++) {
            float y0 = fl ? H1 : 0, H = fl ? H2 : H1, spring = fl ? 2.3f : 2.7f, r = b * 0.5f - 0.24f;
            for (int i = 0; i < n; i++) {
                vec3 mid = o + dir * (b * (i + 0.5f));
                Poly p = {{-b / 2, 0}, {-r, 0}};
                for (int k = 1; k < na; k++) {
                    float a = float(M_PI) * (1 - float(k) / na);
                    p.push_back({r * std::cos(a), r * std::sin(a)});
                }
                p.push_back({r, 0});
                p.push_back({b / 2, 0});
                p.push_back({b / 2, H - spring - 0.35f});
                p.push_back({-b / 2, H - spring - 0.35f});
                put(makeExtrude(p, T * 0.7f), mid + vec3(0, y0 + spring, 0), WALL, R);
                Poly ring;
                for (int k = 0; k <= na; k++) {
                    float a = float(M_PI) * k / na;
                    ring.push_back({(r + 0.13f) * std::cos(a), (r + 0.13f) * std::sin(a)});
                }
                for (int k = na; k >= 0; k--) {
                    float a = float(M_PI) * k / na;
                    ring.push_back({(r - 0.03f) * std::cos(a), (r - 0.03f) * std::sin(a)});
                }
                put(makeExtrude(ring, T * 0.7f + 0.05f), mid + vec3(0, y0 + spring, 0), PALE, R);
                if (fl) {  // balustrade
                    put(makeBox({b / 2 - 0.2f, 0.05f, 0.11f}), mid + vec3(0, y0 + 0.05f, 0), PALE, R);
                    put(makeBox({b / 2 - 0.2f, 0.06f, 0.13f}), mid + vec3(0, y0 + 0.92f, 0), PALE, R);
                    int nb = 7;
                    for (int k = 0; k < nb; k++)
                        put(makeTurned({{0.055f, 0.10f}, {0.055f, 0.14f}, {0.035f, 0.17f}, {0.070f, 0.30f},
                                           {0.074f, 0.36f}, {0.050f, 0.50f}, {0.030f, 0.64f}, {0.030f, 0.70f},
                                           {0.055f, 0.74f}, {0.055f, 0.86f}},
                                nu / 2),
                            mid + dir * ((k - (nb - 1) * 0.5f) * (b - 0.75f) / nb) + vec3(0, y0, 0), STONE);
                }
            }
            for (int i = corners ? 0 : 1; i <= (corners ? n : n - 1); i++)
                column(o + dir * (b * i) + vec3(0, y0, 0), spring, R);
            put(makeBox({len / 2 + T, 0.175f, T}), o + dir * (len / 2) + vec3(0, y0 + H - 0.175f, 0), STONE, R);
            put(makeBox({len / 2 + T + 0.12f, 0.06f, T + 0.12f}), o + dir * (len / 2) + vec3(0, y0 + H - 0.05f, 0),
                PALE, R);
            // walkway ceiling / floor and back wall
            if (!fl)
                put(makeBox({len / 2 + walk, 0.12f, walk / 2}),
                    o + dir * (len / 2) + out * (walk / 2) + vec3(0, H1 - 0.125f, 0), FLOOR, R);
        }
        put(makeBox({len / 2 + walk, (H1 + H2) / 2, 0.15f}),
            o + dir * (len / 2) + out * walk + vec3(0, (H1 + H2) / 2, 0), WALL, R);
        // the street side: base, bands, corner strips, windows with shutters and a door in the short sides
        float full = len / 2 + walk + 0.15f, df = walk + 0.15f;
        auto on = [&](float a, float y, float d) { return o + dir * a + out * d + vec3(0, y, 0); };
        put(makeBox({full + 0.06f, 0.35f, 0.06f}), on(len / 2, 0.35f, df), STONE, R);
        put(makeBox({full + 0.07f, 0.10f, 0.07f}), on(len / 2, H1, df), PALE, R);
        put(makeBox({full + 0.16f, 0.14f, 0.16f}), on(len / 2, H1 + H2 - 0.14f, df), PALE, R);
        for (float a : {-walk + 0.2f, len + walk - 0.2f})
            put(makeBox({0.32f, (H1 + H2) / 2, 0.05f}), on(a, (H1 + H2) / 2, df), PALE, R);
        int nw = 2 * int((len + 2 * walk) / 5.2f) + 1;
        const vec3 PANE(0.05f, 0.08f, 0.12f), SHUT(0.09f, 0.22f, 0.19f);
        for (int i = 0; i < nw; i++)
            for (int fl = 0; fl < 2; fl++) {
                float a = len / 2 + (i - (nw - 1) * 0.5f) * (len + 2 * walk - 1.2f) / nw, y = fl ? H1 + 1.95f : 2.35f;
                if (!fl && corners && i == nw / 2) {
                    put(makeBox({0.95f, 1.60f, 0.07f}), on(a, 1.60f, df), PALE, R);
                    put(makeBox({0.75f, 1.45f, 0.10f}), on(a, 1.45f, df), {0.22f, 0.10f, 0.05f}, R);
                    put(makeBox({1.15f, 0.08f, 0.20f}), on(a, 3.28f, df), PALE, R);
                    continue;
                }
                if (!detail) continue;
                put(makeBox({0.48f, 0.85f, 0.03f}), on(a, y, df), PANE, R);
                for (float k : {-1.f, 1.f}) {
                    put(makeBox({0.06f, 0.85f, 0.07f}), on(a + k * 0.53f, y, df), PALE, R);
                    put(makeBox({0.24f, 0.85f, 0.045f}), on(a + k * 0.86f, y, df), SHUT, R);
                }
                put(makeBox({0.60f, 0.07f, 0.08f}), on(a, y + 0.92f, df), PALE, R);
                put(makeBox({0.70f, 0.06f, 0.14f}), on(a, y - 0.91f, df), PALE, R);
                put(makeBox({0.025f, 0.85f, 0.045f}), on(a, y, df), PALE, R);
                put(makeBox({0.48f, 0.025f, 0.045f}), on(a, y + 0.25f, df), PALE, R);
            }
        // roof with a ridge over the walkway; its ends are cut diagonally so that the four sides meet at the corners
        const float dI = -0.45f, dR = walk / 2, dO = walk + 0.65f, yE = H1 + H2 + 0.08f, yR = yE + 0.95f, th = 0.12f;
        const float D[6] = {dI, dR, dO, dO, dR, dI}, Y[6] = {yE, yR, yE, yE - th, yR - th, yE - th};
        Mesh g;
        for (int e = 0; e < 2; e++)
            for (int k = 0; k < 6; k++) g.v.push_back(on(e ? len + D[k] : -D[k], Y[k], D[k]));
        auto quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
            g.t.push_back({a, b, c});
            g.t.push_back({a, c, d});
        };
        for (uint32_t k = 0; k < 6; k++) {
            uint32_t n = (k + 1) % 6;
            quad(k, k + 6, n + 6, n);
        }
        quad(0, 1, 4, 5);
        quad(1, 2, 3, 4);
        quad(6, 11, 10, 7);
        quad(7, 10, 9, 8);
        float vol = 0;
        for (Tri t : g.t) vol += dot(g.v[t.a] - g.v[0], cross(g.v[t.b] - g.v[0], g.v[t.c] - g.v[0]));
        if (vol < 0)
            for (Tri& t : g.t) std::swap(t.b, t.c);
        put(g, vec3(0.f), ROOF);
        put(makeBox({len / 2 + dR, 0.05f, 0.09f}), on(len / 2, yR + 0.02f, dR), ROOF * 0.8f, R);
        float step = q > 1 ? 0.45f : 0.9f;
        int nr = int((len + 2 * dO) / step);
        for (int i = 0; i <= nr && detail; i++)
            for (int sd = 0; sd < 2; sd++) {  // rows of round tiles
                float a = len / 2 + (i - nr * 0.5f) * step, far = std::max(-a, a - len),
                      d0 = std::max(sd ? dR : dI, far), d1 = sd ? dO : dR;
                if (d1 - d0 < 0.15f) continue;
                auto h = [&](float d) { return yR - (yR - yE) * (sd ? (d - dR) / (dO - dR) : (dR - d) / (dR - dI)); };
                vec3 A = on(a, h(d0), d0), B = on(a, h(d1), d1), w = normalize(B - A), up = cross(w, dir);
                if (up.y < 0) up = -up;
                put(makeTurned({{0.055f, 0.f}, {0.055f, length(B - A)}}, q > 1 ? 8 : 4), A,
                    ROOF * (0.85f + 0.3f * float((i * 7 + sd * 3) % 5) / 5), mat3(cross(w, up), w, up));
            }
    };
    side({-hx, 0, hz}, {1, 0, 0}, 2 * hx, true);
    side({hx, 0, -hz}, {-1, 0, 0}, 2 * hx, true);
    side({hx, 0, hz}, {0, 0, -1}, 2 * hz, false);
    side({-hx, 0, -hz}, {0, 0, 1}, 2 * hz, false);
    return m;
}
