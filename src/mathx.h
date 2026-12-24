// Small float math library for the reference simulator.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cfloat>

struct vec3 {
    float x = 0, y = 0, z = 0;
    vec3() = default;

    vec3(float a, float b, float c) : x(a), y(b), z(c) {}

    explicit vec3(float a) : x(a), y(a), z(a) {}

    float& operator[](int i) { return (&x)[i]; }

    float operator[](int i) const { return (&x)[i]; }
};

inline vec3 operator+(vec3 a, vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

inline vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

inline vec3 operator*(vec3 a, vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }

inline vec3 operator*(vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }

inline vec3 operator*(float s, vec3 a) { return a * s; }

inline vec3 operator/(vec3 a, float s) { return a * (1.0f / s); }

inline vec3 operator-(vec3 a) { return {-a.x, -a.y, -a.z}; }

inline vec3& operator+=(vec3& a, vec3 b) {
    a = a + b;
    return a;
}

inline vec3& operator-=(vec3& a, vec3 b) {
    a = a - b;
    return a;
}

inline vec3& operator*=(vec3& a, float s) {
    a = a * s;
    return a;
}

inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline vec3 cross(vec3 a, vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

inline float length2(vec3 a) { return dot(a, a); }

inline float length(vec3 a) { return std::sqrt(dot(a, a)); }

inline vec3 normalize(vec3 a) {
    float l = length(a);
    return l > 1e-20f ? a / l : vec3(0, 1, 0);
}

inline vec3 vmin(vec3 a, vec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }

inline vec3 vmax(vec3 a, vec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

inline vec3 vabs(vec3 a) { return {std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)}; }

inline float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }

// Any orthonormal tangent for n.
inline void basis(vec3 n, vec3& t1, vec3& t2) {
    float s = n.z >= 0 ? 1.0f : -1.0f, a = -1.0f / (s + n.z), b = n.x * n.y * a;
    t1 = {1.0f + s * n.x * n.x * a, s * b, -s * n.x};
    t2 = {b, s + n.y * n.y * a, -n.y};
}

struct mat3 {
    vec3 c[3];  // columns

    mat3() {
        c[0] = {1, 0, 0};
        c[1] = {0, 1, 0};
        c[2] = {0, 0, 1};
    }

    mat3(vec3 a, vec3 b, vec3 d) {
        c[0] = a;
        c[1] = b;
        c[2] = d;
    }
};

inline vec3 operator*(const mat3& m, vec3 v) { return m.c[0] * v.x + m.c[1] * v.y + m.c[2] * v.z; }

inline vec3 mulT(const mat3& m, vec3 v) { return {dot(m.c[0], v), dot(m.c[1], v), dot(m.c[2], v)}; }

inline mat3 operator*(const mat3& a, const mat3& b) { return {a * b.c[0], a * b.c[1], a * b.c[2]}; }

inline mat3 transpose(const mat3& m) {
    return {{m.c[0].x, m.c[1].x, m.c[2].x}, {m.c[0].y, m.c[1].y, m.c[2].y}, {m.c[0].z, m.c[1].z, m.c[2].z}};
}

struct quat {
    float x = 0, y = 0, z = 0, w = 1;
};

inline quat operator*(quat a, quat b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

inline quat qnormalize(quat q) {
    float l = 1.0f / std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return {q.x * l, q.y * l, q.z * l, q.w * l};
}

inline quat axisAngle(vec3 a, float ang) {
    float s = std::sin(ang * 0.5f);
    a = normalize(a);
    return {a.x * s, a.y * s, a.z * s, std::cos(ang * 0.5f)};
}

inline mat3 toMat(quat q) {
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z, xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z,
          wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    return {{1 - 2 * (yy + zz), 2 * (xy + wz), 2 * (xz - wy)}, {2 * (xy - wz), 1 - 2 * (xx + zz), 2 * (yz + wx)},
        {2 * (xz + wy), 2 * (yz - wx), 1 - 2 * (xx + yy)}};
}

inline quat fromMat(const mat3& m) {
    float t = m.c[0].x + m.c[1].y + m.c[2].z;
    quat q;
    if (t > 0) {
        float s = std::sqrt(t + 1) * 2;
        q = {(m.c[1].z - m.c[2].y) / s, (m.c[2].x - m.c[0].z) / s, (m.c[0].y - m.c[1].x) / s, 0.25f * s};
    } else if (m.c[0].x > m.c[1].y && m.c[0].x > m.c[2].z) {
        float s = std::sqrt(1 + m.c[0].x - m.c[1].y - m.c[2].z) * 2;
        q = {0.25f * s, (m.c[1].x + m.c[0].y) / s, (m.c[2].x + m.c[0].z) / s, (m.c[1].z - m.c[2].y) / s};
    } else if (m.c[1].y > m.c[2].z) {
        float s = std::sqrt(1 + m.c[1].y - m.c[0].x - m.c[2].z) * 2;
        q = {(m.c[1].x + m.c[0].y) / s, 0.25f * s, (m.c[2].y + m.c[1].z) / s, (m.c[2].x - m.c[0].z) / s};
    } else {
        float s = std::sqrt(1 + m.c[2].z - m.c[0].x - m.c[1].y) * 2;
        q = {(m.c[2].x + m.c[0].z) / s, (m.c[2].y + m.c[1].z) / s, 0.25f * s, (m.c[0].y - m.c[1].x) / s};
    }
    return qnormalize(q);
}

inline quat integrate(quat q, vec3 w, float h) {
    float a = length(w) * h;
    quat d = a > 1e-9f ? axisAngle(w, a) : quat{w.x * h * 0.5f, w.y * h * 0.5f, w.z * h * 0.5f, 1};
    return qnormalize(d * q);
}

struct AABB {
    vec3 lo = vec3(FLT_MAX), hi = vec3(-FLT_MAX);

    void grow(vec3 p) {
        lo = vmin(lo, p);
        hi = vmax(hi, p);
    }

    void grow(const AABB& b) {
        lo = vmin(lo, b.lo);
        hi = vmax(hi, b.hi);
    }

    vec3 center() const { return (lo + hi) * 0.5f; }

    vec3 ext() const { return hi - lo; }

    float area() const {
        vec3 e = ext();
        return e.x < 0 ? 0 : 2 * (e.x * e.y + e.y * e.z + e.z * e.x);
    }

    bool overlaps(const AABB& b) const {
        return lo.x <= b.hi.x && hi.x >= b.lo.x && lo.y <= b.hi.y && hi.y >= b.lo.y && lo.z <= b.hi.z && hi.z >= b.lo.z;
    }
};

struct Rng {  // PCG32
    uint64_t s = 0x853c49e6748fea9bULL;

    explicit Rng(uint64_t seed = 1) {
        s = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        next();
    }

    uint32_t next() {
        uint64_t o = s;
        s = o * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t x = uint32_t(((o >> 18u) ^ o) >> 27u), r = uint32_t(o >> 59u);
        return (x >> r) | (x << ((32 - r) & 31));
    }

    float f() { return (next() >> 8) * (1.0f / 16777216.0f); }

    float range(float a, float b) { return a + (b - a) * f(); }
};
