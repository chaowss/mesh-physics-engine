// Triangle meshes, BVH, closest point, procedural shapes.
#pragma once
#include <array>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "mathx.h"

struct Tri {
    uint32_t a, b, c;
};

struct Mesh {
    std::vector<vec3> v;
    std::vector<Tri> t;
    std::vector<uint32_t> c;  // vertex colours (RGBA8, linear); empty = white
};

inline uint32_t rgb8(vec3 c, float tint = 1) {
    auto q = [](float f) { return uint32_t(clampf(f, 0, 1) * 255 + 0.5f); };
    return q(c.x) | q(c.y) << 8 | q(c.z) << 16 | q(tint) << 24;
}  // tint: how much of the body's colour applies

struct RayHit {
    float t = FLT_MAX;
    int tri = -1;
};

struct BVH {
    struct Node {
        vec3 lo;
        uint32_t left;
        vec3 hi;
        uint32_t count;
    };  // count==0: inner, children left,left+1

    std::vector<Node> nodes;
    std::vector<uint32_t> idx;
    std::vector<vec3> p0, e1, e2, fn;  // triangle order = idx order

    void build(const Mesh& m) {
        size_t n = m.t.size();
        idx.resize(n);
        std::vector<AABB> bb(n);
        std::vector<vec3> cen(n);
        for (size_t i = 0; i < n; i++) {
            idx[i] = uint32_t(i);
            bb[i].grow(m.v[m.t[i].a]);
            bb[i].grow(m.v[m.t[i].b]);
            bb[i].grow(m.v[m.t[i].c]);
            cen[i] = bb[i].center();
        }
        nodes.clear();
        nodes.reserve(2 * n + 2);
        nodes.push_back({});
        split(0, 0, uint32_t(n), bb, cen);
        p0.resize(n);
        e1.resize(n);
        e2.resize(n);
        fn.resize(n);
        for (size_t i = 0; i < n; i++) {
            const Tri& t = m.t[idx[i]];
            p0[i] = m.v[t.a];
            e1[i] = m.v[t.b] - p0[i];
            e2[i] = m.v[t.c] - p0[i];
            fn[i] = normalize(cross(e1[i], e2[i]));
        }
    }

    void split(uint32_t ni, uint32_t b, uint32_t e, std::vector<AABB>& bb, std::vector<vec3>& cen) {
        AABB box, cb;
        for (uint32_t i = b; i < e; i++) {
            box.grow(bb[idx[i]]);
            cb.grow(cen[idx[i]]);
        }
        nodes[ni].lo = box.lo;
        nodes[ni].hi = box.hi;
        uint32_t n = e - b;
        if (n <= 4) {
            nodes[ni].left = b;
            nodes[ni].count = n;
            return;
        }
        const int NB = 16;
        float best = FLT_MAX;
        int bax = -1, bbin = 0;
        for (int ax = 0; ax < 3; ax++) {
            float lo = cb.lo[ax], ex = cb.hi[ax] - lo;
            if (ex < 1e-12f) continue;
            AABB bins[NB];
            int cnt[NB] = {};
            for (uint32_t i = b; i < e; i++) {
                int k = std::min(NB - 1, int((cen[idx[i]][ax] - lo) / ex * NB));
                bins[k].grow(bb[idx[i]]);
                cnt[k]++;
            }
            AABB r[NB];
            int rc[NB];
            AABB acc;
            int c = 0;
            for (int k = NB - 1; k > 0; k--) {
                acc.grow(bins[k]);
                c += cnt[k];
                r[k] = acc;
                rc[k] = c;
            }
            acc = AABB();
            c = 0;
            for (int k = 0; k < NB - 1; k++) {
                acc.grow(bins[k]);
                c += cnt[k];
                if (!c || !rc[k + 1]) continue;
                float cost = acc.area() * c + r[k + 1].area() * rc[k + 1];
                if (cost < best) {
                    best = cost;
                    bax = ax;
                    bbin = k;
                }
            }
        }
        uint32_t mid;
        if (bax < 0)
            mid = (b + e) / 2;
        else {
            float lo = cb.lo[bax], ex = cb.hi[bax] - lo;
            auto it = std::partition(idx.begin() + b, idx.begin() + e,
                [&](uint32_t i) { return std::min(NB - 1, int((cen[i][bax] - lo) / ex * NB)) <= bbin; });
            mid = uint32_t(it - idx.begin());
            if (mid == b || mid == e) mid = (b + e) / 2;
        }
        uint32_t l = uint32_t(nodes.size());
        nodes.push_back({});
        nodes.push_back({});
        nodes[ni].left = l;
        nodes[ni].count = 0;
        split(l, b, mid, bb, cen);
        split(l + 1, mid, e, bb, cen);
    }

    static float slab(const Node& n, vec3 o, vec3 id, float tmax) {
        float t0 = 0, t1 = tmax;
        for (int a = 0; a < 3; a++) {
            float x = (n.lo[a] - o[a]) * id[a], y = (n.hi[a] - o[a]) * id[a];
            t0 = std::max(t0, std::min(x, y));
            t1 = std::min(t1, std::max(x, y));
        }
        return t0 <= t1 ? t0 : FLT_MAX;
    }

    // Closest hit in (0,tmax). cullBack: only triangles whose front side faces the ray origin.
    bool trace(vec3 o, vec3 d, float tmax, bool cullBack, RayHit& hit) const {
        if (nodes.empty() || p0.empty()) return false;
        vec3 id(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
        uint32_t st[64];
        int sp = 0;
        st[sp++] = 0;
        float best = std::min(tmax, hit.t);
        bool any = false;
        while (sp) {
            const Node& n = nodes[st[--sp]];
            if (slab(n, o, id, best) == FLT_MAX) continue;
            if (n.count) {
                for (uint32_t i = n.left; i < n.left + n.count; i++) {
                    vec3 P = cross(d, e2[i]);
                    float det = dot(e1[i], P);
                    if (cullBack ? det < 1e-14f : std::fabs(det) < 1e-14f) continue;
                    float inv = 1 / det;
                    vec3 T = o - p0[i];
                    float u = dot(T, P) * inv;
                    if (u < -1e-6f || u > 1 + 1e-6f) continue;
                    vec3 Q = cross(T, e1[i]);
                    float w = dot(d, Q) * inv;
                    if (w < -1e-6f || u + w > 1 + 1e-6f) continue;
                    float t = dot(e2[i], Q) * inv;
                    if (t > 0 && t < best) {
                        best = t;
                        hit.t = t;
                        hit.tri = int(i);
                        any = true;
                    }
                }
            } else {
                float a = slab(nodes[n.left], o, id, best), b = slab(nodes[n.left + 1], o, id, best);
                if (a < b) {
                    if (b < FLT_MAX) st[sp++] = n.left + 1;
                    st[sp++] = n.left;
                } else {
                    if (a < FLT_MAX) st[sp++] = n.left;
                    if (b < FLT_MAX) st[sp++] = n.left + 1;
                }
            }
        }
        return any;
    }

    static vec3 closestTri(vec3 p, vec3 a, vec3 ab, vec3 ac) {
        vec3 ap = p - a;
        float d1 = dot(ab, ap), d2 = dot(ac, ap);
        if (d1 <= 0 && d2 <= 0) return a;
        vec3 bp = ap - ab;
        float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0 && d4 <= d3) return a + ab;
        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
        vec3 cp = ap - ac;
        float d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d6 >= 0 && d5 <= d6) return a + ac;
        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
        float va = d3 * d6 - d5 * d4;
        if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
            return a + ab + (ac - ab) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
        float den = 1 / (va + vb + vc);
        return a + ab * (vb * den) + ac * (vc * den);
    }

    static float boxDist2(const Node& n, vec3 p) {
        vec3 d = vmax(vmax(n.lo - p, p - n.hi), vec3(0.0f));
        return length2(d);
    }

    float dist(vec3 p, float maxD = FLT_MAX) const {
        float best = maxD < 1e18f ? maxD * maxD : FLT_MAX;
        uint32_t st[64];
        int sp = 0;
        st[sp++] = 0;
        while (sp) {
            const Node& n = nodes[st[--sp]];
            if (boxDist2(n, p) >= best) continue;
            if (n.count) {
                for (uint32_t i = n.left; i < n.left + n.count; i++)
                    best = std::min(best, length2(closestTri(p, p0[i], e1[i], e2[i]) - p));
            } else {
                float a = boxDist2(nodes[n.left], p), b = boxDist2(nodes[n.left + 1], p);
                if (a < b) {
                    st[sp++] = n.left + 1;
                    st[sp++] = n.left;
                } else {
                    st[sp++] = n.left;
                    st[sp++] = n.left + 1;
                }
            }
        }
        return std::sqrt(best);
    }
};

inline void addQuad(Mesh& m, vec3 a, vec3 b, vec3 c, vec3 d) {
    uint32_t o = uint32_t(m.v.size());
    m.v.push_back(a);
    m.v.push_back(b);
    m.v.push_back(c);
    m.v.push_back(d);
    m.t.push_back({o, o + 1, o + 2});
    m.t.push_back({o, o + 2, o + 3});
}

inline Mesh makeBox(vec3 h) {
    Mesh m;
    for (int ax = 0; ax < 3; ax++)
        for (int s = -1; s <= 1; s += 2) {
            vec3 n(0.f), u(0.f), w(0.f);
            n[ax] = float(s) * h[ax];
            u[(ax + 1) % 3] = h[(ax + 1) % 3];
            w[(ax + 2) % 3] = h[(ax + 2) % 3];
            if (s > 0)
                addQuad(m, n - u - w, n + u - w, n + u + w, n - u + w);
            else
                addQuad(m, n - u - w, n - u + w, n + u + w, n + u - w);
        }
    return m;
}

inline Mesh makeTorus(float R, float r, int nu, int nv) {
    Mesh m;
    for (int i = 0; i < nu; i++)
        for (int j = 0; j < nv; j++) {
            float a = 2 * float(M_PI) * i / nu, b = 2 * float(M_PI) * j / nv;
            m.v.push_back({(R + r * std::cos(b)) * std::cos(a), r * std::sin(b), (R + r * std::cos(b)) * std::sin(a)});
        }
    for (uint32_t i = 0; i < uint32_t(nu); i++)
        for (uint32_t j = 0; j < uint32_t(nv); j++) {
            uint32_t i1 = (i + 1) % nu, j1 = (j + 1) % nv;
            uint32_t a = i * nv + j, b = i1 * nv + j, c = i1 * nv + j1, d = i * nv + j1;
            m.t.push_back({a, d, c});
            m.t.push_back({a, c, b});
        }
    return m;
}

inline Mesh makeSphere(float r, int nu, int nv) {
    Mesh m;
    for (int j = 0; j <= nv; j++)
        for (int i = 0; i < nu; i++) {
            float a = 2 * float(M_PI) * i / nu, b = float(M_PI) * j / nv;
            m.v.push_back({r * std::sin(b) * std::cos(a), r * std::cos(b), r * std::sin(b) * std::sin(a)});
        }
    for (uint32_t j = 0; j < uint32_t(nv); j++)
        for (uint32_t i = 0; i < uint32_t(nu); i++) {
            uint32_t i1 = (i + 1) % nu, a = j * nu + i, b = j * nu + i1, c = (j + 1) * nu + i1, d = (j + 1) * nu + i;
            if (j) m.t.push_back({a, b, c});
            if (j + 1 < uint32_t(nv)) m.t.push_back({a, c, d});
        }
    return m;
}

// Surface of revolution of a closed profile (x = radius, y = height).
inline Mesh makeLathe(std::vector<std::pair<float, float>> prof, int nu) {
    Mesh m;
    uint32_t n = uint32_t(prof.size());
    float area = 0;
    for (uint32_t i = 0; i < n; i++) {
        auto a = prof[i], b = prof[(i + 1) % n];
        area += a.first * b.second - b.first * a.second;
    }
    if (area < 0) std::reverse(prof.begin(), prof.end());
    for (int i = 0; i < nu; i++) {
        float a = 2 * float(M_PI) * i / nu;
        for (auto& p : prof) m.v.push_back({p.first * std::cos(a), p.second, p.first * std::sin(a)});
    }
    for (uint32_t i = 0; i < uint32_t(nu); i++)
        for (uint32_t j = 0; j < n; j++) {
            uint32_t i1 = (i + 1) % nu, j1 = (j + 1) % n, a = i * n + j, b = i1 * n + j, c = i1 * n + j1,
                     d = i * n + j1;
            if (prof[j].first < 1e-6f && prof[j1].first < 1e-6f) continue;
            if (prof[j].first >= 1e-6f || true) m.t.push_back({a, d, c});
            m.t.push_back({a, c, b});
        }
    return m;
}

inline void append(
    Mesh& a, const Mesh& b, vec3 off = vec3(0.f), const mat3& R = mat3(), const vec3* color = nullptr, float tint = 1) {
    uint32_t o = uint32_t(a.v.size());
    if (color || !b.c.empty() || !a.c.empty()) {
        a.c.resize(o, 0xFFFFFFFFu);
        if (color)
            a.c.resize(o + b.v.size(), rgb8(*color, tint));
        else if (b.c.empty())
            a.c.resize(o + b.v.size(), 0xFFFFFFFFu);
        else
            a.c.insert(a.c.end(), b.c.begin(), b.c.end());
    }
    for (vec3 p : b.v) a.v.push_back(R * p + off);
    for (Tri t : b.t) a.t.push_back({t.a + o, t.b + o, t.c + o});
}

// Merge equal positions, drop degenerate triangles.
inline Mesh weld(const Mesh& in, float eps) {
    Mesh m;
    std::map<std::array<int64_t, 3>, uint32_t> mp;
    std::vector<uint32_t> r(in.v.size());
    for (size_t i = 0; i < in.v.size(); i++) {
        std::array<int64_t, 3> k{
            std::llround(in.v[i].x / eps), std::llround(in.v[i].y / eps), std::llround(in.v[i].z / eps)};
        auto it = mp.find(k);
        if (it == mp.end()) {
            r[i] = uint32_t(m.v.size());
            mp[k] = r[i];
            m.v.push_back(in.v[i]);
            if (!in.c.empty()) m.c.push_back(in.c[i]);
        } else
            r[i] = it->second;
    }
    for (Tri t : in.t) {
        Tri q{r[t.a], r[t.b], r[t.c]};
        if (q.a == q.b || q.b == q.c || q.a == q.c) continue;
        if (length2(cross(m.v[q.b] - m.v[q.a], m.v[q.c] - m.v[q.a])) < 1e-24f) continue;
        m.t.push_back(q);
    }
    return m;
}

bool loadModel(const std::string& path, Mesh& out, std::string& note,
    Mesh* asIs = nullptr);              // import.cpp; asIs: the untouched triangles, good enough for scenery
std::vector<std::string> modelFiles();  // what lies in the folder "models" next to the program or one level up
