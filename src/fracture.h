// Cuts closed meshes into Voronoi pieces. Every cut is closed with a flat cap, so the pieces are solid again.
#pragma once
#include "models.h"

// Joins a hole into the outline around it with a bridge to a vertex that can see it, so that one ear clipping pass
// covers both.
inline void bridgeHole(Poly& out, std::vector<uint32_t>& oi, const Poly& hole, const std::vector<uint32_t>& hi) {
    size_t m = 0;
    for (size_t i = 1; i < hole.size(); i++)
        if (hole[i].first > hole[m].first) m = i;
    auto M = hole[m];
    float best = FLT_MAX;
    size_t pick = 0, n = out.size();
    std::pair<float, float> I;
    for (size_t i = 0; i < n; i++) {  // nearest edge to the right of the hole's rightmost point
        auto a = out[i], b = out[(i + 1) % n];
        if ((a.second > M.second) == (b.second > M.second)) continue;
        float x = a.first + (M.second - a.second) / (b.second - a.second) * (b.first - a.first);
        if (x >= M.first && x < best) {
            best = x;
            I = {x, M.second};
            pick = a.first > b.first ? i : (i + 1) % n;
        }
    }
    if (best == FLT_MAX) {
        for (size_t i = 0; i < n; i++) {
            float d = std::hypot(out[i].first - M.first, out[i].second - M.second);
            if (d < best) {
                best = d;
                pick = i;
            }
        }
    } else {  // a vertex inside the triangle hole point, edge hit, edge end would block the view: take the one with the
              // flattest angle
        auto P = out[pick];
        auto side = [](auto a, auto b, auto c) {
            return (b.first - a.first) * (c.second - a.second) - (b.second - a.second) * (c.first - a.first);
        };
        float s = side(M, I, P) > 0 ? 1.f : -1.f, flat = FLT_MAX;
        for (size_t i = 0; i < n; i++) {
            auto q = out[i];
            if (q == P || q.first < M.first) continue;
            if (s * side(M, I, q) < 0 || s * side(I, P, q) < 0 || s * side(P, M, q) < 0) continue;
            float t = std::fabs(q.second - M.second) / std::max(q.first - M.first, 1e-12f);
            if (t < flat) {
                flat = t;
                pick = i;
            }
        }
    }
    Poly r(out.begin(), out.begin() + long(pick) + 1);
    std::vector<uint32_t> ri(oi.begin(), oi.begin() + long(pick) + 1);
    for (size_t k = 0; k <= hole.size(); k++) {
        r.push_back(hole[(m + k) % hole.size()]);
        ri.push_back(hi[(m + k) % hole.size()]);
    }
    r.insert(r.end(), out.begin() + long(pick), out.end());
    ri.insert(ri.end(), oi.begin() + long(pick), oi.end());
    out.swap(r);
    oi.swap(ri);
}

// Keeps the part of a closed mesh with dot(n, p) < d.
inline Mesh clipMesh(const Mesh& m, vec3 n, float d) {
    Mesh r;
    bool col = !m.c.empty();
    std::vector<float> s(m.v.size());
    size_t in = 0;
    for (size_t i = 0; i < s.size(); i++) {
        s[i] = dot(n, m.v[i]) - d;
        in += s[i] < 0;
    }
    if (in == s.size()) return m;
    if (!in) return r;
    std::vector<uint32_t> id(m.v.size(), ~0u);
    auto keep = [&](uint32_t i) {
        if (id[i] == ~0u) {
            id[i] = uint32_t(r.v.size());
            r.v.push_back(m.v[i]);
            if (col) r.c.push_back(m.c[i]);
        }
        return id[i];
    };
    std::unordered_map<uint64_t, uint32_t> cut;
    auto cross2 = [&](uint32_t a, uint32_t b) {
        if (a > b) std::swap(a, b);
        uint64_t k = uint64_t(a) << 32 | b;
        auto it = cut.find(k);
        if (it != cut.end()) return it->second;
        float t = s[a] / (s[a] - s[b]);
        r.v.push_back(m.v[a] + (m.v[b] - m.v[a]) * t);
        if (col) r.c.push_back(m.c[a]);
        return cut[k] = uint32_t(r.v.size()) - 1;
    };
    std::unordered_map<uint32_t, uint32_t> next;
    for (Tri t : m.t) {
        uint32_t v[3] = {t.a, t.b, t.c}, p[4];
        int k = 0;
        uint32_t leave = ~0u, enter = ~0u;
        for (int e = 0; e < 3; e++) {
            uint32_t a = v[e], b = v[(e + 1) % 3];
            bool ia = s[a] < 0, ib = s[b] < 0;
            if (ia) p[k++] = keep(a);
            if (ia != ib) {
                p[k++] = cross2(a, b);
                (ia ? leave : enter) = p[k - 1];
            }
        }
        for (int e = 1; e + 1 < k; e++) r.t.push_back({p[0], p[e], p[e + 1]});
        if (leave != ~0u && enter != ~0u) next[enter] = leave;  // the cap walks each cut edge the other way
    }

    struct Loop {
        Poly p;
        std::vector<uint32_t> i;
        float area;
    };

    std::vector<Loop> outer, holes;
    vec3 t1, t2;
    basis(n, t1, t2);
    if (dot(cross(t1, t2), n) < 0) std::swap(t1, t2);
    std::unordered_map<uint32_t, bool> seen;
    for (auto& kv : next) {
        if (seen[kv.first]) continue;
        Loop L;
        uint32_t a = kv.first;
        bool closed = false;
        while (!seen[a]) {
            seen[a] = true;
            auto it = next.find(a);
            L.p.push_back({dot(r.v[a], t1), dot(r.v[a], t2)});
            L.i.push_back(a);
            if (it == next.end()) break;
            a = it->second;
            if (a == kv.first) {
                closed = true;
                break;
            }
        }
        if (!closed || L.p.size() < 3) continue;
        L.area = 0;
        for (size_t i = 0; i < L.p.size(); i++) {
            auto u = L.p[i], w = L.p[(i + 1) % L.p.size()];
            L.area += 0.5f * (u.first * w.second - w.first * u.second);
        }
        (L.area > 0 ? outer : holes).push_back(std::move(L));
    }
    auto contains = [](const Poly& p, std::pair<float, float> q) {
        bool c = false;
        for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++)
            if ((p[i].second > q.second) != (p[j].second > q.second) &&
                q.first <
                    (p[j].first - p[i].first) * (q.second - p[i].second) / (p[j].second - p[i].second) + p[i].first)
                c = !c;
        return c;
    };
    std::vector<std::vector<size_t>> own(outer.size());
    for (size_t h = 0; h < holes.size(); h++) {
        size_t b = outer.size();
        for (size_t o = 0; o < outer.size(); o++) {
            size_t in = 0;
            for (auto& q : holes[h].p) in += contains(outer[o].p, q);
            if (in * 2 > holes[h].p.size() && (b == outer.size() || outer[o].area < outer[b].area)) b = o;
        }
        if (b < outer.size())
            own[b].push_back(h);
        else {
            const Loop& L = holes[h];
            Poly back(L.p.rbegin(), L.p.rend());
            size_t n = back.size() - 1;
            for (Tri t : triangulate(back)) r.t.push_back({L.i[n - t.a], L.i[n - t.c], L.i[n - t.b]});
        }
    }  // a sliver that lies the wrong way round
    for (size_t o = 0; o < outer.size(); o++) {
        auto mx = [&](size_t h) {
            float x = -FLT_MAX;
            for (auto& q : holes[h].p) x = std::max(x, q.first);
            return x;
        };
        std::sort(own[o].begin(), own[o].end(), [&](size_t a, size_t b) { return mx(a) > mx(b); });
        for (size_t h : own[o]) bridgeHole(outer[o].p, outer[o].i, holes[h].p, holes[h].i);
        const auto& id = outer[o].i;
        for (Tri t : triangulate(outer[o].p))
            r.t.push_back({id[t.a], id[t.b],
                id[t.c]});  // caps share the rim vertices, so the piece stays closed for the next cut
    }
    return r;
}

// Fills open rims (such as the eye sockets of the monkey head) with a fan.
inline Mesh closeHoles(const Mesh& in) {
    Mesh m = weld(in, 1e-7f);
    std::unordered_map<uint64_t, int> e;
    for (Tri t : m.t)
        for (auto [a, b] : {std::pair{t.a, t.b}, {t.b, t.c}, {t.c, t.a}}) e[uint64_t(a) << 32 | b]++;
    std::unordered_map<uint32_t, uint32_t> next;
    for (auto& k : e) {
        uint32_t a = uint32_t(k.first >> 32), b = uint32_t(k.first);
        if (!e.count(uint64_t(b) << 32 | a)) next[b] = a;
    }
    while (!next.empty()) {
        uint32_t a = next.begin()->first, s = a;
        std::vector<uint32_t> l;
        while (next.count(a)) {
            uint32_t b = next[a];
            next.erase(a);
            l.push_back(a);
            a = b;
        }
        if (a != s || l.size() < 3) continue;
        vec3 c(0.f);
        for (uint32_t i : l) c += m.v[i];
        uint32_t z = uint32_t(m.v.size());
        m.v.push_back(c / float(l.size()));
        if (!m.c.empty()) m.c.push_back(uint32_t(m.c[l[0]]));
        for (size_t i = 0; i < l.size(); i++) m.t.push_back({z, l[i], l[(i + 1) % l.size()]});
    }
    return m;
}

inline std::vector<Mesh> looseParts(const Mesh& in) {  // connected parts
    Mesh m = weld(in, 1e-7f);
    std::vector<uint32_t> p(m.v.size());
    for (uint32_t i = 0; i < p.size(); i++) p[i] = i;
    auto f = [&](uint32_t a) {
        while (p[a] != a) a = p[a] = p[p[a]];
        return a;
    };
    for (Tri t : m.t) {
        p[f(t.a)] = f(t.b);
        p[f(t.b)] = f(t.c);
    }
    std::map<uint32_t, Mesh> g;
    std::vector<uint32_t> id(m.v.size(), ~0u);
    for (Tri t : m.t) {
        Mesh& q = g[f(t.a)];
        auto k = [&](uint32_t i) {
            if (id[i] == ~0u) {
                id[i] = uint32_t(q.v.size());
                q.v.push_back(m.v[i]);
                if (!m.c.empty()) q.c.push_back(m.c[i]);
            }
            return id[i];
        };
        Tri u;
        u.a = k(t.a);
        u.b = k(t.b);
        u.c = k(t.c);
        q.t.push_back(u);
    }
    std::vector<Mesh> r;
    for (auto& k : g) r.push_back(std::move(k.second));
    return r;
}

// About n pieces around random points inside the mesh. Flat things (panes, slabs) are cut straight through.
inline std::vector<Mesh> shatter(const Mesh& in, int n, uint32_t seed) {
    Mesh m = closeHoles(in);
    BVH bvh;
    bvh.build(m);
    AABB box;
    for (vec3 p : m.v) box.grow(p);
    vec3 e = box.ext(), mid = box.center();
    float big = std::max({e.x, e.y, e.z});
    Rng r(seed);
    std::vector<vec3> site;
    for (int k = 0; k < n * 400 && int(site.size()) < n;
         k++) {  // best of a few candidates keeps the pieces similar in size
        vec3 b;
        float bd = -1;
        for (int c = 0; c < 4; c++) {
            vec3 p = box.lo + vec3(r.f() * e.x, r.f() * e.y, r.f() * e.z);
            for (int a = 0; a < 3; a++)
                if (e[a] < 0.15f * big) p[a] = mid[a];
            float d = FLT_MAX;
            for (vec3 q : site) d = std::min(d, length2(p - q));
            if (d > bd) {
                bd = d;
                b = p;
            }
        }
        if (insideSolid(bvh, b)) site.push_back(b);
    }
    std::vector<Mesh> out(site.size());
    float vol;
    vec3 com;
    mat3 I;
    massProps(m, vol, com, I);
    parallelFor(site.size(), 1, [&](size_t i) {
        std::vector<std::pair<float, uint32_t>> o;
        for (uint32_t j = 0; j < site.size(); j++)
            if (j != i) o.push_back({length(site[j] - site[i]), j});
        std::sort(o.begin(), o.end());
        Mesh c = m;
        for (auto [d, j] : o) {
            float reach = 0;
            for (vec3 p : c.v) reach = std::max(reach, length(p - site[i]));
            if (d * 0.5f > reach || c.t.empty()) break;
            vec3 nrm = (site[j] - site[i]) / d;
            c = clipMesh(c, nrm, dot(nrm, (site[i] + site[j]) * 0.5f));
        }
        out[i] = std::move(c);
    });
    std::vector<Mesh> r2;
    for (Mesh& c : out)
        for (Mesh& p : looseParts(c)) {
            float v = 0;
            massProps(p, v, com, I);
            AABB b;
            for (vec3 q : p.v) b.grow(q);
            vec3 s = b.ext();
            if (v > 5e-4f * vol / float(n) * 20 && std::max({s.x, s.y, s.z}) > 0.03f * big) r2.push_back(std::move(p));
        }
    return r2;
}
