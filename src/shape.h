// Collision shape = triangle mesh + BVH + a set of "medial rays".
// Each sample is a surface point s with outward normal n and start depth d. The collision ray runs from
// s - d*n (inside the body, near its medial axis) outwards through s, so every point of the interior that
// is nearest to s lies on it. A hit at distance t means a foreign surface at signed distance t - d.
#pragma once
#include <atomic>
#include <chrono>
#include <thread>
#include <unordered_map>
#include "mesh.h"

template <class F>
inline void parallelFor(size_t n, size_t grain, F f) {
    size_t nt = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), (n + grain - 1) / grain);
    if (nt <= 1) {
        for (size_t i = 0; i < n; i++) f(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> t;
    auto run = [&] {
        for (size_t b; (b = next.fetch_add(grain)) < n;)
            for (size_t i = b; i < std::min(n, b + grain); i++) f(i);
    };
    for (size_t k = 1; k < nt; k++) t.emplace_back(run);
    run();
    for (auto& x : t) x.join();
}

struct Sample {
    vec3 s, n;
    float d;
    float flat;
};  // flat: 1 face sample, 0 edge/corner sample

struct Shape {
    std::string name;
    Mesh mesh;             // in centre-of-mass / principal-axis frame
    std::vector<vec3> vn;  // smooth normals for display
    BVH bvh;
    AABB box;
    std::vector<Sample> samples;
    float volume = 0, radius = 0, spacing = 0;
    vec3 inertia;  // principal inertia for density 1
    vec3 com;
    mat3 axes;                             // original frame -> local: p = axes^T (x - com)
    bool isStatic = false, solid = false;  // solid: closed surface
    double sampleMs = 0;
};

inline void massProps(const Mesh& m, float& vol, vec3& com, mat3& I) {
    double V = 0, C[3] = {}, xx = 0, yy = 0, zz = 0, xy = 0, yz = 0, zx = 0;
    for (const Tri& t : m.t) {
        vec3 a = m.v[t.a], b = m.v[t.b], c = m.v[t.c];
        double d = dot(a, cross(b, c));
        V += d / 6;
        for (int k = 0; k < 3; k++) C[k] += d / 24 * (a[k] + b[k] + c[k]);
        auto f = [&](int i, int j) {
            return d / 120 *
                   ((double)a[i] * a[j] + (double)b[i] * b[j] + (double)c[i] * c[j] +
                       (double)(a[i] + b[i] + c[i]) * (a[j] + b[j] + c[j]));
        };
        xx += f(0, 0);
        yy += f(1, 1);
        zz += f(2, 2);
        xy += f(0, 1);
        yz += f(1, 2);
        zx += f(2, 0);
    }
    vol = float(V);
    if (std::fabs(V) < 1e-12) return;
    double c0 = C[0] / V, c1 = C[1] / V, c2 = C[2] / V;
    com = {float(c0), float(c1), float(c2)};
    xx -= V * c0 * c0;
    yy -= V * c1 * c1;
    zz -= V * c2 * c2;
    xy -= V * c0 * c1;
    yz -= V * c1 * c2;
    zx -= V * c2 * c0;
    I = mat3({float(yy + zz), float(-xy), float(-zx)}, {float(-xy), float(xx + zz), float(-yz)},
        {float(-zx), float(-yz), float(xx + yy)});
}

inline void eigen3(mat3 A, vec3& w, mat3& V) {
    V = mat3();
    for (int it = 0; it < 40; it++) {
        int p = 0, q = 1;
        float mx = std::fabs(A.c[1][0]);
        if (std::fabs(A.c[2][0]) > mx) {
            p = 0;
            q = 2;
            mx = std::fabs(A.c[2][0]);
        }
        if (std::fabs(A.c[2][1]) > mx) {
            p = 1;
            q = 2;
            mx = std::fabs(A.c[2][1]);
        }
        if (mx < 1e-7f * (std::fabs(A.c[0][0]) + std::fabs(A.c[1][1]) + std::fabs(A.c[2][2]))) break;
        float th = (A.c[q][q] - A.c[p][p]) / (2 * A.c[q][p]);
        float t = (th >= 0 ? 1.f : -1.f) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1),
              s = t * c;
        mat3 J;
        J.c[p][p] = c;
        J.c[q][q] = c;
        J.c[q][p] = s;
        J.c[p][q] = -s;
        A = transpose(J) * A * J;
        V = V * J;
    }
    w = {A.c[0][0], A.c[1][1], A.c[2][2]};
    if (dot(cross(V.c[0], V.c[1]), V.c[2]) < 0) V.c[2] = -V.c[2];
}

struct SampleParams {
    int count = 512;
    float etaFace = 0.8f, etaFeat = 0.5f, featureCos = 0.82f, edgeShare = 0.75f;
    bool features = true, adaptive = true;
};  // edgeShare: most of the samples that corners and edges may take

inline float startDepth(const BVH& bvh, vec3 s, vec3 n, float eta, float maxD, float thick) {
    // Largest t such that dist(s - t' n) >= eta t' for all t' <= t, but not past the middle. thick = distance to the
    // opposite side along -n. In a thin sheet all rays then start in the middle, so both sides feel the same overlap.
    float eps = std::min(maxD * 1e-3f, thick * 0.05f);
    float rho = bvh.dist(s - n * eps) / eps;  // sharp features: the best reachable ratio is the sine of the half angle
    eta = std::min(eta, 0.85f * rho);
    float top = std::min(maxD, thick * 0.5f), good = eps;
    const int N = 24;
    for (int i = 1; i <= N; i++) {
        float t = top * i / N;
        if (t <= eps) continue;
        if (bvh.dist(s - n * t, eta * t * 1.01f) >= eta * t * 0.999f) {
            good = t;
            continue;
        }
        float lo = good, hi = t;
        for (int k = 0; k < 6; k++) {
            float md = 0.5f * (lo + hi);
            (bvh.dist(s - n * md, eta * md * 1.01f) >= eta * md * 0.999f ? lo : hi) = md;
        }
        return lo;
    }
    return good;
}

// Signed crossing count along a ray: >= 1 when p is inside the solid.
inline int winding(const BVH& b, vec3 p, vec3 d) {
    int w = 0;
    vec3 o = p;
    float left = 1e6f;
    for (int i = 0; i < 64; i++) {
        RayHit h;
        if (!b.trace(o, d, left, false, h)) break;
        w += dot(b.fn[h.tri], d) > 0 ? 1 : -1;
        o = o + d * (h.t + 1e-5f);
    }
    return w;
}

inline bool insideSolid(const BVH& b, vec3 p) {
    int c = 0;
    for (vec3 d : {vec3(0.577f, 0.612f, 0.541f), vec3(-0.707f, 0.31f, 0.635f), vec3(0.11f, -0.87f, 0.48f)})
        c += winding(b, p, normalize(d)) >= 1;
    return c >= 2;
}

inline void buildSamples(Shape& S, const SampleParams& P) {
    auto t0 = std::chrono::steady_clock::now();
    const Mesh& m = S.mesh;
    const BVH& bvh = S.bvh;
    std::vector<vec3> fn(m.t.size());
    std::vector<float> cdf(m.t.size());
    double A = 0;
    for (size_t i = 0; i < m.t.size(); i++) {
        vec3 c = cross(m.v[m.t[i].b] - m.v[m.t[i].a], m.v[m.t[i].c] - m.v[m.t[i].a]);
        A += 0.5 * length(c);
        fn[i] = normalize(c);
        cdf[i] = float(A);
    }
    float size = S.radius;

    struct Cand {
        vec3 s, n;
        float flat;
        float thick;
        int prio;
    };

    std::vector<Cand> feat;  // corners, then edges, then inset face points
    std::vector<vec3> cornerP;

    struct FE {
        uint32_t a, b;
        vec3 n1, n2, in1, in2;
        bool hidden = false;
    };

    std::vector<FE> fes;
    if (P.features) {
        std::unordered_map<uint64_t, std::vector<uint32_t>> em;
        em.reserve(m.t.size() * 2);
        auto key = [](uint32_t a, uint32_t b) { return a < b ? (uint64_t(a) << 32 | b) : (uint64_t(b) << 32 | a); };
        for (uint32_t i = 0; i < m.t.size(); i++) {
            Tri t = m.t[i];
            em[key(t.a, t.b)].push_back(i);
            em[key(t.b, t.c)].push_back(i);
            em[key(t.c, t.a)].push_back(i);
        }
        std::unordered_map<uint32_t, std::vector<uint32_t>> vfe;
        for (auto& kv : em) {
            if (kv.second.size() != 2) continue;
            uint32_t a = uint32_t(kv.first >> 32), b = uint32_t(kv.first), t1 = kv.second[0], t2 = kv.second[1];
            float c = dot(fn[t1], fn[t2]);
            if (c > P.featureCos) continue;
            auto opp = [&](uint32_t t) {
                Tri q = m.t[t];
                return q.a != a && q.a != b ? q.a : (q.b != a && q.b != b ? q.b : q.c);
            };
            if (dot(fn[t1], m.v[opp(t2)] - m.v[a]) > -1e-7f * size) continue;  // concave
            vec3 e = normalize(m.v[b] - m.v[a]);
            auto inward = [&](uint32_t t) {
                vec3 o = m.v[opp(t)] - m.v[a];
                return normalize(o - e * dot(o, e));
            };
            vfe[a].push_back(uint32_t(fes.size()));
            vfe[b].push_back(uint32_t(fes.size()));
            fes.push_back({a, b, fn[t1], fn[t2], inward(t1), inward(t2)});
        }
        for (auto& kv : vfe) {
            auto& l = kv.second;
            bool corner = l.size() != 2;
            if (!corner) {
                auto dir = [&](uint32_t f) {
                    uint32_t o = fes[f].a == kv.first ? fes[f].b : fes[f].a;
                    return normalize(m.v[o] - m.v[kv.first]);
                };
                corner = dot(dir(l[0]), dir(l[1])) > -0.75f;
            }
            if (!corner) continue;
            std::vector<vec3> ns;
            for (uint32_t f : l)
                for (vec3 n : {fes[f].n1, fes[f].n2}) {
                    bool dup = false;
                    for (vec3 q : ns) dup |= dot(q, n) > 0.95f;
                    if (!dup) ns.push_back(n);
                }
            vec3 n(0.f);
            for (vec3 q : ns) n += q;
            if (length(n) < 0.2f) continue;
            feat.push_back({m.v[kv.first], normalize(n), 0, 0, 0});
            cornerP.push_back(m.v[kv.first]);
        }
        std::sort(feat.begin(), feat.end(), [](const Cand& a, const Cand& b) {
            return std::array<float, 3>{a.s.x, a.s.y, a.s.z} < std::array<float, 3>{b.s.x, b.s.y, b.s.z};
        });
        std::sort(fes.begin(), fes.end(), [](const FE& a, const FE& b) { return a.a != b.a ? a.a < b.a : a.b < b.b; });
    }
    size_t nCorner = feat.size();
    // face candidates
    Rng rng(12345);
    int nc = P.count * 12;
    std::vector<Cand> face(nc);
    auto thickness = [&](vec3 s,
                         vec3 n) {  // way through the body along -n; where parts overlap, on to the end of the last one
        vec3 o = s - n * (1e-4f * size);
        float t = 0;
        for (int k = 0, in = 1; k < 32; k++) {
            RayHit h;
            h.t = 4 * size;
            bvh.trace(o, -n, 4 * size, false, h);
            if (h.tri < 0) return k ? t : 4 * size;
            t += h.t;
            in += dot(bvh.fn[h.tri], n) > 0 ? 1 : -1;
            if (in <= 0) break;
            o = o - n * (h.t + 1e-5f * size);
        }
        return t;
    };
    for (int i = 0; i < nc; i++) {
        float u = (i + rng.f()) / nc * float(A);
        size_t k = std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin();
        k = std::min(k, m.t.size() - 1);
        float r1 = std::sqrt(rng.f()), r2 = rng.f();
        Tri t = m.t[k];
        face[i] = {m.v[t.a] * (1 - r1) + m.v[t.b] * (r1 * (1 - r2)) + m.v[t.c] * (r1 * r2), fn[k], 1, 0, 3};
    }
    for (int i = nc - 1; i > 0; i--) std::swap(face[i], face[rng.next() % (i + 1)]);
    parallelFor(size_t(nc), 64, [&](size_t i) {
        face[i].thick = thickness(face[i].s, face[i].n);
        if (insideSolid(bvh, face[i].s + face[i].n * (1e-3f * size)) ||
            !insideSolid(bvh, face[i].s - face[i].n * std::min(1e-3f * size, 0.3f * face[i].thick)))
            face[i].prio = -1;
    });  // the inside must lie behind it
    face.erase(std::remove_if(face.begin(), face.end(), [](const Cand& c) { return c.prio < 0; }), face.end());
    nc = int(face.size());
    {
        std::vector<Cand> k;
        for (size_t i = 0; i < nCorner; i++)
            if (!insideSolid(bvh, feat[i].s + feat[i].n * (2e-3f * size))) k.push_back(feat[i]);
        feat = k;
        nCorner = k.size();
    }

    for (FE& f : fes)
        f.hidden = insideSolid(bvh, (m.v[f.a] + m.v[f.b]) * 0.5f + normalize(f.n1 + f.n2) * (2e-3f * size));
    // r: distance between samples; rf: the same for corners and edges, larger where a model has more of them than fit
    auto gather = [&](float r, float rf, bool faces) {
        std::vector<Cand> out;
        float g = std::max(r, rf);
        std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
        auto cell = [&](vec3 p, int dx, int dy, int dz) {
            return (uint64_t(int(std::floor(p.x / g)) + dx + 4096) << 40) |
                   (uint64_t(int(std::floor(p.y / g)) + dy + 4096) << 20) |
                   uint64_t(int(std::floor(p.z / g)) + dz + 4096);
        };
        auto tryAdd = [&](const Cand& c, float rad, float ncos) {
            for (int x = -1; x <= 1; x++)
                for (int y = -1; y <= 1; y++)
                    for (int z = -1; z <= 1; z++) {
                        auto f = grid.find(cell(c.s, x, y, z));
                        if (f == grid.end()) continue;
                        for (uint32_t j : f->second)
                            if (length2(out[j].s - c.s) < rad * rad && dot(out[j].n, c.n) > ncos) return false;
                    }
            grid[cell(c.s, 0, 0, 0)].push_back(uint32_t(out.size()));
            out.push_back(c);
            return true;
        };
        for (size_t i = 0; i < nCorner; i++) tryAdd(feat[i], rf * 0.35f, 0.5f);
        float re = rf * 0.9f, inset = std::min(rf * 0.35f, 0.06f * size);
        for (const FE& f : fes) {
            vec3 a = m.v[f.a], b = m.v[f.b];
            float L = length(b - a);
            int n = std::max(1, int(std::ceil(L / re)));
            vec3 e = (b - a) / L;
            for (int k = 0; k < n; k++) {
                vec3 p = a + (b - a) * ((k + 0.5f) / n);
                if (!f.hidden) tryAdd({p, normalize(f.n1 + f.n2), 0, 0, 1}, re * 0.75f, 0.6f);
            }
            int ni = std::max(2, int(std::ceil(L / re)));
            for (int k = 0; k <= ni && !f.hidden; k++) {
                float x = clampf(L * k / ni, std::min(inset, L * 0.5f), L - std::min(inset, L * 0.5f));
                vec3 p = a + e * x;
                for (int sd = 0; sd < 2; sd++) {
                    vec3 q = p + (sd ? f.in2 : f.in1) * inset, nn = sd ? f.n2 : f.n1;
                    RayHit h;
                    if (!bvh.trace(q + nn * (0.02f * size), -nn, 0.021f * size, true, h) ||
                        dot(bvh.fn[h.tri], nn) < 0.98f)
                        continue;
                    tryAdd({q, nn, 1, 0, 2}, re * 0.7f, 0.9f);
                }
            }
        }
        for (int i = 0; faces && i < nc && out.size() < size_t(P.count) * 2; i++) {
            float rr = P.adaptive ? clampf(face[i].thick * 0.8f, 0.4f * r, r) : r;
            tryAdd(face[i], rr, 0.5f);
        }
        return out;
    };
    float r = std::sqrt(float(A) / P.count) * 0.95f, lo = r * 0.4f, hi = r * 3, few = 0;
    size_t most = size_t(P.count * P.edgeShare);
    if (gather(r, r, false).size() > most) {
        float a = r, b = r * 2;
        while (b < 8 * size && gather(b, b, false).size() > most) {
            a = b;
            b *= 2;
        }
        for (int i = 0; i < 6; i++) {
            float c = std::sqrt(a * b);
            (gather(c, c, false).size() > most ? a : b) = c;
        }
        few = b;
    }
    std::vector<Cand> best;
    for (int it = 0; it < 14; it++) {
        r = it == 0 ? r : std::sqrt(lo * hi);
        std::vector<Cand> out = gather(r, std::max(r, few), true);
        if (int(out.size()) <= P.count) {
            if (out.size() > best.size()) {
                best = out;
                S.spacing = r;
            }
            hi = r;
        } else
            lo = r;
        if (int(out.size()) <= P.count && out.size() > P.count * 0.985f) break;
    }
    // progressive order: farthest point first, so any prefix is spread over the surface
    size_t n = best.size();
    std::vector<float> dd(n, FLT_MAX);
    std::vector<Cand> ord;
    ord.reserve(n);
    size_t cur = 0;
    for (size_t i = 0; i < n; i++) {
        ord.push_back(best[cur]);
        dd[cur] = -1;
        size_t nx = 0;
        float bd = -1;
        for (size_t j = 0; j < n; j++) {
            if (dd[j] < 0) continue;
            float q = length2(best[j].s - ord.back().s) * (dot(best[j].n, ord.back().n) > 0 ? 1.f : 2.f);
            dd[j] = std::min(dd[j], q);
            if (dd[j] > bd) {
                bd = dd[j];
                nx = j;
            }
        }
        cur = nx;
    }
    S.samples.resize(n);
    parallelFor(n, 16, [&](size_t i) {
        float eta = ord[i].flat > 0.5f ? P.etaFace : P.etaFeat, th = thickness(ord[i].s, ord[i].n);
        S.samples[i] = {ord[i].s, ord[i].n,
            std::max(std::min(0.01f * size, 0.5f * th), startDepth(bvh, ord[i].s, ord[i].n, eta, size, th)),
            ord[i].flat};
    });
    {
        std::vector<uint8_t> bad(n);
        parallelFor(n, 16, [&](size_t i) {
            const Sample& s = S.samples[i];
            bad[i] = !insideSolid(bvh, s.s - s.n * s.d);
        });
        size_t k = 0;
        for (size_t i = 0; i < n; i++)
            if (!bad[i]) S.samples[k++] = S.samples[i];
        if (k) S.samples.resize(k);
    }  // a ray must start inside
    S.sampleMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// skin: a more detailed mesh to show and to be hit by others, while mass and samples come from the plain one.
inline Shape makeShape(
    const std::string& name, Mesh in, SampleParams P, bool isStatic = false, const Mesh* skin = nullptr) {
    Shape S;
    S.name = name;
    S.isStatic = isStatic;
    AABB b;
    for (vec3 p : in.v) b.grow(p);
    S.mesh = isStatic ? in : weld(in, std::max(1e-6f, length(b.ext()) * 1e-6f));
    if (!isStatic) {
        mat3 I;
        massProps(S.mesh, S.volume, S.com, I);
        if (S.volume < 0) {
            for (Tri& t : S.mesh.t) std::swap(t.b, t.c);
            massProps(S.mesh, S.volume, S.com, I);
        }
        eigen3(I, S.inertia, S.axes);
        for (vec3& p : S.mesh.v) p = mulT(S.axes, p - S.com);
    }
    {  // closed: every edge is walked equally often in both directions
        Mesh w = isStatic ? weld(in, std::max(1e-6f, length(b.ext()) * 1e-6f)) : Mesh();
        std::unordered_map<uint64_t, int> e;
        for (const Tri& t : w.t)
            for (auto [i, j] : {std::pair{t.a, t.b}, {t.b, t.c}, {t.c, t.a}})
                e[i < j ? uint64_t(i) << 32 | j : uint64_t(j) << 32 | i] += i < j ? 1 : -1;
        S.solid = true;
        for (auto& k : e) S.solid &= k.second == 0;
        if (isStatic && S.solid) {
            float V;
            vec3 c;
            mat3 I;
            massProps(w, V, c, I);
            if (V < 0)
                for (Tri& t : S.mesh.t) std::swap(t.b, t.c);
        }
    }
    S.box = AABB();
    for (vec3 p : S.mesh.v) {
        S.box.grow(p);
        S.radius = std::max(S.radius, length(p));
    }
    S.bvh.build(S.mesh);
    if (isStatic && !S.solid &&
        !S.mesh.t.empty()) {  // small gaps do not matter as long as nearly every face has the inside behind it
        size_t n = std::min<size_t>(512, S.mesh.t.size()), ok = 0;
        float e = 1e-3f * S.radius;
        for (size_t i = 0; i < n; i++) {
            size_t k = i * S.mesh.t.size() / n;
            vec3 c = S.bvh.p0[k] + (S.bvh.e1[k] + S.bvh.e2[k]) / 3.f;
            ok += insideSolid(S.bvh, c - S.bvh.fn[k] * e);
        }
        S.solid = ok * 20 >= n * 19;
    }
    S.vn.assign(S.mesh.v.size(), vec3(0.f));
    if (!isStatic) buildSamples(S, P);
    if (skin) {
        S.mesh = *skin;
        if (!isStatic)
            for (vec3& p : S.mesh.v) p = mulT(S.axes, p - S.com);
        for (vec3 p : S.mesh.v) {
            S.box.grow(p);
            S.radius = std::max(S.radius, length(p));
        }
    }
    return S;
}
