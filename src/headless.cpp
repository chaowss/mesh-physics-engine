// Command line runner: steps a scene, prints physics metrics and timings, writes pictures. model:file replaces the
// monkey heads.
#include <chrono>
#include <cstdio>
#include "render.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

int main(int argc, char** argv) try {
    std::string scene = argc > 1 ? argv[1] : "stack";
    Opts o;
    for (int i = 2; i < argc; i++) {
        const char* e = strchr(argv[i], '=');
        if (e) o[std::string(argv[i], e - argv[i])] = float(atof(e + 1));
    }
    auto opt = [&](const char* k, float d) { return o.count(k) ? o[k] : d; };
    Vk vk;
    vk.createInstance({}, opt("validate", 0) > 0);
    vk.createDevice(int(opt("gpu", -1)));
    printf("device: %s\n", vk.props.deviceName);
    Physics ph;
    ph.init(vk, uint32_t(opt("max", 4096)));
    Particles pt;
    if (scene == "sand" || scene == "water" || scene == "cloth" || scene == "jelly" || scene == "hourglass" ||
        scene == "tramp") {
        pt.init(vk, ph, uint32_t(opt("parts", 65536)));
        ph.parts = &pt;
        pt.iterations = int(opt("it", float(pt.iterations)));
        pt.springIterations = int(opt("si", float(pt.springIterations)));
        pt.shapeIterations = int(opt("ji", float(pt.shapeIterations)));
        pt.omega = opt("omega", pt.omega);
        pt.smooth = !opt("beads", 0);
    }
    Scenes sc(ph);
    sc.sp.count = int(opt("rays", 512));
    Camera cam;
    Renderer rn;
    rn.init(vk, ph);
    rn.resize(uint32_t(opt("w", 960)), uint32_t(opt("h", 540)));
    rn.R.spp = int(opt("spp", 4));
    rn.R.scale = opt("scale", 1);
    rn.R.bounces = int(opt("bounces", 2));
    rn.R.denoise = opt("denoise", 1) > 0;
    int warmFrames = int(opt("frames", 4));
    ph.P.substeps = int(opt("sub", 4));
    ph.P.pushRest = opt("pushrest", ph.P.pushRest);
    ph.P.colors = int(opt("colors", float(ph.P.colors)));
    ph.P.rate = opt("rate", 120);
    ph.P.quality = opt("quality", 1);
    ph.P.sleeping = opt("sleep", 0) > 0;
    ph.P.rebuildEvery = int(opt("rebuild", 1));
    ph.P.margin = opt("margin", ph.P.margin);
    ph.P.warm = opt("warm", 1);
    ph.P.gravity.y = -opt("g", 9.81f);
    for (int i = 2; i < argc; i++)
        if (!strncmp(argv[i], "model:", 6)) {
            auto m = std::make_shared<Mesh>();
            std::string note;
            bool ok = loadModel(argv[i] + 6, *m, note);
            printf("%s: %s\n", argv[i] + 6, note.c_str());
            if (!ok) return 1;
            sc.guests.push_back({argv[i] + 6, m});
        }
    sc.load(scene, cam, o);
    if (ph.refused)
        printf(
            "warning: the scene did not fit and was cut down; raise max= (bodies, now %u) or parts= (grains, now %u)\n",
            ph.maxBodies, uint32_t(opt("parts", 65536)));
    cam.eye = {opt("ex", cam.eye.x), opt("ey", cam.eye.y), opt("ez", cam.eye.z)};
    cam.at = {opt("ax", cam.at.x), opt("ay", cam.at.y), opt("az", cam.at.z)};
    cam.fov = opt("fov", cam.fov);
    {
        size_t tris = 0;
        for (auto& b : ph.bodies) tris += ph.shapes[b.shape].cpu->mesh.t.size();
        printf("%zu bodies, %zu joints, %zu triangles in the scene, %zu particles, %zu soft triangles\n",
            ph.bodies.size(), ph.joints.size(), tris, pt.part.size(), pt.soft.t.size());
    }
    float T = opt("T", 4);
    int steps = int(T * ph.P.rate), rep = int(opt("rep", 0.5f) * ph.P.rate), img = int(opt("img", 0) * ph.P.rate),
        chunk = int(opt("chunk", 1));
    std::vector<gpu::PoseG> p, p0;
    std::vector<gpu::SolveG> s;
    double wall = 0;
    size_t nd = 0;
    double acc[4] = {};
    int na = 0;
    std::vector<float> was;
    size_t darts = 0, blows = 0, open = 0;
    float worstGap = 0, worstAt = 0;
    uint64_t lost = 0;
    for (int k = 0; k < steps; k += chunk) {
        auto t0 = std::chrono::steady_clock::now();
        vk.now([&](VkCommandBuffer c) { ph.record(c, chunk, 0); });
        wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        PhysStats st = ph.stats(0);
        acc[0] += st.msAS;
        acc[1] += st.msTrace;
        acc[2] += st.msReduce;
        acc[3] += st.msSolve;
        na++;
        lost += st.c.dropped;
        if (k < int(opt("dump", 0))) {
            auto pp = ph.readPatches();
            printf("tick %d: units %u jobs %u rays %u hits %u patches %zu\n", k, st.c.units, st.c.jobs, st.c.rays,
                st.c.hits, pp.size());
            for (auto& q : pp) {
                printf("  %u->%u n(%.3f %.3f %.3f) ab(%.3f %.3f %.3f) info %x vn0 %.3f:", q.a, q.b, q.n.x, q.n.y, q.n.z,
                    q.ab.x, q.ab.y, q.ab.z, q.info, q.vn0);
                for (uint32_t z = 0; z < (q.info & 15); z++)
                    printf(" [%.3f %.3f %.3f sep %.5f imp %.3f %.3f %.3f]", q.p[z].rA.x, q.p[z].rA.y, q.p[z].rA.z,
                        q.p[z].sep, q.imp[z].x, q.imp[z].y, q.imp[z].z);
                puts("");
            }
        }
        int e = k + chunk;
        if (p0.empty()) {
            ph.readPoses(p0, s);
        }
        if (opt("watch", 0) >
            0) {  // every tick: what was nearly at rest and suddenly darts off, and joints that open wide
            ph.readPoses(p, s);
            was.resize(p.size(), 1e9f);
            std::vector<float> before = was;
            std::vector<gpu::PatchG> pat;
            float now = float(e) / ph.P.rate;
            auto vec = [](auto& a) { return vec3(float(a.x), float(a.y), float(a.z)) / float(VEL_SCALE); };
            for (size_t i = 0; i < p.size(); i++) {
                float R = ph.shapes[ph.bodies[i].shape].cpu->radius,
                      u = length(vec(s[i].v)) + 0.3f * R * length(vec(s[i].w));
                if (was[i] < 0.3f && u > 1 && now > opt("from", 0)) {
                    if (pat.empty()) pat = ph.readPatches();
                    bool hit = false;
                    for (auto& q : pat)
                        if (q.a == i || q.b == i)
                            hit = hit || q.vn0 < -0.4f ||
                                  before[q.a == i ? q.b : q.a] > 0.6f;  // pushed by something that moves is fine
                    if (hit)
                        blows++;
                    else if (darts++ < 8)
                        printf("darts off: %s %zu at %.3f s, %.2f to %.2f m/s, at %.2f %.2f %.2f\n",
                            ph.shapes[ph.bodies[i].shape].cpu->name.c_str(), i, now, was[i], u, p[i].x.x, p[i].x.y,
                            p[i].x.z);
                }
                was[i] = u;
            }
            for (auto& j : ph.joints) {
                auto at = [&](uint32_t b, vec3 l) {
                    return p[b].x + toMat(quat{p[b].q.x, p[b].q.y, p[b].q.z, p[b].q.w}) * l;
                };
                float g = length(at(j.a, j.la) - at(j.b, j.lb)) * 1000;
                open += g > 40;
                if (g > worstGap) {
                    worstGap = g;
                    worstAt = now;
                }
            }
        }
        std::vector<gpu::BodyG> bg;
        auto live = [&](size_t i) {
            return (bg[i].flags & (F_ACTIVE | F_STATIC)) == F_ACTIVE;
        };  // shattered bodies and waiting pieces do not count
        if (e / rep != k / rep) {
            ph.readPoses(p, s);
            bg.resize(p.size());
            if (!bg.empty()) vk.download(ph.bBody, 0, bg.data(), bg.size() * sizeof(gpu::BodyG));
            double ke = 0;
            float vm = 0, dr = 0, lo = 1e9f;
            int bad = 0;
            size_t low = 0;
            nd = 0;
            for (size_t i = 0; i < p.size(); i++) nd += live(i);
            for (size_t i = 0; i < p.size(); i++) {
                const auto& d = ph.bodies[i];
                const Shape& S = *ph.shapes[d.shape].cpu;
                if (!live(i)) continue;
                vec3 v = vec3(float(s[i].v.x), float(s[i].v.y), float(s[i].v.z)) / float(VEL_SCALE);
                if (!(length(p[i].x) < 1e6f)) {
                    bad++;
                    continue;
                }
                ke += 0.5 * d.density * S.volume * length2(v);
                vm = std::max(vm, length(v));
                dr = std::max(dr, length(p[i].x - p0[i].x));
                if (p[i].x.y < lo) {
                    lo = p[i].x.y;
                    low = i;
                }
            }
            {
                auto pp = ph.readPatches();
                std::vector<float> d;
                for (auto& q : pp) {
                    float m = 0;
                    for (uint32_t z = 0; z < (q.info & 15); z++) m = std::min(m, q.p[z].sep);
                    d.push_back(-m);
                }
                if (!d.empty()) {
                    std::sort(d.begin(), d.end());
                    auto at = [&](double f) { return d[size_t(f * double(d.size() - 1))] * 1000; };
                    printf("overlap mm: median %.1f 99%% %.1f 99.9%% %.1f | ", at(0.5), at(0.99), at(0.999));
                }
            }
            {
                int c[3] = {};
                for (size_t i = 0; i < p.size(); i++) {
                    if (!live(i)) continue;
                    float v = length(vec3(float(s[i].v.x), float(s[i].v.y), float(s[i].v.z))) / float(VEL_SCALE);
                    c[0] += v > 0.03f;
                    c[1] += v > 0.1f;
                    c[2] += v > 0.5f;
                }
                printf("moving >3cm/s %d >10 %d >50 %d | ", c[0], c[1], c[2]);
            }
            if (pt.active()) {
                auto q = pt.read();
                double e = 0, h = 0;
                float vm2 = 0, lo2 = 1e9f, hi2 = -1e9f;
                int still = 0, nan = 0;
                for (auto& a : q) {
                    float v = length(a.v);
                    if (!(v < 1e6f)) {
                        nan++;
                        continue;
                    }
                    e += v * v;
                    h += a.x.y;
                    vm2 = std::max(vm2, v);
                    lo2 = std::min(lo2, a.x.y);
                    hi2 = std::max(hi2, a.x.y);
                    still += v < 0.01f;
                }
                double c = double(q.size());
                printf(
                    "particles rms %.3f max %.2f still %.0f%% height mean %.4f low %.3f high %.3f nan %d | ms %.2f "
                    "(rays %.2f) draw %.2f | ",
                    std::sqrt(e / c), vm2, 100.0 * still / c, h / c, lo2, hi2, nan, st.msParts, st.msPartRays,
                    st.msDraw);
            }
            if (opt("worst", 0) > 0) {
                auto pp = ph.readPatches();
                std::sort(pp.begin(), pp.end(), [](auto& a, auto& b) {
                    auto m = [](auto& q) {
                        float v = 1;
                        for (uint32_t z = 0; z < (q.info & 15); z++) v = std::min(v, q.p[z].sep);
                        return v;
                    };
                    return m(a) < m(b);
                });
                for (size_t i = 0; i < std::min<size_t>(pp.size(), size_t(opt("worst", 0))); i++) {
                    auto& q = pp[i];
                    printf("\n  %s(%u) y %.3f -> %s(%u) n(%.2f %.2f %.2f) info %x:",
                        ph.shapes[ph.bodies[q.a].shape].cpu->name.c_str(), q.a, p[q.a].x.y,
                        ph.shapes[ph.bodies[q.b].shape].cpu->name.c_str(), q.b, q.n.x, q.n.y, q.n.z, q.info);
                    for (uint32_t z = 0; z < (q.info & 15); z++)
                        printf(" [r %.3f %.3f %.3f sep %.4f imp %.2f]", q.p[z].rA.x, q.p[z].rA.y, q.p[z].rA.z,
                            q.p[z].sep, q.imp[z].x);
                }
                puts("");
            }
            std::vector<float> je;
            for (auto& j : ph.joints) {
                auto at = [&](uint32_t b, vec3 l) {
                    return p[b].x + toMat(quat{p[b].q.x, p[b].q.y, p[b].q.z, p[b].q.w}) * l;
                };
                je.push_back(length(at(j.a, j.la) - at(j.b, j.lb)) * 1000);
            }
            if (!je.empty()) {
                std::sort(je.begin(), je.end());
                auto at = [&](double f) { return je[size_t(f * double(je.size() - 1))]; };
                printf("joints %zu gap mm: median %.1f 99%% %.1f 99.9%% %.1f worst %.1f | ", je.size(), at(0.5),
                    at(0.99), at(0.999), je.back());
            }
            printf(
                "t %5.2f KE/b %.2e vmax %.3f drift %.3f lowY %.2f (%s) bad %d | awake %u rays/b %.0f hits/b %.1f "
                "patch/b %.1f pen %.4f confl %u drop %u | ms as %.2f trace %.2f reduce %.2f solve %.2f | wall/tick "
                "%.1f\n",
                e / ph.P.rate, ke / nd, vm, dr, lo, ph.shapes[ph.bodies[low].shape].cpu->name.c_str(), bad, st.c.awake,
                st.c.awake ? float(st.c.rays) / st.c.awake : 0, float(st.c.hits) / nd, float(st.c.patches) / nd,
                st.c.maxPen * 1e-6f, st.c.conflicts, st.c.dropped, acc[0] / na, acc[1] / na, acc[2] / na, acc[3] / na,
                wall * 1000 / (rep));
            wall = 0;
            na = 0;
            for (double& a : acc) a = 0;
            fflush(stdout);
        }
        if (img && e / img != k / img) {
            rn.reset();
            auto r0 = std::chrono::steady_clock::now();
            for (int z = 0; z < warmFrames; z++) vk.now([&](VkCommandBuffer c) { rn.record(c, cam); });
            printf("render %ux%u, %d samples: %.2f ms per frame\n", rn.W, rn.H, rn.R.spp,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count() / warmFrames);
            std::vector<uint8_t> px(rn.W * rn.H * 4);
            vk.download(rn.out, 0, px.data(), px.size());
            for (size_t i = 0; i < px.size(); i += 4) {
                std::swap(px[i], px[i + 2]);
                px[i + 3] = 255;
            }
            char f[256];
            snprintf(f, 256, "gpu_%s_%04d.png", scene.c_str(), e);
            stbi_write_png(f, int(rn.W), int(rn.H), 4, px.data(), int(rn.W) * 4);
        }
    }
    if (opt("watch", 0) > 0) {
        printf("watch: %zu of %zu bodies darted off from rest, %zu more were hit", darts, ph.bodies.size(), blows);
        if (!ph.joints.empty())
            printf(" | joints open by more than 40 mm: %.3f of %zu at a time, worst %.0f mm at %.2f s",
                double(open) / steps, ph.joints.size(), worstGap, worstAt);
        puts("");
    }
    if (lost)
        printf("WARNING: %llu contacts did not fit and were dropped, this run is not valid. Raise max= (now %u)\n",
            (unsigned long long)lost, ph.maxBodies);
    vkDeviceWaitIdle(vk.dev);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
