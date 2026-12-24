#include "scenes.h"
#include "suzanne.h"
#include "fracture.h"

vec3 hue(float h) {  // twelve matched colours instead of a raw rainbow
    static const vec3 c[12] = {{0.90f, 0.33f, 0.25f}, {0.97f, 0.62f, 0.20f}, {0.98f, 0.82f, 0.36f},
        {0.55f, 0.75f, 0.35f}, {0.20f, 0.62f, 0.47f}, {0.13f, 0.60f, 0.66f}, {0.45f, 0.76f, 0.88f},
        {0.20f, 0.45f, 0.76f}, {0.34f, 0.31f, 0.62f}, {0.64f, 0.36f, 0.62f}, {0.93f, 0.53f, 0.60f},
        {0.94f, 0.90f, 0.80f}};
    h -= std::floor(h);
    return c[std::min(11, int(h * 12))];
}

Mesh suzanneMesh() {
    Mesh m;
    for (size_t i = 0; i + 2 < std::size(SUZ_V); i += 3)
        m.v.push_back(vec3(float(SUZ_V[i]), float(SUZ_V[i + 1]), float(SUZ_V[i + 2])) * SUZ_SCALE);
    for (size_t i = 0; i + 2 < std::size(SUZ_T); i += 3) m.t.push_back({SUZ_T[i], SUZ_T[i + 1], SUZ_T[i + 2]});
    return m;
}

static Mesh scaled(Mesh m, float s) {
    for (vec3& p : m.v) p *= s;
    return m;
}

int Scenes::shape(const std::string& key, const std::function<Mesh()>& f, int rays, bool isStatic,
    const std::function<Mesh()>& skin) {
    std::string k = key + "/" + std::to_string(rays ? rays : sp.count);
    auto it = cache.find(k);
    if (it != cache.end()) return it->second;
    SampleParams p = sp;
    if (rays) p.count = rays;
    Mesh s;
    if (skin) s = skin();
    return cache[k] = ph.addShape(makeShape(key, f(), p, isStatic, skin ? &s : nullptr));
}

int Scenes::fragile(
    BodyDesc d, const std::string& key, const std::function<Mesh()>& f, int n, float speed, bool fixed, int rays) {
    std::string k = key + "#" + std::to_string(n);
    auto it = cuts.find(k);
    if (it == cuts.end()) {
        std::vector<int> s;
        std::vector<Mesh> m = shatter(f(), n, 11);
        for (size_t i = 0; i < m.size(); i++) s.push_back(shape(k + "." + std::to_string(i), [&] { return m[i]; }, 96));
        it = cuts.emplace(k, s).first;
    }
    float vol = 0;
    for (int s : it->second) vol += ph.shapes[size_t(s)].cpu->volume;
    d.shape = shape(key, f, rays, fixed);
    d.strength = speed * d.density * vol * ph.P.rate * float(ph.P.substeps);
    int b = ph.add(d);
    if (b < 0) return b;
    d.strength = 0;
    d.parent = b;
    for (int s : it->second) {
        d.shape = s;
        ph.add(d);
    }
    return b;
}

int Scenes::suzanne(float size, int rays) {
    if (!guests.empty()) {
        auto& g = guests[turn++ % guests.size()];
        return shape(g.first + std::to_string(size), [&] { return scaled(*g.second, size); }, rays);
    }
    return shape("suzanne" + std::to_string(size), [&] { return scaled(suzanneMesh(), size); }, rays);
}

int Scenes::palace(float size, int rays) {
    return shape(
        "palace" + std::to_string(size), [&] { return scaled(makeCourtyard(6, 9.6f, 1, false), size); }, rays, false,
        [&] { return scaled(makeCourtyard(6, 9.6f, 1), size); });
}

const std::vector<std::pair<const char*, const char*>>& Scenes::list() {
    static const std::vector<std::pair<const char*, const char*>> l = {{"pile", "Monkey pile"},
        {"giant", "Rain on a giant head"}, {"mix", "Everyday things"}, {"tori", "Tori on a pole"},
        {"jenga", "Jenga tower"}, {"chain", "Chain links"}, {"bucket", "Bucket of monkeys"},
        {"sticks", "Pick-up sticks"}, {"bowls", "Nested bowls"}, {"stack", "Box stack"},
        {"bullets", "High speed impact"}, {"heavy", "Heavy block on boxes"}, {"robots", "Ragdoll robots"},
        {"court", "Fill the courtyard"}, {"wreck", "Wrecking ball"}, {"bridge", "Rope bridge"}, {"net", "Rope net"},
        {"handle", "Bucket on a hook"}, {"sand", "Sand"}, {"water", "Water beads"}, {"hourglass", "Hourglass"},
        {"cloth", "Cloth"}, {"tramp", "Trampoline"}, {"jelly", "Jelly"}, {"glass", "Shattering glass"},
        {"tower", "Break the tower"}, {"houses", "Falling palaces"}};
    return l;
}

// Particle materials. Radii in metres.
static Mesh pebble() {
    Mesh m = makeSphere(1, 8, 5);
    Rng r(5);
    for (vec3& p : m.v) p *= r.range(0.82f, 1.08f);
    return m;
}

int Scenes::sand(float r) {
    gpu::PMatG m{};
    m.r = m.skin = r;
    m.friction = 0.6f;
    m.shock = 2;
    m.backing = 60;
    m.color = {0.56f, 0.36f, 0.17f};
    m.flags = PF_REST;
    m.shape = uint32_t(shape("grain", pebble, 0, true));
    m.vary = 0.5f;
    m.draw = 1;
    return ph.parts->material(m);
}

int Scenes::beads(float r, float cohesion) {
    gpu::PMatG m{};
    m.r = m.skin = r;
    m.friction = 0.02f;
    m.cohesion = cohesion;
    m.shock = 0.02f;
    m.backing = 1;
    m.rest = Particles::liquidRest();
    m.flags = PF_LIQUID;
    m.color = {0.06f, 0.56f, 0.80f};
    m.shape = uint32_t(shape("bead", [] { return makeSphere(1.12f, 16, 10); }, 0, true));
    m.draw = 1;
    return ph.parts->material(m);
}

int Scenes::fabric(float a) {
    gpu::PMatG m{};
    m.r = 0.45f * a;
    m.skin = std::max(0.45f * a, 0.014f);
    m.friction = 0.4f;
    m.damping = 0.4f;
    m.backing = 20;
    m.flags = PF_SOFT;
    return ph.parts->material(m);
}

int Scenes::gel(float a, float stiff) {
    gpu::PMatG m{};
    m.r = m.skin = 0.5f * a;
    m.friction = 0.5f;
    m.damping = 0.1f;
    m.backing = 4;
    m.stiff = stiff;
    m.flags = PF_SOFT;
    return ph.parts->material(m);
}

void Scenes::fill(int mat, vec3 lo, vec3 hi, int max, vec3 vel, float density) {
    float r = ph.parts->mats[size_t(mat)].r, d = 2.02f * r,
          mass = density * ((ph.parts->mats[size_t(mat)].flags & PF_LIQUID) ? 8.f : 4.19f / 0.64f) * r * r * r;
    int n = 0;
    Rng g(3);
    for (int y = 0; lo.y + (y + 0.5f) * d < hi.y; y++)
        for (int x = 0; lo.x + (x + 0.5f) * d < hi.x; x++)
            for (int z = 0; lo.z + (z + 0.5f) * d < hi.z; z++) {
                if (n++ >= max) return;
                if (ph.parts->add(mat,
                        lo + vec3(x + 0.5f, y + 0.5f, z + 0.5f) * d +
                            vec3(g.range(-0.05f, 0.05f), 0, g.range(-0.05f, 0.05f)) * r,
                        vel, mass) < 0)
                    return;
            }
}

// Adds one robot standing at p; returns the index of its first body.
int Scenes::robot(vec3 p, quat q, vec3 color, uint32_t id, int level, int rays) {
    int first = -1;
    mat3 R = toMat(q);
    Mesh head = scaled(suzanneMesh(), 0.155f);
    static const uint32_t near[ROBOT_PARTS] = {1u << CHEST | 1u << LEG_UL | 1u << LEG_UR,
        1u << PELVIS | 1u << HEAD | 1u << ARM_UL | 1u << ARM_UR, 1u << CHEST, 1u << CHEST | 1u << ARM_LL,
        1u << CHEST | 1u << ARM_LR, 1u << ARM_UL | 1u << HAND_L, 1u << ARM_UR | 1u << HAND_R, 1u << ARM_LL,
        1u << ARM_LR, 1u << PELVIS | 1u << LEG_LL | 1u << LEG_UR, 1u << PELVIS | 1u << LEG_LR | 1u << LEG_UL,
        1u << LEG_UL | 1u << FOOT_L, 1u << LEG_UR | 1u << FOOT_R, 1u << LEG_LL, 1u << LEG_LR};
    for (int k = 0; k < ROBOT_PARTS; k++) {
        BodyDesc d;
        d.shape = shape(
            "robot" + std::to_string(level) + "_" + std::to_string(k), [&] { return robotPart(k, level, &head); },
            rays ? rays : (k == CHEST ? 256 : 128));
        d.pos = p;
        d.rot = q;
        d.density = 700;
        d.friction = 0.5f;
        d.color = color;
        d.group = id + 1;
        d.part = uint32_t(k);
        d.ignore = near[k];
        int b = ph.add(d);
        if (b < 0) return -1;
        if (!k) first = b;
    }
    for (const RobotJoint& j : robotJoints()) {
        JointDesc d;
        d.a = first + j.a;
        d.b = first + j.b;
        d.type = j.hinge ? J_HINGE : J_BALL;
        d.anchor = p + R * j.at;
        d.axis = R * j.axis;
        d.cone = j.cone;
        d.lo = j.lo;
        d.hi = j.hi;
        d.friction = 3;
        ph.addJoint(d);
    }
    return first;
}

void Scenes::load(const std::string& scene, Camera& cam, const Opts& o) {
    if (scene == "mix") {  // a pile of the models that come with the demo
        if (things.empty())
            for (const std::string& f : modelFiles()) {
                auto m = std::make_shared<Mesh>();
                std::string note;
                if (loadModel(f, *m, note)) things.push_back({f, m});
            }
        Opts q = o;
        q.try_emplace("n", 600.f);
        q.try_emplace("size", 0.3f);
        if (guests.empty()) {
            guests = things;
            load("pile", cam, q);
            guests.clear();
        } else
            load("pile", cam, q);
        return;
    }
    ph.clearBodies();
    rng = Rng(1);
    turn = 0;
    Rng& r = rng;
    auto opt = [&](const char* k, float d) {
        auto i = o.find(k);
        return i == o.end() ? d : i->second;
    };
    int n = int(opt("n", 0));
    float mu = opt("mu", 0.5f), ss = opt("size", 0.25f);
    auto add = [&](int s, vec3 p, quat q = quat(), float dens = 1000, vec3 col = vec3(0.7f), uint32_t fl = 0) {
        BodyDesc d;
        d.shape = s;
        d.pos = p;
        d.rot = q;
        d.density = dens;
        d.friction = mu;
        d.color = col;
        d.flags = fl;
        return ph.add(d);
    };
    auto rq = [&] { return axisAngle({r.range(-1, 1), r.range(-1, 1), r.range(-1, 1)}, r.range(0, 6.28f)); };
    int ground = shape("ground", [] { return makeBox({160, 0.5f, 160}); }, 0, true);
    add(ground, {0, -0.5f, 0}, quat(), 1000, {0.55f, 0.55f, 0.52f}, F_CHECKER);
    if (scene == "stack") {
        if (!n) n = 10;
        int b = shape("box", [] { return makeBox(vec3(0.25f)); });
        for (int i = 0; i < n; i++) add(b, {0, 0.25f + 0.5f * i, 0}, quat(), 1000, hue(i * 0.13f));
        cam = {{4, 0.3f * n, 0.6f * n + 3}, {0, 0.25f * n, 0}};
    }
    if (scene == "jenga") {
        if (!n) n = 18;
        int b = shape("jenga", [] { return makeBox({0.375f, 0.075f, 0.1245f}); });
        for (int l = 0; l < n; l++)
            for (int k = 0; k < 3; k++) {
                float a = (k - 1) * 0.25f;
                bool z = l & 1;
                add(b, {z ? a : 0, 0.075f + 0.15f * l, z ? 0 : a}, z ? axisAngle({0, 1, 0}, float(M_PI) / 2) : quat(),
                    600, vec3(0.8f, 0.58f, 0.36f) * r.range(0.75f, 1.1f));
            }
        cam = {{2.8f, 0.1f * n, 0.12f * n + 2.5f}, {0, 0.075f * n, 0}};
    }
    if (scene == "tori") {
        if (!n) n = 5;
        mu = opt("mu", 0.2f);
        int pole = shape(
            "pole", [] { return makeTurned({{0.06f, -1.5f}, {0.06f, 1.44f}, {0.045f, 1.48f}, {0.02f, 1.5f}}, 40); }, 0,
            true);
        add(pole, {0, 1.5f, 0}, quat(), 1000, {0.8f, 0.8f, 0.85f});
        int t = shape("torus", [] { return makeTorus(0.3f, 0.1f, 48, 24); });
        for (int i = 0; i < n; i++)
            add(t, {r.range(-0.07f, 0.07f), 3.4f + 0.45f * i, r.range(-0.07f, 0.07f)},
                axisAngle({r.range(-1, 1), 0, r.range(-1, 1)}, r.range(0, 0.2f)), 1000, hue(i * 0.17f));
        cam = {{2.9f, 2.3f, 3.4f}, {0, 1.45f, 0}};
    }
    if (scene == "chain") {
        if (!n) n = 10;
        auto l = [] { return makeTorus(0.3f, 0.07f, 48, 24); };
        float top = 0.45f * n + 1.5f;
        add(shape("hook", l, 0, true), {0, top, 0}, axisAngle({1, 0, 0}, float(M_PI) / 2));
        int s = shape("link", l);
        for (int i = 0; i < n; i++) {
            quat q = axisAngle({1, 0, 0}, float(M_PI) / 2);
            if (!(i & 1)) q = axisAngle({0, 1, 0}, float(M_PI) / 2) * q;
            add(s, {0, top - 0.45f * (i + 1), 0}, q, 1000, hue(i * 0.17f));
        }
        cam = {{4, top * 0.7f, 5}, {0, top * 0.6f, 0}};
    }
    if (scene == "sticks") {
        if (!n) n = 30;
        float L = opt("len", 0.8f), t = opt("th", 0.02f);
        int b = shape("stick", [&] { return makeBox({L, t, t}); });
        for (int i = 0; i < n; i++)
            add(b, {r.range(-0.2f, 0.2f), 0.1f + 0.08f * i, r.range(-0.2f, 0.2f)},
                axisAngle({0, 1, 0}, r.range(0, 3.14f)), 700, hue(i * 0.17f));
        cam = {{2.0f, 1.4f, 2.2f}, {0, 0.2f, 0}};
    }
    if (scene == "bowls") {
        if (!n) n = 8;
        int b = shape("bowl", [] {
            return makeLathe({{0.0f, 0.0f}, {0.12f, 0.0f}, {0.25f, 0.08f}, {0.32f, 0.2f}, {0.30f, 0.2f},
                                 {0.235f, 0.095f}, {0.115f, 0.02f}, {0.0f, 0.02f}},
                48);
        });
        for (int i = 0; i < n; i++)
            add(b, {r.range(-0.05f, 0.05f), 0.1f + 0.25f * i, r.range(-0.05f, 0.05f)},
                axisAngle({r.range(-1, 1), 0, r.range(-1, 1)}, r.range(0, 0.3f)), 1500, hue(i * 0.17f));
        cam = {{1.25f, 1.15f, 1.6f}, {0, 0.32f, 0}};
    }
    if (scene == "bucket") {
        if (!n) n = 10;
        int b = shape(
            "bucket",
            [] {
                return makeLathe(
                    {{0.0f, 0.0f}, {0.32f, 0.0f}, {0.42f, 0.8f}, {0.40f, 0.8f}, {0.3025f, 0.02f}, {0.0f, 0.02f}}, 48);
            },
            1024);
        add(b, {0, 0.01f, 0}, quat(), 1500, {0.7f, 0.72f, 0.78f});
        int s = suzanne(ss);
        for (int i = 0; i < n; i++)
            add(s, {r.range(-0.12f, 0.12f), 0.9f + 0.35f * i, r.range(-0.12f, 0.12f)}, rq(), 1000, hue(i * 0.17f));
        cam = {{1.6f, 1.9f, 2.0f}, {0, 0.4f, 0}};
    }
    if (scene ==
        "bullets") {  // waves of fifteen, one after the other: the later ones start farther away and a little upwards
        if (!n) n = 90;
        float th = opt("th", 0.05f), v = opt("v", 40), gap = opt("gap", 0.45f);
        add(shape(
                "wall" + std::to_string(th), [&] { return makeBox({th / 2, 2.2f, 4}); }, 0, true),
            {0, 2.2f, 0}, quat(), 1000, {0.62f, 0.64f, 0.72f});
        int sh[3] = {suzanne(ss), shape("torusS", [&] { return makeTorus(0.75f * ss, 0.25f * ss, 48, 24); }),
            shape("stickS", [&] { return makeBox({ss, 0.1f * ss, 0.1f * ss}); })};
        for (int i = 0; i < n; i++) {
            float t = gap * float(i / 15);
            BodyDesc d;
            d.shape = sh[i % 3];
            d.pos = {-3 - v * t, 0.6f + 0.6f * ((i / 5) % 3), -2 + 1.0f * (i % 5)};
            d.rot = rq();
            d.vel = {v, 4.905f * t, 0};
            d.angVel = {r.range(-20, 20), r.range(-20, 20), r.range(-20, 20)};
            d.color = hue(i * 0.17f);
            ph.add(d);
        }
        cam = {{-4.2f, 3.6f, 6.6f}, {-0.5f, 0.9f, 0.2f}, 50, 2.5f, 0.85f};
    }
    if (scene == "heavy") {
        int b = shape("boxS", [] { return makeBox(vec3(0.1f)); }),
            B = shape("big", [] { return makeBox({0.6f, 0.3f, 0.6f}); });
        for (int x = -1; x <= 1; x++)
            for (int z = -1; z <= 1; z++)
                for (int y = 0; y < 3; y++) add(b, {x * 0.4f, 0.1f + 0.2f * y, z * 0.4f}, quat(), 1000, hue(0.1f * y));
        add(B, {0, 0.9f, 0}, quat(), 1000 * opt("ratio", 1), {0.8f, 0.4f, 0.3f});
        cam = {{2, 1.4f, 2.4f}, {0, 0.5f, 0}};
    }
    if (scene == "robots") {
        if (!n) n = 30;
        int lv = int(opt("level", 2));
        float a = std::max(1.6f, opt("room", 0.34f) * std::sqrt(float(n)));
        int side = std::max(1, int(2 * a / 1.0f));
        int bowl = shape(
            "arena" + std::to_string(a),
            [&] {
                float b = a + 0.8f;
                return makeLathe({{0.f, 0.f}, {b * 0.55f, 0.f}, {b * 0.85f, 0.14f * b}, {b, 0.38f * b},
                                     {b + 0.12f, 0.38f * b}, {b + 0.12f, -0.6f}, {0.f, -0.6f}},
                    96);
            },
            0, true);
        add(bowl, vec3(0, 0.06f, 0), quat(), 1000, {0.62f, 0.62f, 0.66f});
        std::vector<vec3> at;
        float lim = (a + 0.8f) * 0.74f - 0.35f;
        for (int l = 0; int(at.size()) < n; l++)
            for (int x = 0; x < side; x++)
                for (int z = 0; z < side; z++) {
                    vec3 p(
                        (x - (side - 1) * 0.5f) * 0.95f, 0.9f + l * 2.1f + 0.12f * a, (z - (side - 1) * 0.5f) * 0.95f);
                    if (p.x * p.x + p.z * p.z < lim * lim) at.push_back(p);
                }
        for (int i = 0; i < n; i++)
            robot(at[size_t(i)] + vec3(r.range(-0.1f, 0.1f), 0, r.range(-0.1f, 0.1f)),
                axisAngle({0, 1, 0}, r.range(0, 6.28f)) * axisAngle({1, 0, 0}, r.range(-0.5f, 0.5f)), hue(i * 0.383f),
                uint32_t(i), lv);
        cam = {{a * 0.85f, a * 0.85f + 0.9f, a * 1.25f}, {0, a * 0.05f + 0.3f, 0}};
    }
    if (scene == "court") {
        if (!n) n = 6000;
        float hx = opt("hx", 6), hz = opt("hz", 9.6f);
        int c = shape(
            "court" + std::to_string(hx) + "_" + std::to_string(hz), [&] { return makeCourtyard(hx, hz); }, 0, true);
        add(c, vec3(0.f), quat(), 1000, vec3(1.f));
        float g = 2.15f * ss;
        int nx = int((2 * hx - 1.6f) / g), nz = int((2 * hz - 1.6f) / g);
        for (int i = 0; i < n; i++) {
            int l = i / (nx * nz), x = i % nx, z = (i / nx) % nz;
            add(suzanne(ss), {(x - (nx - 1) * 0.5f) * g, opt("y0", 1.0f) + l * 2.25f * ss, (z - (nz - 1) * 0.5f) * g},
                rq(), 1000, hue(r.f()));
        }
        cam = {{hx * 0.25f, 15.5f, hz * 1.15f}, {0, 2.0f, -hz * 0.12f}, 58, 1.1f, 1.22f};
    }
    if (scene ==
        "giant") {  // a rain of heads onto a big one: they roll off its brow and stay lying in its ears and eyes
        if (!n) n = 3000;
        float big = opt("big", 4.2f), g = 2.2f * ss, R = 0.85f * big;
        add(shape(
                "giant" + std::to_string(big), [&] { return scaled(suzanneMesh(), big); }, 0, true),
            {0, 0.84f * big, 0}, axisAngle({1, 0, 0}, opt("tilt", -0.7f)), 1000, {0.42f, 0.45f, 0.52f});
        std::vector<vec3> at;
        int k = int(R / g);
        for (int x = -k; x <= k; x++)
            for (int z = -k; z <= k; z++)
                if (x * x + z * z <= k * k) at.push_back({x * g, 0, z * g});
        for (int i = 0; i < n; i++)
            add(suzanne(ss),
                at[size_t(i) % at.size()] + vec3(r.range(-0.03f, 0.03f), 2.35f * big + float(size_t(i) / at.size()) * g,
                                                r.range(-0.03f, 0.03f)),
                rq(), 1000, hue(r.f()));
        cam = {{1.3f * big, 1.9f * big, 3.2f * big}, {0, 0.8f * big, 0}};
    }
    if (scene == "wreck") {
        if (!n) n = 12;
        int w = int(opt("wide", 14));
        int br = shape("brick", [] { return makeRoundBox({0.2f, 0.1f, 0.1f}, 0.012f, 2); }, 256);
        vec3 c0(0.70f, 0.42f, 0.33f);
        int hb = shape("halfbrick", [] { return makeRoundBox({0.0988f, 0.1f, 0.1f}, 0.012f, 2); }, 192);
        for (int y = 0; y < n; y++)
            for (int x = 0; x < w + (y & 1); x++) {
                bool half = (y & 1) && (x == 0 || x == w);
                float at = y & 1 ? (half ? (x ? 1 : -1) * (w * 0.5f * 0.405f - 0.10125f) : (x - w * 0.5f) * 0.405f)
                                 : (x - (w - 1) * 0.5f) * 0.405f;
                add(half ? hb : br, {at, 0.1f + 0.2f * y, 0}, quat(), 1800, c0 * r.range(0.7f, 1.2f));
            }
        auto l = [] { return makeTorus(0.17f, 0.045f, 48, 20); };
        vec3 top(0, opt("top", 4.85f), 0);
        add(shape("hook2", l, 0, true), top, quat(), 1000, {0.5f, 0.5f, 0.55f});
        int s = shape("link2", l, 256), k = 11;
        float a = opt("angle", 1.15f), st = 0.25f;
        vec3 dir(0, -std::cos(a), std::sin(a));
        quat tilt = axisAngle({1, 0, 0}, -a);
        for (int i = 0; i < k; i++) {
            quat q = axisAngle({1, 0, 0}, float(M_PI) / 2);
            if (!(i & 1)) q = axisAngle({0, 1, 0}, float(M_PI) / 2) * q;
            add(s, top + dir * (st * (i + 1)), tilt * q, 7800, {0.80f, 0.80f, 0.83f}, F_CHROME);
        }
        int ball = shape(
            "wball",
            [&] {
                Mesh m = makeSphere(0.42f, 64, 32);
                append(
                    m, makeTorus(0.17f, 0.045f, 48, 20), {0, 0.55f, 0}, toMat(axisAngle({1, 0, 0}, float(M_PI) / 2)));
                return m;
            },
            512);
        BodyDesc d;
        d.shape = ball;
        d.rot = tilt;
        if (!(k & 1)) d.rot = tilt * axisAngle({0, 1, 0}, float(M_PI) / 2);
        d.pos = top + dir * (st * (k + 1) + 0.55f - 0.0f);
        d.density = 5000;
        d.friction = mu;
        d.color = {0.80f, 0.80f, 0.83f};
        d.flags = F_CHROME;
        ph.add(d);
        cam = {{4.9f, 2.7f, 5.2f}, {0, 1.5f, 0.3f}};
    }
    if (scene == "bridge") {
        if (!n) n = 24;
        int pl = shape(
                "plank", [] { return makeRoundBox({0.11f, 0.03f, 0.7f}, 0.012f, 2); }, 256),
            post = shape("bank", [] { return makeBox({2, 0.9f, 1.4f}); }, 0, true);
        float L = 0.25f * n;
        add(post, {-L / 2 - 2.0f, 0.9f, 0}, quat(), 1000, {0.45f, 0.5f, 0.4f});
        int pb = add(post, {L / 2 + 2.0f, 0.9f, 0}, quat(), 1000, {0.45f, 0.5f, 0.4f});
        int pa = pb - 1, prev = pa;
        for (int i = 0; i < n; i++) {
            int b = add(pl, {-L / 2 + 0.25f * (i + 0.5f), 1.75f, 0}, quat(), 600,
                vec3(0.6f, 0.42f, 0.25f) * r.range(0.8f, 1.15f));
            for (float z : {-0.6f, 0.6f}) {
                JointDesc d;
                d.a = prev;
                d.b = b;
                d.anchor = {-L / 2 + 0.25f * i, 1.75f, z};
                ph.addJoint(d);
            }
            prev = b;
        }
        for (float z : {-0.6f, 0.6f}) {
            JointDesc d;
            d.a = prev;
            d.b = pb;
            d.anchor = {L / 2, 1.75f, z};
            ph.addJoint(d);
        }
        int s = suzanne(0.22f), k = int(opt("load", 24));
        for (int i = 0; i < k; i++)
            add(s, {r.range(-L * 0.35f, L * 0.35f), 2.6f + 0.25f * i, r.range(-0.3f, 0.3f)}, rq(), 1000,
                hue(i * 0.17f));
        cam = {{1.6f, 3.3f, 6.3f}, {0, 1.35f, 0}};
    }
    if (scene == "net") {  // ropes are capsules, jointed to a ball at every knot; the net hangs from its four corners
        if (!n) n = 24;
        int q = int(opt("mesh", 12));
        float w = opt("wide", 3.2f), a = w / q, y = 2.1f, rr = 0.016f, dens = opt("rope", 3000);
        int seg = shape(
                "rope" + std::to_string(a), [&] { return makeCapsule(rr, a / 2 - rr, 12, 3); }, 48),
            knot = shape(
                "knot", [&] { return makeSphere(1.7f * rr, 12, 8); }, 32),
            post = shape(
                "post", [&] { return makeTurned({{0.06f, 0.f}, {0.05f, y + 0.1f}, {0.02f, y + 0.13f}}, 24); }, 0, true);
        auto at = [&](int i, int j) { return vec3(a * i - w / 2, y, a * j - w / 2); };
        std::vector<int> k(size_t((q + 1) * (q + 1)));
        auto id = [&](int i, int j) -> int& { return k[size_t(j * (q + 1) + i)]; };
        auto part = [&](int s, vec3 p, quat t, vec3 c) {
            BodyDesc d;
            d.shape = s;
            d.pos = p;
            d.rot = t;
            d.density = dens;
            d.friction = 0.7f;
            d.color = c;
            d.group = 1;
            d.ignore = 1;
            return ph.add(d);
        };  // the net passes through itself
        auto tie = [&](int b, int c, vec3 p) {
            JointDesc d;
            d.a = b;
            d.b = c;
            d.anchor = p;
            ph.addJoint(d);
        };
        for (int j = 0; j <= q; j++)
            for (int i = 0; i <= q; i++) id(i, j) = part(knot, at(i, j), quat(), {0.45f, 0.36f, 0.25f});
        for (int j = 0; j <= q; j++)
            for (int i = 0; i <= q; i++)
                for (int z = 0; z < 2; z++) {
                    int u = i + !z, v = j + z;
                    if (u > q || v > q) continue;
                    int b = part(seg, (at(i, j) + at(u, v)) * 0.5f,
                        axisAngle(z ? vec3(1, 0, 0) : vec3(0, 0, 1), float(M_PI) / 2),
                        vec3(0.80f, 0.68f, 0.48f) * r.range(0.85f, 1.1f));
                    tie(b, id(i, j), at(i, j));
                    tie(b, id(u, v), at(u, v));
                }
        for (int i : {0, q})
            for (int j : {0, q}) {
                vec3 o = at(i, j) * vec3(1.03f, 0, 1.03f);
                BodyDesc d;
                d.shape = post;
                d.pos = o;
                d.color = {0.35f, 0.37f, 0.42f};
                d.group = 1;
                tie(id(i, j), ph.add(d), at(i, j));
            }
        for (int i = 0; i < n; i++)
            add(suzanne(0.19f), {0.55f * std::cos(i * 2.4f), 3.1f + 0.33f * i, 0.55f * std::sin(i * 2.4f)}, rq(), 700,
                hue(i * 0.17f));
        cam = {{1.0f, 2.9f, 5.0f}, {0, 1.35f, 0}, 48};
    }
    if (scene == "handle") {
        if (!n) n = 15;
        auto bk = [] {
            Mesh m = makeLathe({{0.0f, 0.0f}, {0.30f, 0.0f}, {0.40f, 0.72f}, {0.425f, 0.74f}, {0.40f, 0.76f},
                                   {0.38f, 0.74f}, {0.2825f, 0.02f}, {0.0f, 0.02f}},
                64);
            for (float x : {-1.f, 1.f})
                append(m, makeRoundBox({0.025f, 0.05f, 0.05f}, 0.012f, 3), {x * 0.41f, 0.66f, 0});
            return m;
        };
        auto hd = [] {
            Mesh m;
            int ns = 48, nr = 12;
            float R = 0.455f, t = 0.016f;
            for (int i = 0; i <= ns; i++) {
                float a = float(M_PI) * i / ns;
                vec3 c(-R * std::cos(a), R * std::sin(a) * 1.15f, 0), u = normalize(vec3(-std::cos(a), std::sin(a), 0));
                for (int j = 0; j < nr; j++) {
                    float b = 2 * float(M_PI) * j / nr;
                    m.v.push_back(c + u * (t * std::cos(b)) + vec3(0, 0, t * std::sin(b)));
                }
            }
            for (int i = 0; i < ns; i++)
                for (int j = 0; j < nr; j++) {
                    uint32_t j1 = (j + 1) % nr, a = i * nr + j, b = i * nr + j1, c = b + nr, d = a + nr;
                    m.t.push_back({a, d, c});
                    m.t.push_back({a, c, b});
                }
            for (int j = 1; j + 1 < nr; j++) {
                m.t.push_back({0, uint32_t(j), uint32_t(j + 1)});
                uint32_t o = ns * nr;
                m.t.push_back({o, o + uint32_t(j + 1), o + uint32_t(j)});
            }
            return m;
        };
        float y = 1.6f;
        BodyDesc d;
        d.shape = shape("pail", bk, 1024);
        d.pos = {0, y, 0};
        d.density = 2500;
        d.friction = mu;
        d.color = {0.72f, 0.74f, 0.8f};
        d.group = 1;
        d.part = 0;
        d.ignore = 2;
        int a = ph.add(d);
        d.shape = shape("handle", hd, 384);
        d.pos = {0, y + 0.66f, 0};
        d.part = 1;
        d.ignore = 1;
        d.density = 7800;
        d.color = {0.3f, 0.3f, 0.33f};
        int b = ph.add(d);
        for (float x : {-0.455f, 0.455f}) {
            JointDesc j;
            j.a = a;
            j.b = b;
            j.type = J_HINGE;
            j.anchor = {x, y + 0.66f, 0};
            j.axis = {1, 0, 0};
            ph.addJoint(j);
        }
        add(shape(
                "bighook", [&] { return makeTorus(0.12f, 0.03f, 48, 20); }, 0, true),
            {0, y + 0.66f + 0.523f + 0.09f, 0},
            axisAngle({0, 1, 0}, float(M_PI) / 2) * axisAngle({1, 0, 0}, float(M_PI) / 2), 1000, {0.5f, 0.5f, 0.55f});
        int s = suzanne(0.115f);
        float hang = y + 1.27f;
        for (int i = 0; i < n; i++) {
            float q = 2.094f * (i % 3) + 1.05f * float(i / 3);
            add(s, {0.165f * std::cos(q), y + 0.17f + 0.215f * float(i / 3), 0.165f * std::sin(q)}, rq(), 1000,
                hue(i * 0.17f));
        }
        for (BodyDesc& e : ph.bodies)
            if (!ph.shapes[size_t(e.shape)].cpu->isStatic) e.vel = {0, 0, opt("swing", 1.6f) * (hang - e.pos.y)};
        cam = {{1.7f, 3.5f, 2.1f}, {0, 1.85f, 0}, 48};  // everything starts in one swing about the hook
    }
    if (scene == "sand") {
        ph.P.sleeping = false;
        if (!n) n = 20000;
        float gr = opt("grain", 0.01f), hw = opt("hw", 0.62f);
        auto tray = [&] {
            Mesh m;
            float t = 0.03f, h = 0.24f;
            append(m, makeBox({t / 2, h / 2, hw + t}), {hw + t / 2, h / 2, 0});
            append(m, makeBox({t / 2, h / 2, hw + t}), {-hw - t / 2, h / 2, 0});
            append(m, makeBox({hw, h / 2, t / 2}), {0, h / 2, hw + t / 2});
            append(m, makeBox({hw, h / 2, t / 2}), {0, h / 2, -hw - t / 2});
            return m;
        };
        add(shape("tray" + std::to_string(hw), tray, 0, true), vec3(0.f), quat(), 1000, {0.45f, 0.33f, 0.24f});
        float fw = opt("fw", 0.42f);
        fill(sand(gr), {-fw, opt("y0", 0.22f), -fw}, {fw, 9, fw}, n);
        int s = suzanne(0.13f), k = int(opt("load", 5));
        for (int i = 0; i < k; i++)
            add(s, {0.34f * std::cos(i * 1.9f), 1.6f + 0.35f * i, 0.34f * std::sin(i * 1.9f)}, rq(), 1000,
                hue(i * 0.17f));
        cam = {{1.45f, 1.15f, 1.65f}, {0, 0.12f, 0}, 45};
    }
    if (scene == "hourglass") {
        ph.P.sleeping = false;
        if (!n) n = 40000;
        float gr = opt("grain", 0.007f);
        auto glass = [] {
            Poly in, out;
            const float t = 0.02f;
            int k = 48;
            for (int i = 0; i <= k; i++) {
                float y = 2.0f * i / k - 1, a = std::fabs(y), q = std::min(a * 1.6f, 1.f),
                      rr = 0.05f + 0.37f * q * q * (3 - 2 * q),
                      top = a > 0.8f ? std::sqrt(std::max(0.f, 1 - (a - 0.8f) * (a - 0.8f) / 0.041f)) : 1;
                rr *= top;
                in.push_back({std::max(rr, 0.f), y * 0.75f});
            }
            for (int i = 0; i <= k; i++) {
                size_t a = size_t(std::max(i - 1, 0)), b = size_t(std::min(i + 1, k));
                float dx = in[b].first - in[a].first, dy = in[b].second - in[a].second, l = std::hypot(dx, dy);
                out.push_back({i == 0 || i == k ? 0.f : in[size_t(i)].first + t * dy / l,
                    i == 0   ? -0.75f - t
                    : i == k ? 0.75f + t
                             : in[size_t(i)].second - t * dx / l});
            }
            Poly p = out;
            for (int i = k; i >= 0; i--) p.push_back(in[size_t(i)]);
            return makeLathe(p, 64);
        };
        add(shape("hourglass", glass, 0, true), {0, 0.87f, 0}, quat(), 1000, {0.9f, 0.95f, 0.95f}, F_GLASS);
        auto stand = [] {
            Mesh m;
            append(m, makeTurned({{0.50f, 0.f}, {0.50f, 0.05f}, {0.44f, 0.09f}, {0.16f, 0.10f}}, 64));
            append(m, makeTurned({{0.16f, 1.64f}, {0.44f, 1.65f}, {0.50f, 1.69f}, {0.50f, 1.74f}}, 64));
            for (int i = 0; i < 3; i++) {
                float a = 2.094f * i + 0.5f;
                append(m,
                    makeTurned(
                        {{0.030f, 0.07f}, {0.022f, 0.35f}, {0.034f, 0.87f}, {0.022f, 1.39f}, {0.030f, 1.67f}}, 20),
                    {0.46f * std::cos(a), 0, 0.46f * std::sin(a)});
            }
            return m;
        };
        add(shape("stand", stand, 0, true), vec3(0.f), quat(), 1000, {0.36f, 0.19f, 0.09f});
        int m = sand(gr);
        float d = 2.02f * gr, mass = 1600 * 6.55f * gr * gr * gr;
        int c = 0;
        Rng g(3);
        for (int y = 0; c < n && y < 400; y++)
            for (int x = -60; x <= 60 && c < n; x++)
                for (int z = -60; z <= 60 && c < n; z++) {
                    vec3 p(x * d, 1.10f + y * d, z * d);
                    float up = p.y - 0.87f,
                          rr = (0.05f + 0.37f * std::min(1.f, std::pow(std::min(up / 0.75f * 1.6f, 1.f), 2.f) *
                                                                  (3 - 2 * std::min(up / 0.75f * 1.6f, 1.f))));
                    if (up > 0.56f || std::hypot(p.x, p.z) > rr - 1.5f * gr) continue;
                    ph.parts->add(m, p + vec3(g.range(-0.05f, 0.05f), 0, g.range(-0.05f, 0.05f)) * gr, vec3(0.f), mass);
                    c++;
                }
        cam = {{0.06f, 1.35f, 2.5f}, {0, 0.87f, 0}, 45};
    }
    if (scene == "water") {
        ph.P.sleeping = false;
        if (!n) n = 12000;
        float gr = opt("grain", 0.018f), hw = 0.6f, wt = 0.03f, wh = 0.7f;
        auto tank = [&] {  // one closed frame of glass that reaches a little into the ground
            Mesh m;
            const float sx[] = {-1, 1, 1, -1}, sz[] = {-1, -1, 1, 1};
            auto c = [&](int i, bool out, float y) {
                return vec3(sx[i & 3] * (2 * hw + (out ? wt : 0)), y, sz[i & 3] * (hw + (out ? wt : 0)));
            };
            for (int i = 0; i < 4; i++) {
                int j = i + 1;
                float a = -0.02f, b = wh;
                addQuad(m, c(i, true, a), c(i, true, b), c(j, true, b), c(j, true, a));
                addQuad(m, c(i, false, a), c(j, false, a), c(j, false, b), c(i, false, b));
                addQuad(m, c(i, true, b), c(i, false, b), c(j, false, b), c(j, true, b));
                addQuad(m, c(i, true, a), c(j, true, a), c(j, false, a), c(i, false, a));
            }
            return m;
        };
        add(shape("tank", tank, 0, true), vec3(0.f), quat(), 1000, {0.85f, 0.88f, 0.9f}, F_GLASS);
        fill(beads(gr, opt("coh", 0.05f)), {-1.19f, 0.0f, -0.59f}, {-0.3f, 3, 0.59f}, n, vec3(0.f), 1000);
        int s = suzanne(opt("size", 0.1f)), k = int(opt("load", 8));
        for (int i = 0; i < k; i++)
            add(s, {0.2f + 0.3f * (i % 3), 0.2f + 0.35f * (i / 3), -0.25f + 0.5f * (i & 1)}, rq(),
                i & 1 ? 400.f : 2500.f, hue(i * 0.17f));
        cam = {{1.9f, 1.5f, 2.3f}, {0, 0.2f, 0}, 45};
    }
    if (scene == "cloth") {
        ph.P.sleeping = false;
        int q = int(opt("res", 64));
        float w = 1.6f;
        int m = fabric(w / q);
        auto col = [](float a, float b) {
            return (int(a * 8) + int(b * 8)) & 1 ? vec3(0.55f, 0.03f, 0.02f) : vec3(0.82f, 0.78f, 0.68f);
        };
        int s = shape("clothhead", [] { return scaled(suzanneMesh(), 0.38f); }, 0, true);
        add(s, {0, 0.42f, 0}, quat(), 1000, {0.35f, 0.45f, 0.6f});
        ph.parts->cloth(
            m, {-w / 2, 1.0f, -w / 2}, {w, 0, 0}, {0, 0, w}, q, q, 0.3f, col, [](int, int) { return false; });
        int k = int(opt("load", 4));
        for (int i = 0; i < k; i++)
            add(suzanne(0.09f), {0.25f * std::cos(i * 1.7f), 2.0f + 0.4f * i, 0.25f * std::sin(i * 1.7f)}, rq(), 500,
                hue(i * 0.17f));
        cam = {{1.6f, 1.5f, 1.9f}, {0, 0.4f, 0}, 45};
    }
    if (scene == "tramp") {
        ph.P.sleeping = false;
        if (!n) n = 24;
        int q = int(opt("res", 72));
        float w = 2.4f, y = 0.9f;
        int m = fabric(w / q);
        auto col = [](float a, float b) {
            float d = std::hypot(a - 0.5f, b - 0.5f) * 10;
            return d < 1 || (d > 2 && d < 3) || (d > 4 && d < 5) ? vec3(0.60f, 0.04f, 0.02f)
                                                                 : vec3(0.84f, 0.81f, 0.73f);
        };
        auto rim = [&] {
            Mesh k;
            float b = 0.05f, W = w / 2 + b;
            for (float x : {-1.f, 1.f}) {
                append(k, makeRoundBox({b, b, W + b}, 0.02f, 3), {x * W, 0, 0});
                append(k, makeRoundBox({W - b, b, b}, 0.02f, 3), {0, 0, x * W});
                for (float z : {-1.f, 1.f}) append(k, makeBox({b * 0.8f, y / 2, b * 0.8f}), {x * W, -y / 2, z * W});
            }
            return k;
        };
        add(shape("rim", rim, 0, true), {0, y, 0}, quat(), 1000, {0.25f, 0.27f, 0.30f});
        ph.parts->cloth(
            m, {-w / 2, y, -w / 2}, {w, 0, 0}, {0, 0, w}, q, q, 0.6f, col,
            [=](int i, int j) { return !i || !j || i == q || j == q; }, 0.02f, 1e-4f, opt("give", 2e-5f));
        int s = suzanne(0.14f);
        for (int i = 0; i < n; i++)
            add(s, {0.5f * std::cos(i * 2.4f), 2.2f + 0.4f * i, 0.5f * std::sin(i * 2.4f)}, rq(), 600, hue(i * 0.17f));
        cam = {{2.6f, 2.4f, 3.0f}, {0, 0.9f, 0}, 45};
    }
    if (scene == "jelly") {
        ph.P.sleeping = false;
        if (!n) n = 12;
        float a = opt("cell", 0.045f);
        int m = gel(a, opt("stiff", 0.6f));
        Mesh h = scaled(suzanneMesh(), 0.2f), b = makeRoundBox(vec3(0.15f), 0.03f, 4),
             t = makeTorus(0.15f, 0.06f, 32, 16);
        for (int i = 0; i < n; i++) {
            const char* k[3] = {"head", "cube", "ring"};
            const Mesh* g[3] = {&h, &b, &t};
            ph.parts->jelly(m, k[i % 3], *g[i % 3],
                {0.38f * ((i / 3) % 2) - 0.2f + 0.05f * (i % 3), 0.35f + 0.42f * (i / 2), 0.36f * (i % 2) - 0.18f},
                rq(), vec3(0.f), a, 900, hue(i * 0.383f));
        }
        int k = int(opt("load", 3));
        for (int i = 0; i < k; i++)
            add(suzanne(0.16f), {0.1f * i, 3.4f + 0.5f * i, 0}, rq(), 1500, {0.75f, 0.75f, 0.78f});
        cam = {{2.4f, 1.9f, 3.0f}, {0, 0.3f, 0}, 45};
    }
    if (scene == "glass") {
        if (!n) n = 8;
        float W = 0.8f, H = 0.6f, t = 0.006f;
        auto frame = [&] {
            Mesh m;
            float b = 0.04f;
            for (float x : {-1.f, 1.f}) append(m, makeBox({b, H + 2 * b, 0.05f}), {x * (W + b), H + 2 * b, 0});
            append(m, makeBox({W, b, 0.05f}), {0, b, 0});
            append(m, makeBox({W, b, 0.05f}), {0, 2 * H + 3 * b, 0});
            return m;
        };
        for (int i = 0; i < 4; i++) {
            float z = -1.2f * i;
            add(shape("frame", frame, 0, true), {0, 0, z}, quat(), 1000, {0.30f, 0.20f, 0.12f});
            BodyDesc d;
            d.pos = {0, H + 0.08f, z};
            d.density = 2500;
            d.friction = 0.3f;
            d.color = {0.75f, 0.9f, 0.85f};
            d.flags = F_GLASS;
            fragile(d, "pane", [&] { return makeBox({W - 0.002f, H - 0.002f, t}); }, 70, 0.05f, true);
        }
        for (int i = 0; i < n; i++) {
            BodyDesc d;
            d.shape = suzanne(0.12f);
            d.pos = {-0.45f + 0.9f * (i % 3) / 2.f, 0.5f + 0.35f * ((i / 3) % 3), 2.2f + 1.6f * i};
            d.rot = rq();
            d.vel = {0, 1.0f, -16};
            d.angVel = {r.range(-6, 6), r.range(-6, 6), 0};
            d.density = 3000;
            d.color = hue(i * 0.17f);
            ph.add(d);
        }
        add(shape(
                "shelf", [] { return makeBox({0.35f, 0.45f, 2.0f}); }, 0, true),
            {1.75f, 0.45f, -1.8f}, quat(), 1000, {0.42f, 0.28f, 0.17f});
        static const Poly vase = {{0.06f, 0.f}, {0.10f, 0.07f}, {0.115f, 0.15f}, {0.08f, 0.24f}, {0.05f, 0.30f},
            {0.065f, 0.36f}, {0.057f, 0.36f}, {0.042f, 0.30f}, {0.072f, 0.24f}, {0.107f, 0.15f}, {0.092f, 0.07f},
            {0.05f, 0.012f}};
        for (int i = 0; i < 7; i++) {
            BodyDesc d;
            d.pos = {1.65f, 0.901f, -0.2f - 0.53f * i};
            d.density = 2400;
            d.color = i & 1 ? hue(0.3f + i * 0.11f) : vec3(0.7f, 0.88f, 0.9f);
            d.flags = i & 1 ? 0 : F_GLASS;
            fragile(d, "vase", [&] { return makeTurned(vase, 40); }, 34, 1.2f, false, 256);
        }
        for (int i = 0; i < 3; i++) {
            BodyDesc d;
            d.shape = suzanne(0.12f);
            d.pos = {1.65f, 1.05f + 0.1f * i, 2.5f + 3.0f * i};
            d.rot = rq();
            d.vel = {0, 1.2f, -14};
            d.density = 3000;
            d.color = hue(0.5f + i * 0.21f);
            ph.add(d);
        }
        cam = {{-2.4f, 1.9f, 2.6f}, {0.5f, 0.65f, -1.6f}, 50};
    }
    if (scene == "tower") {
        ph.P.substeps = std::max(ph.P.substeps, int(opt("sub", 8)));
        if (!n) n = 4;
        float S = 1.5f, ch = 1.1f, st = 0.09f;
        int i = 0;
        vec3 grey(0.62f, 0.60f, 0.56f);
        auto col = [&] { return makeRoundBox({0.10f, ch / 2, 0.10f}, 0.012f, 2); };
        auto slab = [&] { return makeRoundBox({S + 0.25f, st, S + 0.25f}, 0.012f, 2); };
        for (int l = 0; l < n; l++) {
            float y = l * (ch + 2 * st);
            for (int x = -1; x <= 1; x++)
                for (int z = -1; z <= 1; z++) {
                    BodyDesc d;
                    d.pos = {x * S, y + ch / 2, z * S};
                    d.density = 2300;
                    d.friction = 0.7f;
                    d.color = grey * r.range(0.85f, 1.1f);
                    fragile(d, "column", col, 14, 1.5f, false, 192);
                    i++;
                }
            BodyDesc d;
            d.pos = {0, y + ch + st, 0};
            d.density = 2300;
            d.friction = 0.7f;
            d.color = grey * r.range(0.85f, 1.1f);
            fragile(d, "slab", slab, 48, opt("slab", 0.07f), false, 768);
        }
        BodyDesc d;
        d.shape = shape("cannonball", [] { return makeSphere(0.38f, 48, 24); });
        d.pos = {-9, 2.2f, 0.5f};
        d.vel = {opt("v", 16), 3.0f, 0};
        d.density = 7000;
        d.color = vec3(0.85f);
        d.flags = F_CHROME;
        ph.add(d);
        float H = n * (ch + 2 * st);
        cam = {{-0.6f * H - 4.8f, 0.35f * H + 2.4f, 0.85f * H + 6}, {0, 0.41f * H, 0}, 50};
    }
    if (scene == "houses") {
        if (!n) n = 8;
        float k = opt("scale", 0.11f);
        int h = palace(k, int(opt("hrays", 2048))), s = suzanne(0.09f),
            b = shape("hball", [] { return makeTorus(0.09f, 0.035f, 32, 16); });
        for (int i = 0; i < n; i++)
            add(h, {0.5f * std::cos(i * 2.4f), 0.7f + 1.5f * i, 0.5f * std::sin(i * 2.4f)},
                axisAngle({r.range(-1, 1), r.range(-1, 1), r.range(-1, 1)}, i ? r.range(0.2f, 1.2f) : 0.f), 500,
                vec3(1.f));
        int k2 = int(opt("load", 160));
        for (int i = 0; i < k2; i++)
            add(i & 1 ? s : b, {r.range(-0.9f, 0.9f), 1.2f + 0.08f * i, r.range(-0.9f, 0.9f)}, rq(), 1000, hue(r.f()));
        cam = {{4.0f + 0.46f * n, 4.0f + 0.36f * n, 5.4f + 0.62f * n}, {0, 0.5f + 0.5f * n, 0}, 52};
    }
    if (scene == "pile") {
        if (!n) n = 1000;
        float hw = opt("hw", std::max(1.5f, ss * 1.35f * std::cbrt(float(n)))), wt = 0.1f, wh = opt("wh", hw * 0.8f);
        add(shape(
                "room" + std::to_string(hw),
                [&] {
                    Mesh m;
                    append(m, makeBox({wt / 2, wh / 2, hw + wt}), {hw + wt / 2, wh / 2, 0});
                    append(m, makeBox({wt / 2, wh / 2, hw + wt}), {-hw - wt / 2, wh / 2, 0});
                    append(m, makeBox({hw, wh / 2, wt / 2}), {0, wh / 2, hw + wt / 2});
                    append(m, makeBox({hw, wh / 2, wt / 2}), {0, wh / 2, -hw - wt / 2});
                    return m;
                },
                0, true),
            vec3(0.f), quat(), 1000, {0.62f, 0.6f, 0.56f});
        int kind = int(opt("kind", 0)),
            sh[3] = {0, shape("torusS", [&] { return makeTorus(0.75f * ss, 0.25f * ss, 48, 24); }),
                shape("boxP", [&] { return makeBox(vec3(0.7f * ss)); })},
            side = std::max(1, int(2 * (hw - ss) / (2.1f * ss)));
        for (int i = 0; i < n; i++) {
            int l = i / (side * side), x = i % side, z = (i / side) % side;
            int k = kind == 3 ? i % 3 : kind;
            int b = k ? sh[k] : suzanne(ss);
            float kg = 1000 * ph.shapes[size_t(b)].cpu->volume;
            add(b,
                {(x - (side - 1) * 0.5f) * 2.1f * ss + r.range(-0.02f, 0.02f), ss * 1.5f + l * 2.2f * ss,
                    (z - (side - 1) * 0.5f) * 2.1f * ss},
                rq(), guests.empty() ? 1000 : 1000 * std::pow(std::min(1.f, 6 / kg), 0.7f), hue(r.f()));
        }  // models are solid here, the real things would be hollow: big ones are made lighter
        cam = {{hw * 1.25f, hw * 1.9f, hw * 1.7f}, {0, hw * 0.2f, 0}};
    }
}
