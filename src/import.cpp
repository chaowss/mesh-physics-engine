// Reads .glb, .gltf, .obj and .stl files and gives every part of the model an inside, so that it can be a moving body.
#define CGLTF_IMPLEMENTATION
#include "cgltf.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include "shape.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>

static std::filesystem::path program() {
    wchar_t b[1024];
    return std::wstring(b, GetModuleFileNameW(nullptr, b, 1024));
}
#else
static std::filesystem::path program() {
    std::error_code e;
    return std::filesystem::read_symlink("/proc/self/exe", e);
}
#endif
std::vector<std::string> modelFiles() {
    std::vector<std::string> r;
    std::error_code e;
    std::filesystem::path here = program().parent_path();
    for (auto& d : {here / "models", here.parent_path() / "models"}) {
        for (auto& f : std::filesystem::directory_iterator(d, e))
            if (f.path().extension() == ".glb") {
                auto u = f.path().u8string();
                r.emplace_back(u.begin(), u.end());
            }
        if (!r.empty()) break;
    }
    std::sort(r.begin(), r.end());
    return r;
}

static bool slurp(const std::string& path, std::vector<char>& b) {
    std::ifstream f(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
    if (!f) return false;
    b.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

static cgltf_result readFile(
    const cgltf_memory_options*, const cgltf_file_options*, const char* path, cgltf_size* size, void** data) {
    std::vector<char> b;
    if (!slurp(path, b)) return cgltf_result_file_not_found;
    if (*size && b.size() < *size) return cgltf_result_data_too_short;
    *size = *size ? *size : b.size();
    *data = malloc(b.size() + 1);
    memcpy(*data, b.data(), b.size());
    return cgltf_result_success;
}

static void freeFile(const cgltf_memory_options*, const cgltf_file_options*, void* data, cgltf_size) { free(data); }

static float linear(float s) { return s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f); }

struct Picture {
    int w = 0, h = 0;
    std::vector<uint8_t> px;

    vec3 at(float u, float v) const {
        int x = std::min(w - 1, int((u - std::floor(u)) * w)), y = std::min(h - 1, int((v - std::floor(v)) * h));
        const uint8_t* p = &px[size_t(y * w + x) * 4];
        return {linear(p[0] / 255.f), linear(p[1] / 255.f), linear(p[2] / 255.f)};
    }  // nearest pixel, repeating

    vec3 around(float u, float v, float r) const {
        vec3 c(0.f);
        for (int i = -2; i <= 2; i++)
            for (int j = -2; j <= 2; j++) c += at(u + r * 0.5f * i, v + r * 0.5f * j);
        return c / 25.f;
    }
};

static std::shared_ptr<Picture> picture(const cgltf_image& im, const std::string& dir) {
    std::vector<char> b;
    if (im.buffer_view) {
        const uint8_t* d = cgltf_buffer_view_data(im.buffer_view);
        if (!d) return nullptr;
        b.assign(d, d + im.buffer_view->size);
    } else if (im.uri && strncmp(im.uri, "data:", 5)) {
        std::string u = im.uri;
        u.resize(cgltf_decode_uri(u.data()));
        if (!slurp(dir + u, b)) return nullptr;
    }
    auto p = std::make_shared<Picture>();
    int n;
    uint8_t* d = b.empty() ? nullptr
                           : stbi_load_from_memory((const uint8_t*)b.data(), int(b.size()), &p->w, &p->h, &n, 4);
    if (!d) return nullptr;
    p->px.assign(d, d + size_t(p->w) * p->h * 4);
    stbi_image_free(d);
    return p;
}

// Colours are kept per vertex, so textured models get more vertices first: every triangle is cut into four until there
// are enough.
struct Skin {
    float u, v;
    vec3 tint;
    float own;
    const Picture* pic;
};  // own: 1 = shows the colour of the body it becomes

static void paint(Mesh& m, std::vector<Skin>& s) {
    bool any = false;
    for (auto& k : s) any |= k.pic != nullptr;
    for (int level = 0; any && level < 4 && m.t.size() * 4 < 40000; level++) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> mid;
        std::vector<Tri> t;
        t.reserve(m.t.size() * 4);
        auto half = [&](uint32_t a, uint32_t b) {
            auto [it, fresh] = mid.try_emplace({std::min(a, b), std::max(a, b)}, uint32_t(m.v.size()));
            if (fresh) {
                m.v.push_back((m.v[a] + m.v[b]) * 0.5f);
                Skin k = s[a];
                k.u = (s[a].u + s[b].u) / 2;
                k.v = (s[a].v + s[b].v) / 2;
                k.tint = (s[a].tint + s[b].tint) * 0.5f;
                s.push_back(k);
            }
            return it->second;
        };
        for (Tri q : m.t) {
            uint32_t a = half(q.a, q.b), b = half(q.b, q.c), c = half(q.c, q.a);
            t.push_back({q.a, a, c});
            t.push_back({a, q.b, b});
            t.push_back({c, b, q.c});
            t.push_back({a, b, c});
        }
        m.t = std::move(t);
    }
    std::vector<float> r(m.v.size(), 1e9f);
    for (Tri q : m.t)
        for (auto [a, b] : {std::pair{q.a, q.b}, {q.b, q.c}, {q.c, q.a}}) {
            float l = std::hypot(s[a].u - s[b].u, s[a].v - s[b].v);
            r[a] = std::min(r[a], l);
            r[b] = std::min(r[b], l);
        }
    m.c.resize(m.v.size());
    parallelFor(m.v.size(), 256, [&](size_t i) {
        const Skin& k = s[i];
        m.c[i] = rgb8(k.pic ? k.tint * k.pic->around(k.u, k.v, std::min(r[i], 0.1f) * 0.8f) : k.tint, k.own);
    });
}

static bool readGltf(const std::string& path, Mesh& out, std::string& note) {
    cgltf_options o{};
    o.file.read = readFile;
    o.file.release = freeFile;
    cgltf_data* d = nullptr;
    if (cgltf_parse_file(&o, path.c_str(), &d) != cgltf_result_success) {
        note = "not a readable glTF file";
        return false;
    }

    struct Free {
        cgltf_data* d;

        ~Free() { cgltf_free(d); }
    } guard{d};

    std::string dir = path.substr(0, path.find_last_of("/\\") + 1);
    for (size_t i = 0; i < d->extensions_required_count; i++) {
        std::string e = d->extensions_required[i];
        if (e.find("draco") != e.npos || e.find("meshopt") != e.npos) {
            note = "compressed glTF (" + e + ") is not supported";
            return false;
        }
    }
    if (cgltf_load_buffers(&o, d, path.c_str()) != cgltf_result_success || cgltf_validate(d) != cgltf_result_success) {
        note = "its data is missing or damaged";
        return false;
    }
    std::map<const cgltf_image*, std::shared_ptr<Picture>> pics;
    std::vector<Skin> look;
    auto mul = [](const float* M, vec3 p) {
        return vec3(M[0] * p.x + M[4] * p.y + M[8] * p.z + M[12], M[1] * p.x + M[5] * p.y + M[9] * p.z + M[13],
            M[2] * p.x + M[6] * p.y + M[10] * p.z + M[14]);
    };
    for (size_t ni = 0; ni < d->nodes_count; ni++) {
        cgltf_node& n = d->nodes[ni];
        if (!n.mesh) continue;
        float M[16];
        cgltf_node_transform_world(&n, M);
        std::vector<std::array<float, 16>> bone;
        if (n.skin)
            for (size_t j = 0; j < n.skin->joints_count; j++) {  // skinned: where the bones stand decides, not the node
                float W[16], B[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
                cgltf_node_transform_world(n.skin->joints[j], W);
                if (n.skin->inverse_bind_matrices) cgltf_accessor_read_float(n.skin->inverse_bind_matrices, j, B, 16);
                std::array<float, 16> R{};
                for (int c = 0; c < 4; c++)
                    for (int r = 0; r < 4; r++)
                        for (int k = 0; k < 4; k++) R[size_t(c * 4 + r)] += W[k * 4 + r] * B[c * 4 + k];
                bone.push_back(R);
            }
        for (size_t pi = 0; pi < n.mesh->primitives_count; pi++) {
            cgltf_primitive& p = n.mesh->primitives[pi];
            if (p.type != cgltf_primitive_type_triangles) continue;
            const cgltf_accessor *pos = nullptr, *uv = nullptr, *col = nullptr, *jo = nullptr, *we = nullptr;
            const cgltf_texture_view* tv = p.material && p.material->has_pbr_metallic_roughness
                                               ? &p.material->pbr_metallic_roughness.base_color_texture
                                               : nullptr;
            for (size_t a = 0; a < p.attributes_count; a++) {
                auto& t = p.attributes[a];
                if (t.type == cgltf_attribute_type_position) pos = t.data;
                if (t.type == cgltf_attribute_type_texcoord && t.index == (tv ? tv->texcoord : 0)) uv = t.data;
                if (t.type == cgltf_attribute_type_color && !t.index) col = t.data;
                if (t.type == cgltf_attribute_type_joints && !t.index) jo = t.data;
                if (t.type == cgltf_attribute_type_weights && !t.index) we = t.data;
            }
            if (!pos) continue;
            vec3 base(1.f);
            std::shared_ptr<Picture> pic;
            if (p.material && p.material->has_pbr_metallic_roughness) {
                const float* f = p.material->pbr_metallic_roughness.base_color_factor;
                base = {f[0], f[1], f[2]};
            }
            if (tv && tv->texture && tv->texture->image && uv) {
                auto it = pics.find(tv->texture->image);
                if (it == pics.end()) it = pics.emplace(tv->texture->image, picture(*tv->texture->image, dir)).first;
                pic = it->second;
            }
            uint32_t first = uint32_t(out.v.size());
            bool flip = !n.skin && M[0] * (M[5] * M[10] - M[6] * M[9]) - M[4] * (M[1] * M[10] - M[2] * M[9]) +
                                           M[8] * (M[1] * M[6] - M[2] * M[5]) <
                                       0;
            for (size_t i = 0; i < pos->count; i++) {
                float f[4] = {};
                cgltf_accessor_read_float(pos, i, f, 3);
                vec3 x(f[0], f[1], f[2]), y;
                if (n.skin && jo && we) {
                    uint32_t j[4] = {};
                    float w[4] = {}, sum = 0;
                    cgltf_accessor_read_uint(jo, i, j, 4);
                    cgltf_accessor_read_float(we, i, w, 4);
                    for (int k = 0; k < 4; k++)
                        if (j[k] < bone.size()) {
                            y += mul(bone[j[k]].data(), x) * w[k];
                            sum += w[k];
                        }
                    if (sum > 0)
                        y = y / sum;
                    else
                        y = x;
                } else
                    y = mul(M, x);
                Skin k{0, 0, base, 1, pic.get()};
                if (pic) {
                    float t[2] = {};
                    cgltf_accessor_read_float(uv, i, t, 2);
                    k.u = t[0];
                    k.v = t[1];
                }
                if (col) {
                    float t[4] = {1, 1, 1, 1};
                    cgltf_accessor_read_float(col, i, t, col->type == cgltf_type_vec4 ? 4 : 3);
                    k.tint = base * vec3(t[0], t[1], t[2]);
                }
                if (pic || col || base.x < 0.99f || base.y < 0.99f || base.z < 0.99f) k.own = 0;
                out.v.push_back(y);
                look.push_back(k);
            }  // models with colours of their own keep them
            size_t ic = p.indices ? p.indices->count : pos->count;
            auto g = [&](size_t k) {
                return first + uint32_t(p.indices ? cgltf_accessor_read_index(p.indices, k) : k);
            };
            for (size_t i = 0; i + 2 < ic; i += 3) {
                Tri t{g(i), g(i + 1), g(i + 2)};
                if (flip) std::swap(t.b, t.c);
                if (std::max({t.a, t.b, t.c}) < out.v.size()) out.t.push_back(t);
            }
        }
    }
    paint(out, look);
    return true;
}

static bool readObj(const std::string& path, Mesh& out) {
    std::vector<char> b;
    if (!slurp(path, b)) return false;
    std::istringstream f(std::string(b.begin(), b.end()));
    std::string l;
    bool colors = false;
    while (std::getline(f, l)) {
        std::istringstream s(l);
        std::string k;
        s >> k;
        if (k == "v") {
            vec3 p, c(1.f);
            s >> p.x >> p.y >> p.z;
            if (s >> c.x >> c.y >> c.z)
                colors = true;
            else
                c = vec3(1.f);
            out.v.push_back(p);
            out.c.push_back(rgb8(c, 0));
        }
        if (k == "f") {
            std::vector<uint32_t> id;
            while (s >> k) {
                long i = atol(k.c_str());
                i = i < 0 ? long(out.v.size()) + i : i - 1;
                if (i >= 0 && size_t(i) < out.v.size()) id.push_back(uint32_t(i));
            }
            for (size_t i = 2; i < id.size(); i++) out.t.push_back({id[0], id[i - 1], id[i]});
        }
    }
    if (!colors) out.c.clear();
    return true;
}

static bool readStl(const std::string& path, Mesh& out) {
    std::vector<char> b;
    if (!slurp(path, b)) return false;
    uint32_t n = 0;
    if (b.size() >= 84) memcpy(&n, &b[80], 4);
    auto tri = [&] {
        uint32_t o = uint32_t(out.v.size());
        if (o >= 3) out.t.push_back({o - 3, o - 2, o - 1});
    };
    if (b.size() >= 84 && b.size() >= 84 + size_t(n) * 50 && n) {
        for (uint32_t i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                vec3 p;
                memcpy(&p, &b[84 + size_t(i) * 50 + 12 + size_t(k) * 12], 12);
                out.v.push_back(p);
            }
            tri();
        }
        return true;
    }
    std::istringstream f(std::string(b.begin(), b.end()));
    std::string k;
    int c = 0;
    while (f >> k)
        if (k == "vertex") {
            vec3 p;
            f >> p.x >> p.y >> p.z;
            out.v.push_back(p);
            if (++c % 3 == 0) tri();
        }
    return true;
}

// Gives every part an inside. Parts are the connected pieces; each is made of patches, whose faces meet along edges
// that only two faces share and can therefore all be turned the same way. Closed patches face outwards by their volume,
// others by looking around: the side from which more rays escape is the outside. Parts with big openings are sheets and
// get a thickness.
static Mesh solidParts(Mesh m, float thick, int& parts, int& sheets) {
    {
        std::set<std::array<uint32_t, 3>> had;
        std::erase_if(m.t, [&](Tri t) {
            std::array<uint32_t, 3> k{t.a, t.b, t.c};
            std::sort(k.begin(), k.end());
            return !had.insert(k).second;
        });
    }  // a face modelled from both sides counts once
    using Edge = std::pair<uint32_t, uint32_t>;
    using List = std::vector<uint32_t>;
    auto key = [](uint32_t a, uint32_t b) { return Edge{std::min(a, b), std::max(a, b)}; };
    auto edges = [](Tri t) { return std::array<Edge, 3>{Edge{t.a, t.b}, {t.b, t.c}, {t.c, t.a}}; };
    std::map<Edge, List> edge;
    for (uint32_t i = 0; i < m.t.size(); i++)
        for (auto [a, b] : edges(m.t[i])) edge[key(a, b)].push_back(i);
    BVH bvh;
    bvh.build(m);
    std::vector<Tri> f = m.t;
    std::vector<uint8_t> inPart(f.size(), 0), inPatch(f.size(), 0);
    List to(m.v.size()), stamp(m.v.size(), ~0u), root(m.v.size());
    for (uint32_t i = 0; i < root.size(); i++) root[i] = i;
    Mesh out;
    uint32_t id = 0;
    parts = sheets = 0;
    auto find = [&](uint32_t v) {
        while (root[v] != v) v = root[v] = root[root[v]];
        return v;
    };
    auto flood = [&](std::vector<uint8_t>& seen, uint32_t s, bool turn) {
        List q{s};
        seen[s] = 1;
        for (size_t h = 0; h < q.size(); h++)
            for (auto [a, b] : edges(f[q[h]])) {
                const List& e = edge[key(a, b)];
                if (turn && e.size() != 2) continue;
                for (uint32_t k : e)
                    if (!seen[k]) {
                        seen[k] = 1;
                        if (turn)
                            for (auto [c, d] : edges(f[k]))
                                if (c == a && d == b) {
                                    std::swap(f[k].b, f[k].c);
                                    break;
                                }
                        q.push_back(k);
                    }
            }
        return q;
    };
    auto normal = [](const Mesh& w, Tri t) { return cross(w.v[t.b] - w.v[t.a], w.v[t.c] - w.v[t.a]); };
    auto outward = [&](const List& q) {  // votes for the side the faces look to now, minus votes for the other
        Rng r(7);
        int free = 0, odd = 0;
        size_t n = std::min<size_t>(q.size(), 96);
        for (size_t i = 0; i < n; i++) {
            Tri t = f[q[i * q.size() / n]];
            vec3 c = (m.v[t.a] + m.v[t.b] + m.v[t.c]) / 3.f, u = normalize(normal(m, t));
            for (int k = 0; k < 16; k++) {
                vec3 d = normalize(vec3(r.range(-1, 1), r.range(-1, 1), r.range(-1, 1)));
                if (dot(d, u) < 0) d = -d;
                for (float side : {1.f, -1.f}) {
                    vec3 o = c + u * (side * 1e-4f);
                    int hits = 0;
                    RayHit h;
                    while (hits < 32 && bvh.trace(o, d * side, 8, false, h)) {
                        hits++;
                        o = o + d * (side * (h.t + 1e-5f));
                        h = {};
                    }
                    free += hits ? 0 : int(side);
                    odd += hits & 1 ? -int(side) : 0;
                }
            }
        }
        return std::abs(free) * 50 > int(n) * 16 ? free : odd;
    };
    for (uint32_t s = 0; s < f.size(); s++) {
        if (inPart[s]) continue;
        std::vector<List> patch;
        double area = 0, hole = 0, vol = 0;
        for (uint32_t p : flood(inPart, s, false))
            if (!inPatch[p]) patch.push_back(flood(inPatch, p, true));
        std::map<uint32_t, vec3> loop;
        vec3 o = m.v[f[s].a];
        auto rim = [&](auto g) {
            for (auto& q : patch)
                for (uint32_t k : q)
                    for (auto [a, b] : edges(f[k]))
                        if (edge[key(a, b)].size() == 1) g(a, b);
        };
        rim([&](uint32_t a, uint32_t b) { root[find(a)] = find(b); });
        rim([&](uint32_t a, uint32_t b) { loop[find(a)] += cross(m.v[a] - o, m.v[b] - o) * 0.5f; });
        for (auto& l : loop) hole += length(l.second);
        for (auto& q : patch)
            for (uint32_t k : q) area += 0.5 * length(normal(m, f[k]));
        bool sheet = hole > 0.05 * area;
        parts++;
        sheets += sheet;
        id++;
        uint32_t base = uint32_t(out.v.size());
        size_t first = out.t.size();
        for (auto& q : patch) {
            bool turn = false, open = false;
            for (uint32_t k : q)
                for (auto [a, b] : edges(f[k])) open |= edge[key(a, b)].size() != 2;
            if (sheet) id++;
            if (!sheet) {
                double v = 0;
                for (uint32_t k : q) v += dot(m.v[f[k].a] - o, normal(m, f[k]));
                turn = open ? outward(q) < 0 : v < 0;
            }
            uint32_t v0 = uint32_t(out.v.size());
            size_t t0 = out.t.size();
            for (uint32_t k : q) {
                Tri t = f[k];
                if (turn) std::swap(t.b, t.c);
                for (uint32_t* v : {&t.a, &t.b, &t.c}) {
                    if (stamp[*v] != id) {
                        stamp[*v] = id;
                        to[*v] = uint32_t(out.v.size());
                        out.v.push_back(m.v[*v]);
                        if (!m.c.empty()) out.c.push_back(m.c[*v]);
                    }
                    *v = to[*v];
                }
                out.t.push_back(t);
                vol += dot(m.v[f[k].a] - o, normal(out, t)) / 6;
            }
            if (!sheet) continue;
            uint32_t nv = uint32_t(out.v.size()) - v0;
            size_t t1 = out.t.size();
            std::vector<vec3> n(nv, vec3(0.f));
            for (size_t i = t0; i < t1; i++)
                for (uint32_t v : {out.t[i].a, out.t[i].b, out.t[i].c}) n[v - v0] += normal(out, out.t[i]);
            for (uint32_t i = 0; i < nv; i++) {
                vec3 d = length(n[i]) > 0 ? normalize(n[i]) * (0.5f * thick) : vec3(0.f), x = out.v[v0 + i];
                out.v.push_back(x - d);
                if (!out.c.empty()) out.c.push_back(out.c[v0 + i]);
                out.v[v0 + i] = x + d;
            }
            for (size_t i = t0; i < t1; i++) {
                Tri t = out.t[i];
                out.t.push_back({t.a + nv, t.c + nv, t.b + nv});
            }
            for (uint32_t k : q)
                for (auto [a, b] : edges(f[k]))
                    if (edge[key(a, b)].size() != 2) {
                        uint32_t x = to[a], y = to[b];
                        out.t.push_back({y, x, x + nv});
                        out.t.push_back({y, x + nv, y + nv});
                    }
        }
        if (sheet || std::fabs(vol) > 0.1 * thick * area) continue;
        std::vector<vec3> n(out.v.size() - base, vec3(0.f));  // closed but nearly flat
        for (size_t i = first; i < out.t.size(); i++)
            for (uint32_t v : {out.t[i].a, out.t[i].b, out.t[i].c}) n[v - base] += normal(out, out.t[i]);
        for (size_t i = 0; i < n.size(); i++)
            if (length(n[i]) > 0) out.v[base + i] += normalize(n[i]) * (0.5f * thick);
    }
    return out;
}

// What nothing can get into counts as solid: water is poured around the model on a grid, and the spaces that stay dry
// are filled by dropping their walls, together with faces that lie inside other parts. Rays can then start in the
// middle of the whole thing.
static bool fillHollows(Mesh& m) {
    AABB b;
    for (vec3 p : m.v) b.grow(p);
    vec3 s = b.ext();
    float h = std::max({s.x, s.y, s.z}) / 96;
    vec3 o = b.lo - vec3(3 * h);
    int n[3] = {int(s.x / h) + 7, int(s.y / h) + 7, int(s.z / h) + 7};
    std::vector<uint8_t> g(size_t(n[0]) * n[1] * n[2], 0);
    auto at = [&](vec3 p) -> uint8_t& {
        vec3 q = (p - o) / h;
        auto c = [](float f, int k) { return size_t(std::clamp(int(f), 0, k - 1)); };
        return g[(c(q.z, n[2]) * n[1] + c(q.y, n[1])) * n[0] + c(q.x, n[0])];
    };  // 0 dry, 1 wall, 2 wet
    for (Tri t : m.t) {
        vec3 A = m.v[t.a], u = m.v[t.b] - A, v = m.v[t.c] - A;
        int k = 1 + int(std::max({length(u), length(v), length(u - v)}) / (0.4f * h));
        for (int i = 0; i <= k; i++)
            for (int j = 0; i + j <= k; j++) at(A + u * (float(i) / k) + v * (float(j) / k)) = 1;
    }
    std::vector<size_t> q{0};
    g[0] = 2;
    size_t step[3] = {1, size_t(n[0]), size_t(n[0]) * n[1]};
    while (!q.empty()) {
        size_t c = q.back();
        q.pop_back();
        size_t x[3] = {c % n[0], c / n[0] % n[1], c / step[2]};
        for (int d = 0; d < 3; d++) {
            if (x[d] > 0 && !g[c - step[d]]) {
                g[c - step[d]] = 2;
                q.push_back(c - step[d]);
            }
            if (x[d] + 1 < size_t(n[d]) && !g[c + step[d]]) {
                g[c + step[d]] = 2;
                q.push_back(c + step[d]);
            }
        }
    }
    BVH bvh;
    bvh.build(m);
    std::vector<uint8_t> keep(m.t.size(), 0);
    parallelFor(m.t.size(), 256, [&](size_t i) {
        Tri t = m.t[i];
        vec3 c = (m.v[t.a] + m.v[t.b] + m.v[t.c]) / 3.f, N = cross(m.v[t.b] - m.v[t.a], m.v[t.c] - m.v[t.a]);
        if (!(length(N) > 0)) return;
        N = normalize(N);
        for (vec3 p : {c, (c + m.v[t.a] * 4.f) / 5.f, (c + m.v[t.b] * 4.f) / 5.f, (c + m.v[t.c] * 4.f) / 5.f}) {
            int w = 1;
            for (int k = 1; k <= 6 && w == 1; k++) w = at(p + N * (0.5f * h * k));
            if (w != 0 && !insideSolid(bvh, p + N * 1e-4f)) keep[i] = 1;
        }
    });
    Mesh r;
    std::vector<uint32_t> to(m.v.size(), ~0u);
    for (size_t i = 0; i < m.t.size(); i++)
        if (keep[i]) {
            Tri t = m.t[i];
            for (uint32_t* v : {&t.a, &t.b, &t.c}) {
                if (to[*v] == ~0u) {
                    to[*v] = uint32_t(r.v.size());
                    r.v.push_back(m.v[*v]);
                    if (!m.c.empty()) r.c.push_back(m.c[*v]);
                }
                *v = to[*v];
            }
            r.t.push_back(t);
        }
    if (r.t.size() * 50 > m.t.size() * 49 || r.t.size() < 4) return false;
    BVH rb;
    rb.build(r);
    size_t k = std::min<size_t>(600, r.t.size());
    int bad = 0, was = 0;  // the inside must still lie behind the faces that are left, or nearly so
    for (size_t i = 0; i < k; i++) {
        Tri t = r.t[i * r.t.size() / k];
        vec3 N = cross(r.v[t.b] - r.v[t.a], r.v[t.c] - r.v[t.a]),
             p = (r.v[t.a] + r.v[t.b] + r.v[t.c]) / 3.f - normalize(N) * 1e-3f;
        bad += !insideSolid(rb, p);
        was += !insideSolid(bvh, p);
    }
    if ((bad - was) * 20 > int(k)) return false;
    m = std::move(r);
    return true;
}

// The model comes back centred, with its longest side from -1 to 1. note: what was found, or why it failed.
bool loadModel(const std::string& path, Mesh& out, std::string& note, Mesh* asIs) {
    std::string e = path.substr(std::min(path.size(), path.find_last_of('.') + 1));
    for (char& c : e) c = char(tolower(c));
    Mesh m;
    note.clear();
    bool ok = e == "glb" || e == "gltf" ? readGltf(path, m, note)
              : e == "obj"              ? readObj(path, m)
              : e == "stl"              ? readStl(path, m)
                                        : false;
    if (!ok) {
        if (note.empty())
            note = e == "glb" || e == "gltf" || e == "obj" || e == "stl"
                       ? "could not read the file"
                       : "please use a .glb, .gltf, .obj or .stl file";
        return false;
    }
    AABB b;
    for (Tri t : m.t)
        for (uint32_t v : {t.a, t.b, t.c}) b.grow(m.v[v]);
    vec3 s = b.ext();
    float big = std::max({s.x, s.y, s.z});
    if (m.t.empty() || !(big > 0 && big < 1e18f)) {
        note = "it has no triangles";
        return false;
    }
    for (vec3& p : m.v) p = (p - b.center()) * (2 / big);
    if (asIs) *asIs = m;
    int parts, sheets;
    out = solidParts(weld(m, 2e-6f), 0.02f, parts, sheets);
    note = std::to_string(m.t.size()) + " triangles, " + std::to_string(parts) + (parts == 1 ? " part" : " parts");
    if (sheets)
        note += ", " + std::to_string(sheets) + (sheets == 1 ? " open sheet" : " open sheets") + " given a thickness";
    if (fillHollows(out)) note += ", closed hollows filled";
    return true;
}
