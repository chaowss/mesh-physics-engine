#include "particles.h"
#include "shaders.h"
using namespace gpu;
static constexpr VkBufferUsageFlags SSBO = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
static constexpr uint32_t CX = 128, CY = 64, CZ = 128, CELLS = CX * CY * CZ;

static VkAccelerationStructureKHR makeAS(Vk& v, VkAccelerationStructureTypeKHR type,
    const VkAccelerationStructureGeometryKHR& geo, uint32_t count, Buffer& mem, VkDeviceSize& scratch,
    VkDeviceAddress& addr) {
    VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bi.type = type;
    bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    bi.geometryCount = 1;
    bi.pGeometries = &geo;
    VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(v.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &count, &sz);
    mem = v.buffer(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
    scratch = std::max(scratch, sz.buildScratchSize);
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = mem.h;
    ci.size = sz.accelerationStructureSize;
    ci.type = type;
    VkAccelerationStructureKHR as;
    VKC(vkCreateAccelerationStructureKHR(v.dev, &ci, nullptr, &as));
    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    ai.accelerationStructure = as;
    addr = vkGetAccelerationStructureDeviceAddressKHR(v.dev, &ai);
    return as;
}

static VkAccelerationStructureGeometryKHR instanceGeo(VkDeviceAddress a) {
    VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    g.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    g.geometry.instances.data.deviceAddress = a;
    return g;
}

static VkAccelerationStructureGeometryKHR triangleGeo(VkDeviceAddress v, VkDeviceAddress i, uint32_t nv) {
    VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto& t = g.geometry.triangles;
    t = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    t.vertexData.deviceAddress = v;
    t.vertexStride = 12;
    t.maxVertex = nv - 1;
    t.indexType = VK_INDEX_TYPE_UINT32;
    t.indexData.deviceAddress = i;
    return g;
}

void Particles::init(Vk& v, Physics& p, uint32_t mp) {
    vk = &v;
    ph = &p;
    maxParts = mp;
    auto as = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    auto B = [&](uint64_t n, size_t s) { return v.buffer(n * s, SSBO); };
    const uint32_t SV = Physics::SOFTV, ST = Physics::SOFTT;
    bPart = B(mp, sizeof(PartG));
    bMat = B(256, sizeof(PMatG));
    bTri = B(mp * uint64_t(PTRIS), sizeof(PTriG));
    bDist = B(mp * 6ull, sizeof(DistG));
    bCount = B(CELLS, 4);
    bStart = B(CELLS + 1, 4);
    bCellOf = B(mp, 4);
    bBlock = B(CELLS / PGRID_BLOCK, 4);
    bS0 = B(mp, 16);
    bS1 = B(mp, 16);
    bSx = B(mp, 16);
    bRest = B(mp, 12);
    bBodyCnt = B(p.maxBodies, 4);
    bRegPart = B(mp, 4);
    bRegStart = B(mp + 1, 4);
    bRegAdj = B(mp * 27ull, 4);
    bReg = B(mp, sizeof(PRegG));
    bSkin = B(SV, sizeof(SkinG));
    bSkinRest = B(SV, 12);
    bVtStart = B(SV + 1, 4);
    bVtList = B(ST * 3ull, 4);
    bVertPrev = B(SV, 12);
    bLam = B(mp, 4);
    bStartPos = B(mp, 12);
    bGlob = B(1, sizeof(PGlobG));
    uint32_t ni = p.maxBodies + 1 + mp;
    bInst = v.buffer(ni * 64ull, SSBO | as);
    VkDeviceSize scr = 0;
    VkDeviceAddress ba;
    tlas = makeAS(v, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, instanceGeo(bInst.addr), ni, bTlas, scr, ba);
    v.setScene(1, p.tlas, tlas);
    blas = makeAS(v, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        triangleGeo(p.bVert.addr + p.MAXV * 12ull, p.bIndex.addr + p.MAXT * 12ull, SV), ST, bBlas, scr, ba);
    softBlasAddr = ba;
    bScratch = v.buffer(scr + v.asp.minAccelerationStructureScratchOffsetAlignment, SSBO);
#define MK(i, n) pipe[i] = v.compute(n##_spv, sizeof(n##_spv))
    MK(STEP, pstep);
    MK(DIST, pdist);
    MK(REGION, pregion);
    MK(GRID, pgrid);
    MK(RAY, pray);
    MK(FLUID, pfluid);
    MK(CONTACT, pcontact);
    MK(MESH, pmesh);
    MK(DRAW, pdraw);
#undef MK
    clear();
}

void Particles::clear() {
    if (!vk) return;
    vkDeviceWaitIdle(vk->dev);
    part.clear();
    mats.clear();
    rest.clear();
    soft = Mesh();
    springs.clear();
    springStart.clear();
    regPart.clear();
    regStart.assign(1, 0);
    regAdj.clear();
    regs.clear();
    skin.clear();
    skinRest.clear();
    objects = uploaded = 0;
    softDirty = matsDirty = false;
    emitR = 0;
    killY = -20;
}

float Particles::liquidRest() {
    float s = 0, d = 2.0f / float(LIQ_H);
    for (int x = -2; x <= 2; x++)
        for (int y = -2; y <= 2; y++)
            for (int z = -2; z <= 2; z++) {
                float q = d * d * float(x * x + y * y + z * z);
                if (q < 1) s += (1 - q) * (1 - q) * (1 - q);
            }
    return s;
}

int Particles::add(int mat, vec3 x, vec3 v, float mass, uint32_t obj, vec3 rp) {
    if (part.size() >= maxParts) {
        ph->refused++;
        return -1;
    }
    PartG p{};
    p.x = p.p = x;
    p.v = v;
    p.mat = uint32_t(mat);
    p.invM = mass > 0 ? 1 / mass : 0;
    p.obj = obj;
    part.push_back(p);
    rest.push_back(rp);
    return int(part.size()) - 1;
}

void Particles::cloth(int mat, vec3 o, vec3 du, vec3 dv, int nu, int nv, float density,
    const std::function<vec3(float, float)>& color, const std::function<bool(int, int)>& pin, float bend, float shear,
    float stretch) {
    uint32_t first = uint32_t(part.size()), n = uint32_t((nu + 1) * (nv + 1)), v0 = uint32_t(soft.v.size());
    if (part.size() + n > maxParts || v0 + n > Physics::SOFTV || soft.t.size() + size_t(nu * nv * 2) > Physics::SOFTT)
        return;
    float m = density * length(du) * length(dv) / float(n);
    objects++;
    auto id = [&](int i, int j) { return first + uint32_t(j * (nu + 1) + i); };
    for (int j = 0; j <= nv; j++)
        for (int i = 0; i <= nu; i++) {
            float a = float(i) / nu, b = float(j) / nv;
            vec3 x = o + du * a + dv * b;
            uint32_t k = uint32_t(add(mat, x, vec3(0.f), pin(i, j) ? 0 : m, objects, x));
            soft.v.push_back(x);
            soft.c.push_back(rgb8(color(a, b), 0));
            SkinG s{};
            s.id[0] = k;
            s.w[0] = -1;
            skin.push_back(s);
            skinRest.push_back(x);
        }
    for (int j = 0; j < nv; j++)
        for (int i = 0; i < nu; i++) {
            uint32_t w = uint32_t(nu + 1), a = v0 + uint32_t(j) * w + uint32_t(i), b = a + 1, c = a + w + 1, d = a + w;
            if ((i + j) & 1) {
                soft.t.push_back({a, b, c});
                soft.t.push_back({a, c, d});
            } else {
                soft.t.push_back({a, b, d});
                soft.t.push_back({b, c, d});
            }
        }
    auto link = [&](int i, int j, int k, int l, float comp) {
        if (k < 0 || l < 0 || k > nu || l > nv) return;
        uint32_t a = id(i, j), b = id(k, l);
        springs.push_back({a, b, length(rest[a] - rest[b]), comp});
    };
    for (int j = 0; j <= nv; j++)
        for (int i = 0; i <= nu; i++) {
            link(i, j, i + 1, j, stretch);
            link(i, j, i, j + 1, stretch);
            link(i, j, i + 1, j + 1, shear);
            link(i, j, i - 1, j + 1, shear);
            link(i, j, i + 2, j, bend);
            link(i, j, i, j + 2, bend);
        }
    softDirty = true;
}

bool Particles::jelly(
    int mat, const std::string& key, const Mesh& m, vec3 pos, quat rot, vec3 vel, float a, float density, vec3 color) {
    std::string k = key + "/" + std::to_string(a);
    auto it = lattices.find(k);
    if (it == lattices.end()) {
        Lattice L;
        BVH bvh;
        bvh.build(m);
        AABB box;
        for (vec3 p : m.v) box.grow(p);
        vec3 e = box.ext(), c = box.center();
        int n[3];
        for (int q = 0; q < 3; q++) n[q] = std::max(1, int(std::lround(e[q] / a)));
        float r = a * 0.5f;
        std::map<std::array<int, 3>, uint32_t> at;
        auto depth = [&](vec3 p) {
            float d = bvh.dist(p);
            return insideSolid(bvh, p) ? d : -d;
        };
        for (int x = 0; x < n[0]; x++)
            for (int y = 0; y < n[1]; y++)
                for (int z = 0; z < n[2]; z++) {
                    vec3 p =
                        c + vec3((x - (n[0] - 1) * 0.5f) * a, (y - (n[1] - 1) * 0.5f) * a, (z - (n[2] - 1) * 0.5f) * a);
                    float d = depth(p);
                    if (d < -0.2f * a) continue;
                    for (int q = 0; q < 3 && d < r; q++) {
                        float h = 0.02f * a;
                        vec3 g(depth(p + vec3(h, 0, 0)) - depth(p - vec3(h, 0, 0)),
                            depth(p + vec3(0, h, 0)) - depth(p - vec3(0, h, 0)),
                            depth(p + vec3(0, 0, h)) - depth(p - vec3(0, 0, h)));
                        vec3 t = p + normalize(g) * std::min(r - d, 0.5f * a);
                        float dt = depth(t);
                        if (dt <= d) break;
                        p = t;
                        d = dt;
                    }  // the node's sphere should touch the skin from inside
                    at[{x, y, z}] = uint32_t(L.node.size());
                    L.node.push_back(p);
                }
        if (L.node.empty()) return false;
        L.nb.resize(L.node.size());
        for (auto& kv : at)
            for (int x = -1; x <= 1; x++)
                for (int y = -1; y <= 1; y++)
                    for (int z = -1; z <= 1; z++) {
                        auto o = at.find({kv.first[0] + x, kv.first[1] + y, kv.first[2] + z});
                        if (o == at.end()) continue;
                        if (o->second == kv.second ||
                            depth((L.node[kv.second] + L.node[o->second]) * 0.5f) > -0.15f * a)
                            L.nb[kv.second].push_back(o->second);
                    }
        L.skin.resize(m.v.size());
        parallelFor(m.v.size(), 64, [&](size_t i) {
            std::vector<std::pair<float, uint32_t>> d;
            for (uint32_t j = 0; j < L.node.size(); j++) d.push_back({length(L.node[j] - m.v[i]), j});
            size_t q = std::min<size_t>(8, d.size());
            std::partial_sort(d.begin(), d.begin() + q, d.end());
            float h = std::max(1.7f * a, d[0].first * 1.3f), sum = 0;
            SkinG s{};
            for (size_t j = 0; j < q; j++) {
                float u = 1 - d[j].first * d[j].first / (h * h);
                if (u <= 0) break;
                s.id[j] = d[j].second;
                s.w[j] = u * u * u;
                sum += s.w[j];
            }
            for (float& w : s.w) w /= sum;
            L.skin[i] = s;
        });
        vec3 com;
        mat3 I;
        massProps(m, L.volume, com, I);
        it = lattices.emplace(k, std::move(L)).first;
    }
    const Lattice& L = it->second;
    uint32_t n = uint32_t(L.node.size()), r0 = uint32_t(regs.size()), v0 = uint32_t(soft.v.size());
    if (part.size() + n > maxParts || v0 + m.v.size() > Physics::SOFTV || soft.t.size() + m.t.size() > Physics::SOFTT)
        return false;
    float mass = density * std::fabs(L.volume) / n;
    mat3 R = toMat(rot);
    objects++;
    for (uint32_t i = 0; i < n; i++) {
        regPart.push_back(uint32_t(add(mat, pos + R * L.node[i], vel, mass, objects, L.node[i])));
        vec3 c(0.f);
        for (uint32_t j : L.nb[i]) {
            regAdj.push_back(r0 + j);
            c += L.node[j];
        }
        regStart.push_back(uint32_t(regAdj.size()));
        PRegG g{};
        g.q = {rot.x, rot.y, rot.z, rot.w};
        g.c0 = c / float(L.nb[i].size());
        g.c = pos + R * g.c0;
        regs.push_back(g);
    }
    for (size_t i = 0; i < m.v.size(); i++) {
        soft.v.push_back(pos + R * m.v[i]);
        soft.c.push_back(m.c.empty() ? rgb8(color * color, 0) : m.c[i]);
        SkinG s = L.skin[i];
        for (uint32_t& q : s.id) q += r0;
        skin.push_back(s);
        skinRest.push_back(m.v[i]);
    }
    for (Tri t : m.t) soft.t.push_back({t.a + v0, t.b + v0, t.c + v0});
    softDirty = true;
    return true;
}

uint32_t packOct(vec3 n);

void Particles::uploadSoft() {  // springs by colour, regions, skinning tables, mesh
    std::vector<uint32_t> used(part.size(), 0), col(springs.size()), cnt(33, 0);
    for (size_t i = 0; i < springs.size(); i++) {
        uint32_t m = used[springs[i].a] | used[springs[i].b], k = 0;
        while (k < 31 && (m >> k & 1)) k++;
        col[i] = k;
        cnt[k + 1]++;
        used[springs[i].a] |= 1u << k;
        used[springs[i].b] |= 1u << k;
    }
    for (int k = 0; k < 32; k++) cnt[k + 1] += cnt[k];
    springStart = cnt;
    std::vector<DistG> s(springs.size());
    {
        std::vector<uint32_t> at(cnt.begin(), cnt.end());
        for (size_t i = 0; i < springs.size(); i++) s[at[col[i]]++] = springs[i];
    }
    uint32_t nv = uint32_t(soft.v.size()), nt = uint32_t(soft.t.size());
    std::vector<uint32_t> vs(nv + 1, 0), vl(nt * 3);
    for (Tri t : soft.t) {
        vs[t.a + 1]++;
        vs[t.b + 1]++;
        vs[t.c + 1]++;
    }
    for (uint32_t i = 0; i < nv; i++) vs[i + 1] += vs[i];
    {
        std::vector<uint32_t> at(vs.begin(), vs.end());
        for (uint32_t i = 0; i < nt; i++) {
            vl[at[soft.t[i].a]++] = i;
            vl[at[soft.t[i].b]++] = i;
            vl[at[soft.t[i].c]++] = i;
        }
    }
    std::vector<uvec2> attr(nv);
    for (uint32_t i = 0; i < nv; i++) attr[i] = {packOct(vec3(0, 1, 0)), soft.c[i]};
    // regions that already move keep their rotation: only new ones are written
    vk->upload(bDist, 0, s.data(), s.size() * sizeof(DistG));
    vk->upload(bRegPart, 0, regPart.data(), regPart.size() * 4);
    vk->upload(bRegStart, 0, regStart.data(), regStart.size() * 4);
    vk->upload(bRegAdj, 0, regAdj.data(), regAdj.size() * 4);
    vk->upload(bReg, regsUp * sizeof(PRegG), regs.data() + regsUp, (regs.size() - regsUp) * sizeof(PRegG));
    regsUp = regs.size();
    vk->upload(bSkin, 0, skin.data(), skin.size() * sizeof(SkinG));
    vk->upload(bSkinRest, 0, skinRest.data(), skinRest.size() * 12);
    vk->upload(bVtStart, 0, vs.data(), vs.size() * 4);
    vk->upload(bVtList, 0, vl.data(), vl.size() * 4);
    vk->upload(ph->bVert, (ph->MAXV + uint64_t(vertsUp)) * 12, soft.v.data() + vertsUp, (nv - vertsUp) * 12ull);
    vertsUp = nv;
    vk->upload(ph->bIndex, ph->MAXT * 12ull, soft.t.data(), nt * 12ull);
    vk->upload(ph->bAttr, ph->MAXV * 8ull, attr.data(), nv * 8ull);
    softDirty = false;
}

void Particles::begin(VkCommandBuffer c) {
    uint32_t n = uint32_t(part.size());
    if (!n) return;
    if (matsDirty) {
        vkDeviceWaitIdle(vk->dev);
        vk->upload(bMat, 0, mats.data(), mats.size() * sizeof(PMatG));
        matsDirty = false;
    }
    if (!uploaded) regsUp = vertsUp = 0;
    if (softDirty) {
        vkDeviceWaitIdle(vk->dev);
        uploadSoft();
    }
    if (uploaded < n) {
        uint32_t k = n - uploaded;
        std::vector<PTriG> t(k * PTRIS, {~0u, 0});
        if (k * sizeof(PartG) <= 65536 && k * PTRIS * sizeof(PTriG) <= 65536) {
            Vk::fullBarrier(c);
            vkCmdUpdateBuffer(c, bPart.h, uploaded * sizeof(PartG), k * sizeof(PartG), &part[uploaded]);
            vkCmdUpdateBuffer(
                c, bTri.h, uploaded * uint64_t(PTRIS) * sizeof(PTriG), t.size() * sizeof(PTriG), t.data());
            vkCmdUpdateBuffer(c, bRest.h, uploaded * 12ull, k * 12ull, &rest[uploaded]);
            Vk::fullBarrier(c);
        } else {
            vkDeviceWaitIdle(vk->dev);
            vk->upload(bPart, uploaded * sizeof(PartG), &part[uploaded], k * sizeof(PartG));
            vk->upload(bTri, uploaded * uint64_t(PTRIS) * sizeof(PTriG), t.data(), t.size() * sizeof(PTriG));
            vk->upload(bRest, uploaded * 12ull, &rest[uploaded], k * 12ull);
        }
        uploaded = n;
    }
    PGlobG g{};
    g.part = bPart.addr;
    g.mat = bMat.addr;
    g.tri = bTri.addr;
    g.dist = bDist.addr;
    g.cellCount = bCount.addr;
    g.cellStart = bStart.addr;
    g.cellOf = bCellOf.addr;
    g.blockSum = bBlock.addr;
    g.s0 = bS0.addr;
    g.s1 = bS1.addr;
    g.sx = bSx.addr;
    g.rest = bRest.addr;
    g.bodyCnt = bBodyCnt.addr;
    g.regPart = bRegPart.addr;
    g.regStart = bRegStart.addr;
    g.regAdj = bRegAdj.addr;
    g.reg = bReg.addr;
    g.skin = bSkin.addr;
    g.skinRest = bSkinRest.addr;
    g.vtStart = bVtStart.addr;
    g.vtList = bVtList.addr;
    g.vertPrev = bVertPrev.addr;
    g.inst = bInst.addr;
    g.lam = bLam.addr;
    g.start = bStartPos.addr;
    float R = 0;
    liquid = false;
    for (auto& m : mats) {
        bool l = m.flags & PF_LIQUID;
        liquid |= l;
        R = std::max(R, m.r * (l ? float(LIQ_H) : 2.0f));
    }
    g.count = n;
    g.cells = CELLS;
    g.cell = R * 1.05f;
    g.h = 1 / (ph->P.rate * ph->P.substeps);
    g.dim = {CX, CY, CZ};
    g.maxSpeed = 60;
    g.regs = uint32_t(regs.size());
    g.softVerts = uint32_t(soft.v.size());
    g.softTris = uint32_t(soft.t.size());
    g.softVertFirst = ph->MAXV;
    g.softTriFirst = ph->MAXT;
    g.omega = omega;
    g.killY = killY;
    g.bodies = ph->maxBodies;
    g.softBlas = {uint32_t(softBlasAddr), uint32_t(softBlasAddr >> 32)};
    g.emitPos = emitPos;
    g.emitR = emitR;
    g.emitVel = emitVel;
    Vk::fullBarrier(c);
    vkCmdUpdateBuffer(c, bGlob.h, 0, sizeof(g), &g);
    Vk::fullBarrier(c);
}

void Particles::dispatch(VkCommandBuffer c, int p, uint32_t groups, uint32_t a, uint32_t b, uint32_t d) {
    struct {
        uint64_t g;
        uint32_t p[4];
        uint64_t e;
    } pc{ph->globals(), {a, b, d, 0}, bGlob.addr};

    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[p]);
    vkCmdPushConstants(c, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(c, groups, 1, 1);
}

void Particles::rays(VkCommandBuffer c) { dispatch(c, RAY, (uint32_t(part.size()) + 63) / 64); }

void Particles::substep(VkCommandBuffer c) {
    uint32_t n = uint32_t(part.size()), g64 = (n + 63) / 64, g128 = (n + 127) / 128, g256 = (n + 255) / 256,
             blocks = CELLS / PGRID_BLOCK;
    auto bar = [&] { Vk::computeBarrier(c); };
    vkCmdFillBuffer(c, bBodyCnt.h, 0, std::max<VkDeviceSize>(4, ph->bodies.size() * 4), 0);
    vkCmdFillBuffer(c, bCount.h, 0, VK_WHOLE_SIZE, 0);
    Vk::fullBarrier(c);
    dispatch(c, STEP, g128, 0);
    bar();
    if (!regs.empty())
        for (int k = 0; k < shapeIterations; k++) {
            dispatch(c, REGION, (uint32_t(regs.size()) + 63) / 64, 0);
            bar();
            dispatch(c, REGION, (uint32_t(regs.size()) + 63) / 64, 1);
            bar();
        }
    if (!springs.empty())
        for (int k = 0; k < springIterations; k++)
            for (int q = 0; q < 32; q++) {
                uint32_t m = springStart[q + 1] - springStart[q];
                if (m) {
                    dispatch(c, DIST, (m + 63) / 64, springStart[q], m);
                    bar();
                }
            }
    dispatch(c, GRID, g256, 0);
    bar();
    dispatch(c, GRID, blocks, 1);
    bar();
    dispatch(c, GRID, 1, 2);
    bar();
    dispatch(c, GRID, blocks, 3);
    bar();
    dispatch(c, GRID, g256, 4);
    bar();
    for (int k = 0; k < iterations; k++) {
        if (liquid) {
            dispatch(c, FLUID, g64, uint32_t(k & 1));
            bar();
        }
        dispatch(c, CONTACT, g64, uint32_t(k & 1), k == iterations - 1, uint32_t(k));
        bar();
    }
    dispatch(c, STEP, g128, 1);
    bar();
}

void Particles::finish(VkCommandBuffer c) {
    uint32_t nv = uint32_t(soft.v.size()), nt = uint32_t(soft.t.size()), ni = uint32_t(ph->stepped + 1 + part.size()),
             al = vk->asp.minAccelerationStructureScratchOffsetAlignment;
    VkDeviceAddress scr = (bScratch.addr + al - 1) / al * al;
    auto build = [&](VkAccelerationStructureTypeKHR type, VkAccelerationStructureKHR dst,
                     const VkAccelerationStructureGeometryKHR& geo, uint32_t count) {
        VkAccelerationStructureBuildGeometryInfoKHR bi{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bi.type = type;
        bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        bi.geometryCount = 1;
        bi.pGeometries = &geo;
        bi.dstAccelerationStructure = dst;
        bi.scratchData.deviceAddress = scr;
        VkAccelerationStructureBuildRangeInfoKHR ri{count, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* pr = &ri;
        vkCmdBuildAccelerationStructuresKHR(c, 1, &bi, &pr);
        Vk::fullBarrier(c);
    };
    if (nt) {
        Vk::fullBarrier(c);
        VkBufferCopy cp{ph->MAXV * 12ull, 0, nv * 12ull};
        vkCmdCopyBuffer(c, ph->bVert.h, bVertPrev.h, 1, &cp);
        Vk::fullBarrier(c);
        if (!regs.empty()) {
            dispatch(c, REGION, (uint32_t(regs.size()) + 63) / 64, 0);
            Vk::computeBarrier(c);
        }
        dispatch(c, MESH, (nv + 63) / 64, 0);
        Vk::computeBarrier(c);
        dispatch(c, MESH, (nt + 63) / 64, 1);
        Vk::computeBarrier(c);
        dispatch(c, MESH, (nv + 63) / 64, 2);
        Vk::fullBarrier(c);
        build(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, blas,
            triangleGeo(ph->bVert.addr + ph->MAXV * 12ull, ph->bIndex.addr + ph->MAXT * 12ull, nv), nt);
    }
    dispatch(c, DRAW, (ni + 63) / 64);
    Vk::fullBarrier(c);
    build(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, tlas, instanceGeo(bInst.addr), ni);
}

std::vector<PartG> Particles::read() {
    std::vector<PartG> p(part.size());
    if (!p.empty()) vk->download(bPart, 0, p.data(), p.size() * sizeof(PartG));
    return p;
}
