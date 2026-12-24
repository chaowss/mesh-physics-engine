#include "particles.h"
#include "shaders.h"
using namespace gpu;
static constexpr VkBufferUsageFlags SSBO = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

static uint32_t packHalf(float a, float b) {
    auto h = [](float f) -> uint32_t {
        uint32_t x;
        memcpy(&x, &f, 4);
        int e = int(x >> 23 & 255) - 112;
        uint32_t s = x >> 16 & 0x8000, m = x & 0x7fffff;
        if (e <= 0) return s;
        if (e >= 31) return s | 0x7bff;
        return s | uint32_t(e) << 10 | m >> 13;
    };
    return h(a) | h(b) << 16;
}

uint32_t packOct(vec3 n) {
    n = n / (std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z));
    float x = n.x, y = n.y;
    if (n.z < 0) {
        x = (1 - std::fabs(n.y)) * (n.x >= 0 ? 1 : -1);
        y = (1 - std::fabs(n.x)) * (n.y >= 0 ? 1 : -1);
    }
    auto q = [](float f) { return uint32_t(uint16_t(int16_t(std::lround(clampf(f, -1, 1) * 32767)))); };
    return q(x) | q(y) << 16;
}

static uint32_t packColor(vec3 c) {
    auto q = [](float f) { return uint32_t(clampf(f, 0, 1) * 255 + 0.5f); };
    return q(c.x) | q(c.y) << 8 | q(c.z) << 16 | 255u << 24;
}

void Physics::init(Vk& v, uint32_t mb) {
    vk = &v;
    maxBodies = mb;
    maxUnits = mb + 4096;
    maxJobs = mb * 8 + 8192;
    maxHits = std::max(mb * 48u, 262144u);
    maxPatches = std::max(mb * 12u, 32768u);
    const uint32_t MJ = 131072, MS = 1500000;
    auto as = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    bShape = v.buffer(4096 * sizeof(ShapeG), SSBO);
    bSample = v.buffer(MS * sizeof(SampleG), SSBO);
    bBody = v.buffer(mb * sizeof(BodyG), SSBO);
    bPose = v.buffer(mb * sizeof(PoseG), SSBO);
    bSolve = v.buffer(mb * sizeof(SolveG), SSBO);
    bBreak = v.buffer(mb * sizeof(BreakG), SSBO);
    bUnit = v.buffer(maxUnits * sizeof(UnitG), SSBO);
    bJob = v.buffer(maxJobs * sizeof(JobG), SSBO);
    bHit = v.buffer(VkDeviceSize(maxHits) * sizeof(HitG), SSBO);
    bJobHits = v.buffer(maxJobs * 8ull, SSBO);
    for (int i = 0; i < 2; i++) {
        bPatch[i] = v.buffer(VkDeviceSize(maxPatches) * sizeof(PatchG), SSBO);
        bUnitP[i] = v.buffer(maxUnits * 8ull, SSBO);
    }
    bColor = v.buffer(VkDeviceSize(maxPatches) * COLORS * 4, SSBO);
    bNCol = v.buffer(mb * (COLORS / 2) * 4ull, SSBO);
    bCnt = v.buffer(sizeof(CountersG), SSBO | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    bInst = v.buffer(mb * 64ull, SSBO | as);
    bVert = v.buffer((MAXV + SOFTV) * 12ull, SSBO | as);
    bIndex = v.buffer((MAXT + SOFTT) * 12ull, SSBO | as);
    bTriN = v.buffer((MAXT + SOFTT) * 4ull, SSBO);
    bAttr = v.buffer((MAXV + SOFTV) * 8ull, SSBO);
    bGlobals = v.buffer(GSLOTS * GSTRIDE, SSBO);
    bJoint = v.buffer(MJ * sizeof(JointG), SSBO);
    bJointCol = v.buffer(MJ * 4, SSBO);
    for (uint32_t i = 0; i < FRAMES; i++) {
        bStage[i] = v.buffer(mb * (sizeof(BodyG) + sizeof(PoseG) + sizeof(SolveG) + sizeof(BreakG)) + 1024, 0, true);
        bRead[i] = v.buffer(4096, 0, true, true);
        VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        q.queryType = VK_QUERY_TYPE_TIMESTAMP;
        q.queryCount = 64;
        VKC(vkCreateQueryPool(v.dev, &q, nullptr, &qp[i]));
    }
    // top level structure, sized for the maximum body count
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geo.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    geo.geometry.instances.data.deviceAddress = bInst.addr;
    VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
               VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    bi.geometryCount = 1;
    bi.pGeometries = &geo;
    VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(v.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &mb, &sz);
    bTlas = v.buffer(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
    bScratch = v.buffer(
        std::max(sz.buildScratchSize, sz.updateScratchSize) + v.asp.minAccelerationStructureScratchOffsetAlignment,
        SSBO);
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = bTlas.h;
    ci.size = sz.accelerationStructureSize;
    ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    VKC(vkCreateAccelerationStructureKHR(v.dev, &ci, nullptr, &tlas));
    v.setScene(0, tlas, tlas);
#define MK(i, n) pipe[i] = v.compute(n##_spv, sizeof(n##_spv))
    MK(PREPARE, prepare);
    MK(ARGS, args);
    MK(TRACE, trace);
    MK(REDUCE, reduce);
    MK(COLOR, color);
    MK(WARM, warm);
    MK(SOLVE, solve);
    MK(FORCE, force);
    MK(MOVE, move);
    MK(JOINT, joint);
    MK(STOP, stop);
    MK(WAKE, wake);
    MK(ROUSE, rouse);
#undef MK
    clearBodies();
}

int Physics::addShape(Shape s) {
    GpuShape gs;
    gs.cpu = std::make_shared<Shape>(std::move(s));
    const Shape& S = *gs.cpu;
    const Mesh& m = S.mesh;
    ShapeG& g = gs.g;
    Vk& v = *vk;
    if (nVert + m.v.size() > MAXV || nTri + m.t.size() > MAXT ||
        nSample + S.samples.size() > bSample.size / sizeof(SampleG))
        throw std::runtime_error("geometry memory is full");
    g.boxC = S.box.center();
    g.boxH = S.box.ext() * 0.5f;
    g.radius = S.radius;
    g.sampleFirst = nSample;
    g.sampleCount = uint32_t(S.samples.size());
    g.units = (g.sampleCount + UNIT_RAYS - 1) / UNIT_RAYS;
    g.triFirst = nTri;
    g.idxFirst = nTri * 3;
    g.vertFirst = nVert;
    g.triCount = uint32_t(m.t.size());
    std::vector<uint32_t> tn(m.t.size());
    std::vector<vec3> vn(m.v.size(), vec3(0.f));
    std::vector<uvec2> at(m.v.size());
    for (size_t i = 0; i < m.t.size(); i++) {
        Tri t = m.t[i];
        vec3 c = cross(m.v[t.b] - m.v[t.a], m.v[t.c] - m.v[t.a]);
        tn[i] = packOct(length2(c) > 0 ? normalize(c) : vec3(0, 1, 0));
        vn[t.a] += c;
        vn[t.b] += c;
        vn[t.c] += c;
    }
    for (size_t i = 0; i < at.size(); i++) at[i] = {packOct(normalize(vn[i])), m.c.empty() ? 0xFFFFFFFFu : m.c[i]};
    std::vector<SampleG> sm(S.samples.size());
    for (size_t i = 0; i < sm.size(); i++)
        sm[i] = {S.samples[i].s, S.samples[i].d, packOct(S.samples[i].n), S.samples[i].flat};
    v.upload(bVert, nVert * 12ull, m.v.data(), m.v.size() * 12);
    v.upload(bIndex, nTri * 12ull, m.t.data(), m.t.size() * 12);
    v.upload(bTriN, nTri * 4ull, tn.data(), tn.size() * 4);
    v.upload(bAttr, nVert * 8ull, at.data(), at.size() * 8);
    v.upload(bSample, nSample * sizeof(SampleG), sm.data(), sm.size() * sizeof(SampleG));
    // bottom level structure straight from the mesh
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geo.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto& tr = geo.geometry.triangles;
    tr = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    tr.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tr.vertexData.deviceAddress = bVert.addr + nVert * 12ull;
    tr.vertexStride = 12;
    tr.maxVertex = uint32_t(m.v.size()) - 1;
    tr.indexType = VK_INDEX_TYPE_UINT32;
    tr.indexData.deviceAddress = bIndex.addr + nTri * 12ull;
    VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bi.geometryCount = 1;
    bi.pGeometries = &geo;
    uint32_t cnt = g.triCount;
    VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(v.dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &cnt, &sz);
    gs.mem = v.buffer(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
    uint32_t al = v.asp.minAccelerationStructureScratchOffsetAlignment;
    Buffer scr = v.buffer(sz.buildScratchSize + al, SSBO);
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = gs.mem.h;
    ci.size = sz.accelerationStructureSize;
    ci.type = bi.type;
    VKC(vkCreateAccelerationStructureKHR(v.dev, &ci, nullptr, &gs.as));
    bi.dstAccelerationStructure = gs.as;
    bi.scratchData.deviceAddress = (scr.addr + al - 1) / al * al;
    VkAccelerationStructureBuildRangeInfoKHR ri{cnt, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* pr = &ri;
    v.now([&](VkCommandBuffer c) { vkCmdBuildAccelerationStructuresKHR(c, 1, &bi, &pr); });
    v.destroy(scr);
    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    ai.accelerationStructure = gs.as;
    uint64_t ad = vkGetAccelerationStructureDeviceAddressKHR(v.dev, &ai);
    g.blas = {uint32_t(ad), uint32_t(ad >> 32)};
    int id = int(shapes.size());
    v.upload(bShape, id * sizeof(ShapeG), &g, sizeof(g));
    nVert += uint32_t(m.v.size());
    nTri += g.triCount;
    nSample += g.sampleCount;
    shapes.push_back(std::move(gs));
    return id;
}

int Physics::add(const BodyDesc& d) {
    if (bodies.size() >= maxBodies || unitCount + shapes[d.shape].g.units > maxUnits) {
        refused++;
        return -1;
    }
    bodies.push_back(d);
    unitCount += shapes[d.shape].g.units;
    topologyChanged = true;
    return int(bodies.size()) - 1;
}

static void bodyPose(const Shape& s, const BodyDesc& d, vec3& x, quat& q) {
    x = d.pos;
    q = d.rot;
    if (!s.isStatic) {
        mat3 R = toMat(d.rot);
        x = d.pos + R * s.com;
        q = fromMat(R * s.axes);
    }
}

int Physics::addJoint(const JointDesc& d) {
    if (joints.size() >= bJoint.size / sizeof(JointG)) return -1;
    JointG j{};
    vec3 xa, xb;
    quat qa, qb;
    bodyPose(*shapes[bodies[d.a].shape].cpu, bodies[d.a], xa, qa);
    bodyPose(*shapes[bodies[d.b].shape].cpu, bodies[d.b], xb, qb);
    vec3 z = normalize(d.axis), t1, t2;
    basis(z, t1, t2);
    quat f = fromMat(mat3(t1, cross(z, t1), z));
    auto rel = [&](quat q) {
        quat c{-q.x, -q.y, -q.z, q.w};
        quat r = qnormalize(c * f);
        return vec4{r.x, r.y, r.z, r.w};
    };
    j.a = uint32_t(d.a);
    j.b = uint32_t(d.b);
    j.type = d.type;
    j.breakImp = d.breakForce;
    j.la = mulT(toMat(qa), d.anchor - xa);
    j.lb = mulT(toMat(qb), d.anchor - xb);
    j.lo = d.lo;
    j.hi = d.hi;
    j.cone = d.cone;
    j.friction = d.friction;
    j.qa = rel(qa);
    j.qb = rel(qb);
    bodies[d.a].flags |= F_JOINTED;
    bodies[d.b].flags |= F_JOINTED;
    joints.push_back(j);
    jointsDirty = true;
    return int(joints.size()) - 1;
}

void Physics::clearShapes() {
    vkDeviceWaitIdle(vk->dev);
    for (GpuShape& s : shapes) {
        vkDestroyAccelerationStructureKHR(vk->dev, s.as, nullptr);
        vk->destroy(s.mem);
    }
    shapes.clear();
    nVert = nTri = nSample = 0;
}

void Physics::clearBodies() {
    vkDeviceWaitIdle(vk->dev);
    bodies.clear();
    joints.clear();
    jointColorOf.clear();
    jointColorStart.clear();
    jointsDirty = false;
    unitCount = uploaded = 0;
    topologyChanged = true;
    grabBody = -1;
    tick = stepped = refused = 0;
    if (parts) parts->clear();
    vk->now([&](VkCommandBuffer c) {
        for (int i = 0; i < 2; i++) vkCmdFillBuffer(c, bUnitP[i].h, 0, VK_WHOLE_SIZE, 0);
    });
}

void Physics::fillGlobals(GlobalsG& g) {
    g = GlobalsG();
    uint32_t w = tick & 1;
    float h = 1 / (P.rate * P.substeps);
    g.shape = bShape.addr;
    g.samples = bSample.addr;
    g.body = bBody.addr;
    g.pose = bPose.addr;
    g.sb = bSolve.addr;
    g.brk = bBreak.addr;
    g.unit = bUnit.addr;
    g.job = bJob.addr;
    g.hit = bHit.addr;
    g.jobHits = bJobHits.addr;
    g.patchNew = bPatch[w].addr;
    g.patchOld = bPatch[w ^ 1].addr;
    g.unitNew = bUnitP[w].addr;
    g.unitOld = bUnitP[w ^ 1].addr;
    g.jointColor = bJointCol.addr;
    g.joints = uint32_t(joints.size());
    g.colorList = bColor.addr;
    g.nCol = bNCol.addr;
    g.cnt = bCnt.addr;
    g.inst = bInst.addr;
    g.triNormal = bTriN.addr;
    g.joint = bJoint.addr;
    g.vert = bVert.addr;
    g.index = bIndex.addr;
    g.vattr = bAttr.addr;
    g.bodies = uint32_t(bodies.size());
    g.maxHits = maxHits;
    g.maxPatches = maxPatches;
    g.maxJobs = maxJobs;
    g.tick = tick;
    g.gravity = P.gravity;
    g.wakeAll = tick && length(P.gravity - lastGravity) > 0;
    lastGravity = P.gravity;
    g.dt = 1 / P.rate;
    g.h = h;
    g.margin = P.margin;
    g.quality = P.quality;
    g.clusterCos = P.clusterCos;
    g.minCos = P.minCos;
    float hz = std::min(P.hertz, 0.25f / h), hx = 0.25f / h / hz;
    g.omega = 2 * float(M_PI) * hz;
    g.zeta = P.zeta;
    g.stiffMax = hx * hx;
    g.pushMax = P.pushMax;
    g.pushRest = P.pushRest;
    g.linDamp = P.linDamp;
    g.angDamp = P.angDamp;
    g.sleepTime = P.sleeping ? P.sleepTime : 1e30f;
    g.sleepV = P.sleepV;
    g.sleepW = P.sleepV;
    g.warm = P.warm;
    g.restitution = P.restitution;
    g.solverColors = uint32_t(std::min(P.colors, COLORS));
    {
        float jh = std::min(2 * P.hertz, 0.125f / h), o = 2 * float(M_PI) * jh, b1 = 2 * 2.0f + h * o, b2 = h * o * b1,
              b3 = 1 / (1 + b2);
        g.jBias = o / b1;
        g.jMass = b2 * b3;
        g.jImp = b3;
        g.jOmega = o;
        g.jStiffMax = 0.0625f / (h * h * jh * jh);
    }
    g.grabBody = grabBody >= 0 ? uint32_t(grabBody) : ~0u;
    g.grabLocal = grabLocal;
    g.grabTarget = grabTarget;
    g.grabK = grabK;
}

void Physics::buildTlas(VkCommandBuffer c) {
    uint32_t n = uint32_t(bodies.size());
    bool upd = !topologyChanged && n == lastBuildCount && ++sinceBuild < uint32_t(P.rebuildEvery);
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geo.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    geo.geometry.instances.data.deviceAddress = bInst.addr;
    VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
               VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    bi.geometryCount = 1;
    bi.pGeometries = &geo;
    bi.mode = upd ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bi.srcAccelerationStructure = upd ? tlas : VK_NULL_HANDLE;
    bi.dstAccelerationStructure = tlas;
    uint32_t al = vk->asp.minAccelerationStructureScratchOffsetAlignment;
    bi.scratchData.deviceAddress = (bScratch.addr + al - 1) / al * al;
    VkAccelerationStructureBuildRangeInfoKHR ri{n, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* pr = &ri;
    vkCmdBuildAccelerationStructuresKHR(c, 1, &bi, &pr);
    if (!upd) {
        sinceBuild = 0;
        lastBuildCount = n;
        topologyChanged = false;
    }
}

void Physics::record(VkCommandBuffer c, int ticks, uint32_t f) {
    vk->bindScene(c, 0);
    // new bodies
    if (uploaded < bodies.size()) {
        uint32_t n = uint32_t(bodies.size()) - uploaded;
        char* p = (char*)bStage[f].map;
        auto* B = (BodyG*)p;
        auto* X = (PoseG*)(p + n * sizeof(BodyG));
        auto* S = (SolveG*)(p + n * (sizeof(BodyG) + sizeof(PoseG)));
        auto* K = (BreakG*)(p + n * (sizeof(BodyG) + sizeof(PoseG) + sizeof(SolveG)));
        uint32_t uf = 0;
        for (uint32_t i = 0; i < uploaded; i++) uf += shapes[bodies[i].shape].g.units;
        for (uint32_t i = 0; i < n; i++) {
            const BodyDesc& d = bodies[uploaded + i];
            const Shape& s = *shapes[d.shape].cpu;
            BodyG b{};
            PoseG x{};
            SolveG sv{};
            BreakG k{};
            quat q = d.rot;
            vec3 pos = d.pos;
            if (!s.isStatic) {
                mat3 R = toMat(d.rot);
                pos = d.pos + R * s.com;
                q = fromMat(R * s.axes);
                b.invM = 1 / (d.density * s.volume);
                vec3 I = s.inertia;
                if (d.parent >= 0) I = vmax(I, vec3(0.1f * std::max({I.x, I.y, I.z})));
                b.invI = vec3(1 / (d.density * I.x), 1 / (d.density * I.y), 1 / (d.density * I.z));
            }
            b.shape = uint32_t(d.shape);
            b.matl = packHalf(d.friction, d.restitution);
            b.color = packColor(d.color);
            b.parent = uint32_t(d.parent);
            b.strength = d.strength;
            if (d.parent >= 0) {
                const BodyDesc& m = bodies[size_t(d.parent)];
                vec3 mx;
                quat mq;
                bodyPose(*shapes[m.shape].cpu, m, mx, mq);
                mat3 M = toMat(mq);
                vec3 r = mulT(M, pos - mx);
                quat t = fromMat(transpose(M) * toMat(q));
                k.a = {r.x, r.y, r.z, 0};
                k.b = {t.x, t.y, t.z, t.w};
            }
            b.flags = d.flags | (d.parent >= 0 ? F_PIECE : F_ACTIVE) | (d.strength > 0 ? F_FRAGILE : 0) |
                      (s.isStatic ? F_STATIC : 0) | (s.solid ? F_SOLID : 0);
            b.unitFirst = uf;
            b.group = d.group ? d.group << 5 | (d.part & 31) : 0;
            b.ignore = d.ignore;
            uf += shapes[d.shape].g.units;
            x.x = pos;
            x.q = {q.x, q.y, q.z, q.w};
            auto fx = [](float a) { return int(std::lround(double(a) * VEL_SCALE)); };
            sv.v = {fx(d.vel.x), fx(d.vel.y), fx(d.vel.z)};
            sv.w = {fx(d.angVel.x), fx(d.angVel.y), fx(d.angVel.z)};
            B[i] = b;
            X[i] = x;
            S[i] = sv;
            K[i] = k;
        }
        Vk::fullBarrier(c);
        auto cp = [&](const Buffer& dst, VkDeviceSize src, VkDeviceSize st) {
            VkBufferCopy r{src, uploaded * st, n * st};
            vkCmdCopyBuffer(c, bStage[f].h, dst.h, 1, &r);
        };
        cp(bBody, 0, sizeof(BodyG));
        cp(bPose, n * sizeof(BodyG), sizeof(PoseG));
        cp(bSolve, n * (sizeof(BodyG) + sizeof(PoseG)), sizeof(SolveG));
        cp(bBreak, n * (sizeof(BodyG) + sizeof(PoseG) + sizeof(SolveG)), sizeof(BreakG));
        Vk::fullBarrier(c);
        uploaded = uint32_t(bodies.size());
    }
    if (jointsDirty) {  // greedy colouring: joints of one colour never share a body
        std::vector<uint32_t> used(bodies.size(), 0), col(joints.size()), cnt(33, 0);
        for (size_t i = 0; i < joints.size(); i++) {
            bool sa = shapes[bodies[joints[i].a].shape].cpu->isStatic,
                 sb = shapes[bodies[joints[i].b].shape].cpu->isStatic;
            uint32_t m = (sa ? 0 : used[joints[i].a]) | (sb ? 0 : used[joints[i].b]), k = 0;
            while (k < 31 && (m >> k & 1)) k++;
            col[i] = k;
            cnt[k + 1]++;
            used[joints[i].a] |= 1u << k;
            used[joints[i].b] |= 1u << k;
        }
        for (int k = 0; k < 32; k++) cnt[k + 1] += cnt[k];
        jointColorStart = cnt;
        std::vector<uint32_t> list(joints.size()), at(cnt.begin(), cnt.end());
        for (size_t i = 0; i < joints.size(); i++) list[at[col[i]]++] = uint32_t(i);
        vkDeviceWaitIdle(vk->dev);
        vk->upload(bJoint, 0, joints.data(), joints.size() * sizeof(JointG));
        vk->upload(bJointCol, 0, list.data(), list.size() * 4);
        jointsDirty = false;
    }
    vkResetQueryPool(vk->dev, qp[f], 0, 64);
    haveTimes[f] = ticks > 0;
    partStamps[f] = 0;
    Particles* pt = parts && parts->active() ? parts : nullptr;
    if (pt) pt->begin(c);

    struct {
        uint64_t g;
        uint32_t p[4];
    } pc{};

    auto push = [&](uint32_t a, uint32_t b) {
        pc.p[0] = a;
        pc.p[1] = b;
        vkCmdPushConstants(c, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    };
    auto bind = [&](int p) { vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[p]); };
    auto indirect = [&](size_t off) { vkCmdDispatchIndirect(c, bCnt.h, off); };
    uint32_t nb = (uint32_t(bodies.size()) + 63) / 64;
    for (int t = 0; t < ticks && !bodies.empty(); t++) {
        bool last = t == ticks - 1;
        auto stamp = [&](uint32_t i) {
            if (last) vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp[f], i);
        };
        slot++;
        GlobalsG g;
        fillGlobals(g);
        static_assert(sizeof(g) <= GSTRIDE);
        Vk::fullBarrier(c);
        vkCmdUpdateBuffer(c, bGlobals.h, (slot % GSLOTS) * GSTRIDE, sizeof(g), &g);
        vkCmdFillBuffer(c, bCnt.h, 0, VK_WHOLE_SIZE, 0);
        Vk::fullBarrier(c);
        pc.g = globals();
        stamp(0);
        bind(PREPARE);
        push(pt != nullptr, vk->parks);
        vkCmdDispatch(c, nb, 1, 1);
        Vk::fullBarrier(c);
        bind(ARGS);
        push(0, 0);
        vkCmdDispatch(c, 1, 1, 1);
        buildTlas(c);
        Vk::fullBarrier(c);
        stamp(1);
        bind(TRACE);
        push(0, 0);
        indirect(offsetof(CountersG, dTrace));
        Vk::computeBarrier(c);
        stamp(2);
        if (pt) {
            stamp(5);
            pt->rays(c);
            Vk::computeBarrier(c);
            stamp(6);
            partStamps[f] = 1;
            stamp(7);
        }
        bind(WAKE);
        push(0, 0);
        vkCmdDispatch(c, nb, 1, 1);
        Vk::computeBarrier(c);
        bind(REDUCE);
        push(0, 0);
        indirect(offsetof(CountersG, dReduce));
        bind(ROUSE);
        push(0, 0);
        indirect(offsetof(CountersG, dKept));
        Vk::computeBarrier(c);
        bind(ARGS);
        push(1, 0);
        vkCmdDispatch(c, 1, 1, 1);
        Vk::computeBarrier(c);
        bind(COLOR);
        push(0, 0);
        indirect(offsetof(CountersG, dPatch));
        Vk::computeBarrier(c);
        bind(ARGS);
        push(2, 0);
        vkCmdDispatch(c, 1, 1, 1);
        Vk::computeBarrier(c);
        stamp(3);
        auto pass = [&](uint32_t mode) {
            bind(SOLVE);
            for (uint32_t k = 0; k < g.solverColors; k++) {
                push(k, mode);
                indirect(offsetof(CountersG, dColor) + k * 12);
                Vk::computeBarrier(c);
            }
        };
        auto jpass = [&](uint32_t mode) {
            if (joints.empty()) return;
            bind(JOINT);
            for (uint32_t k = 0; k < 32; k++) {
                uint32_t n = jointColorStart[k + 1] - jointColorStart[k];
                if (!n) continue;
                pc.p[2] = n;
                push(jointColorStart[k], mode);
                vkCmdDispatch(c, (n + 63) / 64, 1, 1);
                if (mode) Vk::computeBarrier(c);
            }
        };
        for (int s = 0; s < P.substeps; s++) {
            bind(FORCE);
            push(0, 0);
            vkCmdDispatch(c, nb, 1, 1);
            jpass(0);
            bind(WARM);
            push(0, 0);
            indirect(offsetof(CountersG, dPatch));
            Vk::computeBarrier(c);
            jpass(1);
            pass(1);
            bind(MOVE);
            push(0, 0);
            vkCmdDispatch(c, nb, 1, 1);
            Vk::computeBarrier(c);
            if (pt) {
                bool t = s < 12;
                if (t) stamp(8 + 2 * s);
                pt->substep(c);
                if (t) {
                    stamp(9 + 2 * s);
                    partStamps[f] = 2 + s;
                }
            }
            jpass(2);
            pass(2);
        }
        if (P.restitution) pass(3);
        bind(MOVE);
        push(0, 1);
        vkCmdDispatch(c, nb, 1, 1);
        Vk::computeBarrier(c);
        bind(STOP);
        push(0, 0);
        indirect(offsetof(CountersG, dTrace));
        Vk::computeBarrier(c);
        push(1, 0);
        vkCmdDispatch(c, nb, 1, 1);
        Vk::computeBarrier(c);
        stamp(4);
        tick++;
        stepped = g.bodies;
    }
    if (pt && tick) {
        Vk::fullBarrier(c);
        if (ticks) vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp[f], 40);
        pt->finish(c);
        if (ticks) vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp[f], 41);
    }
    Vk::fullBarrier(c);
    VkBufferCopy r{0, 0, sizeof(CountersG)};
    vkCmdCopyBuffer(c, bCnt.h, bRead[f].h, 1, &r);
    Vk::fullBarrier(c);
}

PhysStats Physics::stats(uint32_t f) {
    PhysStats s;
    memcpy(&s.c, bRead[f].map, sizeof(s.c));
    s.bodies = uint32_t(bodies.size());
    if (!haveTimes[f]) return s;
    uint64_t t[5] = {};
    if (vkGetQueryPoolResults(vk->dev, qp[f], 0, 5, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        double k = vk->props.limits.timestampPeriod * 1e-6;
        s.msAS = float((t[1] - t[0]) * k);
        s.msTrace = float((t[2] - t[1]) * k);
        s.msReduce = float((t[3] - t[2]) * k);
        s.msSolve = float((t[4] - t[3]) * k);
        if (uint32_t n = partStamps[f]) {
            uint64_t q[2];
            auto span = [&](uint32_t a) {
                return vkGetQueryPoolResults(vk->dev, qp[f], a, 2, sizeof(q), q, 8, VK_QUERY_RESULT_64_BIT) ==
                               VK_SUCCESS
                           ? float((q[1] - q[0]) * k)
                           : 0.f;
            };
            float r = span(5), u = 0;
            for (uint32_t i = 0; i + 1 < n; i++) u += span(8 + 2 * i);
            s.msReduce -= r;
            s.msSolve -= u;
            s.msParts = r + u;
            s.msPartRays = r;
            s.msDraw = span(40);
        }
    }
    return s;
}

void Physics::readPoses(std::vector<PoseG>& p, std::vector<SolveG>& s) {
    p.resize(bodies.size());
    s.resize(bodies.size());
    if (p.empty()) return;
    vk->download(bPose, 0, p.data(), p.size() * sizeof(PoseG));
    vk->download(bSolve, 0, s.data(), s.size() * sizeof(SolveG));
}

std::vector<PatchG> Physics::readPatches() {
    CountersG c;
    vk->download(bCnt, 0, &c, sizeof(c));
    std::vector<PatchG> p(c.patches);
    if (c.patches) vk->download(bPatch[(tick - 1) & 1], 0, p.data(), p.size() * sizeof(PatchG));
    return p;
}
