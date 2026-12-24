// Sand, water beads, cloth and jelly: position based particles stepped inside the rigid body substeps. They find the
// meshes around them with rays, like the bodies do, and push back on them.
#pragma once
#include "physics.h"

struct Particles {
    Vk* vk = nullptr;
    Physics* ph = nullptr;
    uint32_t maxParts = 0;
    int iterations = 2, springIterations = 3, shapeIterations = 1;
    float omega = 1.5f, killY = -20;
    vec3 emitPos, emitVel;
    float emitR = 0;  // particles that fall below killY come back here when emitR > 0
    std::vector<gpu::PartG> part;
    std::vector<gpu::PMatG> mats;
    std::vector<vec3> rest;
    Mesh soft;  // every visible cloth and jelly triangle, bent by its particles

    void init(Vk& v, Physics& p, uint32_t maxParts);

    bool active() const { return !part.empty(); }

    void clear();

    int material(const gpu::PMatG& m) {
        mats.push_back(m);
        smoothWater(smooth);
        return int(mats.size()) - 1;
    }

    bool smooth = true;

    void smoothWater(bool on) {
        smooth = on;
        for (auto& m : mats)
            if (m.flags & PF_LIQUID) m.flags = on ? m.flags | PF_SMOOTH : m.flags & ~PF_SMOOTH;
        matsDirty = true;
    }  // liquids look smooth, or like the beads they are

    bool anySmooth() const {
        for (auto& m : mats)
            if (m.flags & PF_SMOOTH) return true;
        return false;
    }

    static float liquidRest();  // kernel sum of an evenly filled liquid
    int add(int mat, vec3 x, vec3 v, float mass, uint32_t obj = 0, vec3 restPos = vec3(0.f));
    // a sheet of (nu + 1) x (nv + 1) nodes from corner o along du and dv; mass per square metre; pin(i, j) fixes a node
    void cloth(int mat, vec3 o, vec3 du, vec3 dv, int nu, int nv, float density,
        const std::function<vec3(float, float)>& color, const std::function<bool(int, int)>& pin, float bend = 0.02f,
        float shear = 1e-4f, float stretch = 0);
    // a soft copy of a closed mesh, filled with nodes a apart; key names the mesh so that copies are cheap
    bool jelly(int mat, const std::string& key, const Mesh& m, vec3 pos, quat rot, vec3 vel, float a, float density,
        vec3 color);

    void begin(VkCommandBuffer c);
    void rays(VkCommandBuffer c);
    void substep(VkCommandBuffer c);
    void finish(VkCommandBuffer c);  // called by Physics::record

    VkDeviceAddress globals() const { return bGlob.addr; }

    Buffer bInst;  // everything the picture shows
    std::vector<gpu::PartG> read();

private:
    enum { STEP, DIST, REGION, GRID, RAY, FLUID, CONTACT, MESH, DRAW, NPIPE };

    VkPipeline pipe[NPIPE]{};

    struct Lattice {
        std::vector<vec3> node;
        std::vector<std::vector<uint32_t>> nb;
        std::vector<gpu::SkinG> skin;
        float volume = 0;
    };

    std::map<std::string, Lattice> lattices;
    std::vector<gpu::DistG> springs;
    std::vector<uint32_t> springStart, regPart, regStart, regAdj;
    std::vector<gpu::PRegG> regs;
    std::vector<gpu::SkinG> skin;
    std::vector<vec3> skinRest;
    uint32_t objects = 0, uploaded = 0, vertsUp = 0;
    size_t regsUp = 0;
    bool softDirty = false, matsDirty = false, liquid = false;
    VkDeviceAddress softBlasAddr = 0;
    Buffer bPart, bMat, bTri, bDist, bCount, bStart, bCellOf, bBlock, bS0, bS1, bSx, bRest, bBodyCnt, bRegPart,
        bRegStart, bRegAdj, bReg, bSkin, bSkinRest, bVtStart, bVtList, bVertPrev, bLam, bStartPos, bGlob, bTlas, bBlas,
        bScratch;
    VkAccelerationStructureKHR tlas{}, blas{};
    void uploadSoft();
    void dispatch(VkCommandBuffer c, int p, uint32_t groups, uint32_t a = 0, uint32_t b = 0, uint32_t d = 0);
};
