// GPU rigid body world: ray trace -> reduce -> solve, all in compute shaders driven by indirect dispatches.
#pragma once
#include <deque>
#include <memory>
#include "shape.h"
#include "shared.h"
#include "vkx.h"

struct PhysParams {
    float rate = 120;
    int substeps = 4;
    vec3 gravity{0, -9.81f, 0};
    float hertz = 40, zeta = 10, pushMax = 3, pushRest = 0.3f, margin = 0.005f, clusterCos = 0.62f, minCos = 0.2f;
    float angDamp = 0.05f, linDamp = 0.0f, warm = 1.0f, quality = 1.0f, sleepTime = 0.5f, sleepV = 0.03f;
    int colors = 16;
    bool sleeping = true, restitution = true;
    int rebuildEvery = 1;
};

struct PhysStats {
    gpu::CountersG c{};
    float msAS = 0, msTrace = 0, msReduce = 0, msSolve = 0, msParts = 0, msPartRays = 0, msDraw = 0;
    uint32_t bodies = 0;
};  // msParts: particle rays (msPartRays) and substeps, msDraw: skinning and structures for the picture

struct BodyDesc {
    int shape = 0;
    vec3 pos;
    quat rot;
    vec3 vel, angVel;
    float density = 1000, friction = 0.5f, restitution = 0;
    vec3 color = vec3(0.7f);
    uint32_t flags = 0, group = 0, part = 0, ignore = 0;
    int parent = -1;
    float strength = 0;
};  // parent: this is a hidden piece of that fragile body; strength: force that breaks it, 0 = never

// Joint frames are given in world space at creation time; axis is the hinge axis or the middle of the cone.
struct JointDesc {
    int a = 0, b = 0;
    uint32_t type = J_BALL;
    vec3 anchor, axis{0, 1, 0};
    float cone = 4, lo = 1, hi = 0, friction = 0, breakForce = 0;
};

struct GpuShape {
    std::shared_ptr<Shape> cpu;
    gpu::ShapeG g;
    VkAccelerationStructureKHR as{};
    Buffer mem;
};

struct Particles;

struct Physics {
    static constexpr uint32_t MAXV = 3000000, MAXT = 3000000, SOFTV = 400000,
                              SOFTT = 800000;  // vertices and triangles of rigid and soft meshes
    Vk* vk = nullptr;
    PhysParams P;
    Particles* parts = nullptr;
    uint32_t maxBodies, maxUnits, maxJobs, maxHits, maxPatches;
    std::vector<GpuShape> shapes;
    std::vector<BodyDesc> bodies;
    std::vector<gpu::JointG> joints;
    std::vector<uint32_t> jointColorOf, jointColorStart;
    bool jointsDirty = false;
    uint32_t unitCount = 0, uploaded = 0, tick = 0, stepped = 0, refused = 0;
    bool topologyChanged = true;
    int grabBody = -1;
    vec3 grabLocal, grabTarget;
    float grabK = 200;
    vec3 lastGravity;

    void init(Vk& v, uint32_t maxBodies);
    int addShape(Shape s);
    int add(const BodyDesc& d);         // returns the body index
    int addJoint(const JointDesc& d);   // bodies must be at their creation pose
    void clearBodies(), clearShapes();  // shapes only when there are no bodies
    void record(VkCommandBuffer c, int ticks,
        uint32_t frame);  // frame: index of the frame in flight (0..1); stepped: bodies that took part in the last tick
    PhysStats stats(uint32_t frame);

    VkDeviceAddress globals() const { return bGlobals.addr + (slot % GSLOTS) * GSTRIDE; }

    std::vector<gpu::PatchG> readPatches();
    void readPoses(std::vector<gpu::PoseG>& p, std::vector<gpu::SolveG>& s);
    Buffer bPose, bBody, bSolve, bBreak, bInst, bVert, bIndex, bTriN, bAttr;
    VkAccelerationStructureKHR tlas{};
    static constexpr uint32_t FRAMES = 2;

private:
    static constexpr uint32_t GSLOTS = 64, GSTRIDE = 1024;

    enum { PREPARE, ARGS, TRACE, REDUCE, COLOR, WARM, SOLVE, FORCE, MOVE, JOINT, STOP, WAKE, ROUSE, NPIPE };

    VkPipeline pipe[NPIPE]{};
    Buffer bShape, bSample, bUnit, bJob, bHit, bJobHits, bPatch[2], bUnitP[2], bColor, bNCol, bCnt, bGlobals, bJoint,
        bJointCol, bTlas, bScratch, bStage[FRAMES], bRead[FRAMES];
    VkQueryPool qp[FRAMES]{};
    uint32_t slot = 0, nVert = 0, nTri = 0, nSample = 0, lastBuildCount = 0, sinceBuild = 0;
    bool haveTimes[FRAMES]{};
    uint32_t partStamps[FRAMES]{};
    void fillGlobals(gpu::GlobalsG& g);
    void buildTlas(VkCommandBuffer c);
};
