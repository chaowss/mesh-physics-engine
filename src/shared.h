// Data layouts shared by the C++ host and the GLSL shaders (scalar block layout, so C++ packing matches).
#ifdef __cplusplus
#pragma once
#include <cstdint>
#include "mathx.h"
namespace gpu {
using uint = uint32_t;

struct uvec2 {
    uint x = 0, y = 0;
};

struct uvec3 {
    uint x = 0, y = 0, z = 0;
};

struct uvec4 {
    uint x = 0, y = 0, z = 0, w = 0;
};

struct ivec3 {
    int x = 0, y = 0, z = 0;
};

struct vec4 {
    float x = 0, y = 0, z = 0, w = 0;
};

#define PTR(T) uint64_t
#else
#define PTR(T) T
#endif

#define COLORS 16       // solver colours; conflicts inside a colour are handled by mass splitting
#define JOB_RAYS 64     // rays per trace workgroup
#define UNIT_RAYS 1024  // rays per reduction unit; big meshes are cut into several spatial units
#define UNIT_JOBS 16
#define UNIT_PATCHES 16
#define DISPATCH_W 32768u
#define MASK_STATIC 4u  // instance mask bits: 2 glass, 4 scenery, 8 asleep, 16 water
#define MASK_ASLEEP 8u
#define MASK_WATER 16u       // smooth water, only in the structure for the picture
#define VEL_SCALE 1048576.0  // velocities are fixed point so that parallel impulses add up without locks

#define F_ACTIVE 1u
#define F_STATIC 2u
#define F_NOSLEEP 4u
#define F_CHROME 16u
#define F_GLASS 32u
#define F_CHECKER 64u
#define F_SOLID 128u  // closed scenery: anything that ends up inside is pushed out through the nearest face

#define F_FRAGILE 256u   // shatters when something pushes harder than its strength
#define F_BROKEN 512u    // has shattered: its pieces take over at the next tick
#define F_PIECE 1024u    // part of a fragile body, unseen until that breaks
#define F_JOINTED 2048u  // hangs on a joint

struct ShapeG {
    vec3 boxC;
    float radius;
    vec3 boxH;
    uint sampleFirst;
    uint sampleCount;
    uint units;
    uint triFirst;
    uint idxFirst;
    uint vertFirst;
    uint triCount;
    uvec2 blas;
};

struct SampleG {
    vec3 s;
    float d;
    uint n;
    float flatness;
};

struct BodyG {
    vec3 invI;
    float invM;
    uint shape;
    uint matl;
    uint color;
    uint flags;
    uint unitFirst;
    uint group;
    uint ignore;
    uint touch;
    uint toucher;
    uint parent;
    float strength;
};  // parent: body a piece belongs to; strength: newtons; touch: tick of the last contact between this sleeping body
    // and an awake one (toucher); group: ragdoll id << 5 | part; ignore: parts of the same group it passes through

struct PoseG {
    vec3 x;
    float still;
    vec4 q;
};

struct BreakG {
    vec4 a;
    vec4 b;
};  // waiting piece: place (a) and turn (b) inside its parent; broken body: point hit and reach (a), speed of what hit
    // it (b)

// Everything the solver touches per body, in one place: fixed point velocities, inverse mass (0 for static and
// sleeping bodies), motion since the start of the tick, world inverse inertia (diagonal, off-diagonal xy xz yz).
// mask: colours in use, and before that how loudly a sleeper was called (trace.comp). alarm: tick * 8 + number of
// neighbours, one after the other, that are still to be woken. rush: something comes closer fast, tick << 12 | cm/s.
struct SolveG {
    ivec3 v;
    float invM;
    ivec3 w;
    uint mask;
    vec3 dx;
    uint alarm;
    vec3 dth;
    uint rush;
    vec3 iiD;
    float pad2;
    vec3 iiO;
    float pad3;
};

struct UnitG {
    uint slot;
    uint body;
    uint firstJob;
    uint jobs;
};

struct JobG {
    uint body;
    uint sampleFirst;
    uint count;
    uint pad0;
};

struct HitG {
    vec3 rs;
    uint other;
    uint nB;
    uint nA;
    uint gapXY;
    uint gapZs;
};

struct PointG {
    vec3 rA;
    float sep;
};

struct PatchG {
    uint a;
    uint b;
    vec3 n;
    vec3 ab;
    uint matl;
    uint info;  // info: count | colour << 4 | b fixed << 12 | a fixed << 13 | a fragile << 14 | b fragile << 15
    vec3 cen;
    uint smp01;
    uint smp23;
    float vn0;
    PointG p[4];
    vec3 imp[4];
};

#define J_BALL 1u   // point only, optional cone and twist limits
#define J_HINGE 2u  // free turn about the joint frame's z axis, optional angle limits
#define J_WELD 3u   // rigid, breaks when breakImp is exceeded

struct JointG {
    uint a;
    uint b;
    uint type;
    float breakImp;
    vec3 la;
    float lo;
    vec3 lb;
    float hi;  // anchors in body space; twist or hinge limits (radians)
    vec4 qa;
    vec4 qb;  // joint frame in body space
    float cone;
    float friction;
    uint pad0;
    uint pad1;  // cone half angle (>= pi: none); friction as an angular rate
    vec3 imp;
    float iLo;
    vec3 impA;
    float iHi;
    float iCone;
    float pad2;
    float pad3;
    float pad4;
};

// ---- particles: grains, liquid beads, and the nodes of cloth and jelly ----
#define PF_REST 1u  // stops dead when it hardly moves (keeps heaps from creeping)
#define PF_SOFT 2u  // node of a cloth or jelly: ignores its rest neighbours, drawn by the skinned mesh
#define PF_GLASS 4u
#define PF_LIQUID 8u   // keeps its density instead of colliding bead by bead
#define PF_SMOOTH 16u  // liquid drawn as one smooth body instead of beads
#define LIQ_H 3.6      // reach of a liquid particle in radii
#define PTRIS 3u       // mesh triangles kept per particle for one tick
#define PGRID_BLOCK 256u

struct PartG {
    vec3 x;
    uint mat;
    vec3 v;
    float invM;
    vec3 p;
    uint obj;
};  // x: start of the substep, p: predicted

struct PMatG {
    float r;
    float skin;
    float friction;
    float cohesion;  // radius against particles, radius against meshes
    float damping;
    float shock;
    float backing;
    float stiff;  // shock: lower particles act heavier; backing: how much supported particles hold up bodies
    vec3 color;
    uint flags;
    uint shape;
    float vary;
    uint draw;
    float rest;  // rest: kernel sum of a liquid at rest
};

struct PTriG {
    uint body;
    uint tri;
};  // tri bit 31: use the other side, bit 30: found from inside the body

struct DistG {
    uint a;
    uint b;
    float rest;
    float comp;
};

struct PSortG {
    vec3 p;
    uint id;
};  // id: particle | material << 24

struct PRegG {
    vec4 q;
    vec3 c;
    float pad0;
    vec3 c0;
    float pad1;
};  // jelly region: rotation, centre now and at rest

struct SkinG {
    uint id[8];
    float w[8];
};  // w[0] < 0: vertex sits on particle id[0]

struct InstanceG {
    vec4 r0;
    vec4 r1;
    vec4 r2;
    uint customMask;
    uint sbtFlags;
    uvec2 blas;
};

struct CountersG {
    uint units, jobs, hits, patches;
    uint awake, rays, maxPen, conflicts;
    uint maxSpeed, penCount, dropped,
        kept;  // kept: contacts that sleepers put by, stored from the end of the list downwards
    uvec3 dTrace;
    uvec3 dReduce;
    uvec3 dPatch;
    uvec3 dKept;
    uint colorCount[COLORS];
    uvec3 dColor[COLORS];
};

#ifndef __cplusplus
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer ShapeRef { ShapeG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer SampleRef { SampleG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer BodyRef { BodyG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PoseRef { PoseG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer SolveRef { SolveG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer BreakRef { BreakG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer UnitRef { UnitG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer JobRef { JobG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer HitRef { HitG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PatchRef { PatchG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer JointRef { JointG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer InstanceRef { InstanceG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer UvecRef { uvec2 d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer UintRef { uint d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Vec3Ref { vec3 d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer Vec4Ref { vec4 d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer CountersRef { CountersG d; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer FloatRef { float d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PartRef { PartG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PMatRef { PMatG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PTriRef { PTriG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer DistRef { DistG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PSortRef { PSortG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PRegRef { PRegG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer SkinRef { SkinG d[]; };
#endif
struct PGlobG {
    PTR(PartRef) part;
    PTR(PMatRef) mat;
    PTR(PTriRef) tri;
    PTR(DistRef) dist;
    PTR(UintRef) cellCount;
    PTR(UintRef) cellStart;
    PTR(UintRef) cellOf;
    PTR(UintRef) blockSum;
    PTR(PSortRef) s0;
    PTR(PSortRef) s1;
    PTR(Vec4Ref) sx;
    PTR(Vec3Ref) rest;
    PTR(UintRef) bodyCnt;
    PTR(UintRef) regPart;
    PTR(UintRef) regStart;
    PTR(UintRef) regAdj;
    PTR(PRegRef) reg;
    PTR(SkinRef) skin;
    PTR(Vec3Ref) skinRest;
    PTR(UintRef) vtStart;
    PTR(UintRef) vtList;
    PTR(Vec3Ref) vertPrev;
    PTR(InstanceRef) inst;
    PTR(FloatRef) lam;
    PTR(Vec3Ref) start;  // start: places at the start of the tick
    uint count;
    uint cells;
    float cell;
    float h;
    uvec3 dim;
    float maxSpeed;
    uint regs;
    uint softVerts;
    uint softTris;
    uint softVertFirst;
    uint softTriFirst;
    float omega;
    float killY;
    uint bodies;
    uvec2 softBlas;
    vec3 emitPos;
    float emitR;
    vec3 emitVel;
    float pad0;
};

struct GlobalsG {
    PTR(ShapeRef) shape;
    PTR(SampleRef) samples;
    PTR(BodyRef) body;
    PTR(PoseRef) pose;
    PTR(SolveRef) sb;
    PTR(BreakRef) brk;
    PTR(UnitRef) unit;
    PTR(JobRef) job;
    PTR(HitRef) hit;
    PTR(UvecRef) jobHits;
    PTR(PatchRef) patchNew;
    PTR(PatchRef) patchOld;
    PTR(UvecRef) unitNew;
    PTR(UvecRef) unitOld;
    PTR(UintRef) colorList;
    PTR(UintRef) nCol;
    PTR(CountersRef) cnt;
    PTR(InstanceRef) inst;
    PTR(UintRef) triNormal;
    PTR(JointRef) joint;
    PTR(Vec3Ref) vert;
    PTR(UintRef) index;
    PTR(UvecRef) vattr;
    PTR(UintRef) unused1;
    uint bodies;
    uint maxHits;
    uint maxPatches;
    uint maxJobs;
    uint tick;
    uint joints;
    vec3 gravity;
    float dt;
    float h;
    float margin;
    float quality;
    float clusterCos;
    float minCos;
    float omega;
    float zeta;
    float stiffMax;  // soft contact: frequency, damping, how much stiffer it may get under load
    float pushMax;
    float linDamp;
    float angDamp;
    float sleepTime;
    float sleepV;
    float sleepW;
    float warm;
    uint restitution;
    uint grabBody;
    vec3 grabLocal;
    vec3 grabTarget;
    float grabK;
    float jBias;
    float jMass;
    float jImp;
    uint solverColors;
    float jOmega;
    float jStiffMax;  // point of a joint: frequency, how much stiffer it may get under load
    float pushRest;   // fastest push out of an overlap between things that were not closing in on each other
    uint wakeAll;     // gravity has changed: nobody sleeps on
    PTR(UintRef) jointColor;
};
#ifdef __cplusplus
}  // namespace gpu
#undef PTR
#endif
