#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require
#include "../src/shared.h"

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer GlobalsRef { GlobalsG d; };

layout(push_constant, scalar) uniform PC {
    GlobalsRef gp;
    uint p0;
    uint p1;
    uint p2;
    uint p3;
    uint64_t ext;
}

pc;
#define G pc.gp.d

vec3 rot(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

vec3 rotInv(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(v, q.xyz);
    return v + q.w * t + cross(t, q.xyz);
}

vec4 qmul(vec4 a, vec4 b) {
    return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

mat3 qmat(vec4 q) {
    vec3 a = q.xyz * 2.0;
    float xx = q.x * a.x, yy = q.y * a.y, zz = q.z * a.z, xy = q.x * a.y, xz = q.x * a.z, yz = q.y * a.z;
    vec3 w = q.w * a;
    return mat3(
        1.0 - yy - zz, xy + w.z, xz - w.y, xy - w.z, 1.0 - xx - zz, yz + w.x, xz + w.y, yz - w.x, 1.0 - xx - yy);
}

mat3 invInertia(vec4 q, vec3 i) {
    mat3 R = qmat(q);
    return mat3(R[0] * i.x, R[1] * i.y, R[2] * i.z) * transpose(R);
}

vec4 qintegrate(vec4 q, vec3 wh) {
    float a = length(wh);
    vec4 d = a > 1e-6 ? vec4(wh * (sin(a * 0.5) / a), cos(a * 0.5)) : vec4(wh * 0.5, 1.0);
    return normalize(qmul(d, q));
}

// 32-bit octahedral unit vectors
uint octPack(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return packSnorm2x16(e);
}

vec3 octUnpack(uint p) {
    vec2 e = unpackSnorm2x16(p);
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-n.z, 0.0);
    n.x += n.x >= 0.0 ? -t : t;
    n.y += n.y >= 0.0 ? -t : t;
    return normalize(n);
}

void basis(vec3 n, out vec3 t1, out vec3 t2) {
    float s = n.z >= 0.0 ? 1.0 : -1.0, a = -1.0 / (s + n.z), b = n.x * n.y * a;
    t1 = vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    t2 = vec3(b, s + n.y * n.y * a, -n.y);
}

uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float rnd(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return float((w >> 22u) ^ w) * 2.3283064365386963e-10;
}

vec3 velV(uint i) { return vec3(G.sb.d[i].v) * float(1.0 / VEL_SCALE); }

vec3 velW(uint i) { return vec3(G.sb.d[i].w) * float(1.0 / VEL_SCALE); }

void addVel(uint i, vec3 dv, vec3 dw) {
    ivec3 a = ivec3(round(clamp(dv, -1900.0, 1900.0) * float(VEL_SCALE))),
          b = ivec3(round(clamp(dw, -1900.0, 1900.0) * float(VEL_SCALE)));
    atomicAdd(G.sb.d[i].v.x, a.x);
    atomicAdd(G.sb.d[i].v.y, a.y);
    atomicAdd(G.sb.d[i].v.z, a.z);
    atomicAdd(G.sb.d[i].w.x, b.x);
    atomicAdd(G.sb.d[i].w.y, b.y);
    atomicAdd(G.sb.d[i].w.z, b.z);
}

mat3 symMat(vec3 d, vec3 o) { return mat3(d.x, o.x, o.y, o.x, d.y, o.z, o.y, o.z, d.z); }

void setInertia(uint i, vec4 q, vec3 ii) {
    mat3 M = invInertia(q, ii);
    G.sb.d[i].iiD = vec3(M[0].x, M[1].y, M[2].z);
    G.sb.d[i].iiO = vec3(M[0].y, M[0].z, M[1].z);
}

bool isAwake(uint i) {
    return (G.body.d[i].flags & (F_ACTIVE | F_STATIC)) == F_ACTIVE && G.pose.d[i].still < G.sleepTime;
}

uint hops(uint i) {
    uint a = G.sb.d[i].alarm;
    return (a >> 3) + 1u >= G.tick ? a & 7u : 0u;
}  // how much further the alarm of this body has to go

uint claimColor(uint a, uint b, bool fixedA, bool fixedB,
    uint col) {  // the solver colour of last tick, if both bodies still have it free; 255: none
    if (col >= G.solverColors) return 255;
    uint bit = 1u << col;
    bool taken = !fixedA && (atomicOr(G.sb.d[a].mask, bit) & bit) != 0;
    if (!taken && !fixedB) taken = (atomicOr(G.sb.d[b].mask, bit) & bit) != 0;
    return taken ? 255 : col;
}

uint patchRoom() {
    return G.maxPatches - min(G.cnt.d.kept, G.maxPatches / 2);
}  // the end of the patch list belongs to the sleepers
