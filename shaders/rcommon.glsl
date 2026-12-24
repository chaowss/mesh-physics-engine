// Shared by the render passes. All images are plain buffers, one row after the other.
struct CamG {
    vec3 eye;
    float tanY;
    vec3 fwd;
    float aspect;
    vec3 right;
    float jx;
    vec3 up;
    float jy;
};

struct GbufG {
    uint n;
    float t;
    uint id;
    uint albedo;
};  // first diffuse surface seen by the pixel

struct MotG {
    vec2 uv;
    float t;
    uint pad;
};  // where that point was in the last frame

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer GbufRef { GbufG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer MotRef { MotG d[]; };

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer PGRef { PGlobG d; };

struct RenderG {
    CamG cam;
    CamG prev;
    uint w;
    uint h;
    uint spp;
    uint frame;
    vec3 sun;
    float exposure;
    uint denoise;
    uint reset;
    uint bounces;
    float sky;
    GbufRef gbuf;
    GbufRef gbufPrev;
    MotRef mot;
    UvecRef direct;
    UvecRef irr;
    UvecRef hist;
    UvecRef histPrev;
    UvecRef ping;
    UvecRef pong;
    UvecRef taa;
    UvecRef taaPrev;
    UintRef color;
    InstanceRef instPrev;
    PGRef parts;
    uint hasParts;
    uint partPrev;  // particles and soft meshes live in a structure of their own, together with the bodies
    uint ow;
    uint oh;
    uint pw;
    uint ph;  // w x h pixels are traced, ow x oh shown, pw x ph were traced in the last frame
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer RenderRef { RenderG d; };

#define V RenderRef(pc.ext).d
#define SKY_ID 0xFFFFFFu
#define PART_BIT 0x800000u
#define SOFT_ID 0x7FFFFFu

uvec2 pack4(vec4 v) { return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw)); }

vec4 unpack4(uvec2 p) { return vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y)); }

vec3 camRay(CamG c, vec2 uv) {
    vec2 s = uv * 2.0 - 1.0;
    return normalize(c.fwd + c.right * (s.x * c.tanY * c.aspect) - c.up * (s.y * c.tanY));
}

float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
