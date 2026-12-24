// Shared by the particle passes. pc.ext points at the particle globals.
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer PGlobRef { PGlobG d; };

#define S PGlobRef(pc.ext).d

ivec3 cellXyz(vec3 p) { return ivec3(floor(p / S.cell)); }

uint cellId(ivec3 c) {
    uvec3 k = uvec3(c) & (S.dim - 1u);
    return k.x + S.dim.x * (k.z + S.dim.z * k.y);
}

vec3 freeStep(vec3 x, vec3 v, PMatG m) {
    v = (v + G.gravity * S.h) / (1.0 + S.h * m.damping);
    float l = length(v);
    return x + v * (l > S.maxSpeed ? S.maxSpeed / l : 1.0) * S.h;
}

vec3 closestTri(vec3 p, vec3 a, vec3 b, vec3 c) {
    vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return a + ab * (d1 / (d1 - d3));
    vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return a + ac * (d2 / (d2 - d6));
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    float w = 1.0 / (va + vb + vc);
    return a + ab * (vb * w) + ac * (vc * w);
}

// Gap between a sphere at p and one mesh triangle, with the normal pointing away from the surface. Just past an edge
// the triangle still counts as flat, further out it acts as a rounded edge.
bool triGap(PTriG T, vec3 p, float r, out vec3 n, out float s) {
    PoseG B = G.pose.d[T.body];
    ShapeG H = G.shape.d[G.body.d[T.body].shape];
    uint t = T.tri & 0x3FFFFFFFu, o = H.idxFirst + t * 3;
    vec3 q = rotInv(B.q, p - B.x);
    vec3 a = G.vert.d[H.vertFirst + G.index.d[o]], b = G.vert.d[H.vertFirst + G.index.d[o + 1]],
         c = G.vert.d[H.vertFirst + G.index.d[o + 2]], fn = octUnpack(G.triNormal.d[H.triFirst + t]);
    if ((T.tri >> 31) != 0) fn = -fn;
    float h = dot(q - a, fn);
    vec3 f = q - fn * h, e = f - closestTri(f, a, b, c);
    n = fn;
    s = h - r;
    if (dot(e, e) > 0.2 * r * r) {
        if (h < 0.0) return false;
        vec3 d = e + fn * h;
        float l = length(d);
        n = d / l;
        s = l - r;
    }
    n = rot(B.q, n);
    return true;
}
