// Turns a textured model into a small .glb without textures: its colours move into the vertices.
//   pack_model in.glb out.glb        (link with the engine's core library)
#include <cstdio>
#include "../src/mesh.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        puts("usage: pack_model in out.glb");
        return 1;
    }
    Mesh solid, m;
    std::string note;
    if (!loadModel(argv[1], solid, note, &m)) {
        printf("%s: %s\n", argv[1], note.c_str());
        return 1;
    }
    m = weld(m, 1e-6f);
    AABB b;
    for (vec3 p : m.v) b.grow(p);
    if (m.c.empty()) m.c.assign(m.v.size(), 0xFFFFFFFFu);
    for (uint32_t& c : m.c) c |= 0xFF000000u;
    size_t nv = m.v.size(), nt = m.t.size(), pos = 0, col = nv * 12, idx = col + nv * 4, end = idx + nt * 12;
    char js[2048];
    int n = snprintf(js, sizeof js,
        R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1},"indices":2}]}],"buffers":[{"byteLength":%zu}],"bufferViews":[{"buffer":0,"byteOffset":%zu,"byteLength":%zu},{"buffer":0,"byteOffset":%zu,"byteLength":%zu},{"buffer":0,"byteOffset":%zu,"byteLength":%zu}],"accessors":[{"bufferView":0,"componentType":5126,"count":%zu,"type":"VEC3","min":[%f,%f,%f],"max":[%f,%f,%f]},{"bufferView":1,"componentType":5121,"normalized":true,"count":%zu,"type":"VEC4"},{"bufferView":2,"componentType":5125,"count":%zu,"type":"SCALAR"}]})",
        end, pos, nv * 12, col, nv * 4, idx, nt * 12, nv, b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z, nv, nt * 3);
    while (n % 4) js[n++] = ' ';
    uint32_t head[5] = {0x46546C67, 2, uint32_t(12 + 8 + n + 8 + end), uint32_t(n), 0x4E4F534A},
             bin[2] = {uint32_t(end), 0x004E4942};
    FILE* f = fopen(argv[2], "wb");
    if (!f) return 1;
    fwrite(head, 4, 5, f);
    fwrite(js, 1, size_t(n), f);
    fwrite(bin, 4, 2, f);
    fwrite(m.v.data(), 12, nv, f);
    fwrite(m.c.data(), 4, nv, f);
    fwrite(m.t.data(), 12, nt, f);
    fclose(f);
    printf("%s: %zu vertices, %zu triangles, %.0f KB\n", argv[2], nv, nt, (28 + n + double(end)) / 1024);
    return 0;
}
