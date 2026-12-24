#include "render.h"
#include "particles.h"
#include "shaders.h"

namespace gpu {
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

struct RenderG {
    CamG cam, prev;
    uint w, h, spp, frame;
    vec3 sun;
    float exposure;
    uint denoise, reset, bounces;
    float sky;
    uint64_t gbuf, gbufPrev, mot, direct, irr, hist, histPrev, ping, pong, taa, taaPrev, color, instPrev, parts;
    uint hasParts, partPrev, ow, oh, pw, ph;
};
}  // namespace gpu

void Renderer::init(Vk& v, Physics& p) {
    vk = &v;
    ph = &p;
    pipe[TRACE] = v.compute(render_spv, sizeof(render_spv));
    pipe[TEMPORAL] = v.compute(temporal_spv, sizeof(temporal_spv));
    pipe[ATROUS] = v.compute(atrous_spv, sizeof(atrous_spv));
    pipe[POST] = v.compute(post_spv, sizeof(post_spv));
    params = v.buffer(8 * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    instPrev = v.buffer(
        p.bInst.size + 64 + (p.parts ? p.parts->maxParts * 64ull : 0), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
}

void Renderer::resize(uint32_t w, uint32_t h) {
    if (w == W && h == H) return;
    vkDeviceWaitIdle(vk->dev);
    for (Buffer* b :
        {&out, &gbuf[0], &gbuf[1], &mot, &direct, &irr, &hist[0], &hist[1], &ping, &pong, &taa[0], &taa[1]})
        vk->destroy(*b);
    W = w;
    H = h;
    VkDeviceSize n = VkDeviceSize(w) * h;
    auto mk = [&](VkDeviceSize s) { return vk->buffer(n * s, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT); };
    out = mk(4);
    mot = mk(16);
    direct = mk(8);
    irr = mk(8);
    ping = mk(8);
    pong = mk(8);
    for (int i = 0; i < 2; i++) {
        gbuf[i] = mk(16);
        hist[i] = mk(8);
        taa[i] = mk(8);
    }
    fresh = true;
}

void Renderer::record(VkCommandBuffer c, const Camera& cam) {
    auto mk = [&](const Camera& k) {
        gpu::CamG g{};
        g.eye = k.eye;
        g.fwd = normalize(k.at - k.eye);
        g.right = normalize(cross(g.fwd, vec3(0, 1, 0)));
        g.up = cross(g.right, g.fwd);
        g.tanY = std::tan(k.fov * float(M_PI) / 360);
        g.aspect = float(W) / H;
        return g;
    };
    auto halton = [](uint32_t i, uint32_t b) {
        float f = 1, r = 0;
        for (; i; i /= b) {
            f /= b;
            r += f * (i % b);
        }
        return r;
    };
    gpu::RenderG r{};
    r.cam = mk(cam);
    r.prev = mk(fresh ? cam : last);
    if (R.denoise) {
        r.cam.jx = halton(frame % 16 + 1, 2) - 0.5f;
        r.cam.jy = halton(frame % 16 + 1, 3) - 0.5f;
    }
    uint32_t pw = w, ph0 = h;
    w = std::clamp(uint32_t(float(W) * R.scale + 0.5f), 1u, W);
    h = std::clamp(uint32_t(float(H) * R.scale + 0.5f), 1u, H);
    r.w = w;
    r.h = h;
    r.ow = W;
    r.oh = H;
    r.pw = fresh ? w : pw;
    r.ph = fresh ? h : ph0;
    r.spp = uint32_t(R.spp);
    r.frame = frame;
    r.exposure = R.exposure;
    r.sky = R.sky;
    r.bounces = uint32_t(R.bounces);
    r.denoise = R.denoise;
    r.reset = fresh;
    r.sun = normalize(vec3(std::cos(cam.sunAngle) * std::cos(cam.sunHeight), std::sin(cam.sunHeight),
        std::sin(cam.sunAngle) * std::cos(cam.sunHeight)));
    int a = frame & 1, b = a ^ 1;
    r.gbuf = gbuf[a].addr;
    r.gbufPrev = gbuf[b].addr;
    r.mot = mot.addr;
    r.direct = direct.addr;
    r.irr = irr.addr;
    r.hist = hist[a].addr;
    r.histPrev = hist[b].addr;
    r.ping = ping.addr;
    r.pong = pong.addr;
    r.taa = taa[a].addr;
    r.taaPrev = taa[b].addr;
    r.color = out.addr;
    r.instPrev = instPrev.addr;
    Particles* pt = ph->parts && ph->parts->active() ? ph->parts : nullptr;
    r.hasParts = pt ? pt->anySmooth() ? 3 : 1 : 0;
    r.partPrev = ph->maxBodies + 1;
    r.parts = pt ? pt->globals() : 0;
    auto keep = [&] {
        VkBufferCopy cp{0, 0, std::max<VkDeviceSize>(64, ph->stepped * 64ull)};
        vkCmdCopyBuffer(c, ph->bInst.h, instPrev.h, 1, &cp);
        if (pt) {
            cp = {(ph->stepped + 1) * 64ull, (ph->maxBodies + 1) * 64ull, pt->part.size() * 64};
            vkCmdCopyBuffer(c, pt->bInst.h, instPrev.h, 1, &cp);
        }
    };
    uint32_t s = frame % 8;
    static_assert(sizeof(r) <= 1024);
    vkCmdUpdateBuffer(c, params.h, s * 1024, sizeof(r), &r);
    if (fresh) keep();
    Vk::fullBarrier(c);
    vk->bindScene(c, pt ? 1 : 0);

    struct {
        uint64_t g;
        uint32_t p[4];
        uint64_t r;
    } pc{ph->globals(), {}, params.addr + s * 1024};

    auto run = [&](int p, uint32_t x, uint32_t y) {
        pc.p[0] = x;
        pc.p[1] = y;
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[p]);
        vkCmdPushConstants(c, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        bool all = p == POST;
        vkCmdDispatch(c, ((all ? W : w) + 7) / 8, ((all ? H : h) + 7) / 8, 1);
        Vk::computeBarrier(c);
    };
    run(TRACE, 0, 0);
    uint32_t it = 0;
    if (R.denoise) {
        run(TEMPORAL, 0, 0);
        for (; it < uint32_t(R.blur); it++) run(ATROUS, 1u << it, it);
    }
    run(POST, 0, it);
    run(POST, 1, it);
    Vk::fullBarrier(c);
    keep();
    Vk::fullBarrier(c);
    last = cam;
    frame++;
    fresh = false;
}
