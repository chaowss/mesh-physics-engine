// Ray traced renderer (compute, same acceleration structure as the physics) with a temporal + wavelet denoiser.
#pragma once
#include "physics.h"
#include "scenes.h"

struct RenderParams {
    int spp = 1, bounces = 2, blur = 4;
    bool denoise = true;
    float exposure = 1.0f, sky = 1.0f, scale = 1.0f;
};  // scale: share of the width and height that is traced, the rest is filled in from earlier frames

struct Renderer {
    Vk* vk = nullptr;
    Physics* ph = nullptr;
    uint32_t W = 0, H = 0;
    RenderParams R;
    Buffer out;  // out: BGRA8, W x H
    void init(Vk& v, Physics& p);
    void resize(uint32_t w, uint32_t h);
    void record(VkCommandBuffer c, const Camera& cam);

    void reset() { fresh = true; }

private:
    enum { TRACE, TEMPORAL, ATROUS, POST, NPIPE };

    VkPipeline pipe[NPIPE]{};
    Buffer params, instPrev, gbuf[2], mot, direct, irr, hist[2], ping, pong, taa[2];
    uint32_t frame = 0, w = 0, h = 0;
    bool fresh = true;
    Camera last;  // w x h: size that was traced last
};
