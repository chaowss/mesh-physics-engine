// Demo scenes. Shapes are created on first use and shared between scenes.
#pragma once
#include <map>
#include <memory>
#include "particles.h"

struct Camera {
    vec3 eye{4, 2.5f, 6}, at{0, 0.8f, 0};
    float fov = 50, sunAngle = 0.6f, sunHeight = 0.9f;
};

using Opts = std::map<std::string, float>;

struct Scenes {
    Physics& ph;
    std::map<std::string, int> cache;
    std::map<std::string, std::vector<int>> cuts;
    SampleParams sp;
    Rng rng{1};
    std::vector<std::pair<std::string, std::shared_ptr<Mesh>>> guests, things;
    size_t turn = 0;  // loaded models that take the place of the monkey heads, one after the other; things: the ones
                      // that come with the demo

    explicit Scenes(Physics& p) : ph(p) {}

    static const std::vector<std::pair<const char*, const char*>>& list();  // key, title

    void forget() {
        ph.clearBodies();
        ph.clearShapes();
        cache.clear();
        cuts.clear();
    }  // frees the memory of every mesh

    void load(const std::string& key, Camera& cam, const Opts& o = {});
    int shape(const std::string& key, const std::function<Mesh()>& f, int rays = 0, bool isStatic = false,
        const std::function<Mesh()>& skin = {});
    int suzanne(float size, int rays = 0), palace(float size, int rays = 2048);
    // A body that shatters into about n pieces once something changes its speed by more than speed (m/s) at a blow.
    // d.shape is filled in.
    int fragile(BodyDesc d, const std::string& key, const std::function<Mesh()>& f, int n, float speed,
        bool fixed = false, int rays = 0);
    int robot(vec3 p, quat q, vec3 color, uint32_t id, int level = 2, int rays = 0);
    int sand(float r), beads(float r, float cohesion), fabric(float a),
        gel(float a, float stiff);  // particle materials
    void fill(int mat, vec3 lo, vec3 hi, int max, vec3 vel = vec3(0.f),
        float density = 1600);  // block of particles, loosely packed
};

vec3 hue(float h);
Mesh suzanneMesh();
