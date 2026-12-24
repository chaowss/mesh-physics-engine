// Live demo: window, camera, tools and settings panels around the GPU physics world.
#include <chrono>
#include <cstdio>
#include "models.h"
#include "render.h"
#include "shaders.h"
#include "GLFW/glfw3.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#ifdef _WIN32
#include <windows.h>
#endif

#ifdef _WIN32
static FILE* openPipe(const std::string& c) { return _popen(("\"" + c + "\"").c_str(), "wb"); }

static void closePipe(FILE* f) { _pclose(f); }
#else
static FILE* openPipe(const std::string& c) { return popen(c.c_str(), "w"); }

static void closePipe(FILE* f) { pclose(f); }
#endif
#ifdef _WIN32
static std::string utf8(const std::string& s) {
    int n = MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(size_t(n), 0);
    MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, w.data(), n);
    n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string r(size_t(n), 0);
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, r.data(), n, nullptr, nullptr);
    r.resize(size_t(n) - 1);
    return r;
}
#else
static std::string utf8(const std::string& s) { return s; }
#endif
struct Pick {
    vec3 o;
    float p0;
    vec3 d;
    float p1;
    uint32_t body;
    float t;
    vec3 local;
    uint32_t p2;
};

// Sliders that also keep numbers typed after a Ctrl+click within their range
static bool slide(const char* name, float* v, float lo, float hi, const char* fmt = "%.3f", ImGuiSliderFlags f = 0) {
    return ImGui::SliderFloat(name, v, lo, hi, fmt, f | ImGuiSliderFlags_AlwaysClamp);
}

static bool slide(const char* name, int* v, int lo, int hi, const char* fmt = "%d", ImGuiSliderFlags f = 0) {
    return ImGui::SliderInt(name, v, lo, hi, fmt, f | ImGuiSliderFlags_AlwaysClamp);
}

struct App {
    GLFWwindow* win{};
    Vk vk;
    Physics ph;
    Particles pt;
    Scenes* sc{};
    Renderer rn;
    Camera cam;
    float yaw = 0, pitch = 0;
    std::string scene = "pile";
    VkSwapchainKHR swap{};
    std::vector<VkImage> img;
    std::vector<VkImageView> view;
    std::vector<VkSemaphore> doneSem;
    VkExtent2D ext{};
    VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
    bool vsync = false, dirty = false;
    static constexpr uint32_t F = Physics::FRAMES;
    VkCommandBuffer cb[F]{};
    VkFence fence[F]{};
    VkSemaphore acq[F]{};
    VkQueryPool rq[F]{};
    Buffer pickBuf[F];
    VkPipeline pPick{};
    uint32_t fi = 0;
    bool first[F]{true, true};
    PhysStats st;
    float msRender = 0, fps = 0, msFrame = 0;
    double acc = 0;
    bool paused = false, stepOnce = false, lockstep = false;
    float timeScale = 1;
    int maxTicks = 3;
    int thShape = 0;
    float thSize = 0.25f, thSpeed = 15, thDensity = 1000, thFriction = 0.5f, thBounce = 0.0f;
    bool thChrome = false, thGlass = false, thBreak = false, autoFire = false;
    double lastShot = 0;
    Rng rng{7};
    int rays = 256;
    Opts given;  // key=value options from the command line go to the first scene

    struct Count {
        int now, lo, hi;
        const char* what;
    };

    std::map<std::string, Count> counts = {{"pile", {1000, 100, 50000, "Monkeys"}},
        {"giant", {3000, 100, 30000, "Monkeys"}}, {"mix", {600, 10, 20000, "Things"}},
        {"court", {6000, 500, 50000, "Monkeys"}}, {"robots", {60, 1, 3000, "Robots"}},
        {"sand", {100000, 1000, 280000, "Grains"}}, {"water", {60000, 1000, 200000, "Beads"}},
        {"jelly", {24, 1, 60, "Jellies"}}, {"hourglass", {40000, 1000, 60000, "Grains"}},
        {"tower", {4, 1, 10, "Storeys"}}, {"houses", {8, 1, 40, "Palaces"}}, {"tramp", {24, 1, 200, "Monkeys"}},
        {"net", {24, 1, 200, "Monkeys"}}};
    bool thJelly = false;
    int pourSand = -1, pourWater = -1, gelMat = -1;
    float pourAt = 0, grain = 0.01f;
    int autoPour = 0;
    Pick pick{};
    bool grabbing = false;
    float grabDist = 2;
    int winAt[4]{};                  // place and size of the window before it filled the screen
    float panelW = 0, panelFor = 0;  // width of the controls, height of the window they were fitted to
    float simTime = 0;
    std::string shot;
    float shotAt = 0;
    Buffer shotBuf;  // --shot file.png --after seconds: save the window and quit
    // --video file.mp4 --secs n: every frame advances 1/60 s and goes to ffmpeg, however long it takes. ex..az and
    // ex2..az2 move the camera, orbit turns it.
    std::string video, ffmpeg = "ffmpeg", codec = "-c:v libx264 -preset medium -crf 18";
    float secs = 10, uiScale = 0, fireRate = 50;
    int uiMode = 2, vframe = 0;
    FILE* pipe = nullptr;
    Buffer vbuf[Physics::FRAMES];
    bool vfull[Physics::FRAMES]{};
    Camera camA, camB;
    std::string caption, caption2, logFile;
    ImFont* capFont = nullptr;  // --caption, --sub: text in the lower left corner
    // --bench secs --log file: run live, append one line of averages to the file and quit
    bool autoRes = true;
    double resAt =
        0;  // --res 0.7: fixed share of the resolution to trace; otherwise as much as leaves 60 pictures per second

    struct Bench {
        float secs = 0;
        double t0 = -1, res = 0, render = 0, phys = 0, part[5] = {}, awake = 0, worst = 0;
        int frames = 0, n = 0;
        float sim0 = 0;
    } bench;

    // models from files: dropped onto the window or named with --model. solid: made of closed parts, so that it can be
    // a body; asIs: every triangle of the file, for scenery
    struct Model {
        std::string name;
        std::shared_ptr<Mesh> solid, asIs;
    };

    std::vector<Model> models;
    int modelPick = 0;
    bool modelHeads = false, memoryFull = false;
    float scenerySize = 6, skip = 0;
    std::string note;
    double noteUntil = 0;
    int fuzz = 0, fuzzHold = 0, fuzzFrames = 0;
    float fuzzLoad = 1;
    Rng frz{1};
    std::vector<std::string> shipped;  // --fuzz seed: random clicks, keys, files and window sizes for --secs seconds,
                                       // to see whether anything breaks
    static constexpr int PALACE = 6, MODEL = 7;  // entries of the list of throwables

    double clock() const { return video.empty() ? glfwGetTime() : vframe / 60.0; }

    void flushVideo(uint32_t i) {
        if (vfull[i]) {
            fwrite(vbuf[i].map, 1, size_t(ext.width) * ext.height * 4, pipe);
            vfull[i] = false;
        }
    }

    void orient() {
        vec3 d = normalize(cam.at - cam.eye);
        yaw = std::atan2(d.x, -d.z);
        pitch = std::asin(clampf(d.y, -1, 1));
    }

    vec3 dir() const { return {std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)}; }

    void load(const std::string& s) {
        Opts o;
        if (s != scene) ph.P.substeps = 4;
        if (s == scene || simTime == 0)
            o = given;
        else
            given.clear();
        scene = s;
        auto c = counts.find(s);
        if (c != counts.end()) {
            if (simTime == 0 && o.count("n")) c->second.now = int(o["n"]);
            o["n"] = float(c->second.now);
        }
        pourSand = pourWater = gelMat = -1;
        ph.P.sleeping = true;
        sc->sp.count = rays;
        sc->guests.clear();
        if (modelHeads)
            for (auto& m : models) sc->guests.push_back({m.name, m.solid});
        if (memoryFull) sc->forget();
        memoryFull = false;
        try {
            sc->load(s, cam, o);
        } catch (const std::runtime_error&) {
            sc->forget();
            sc->load(s, cam, o);
        }
        auto key = [&](Camera& c, const char* e) {
            auto g = [&](const char* k, float& v) {
                auto i = o.find(std::string(k) + e);
                if (i != o.end()) v = i->second;
            };
            g("ex", c.eye.x);
            g("ey", c.eye.y);
            g("ez", c.eye.z);
            g("ax", c.at.x);
            g("ay", c.at.y);
            g("az", c.at.z);
            g("fov", c.fov);
            g("sun", c.sunAngle);
        };
        key(cam, "");
        camA = camB = cam;
        key(camB, "2");
        orient();
        rn.reset();
        acc = 0;
        simTime = 0;
        grabbing = false;
        if (ph.refused) say("That is more than the demo has room for, so some of it was left out.");
    }

    bool makeSwap() {  // waits while the window is minimised; false if it was closed meanwhile
        vkDeviceWaitIdle(vk.dev);
        VkSurfaceCapabilitiesKHR c;
        for (;;) {
            int w = 0, h = 0;
            glfwGetFramebufferSize(win, &w, &h);
            vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk.pd, vk.surface, &c);
            ext = c.currentExtent.width != UINT32_MAX ? c.currentExtent : VkExtent2D{uint32_t(w), uint32_t(h)};
            if (w && h && ext.width && ext.height) break;
            if (glfwWindowShouldClose(win)) return false;
            glfwWaitEventsTimeout(0.1);
        }
        uint32_t n = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(vk.pd, vk.surface, &n, nullptr);
        std::vector<VkPresentModeKHR> pm(n);
        vkGetPhysicalDeviceSurfacePresentModesKHR(vk.pd, vk.surface, &n, pm.data());
        VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
        if (!vsync)
            for (auto want : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR})
                if (std::find(pm.begin(), pm.end(), want) != pm.end()) {
                    mode = want;
                    break;
                }
        vkGetPhysicalDeviceSurfaceFormatsKHR(vk.pd, vk.surface, &n, nullptr);
        std::vector<VkSurfaceFormatKHR> sf(n);
        vkGetPhysicalDeviceSurfaceFormatsKHR(vk.pd, vk.surface, &n, sf.data());
        VkColorSpaceKHR cs = sf[0].colorSpace;
        for (auto& s : sf)
            if (s.format == fmt) cs = s.colorSpace;
        VkSwapchainCreateInfoKHR si{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        si.surface = vk.surface;
        si.minImageCount = std::max(3u, c.minImageCount);
        if (c.maxImageCount) si.minImageCount = std::min(si.minImageCount, c.maxImageCount);
        si.imageFormat = fmt;
        si.imageColorSpace = cs;
        si.imageExtent = ext;
        si.imageArrayLayers = 1;
        si.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        (c.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        si.preTransform = c.currentTransform;
        si.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        si.presentMode = mode;
        si.clipped = VK_TRUE;
        si.oldSwapchain = swap;
        VkSwapchainKHR ns;
        VKC(vkCreateSwapchainKHR(vk.dev, &si, nullptr, &ns));
        for (auto v : view) vkDestroyImageView(vk.dev, v, nullptr);
        for (auto s : doneSem) vkDestroySemaphore(vk.dev, s, nullptr);
        if (swap) vkDestroySwapchainKHR(vk.dev, swap, nullptr);
        swap = ns;
        vkGetSwapchainImagesKHR(vk.dev, swap, &n, nullptr);
        img.resize(n);
        view.resize(n);
        doneSem.resize(n);
        vkGetSwapchainImagesKHR(vk.dev, swap, &n, img.data());
        VkSemaphoreCreateInfo ss{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (uint32_t i = 0; i < n; i++) {
            VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            v.image = img[i];
            v.viewType = VK_IMAGE_VIEW_TYPE_2D;
            v.format = fmt;
            v.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VKC(vkCreateImageView(vk.dev, &v, nullptr, &view[i]));
            VKC(vkCreateSemaphore(vk.dev, &ss, nullptr, &doneSem[i]));
        }
        rn.resize(ext.width, ext.height);
        dirty = false;
        return true;
    }

    void init(int argc, char** argv) {
        bool validate = false;
        int gpu = -1, w = 1600, h = 900;
        uint32_t most = 65536;
        std::vector<std::string> files;
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            size_t eq = a.find('=');
            if (a[0] != '-' && eq != std::string::npos) given[a.substr(0, eq)] = float(atof(a.c_str() + eq + 1));
            if (a == "--validate") validate = true;
            if (a == "--gpu" && i + 1 < argc) gpu = atoi(argv[++i]);
            if (a == "--scene" && i + 1 < argc) scene = argv[++i];
            if (a == "--n" && i + 1 < argc) given["n"] = float(atof(argv[++i]));
            if (a == "--rays" && i + 1 < argc) rays = atoi(argv[++i]);
            if (a == "--max" && i + 1 < argc) most = uint32_t(atoi(argv[++i]));
            if (a == "--shot" && i + 1 < argc) shot = argv[++i];
            if (a == "--after" && i + 1 < argc) shotAt = float(atof(argv[++i]));
            if (a == "--autofire") autoFire = true;
            if (a == "--fire" && i + 1 < argc) {
                autoFire = true;
                fireRate = float(atof(argv[++i]));
            }
            if (a == "--shape" && i + 1 < argc) thShape = atoi(argv[++i]);
            if (a == "--thsize" && i + 1 < argc) thSize = float(atof(argv[++i]));
            if (a == "--speed" && i + 1 < argc) thSpeed = float(atof(argv[++i]));
            if (a == "--density" && i + 1 < argc) thDensity = float(atof(argv[++i]));
            if (a == "--skip" && i + 1 < argc) skip = float(atof(argv[++i]));
            if (a == "--model" && i + 1 < argc) files.push_back(utf8(argv[++i]));
            if (a == "--heads") modelHeads = true;
            if (a == "--fuzz" && i + 1 < argc) {
                fuzz = atoi(argv[++i]);
                frz = Rng(uint64_t(fuzz));
                shipped = modelFiles();
            }
            if (a == "--load" && i + 1 < argc) fuzzLoad = float(atof(argv[++i]));
            if (a == "--video" && i + 1 < argc) video = argv[++i];
            if (a == "--ffmpeg" && i + 1 < argc) ffmpeg = argv[++i];
            if (a == "--codec" && i + 1 < argc) codec = argv[++i];
            if (a == "--secs" && i + 1 < argc) secs = float(atof(argv[++i]));
            if (a == "--ui" && i + 1 < argc) uiMode = atoi(argv[++i]);
            if (a == "--uiscale" && i + 1 < argc) uiScale = float(atof(argv[++i]));
            if (a == "--spp" && i + 1 < argc) rn.R.spp = atoi(argv[++i]);
            if (a == "--caption" && i + 1 < argc) caption = argv[++i];
            if (a == "--sub" && i + 1 < argc) caption2 = argv[++i];
            if (a == "--bench" && i + 1 < argc) bench.secs = float(atof(argv[++i]));
            if (a == "--log" && i + 1 < argc) logFile = argv[++i];
            if (a == "--res" && i + 1 < argc) {
                autoRes = false;
                rn.R.scale = clampf(float(atof(argv[++i])), 0.25f, 1);
            }
            if (a == "--video" || a == "--shot") autoRes = false;
            if (a == "--jelly") thJelly = true;
            if (a == "--beads") pt.smooth = false;
            if (a == "--break") thBreak = true;
            if (a == "--glass") thGlass = true;
            if (a == "--pour" && i + 1 < argc) autoPour = std::string(argv[++i]) == "water" ? 2 : 1;
            if (a == "--size" && i + 2 < argc) {
                w = atoi(argv[++i]);
                h = atoi(argv[++i]);
            }
        }
        Vk::loadDriver();
        glfwInitVulkanLoader(vkGetInstanceProcAddr);
        if (!glfwInit()) throw std::runtime_error("could not open a window");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        win = glfwCreateWindow(w, h, "Ray traced physics", nullptr, nullptr);
        if (!win) throw std::runtime_error("could not open a window");
        uint32_t n = 0;
        const char** ge = glfwGetRequiredInstanceExtensions(&n);
        if (!ge) throw std::runtime_error("this system has no Vulkan window support");
        vk.createInstance({ge, ge + n}, validate);
        VKC(glfwCreateWindowSurface(vk.inst, win, nullptr, &vk.surface));
        vk.createDevice(gpu);
        if (vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            for (auto [name, many] :
                std::initializer_list<std::pair<const char*, int>>{{"pile", 10000}, {"giant", 6000}, {"mix", 1500},
                    {"court", 16000}, {"robots", 300}, {"sand", 150000}, {"water", 100000}})
                counts[name].now = many;
        ph.init(vk, most);
        pt.init(vk, ph, 300000);
        ph.parts = &pt;
        sc = new Scenes(ph);
        rn.init(vk, ph);
        makeSwap();
        pPick = vk.compute(pick_spv, sizeof(pick_spv));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fc.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VkSemaphoreCreateInfo ss{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        q.queryType = VK_QUERY_TYPE_TIMESTAMP;
        q.queryCount = 2;
        for (uint32_t i = 0; i < F; i++) {
            cb[i] = vk.cmd();
            VKC(vkCreateFence(vk.dev, &fc, nullptr, &fence[i]));
            VKC(vkCreateSemaphore(vk.dev, &ss, nullptr, &acq[i]));
            VKC(vkCreateQueryPool(vk.dev, &q, nullptr, &rq[i]));
            pickBuf[i] = vk.buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true);
            ((Pick*)pickBuf[i].map)->body = ~0u;
        }
        ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::GetIO().ConfigDebugHighlightIdConflicts = false;
        ImGui::StyleColorsDark();
        auto& s = ImGui::GetStyle();
        s.WindowRounding = 6;
        s.FrameRounding = 4;
        s.Colors[ImGuiCol_WindowBg].w = 0.82f;
        float sx = uiScale > 0 ? uiScale : ImGui_ImplGlfw_GetContentScaleForWindow(win);
        s.ScaleAllSizes(sx);
        s.FontScaleMain = sx;
        ImGui_ImplGlfw_InitForVulkan(win, true);
        ImGui_ImplVulkan_LoadFunctions(
            VK_API_VERSION_1_3, [](const char* f, void* u) { return vkGetInstanceProcAddr((VkInstance)u, f); },
            vk.inst);
        ImGui_ImplVulkan_InitInfo ii{};
        ii.ApiVersion = VK_API_VERSION_1_3;
        ii.Instance = vk.inst;
        ii.PhysicalDevice = vk.pd;
        ii.Device = vk.dev;
        ii.QueueFamily = vk.qf;
        ii.Queue = vk.queue;
        ii.DescriptorPoolSize = 64;
        ii.MinImageCount = 2;
        ii.ImageCount = uint32_t(img.size());
        ii.UseDynamicRendering = true;
        auto& pr = ii.PipelineInfoMain.PipelineRenderingCreateInfo;
        pr = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        pr.colorAttachmentCount = 1;
        pr.pColorAttachmentFormats = &fmt;
        ImGui_ImplVulkan_Init(&ii);
        ImGui::GetIO().Fonts->AddFontDefault();
        for (const char* f : {"C:/Windows/Fonts/segoeuib.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"})
            if (FILE* t = fopen(f, "rb")) {
                fclose(t);
                capFont = ImGui::GetIO().Fonts->AddFontFromFileTTF(f);
                break;
            }
        if (given.count("rate")) ph.P.rate = given["rate"];
        if (given.count("slow")) timeScale = given["slow"];
        bool heads = modelHeads;
        modelHeads = false;
        int kind = thShape;
        for (auto& f : files) import(f);
        modelHeads = heads;
        if (kind) thShape = kind;
        load(scene);
        glfwSetWindowUserPointer(win, this);
        glfwSetDropCallback(win, [](GLFWwindow* w, int n, const char** f) {
            for (int i = 0; i < n; i++) ((App*)glfwGetWindowUserPointer(w))->import(f[i]);
        });
        for (int k = int(skip * ph.P.rate); k > 0; k--) {
            vk.now([&](VkCommandBuffer c) { ph.record(c, 1, 0); });
            simTime += 1 / ph.P.rate;
        }
    }

    std::pair<std::string, std::function<Mesh()>> thrown() {  // name and mesh of the selected shape
        float s = thSize;
        auto key = [&](const char* n) { return std::string(n) + std::to_string(s); };
        auto big = [](Mesh m, float k) {
            for (vec3& p : m.v) p *= k;
            return m;
        };
        switch (thShape) {
            case 1:
                return {key("t_torus"), [=] { return makeTorus(0.75f * s, 0.25f * s, 48, 24); }};
            case 2:
                return {key("t_box"), [=] { return makeBox(vec3(0.7f * s)); }};
            case 3:
                return {key("t_sphere"), [=] { return makeSphere(0.8f * s, 32, 16); }};
            case 4:
                return {key("t_bowl"), [=] {
                            return makeLathe({{0.0f, 0.0f}, {0.12f * 3 * s, 0.0f}, {0.75f * s, 0.24f * s},
                                                 {0.96f * s, 0.6f * s}, {0.90f * s, 0.6f * s}, {0.70f * s, 0.285f * s},
                                                 {0.345f * s, 0.06f * s}, {0.0f, 0.06f * s}},
                                48);
                        }};
            case 5:
                return {key("t_stick"), [=] { return makeBox({2.5f * s, 0.08f * s, 0.08f * s}); }};
            case PALACE:
                return {key("t_palace"), [=] { return big(makeCourtyard(6, 9.6f, 1, false), 0.25f * s); }};
            case MODEL:
                if (modelPick < int(models.size())) {
                    const Model& m = models[size_t(modelPick)];
                    return {key(m.name.c_str()), [=, x = m.solid] { return big(*x, s); }};
                }
                [[fallthrough]];
            default:
                return {key("suzanne"), [=] { return big(suzanneMesh(), s); }};
        }
    }

    void say(const std::string& s) {
        note = s;
        noteUntil = glfwGetTime() + 8;
    }

    void import(const std::string& path) {
        std::string file = path.substr(path.find_last_of("/\\") + 1), info;
        Model m;
        m.solid = std::make_shared<Mesh>();
        m.asIs = std::make_shared<Mesh>();
        static int count = 0;
        if (!loadModel(path, *m.solid, info, m.asIs.get())) {
            say("Could not use " + file + ": " + info);
            return;
        }
        m.name = file + "#" + std::to_string(++count);
        models.push_back(m);
        modelPick = int(models.size()) - 1;
        thShape = MODEL;
        say(file + ": " + info + ". Press Space to throw it.");
        if (modelHeads) load(scene);
    }

    void place() {  // the picked model as scenery on the ground in front of the camera
        const Model& m = models[size_t(modelPick)];
        float k = scenerySize / 2, low = 0;
        for (vec3 p : m.asIs->v) low = std::min(low, p.y);
        BodyDesc d;
        try {
            d.shape = sc->shape(
                m.name + "scenery" + std::to_string(k),
                [&] {
                    Mesh s = *m.asIs;
                    for (vec3& p : s.v) p *= k;
                    return s;
                },
                0, true);
        } catch (const std::runtime_error&) {
            full();
            return;
        }
        vec3 f = dir();
        f.y = 0;
        d.pos = vec3(cam.eye.x, -low * k, cam.eye.z) + normalize(f) * (scenerySize * 0.8f + 1);
        d.rot = axisAngle({0, 1, 0}, -yaw);
        d.color = vec3(0.75f);
        ph.add(d);
    }

    void full() {
        memoryFull = true;
        say("There is no room for more meshes. Restart the scene (R) to clear them.");
    }

    void shoot(
        bool aimed = false) {  // from the camera, or for films from the point fx fy fz (spread fr) towards gx gy gz
        BodyDesc d;
        vec3 f = dir();
        d.pos = cam.eye + f * (0.6f + thSize * 1.5f) + vec3(0, -0.1f, 0);
        if (aimed) {
            auto g = [&](const char* k, float v) {
                auto i = given.find(k);
                return i == given.end() ? v : i->second;
            };
            float a = rng.range(0, 6.28f), r = g("fr", 0) * std::sqrt(rng.f());
            d.pos = vec3(g("fx", 0) + r * std::cos(a), g("fy", 5), g("fz", 0) + r * std::sin(a));
            f = normalize(vec3(g("gx", d.pos.x), g("gy", 0), g("gz", d.pos.z)) - d.pos);
        }
        d.rot = axisAngle({rng.range(-1, 1), rng.range(-1, 1), rng.range(-1, 1)}, rng.range(0, 6));
        auto [name, mesh] = thrown();
        try {
            d.shape = thShape == PALACE ? sc->palace(0.25f * thSize) : sc->shape(name, mesh);
        } catch (const std::runtime_error&) {
            full();
            return;
        }
        if (thJelly) {
            float a = std::max(0.02f, thSize * 0.2f);
            if (gelMat < 0 || pt.mats[size_t(gelMat)].r != 0.5f * a) gelMat = sc->gel(a, 0.6f);
            const Shape& s = *ph.shapes[size_t(d.shape)].cpu;
            pt.jelly(gelMat, s.name, s.mesh, d.pos, d.rot, f * thSpeed, a, thDensity, hue(rng.f()));
            return;
        }
        d.vel = f * thSpeed;
        d.angVel = {rng.range(-2, 2), rng.range(-2, 2), rng.range(-2, 2)};
        d.density = thDensity;
        d.friction = thFriction;
        d.restitution = thBounce;
        d.color = thChrome ? vec3(0.95f) : thShape == PALACE ? vec3(1) : hue(rng.f());
        d.flags = thChrome ? F_CHROME : thGlass ? F_GLASS : 0;
        if (thBreak && thShape != PALACE) {
            try {
                sc->fragile(d, name, mesh, 24, 3.0f);
            } catch (const std::runtime_error&) {
                full();
            }
        } else
            ph.add(d);
    }

    void pour(int& mat, bool water,
        float dt) {  // a stream of grains from just below the camera, one flat layer after the other
        float r = grain, v = water ? 4.f : 2.5f;
        if (mat < 0 || pt.mats[size_t(mat)].r != r) mat = water ? sc->beads(r, 0.05f) : sc->sand(r);
        vec3 f = dir(), a, b;
        basis(f, a, b);
        float R = std::max(4 * r, 0.05f), d = 2.05f * r, m = (water ? 8000.f : 1600 * 6.55f) * r * r * r;
        for (pourAt += v * std::min(dt, 0.03f); pourAt > d; pourAt -= d)
            for (float x = -R; x <= R; x += d)
                for (float y = -R; y <= R; y += d)
                    if (x * x + y * y <= R * R)
                        pt.add(mat,
                            cam.eye + f * (0.7f + pourAt) + a * (x + rng.range(-0.02f, 0.02f) * r) +
                                b * (y + rng.range(-0.02f, 0.02f) * r) - vec3(0, 0.15f, 0),
                            f * v, m);
    }

    void fuzzStep() {
        ImGuiIO& io = ImGui::GetIO();
        auto chance = [&](float p) { return frz.f() < p; };
        float em = ImGui::GetFontSize();
        FILE* f = logFile.empty() ? stderr : fopen(logFile.c_str(), "a");
        auto log = [&](const std::string& t) {
            if (f) {
                fprintf(f, "%d %s\n", fuzzFrames, t.c_str());
                fflush(f);
            }
        };
        if (fuzzHold > 0 && --fuzzHold == 0) {
            io.AddMouseButtonEvent(0, false);
            io.AddMouseButtonEvent(1, false);
        } else if (fuzzHold > 0)
            io.AddMousePosEvent(io.MousePos.x + frz.range(-40, 40), io.MousePos.y + frz.range(-20, 20));
        else if (chance(0.5f)) {
            io.AddMousePosEvent(
                chance(0.75f) ? frz.range(0, em * 32) : frz.range(0, io.DisplaySize.x), frz.range(0, io.DisplaySize.y));
            if (chance(0.2f))
                io.AddMouseWheelEvent(0, frz.range(-8, 8));
            else {
                io.AddMouseButtonEvent(chance(0.9f) ? 0 : 1, true);
                fuzzHold = 1 + int(frz.f() * 8);
            }
        }
        if (chance(0.06f)) {
            const ImGuiKey k[] = {
                ImGuiKey_Space, ImGuiKey_Space, ImGuiKey_Space, ImGuiKey_P, ImGuiKey_O, ImGuiKey_F1, ImGuiKey_R};
            ImGuiKey q = k[int(frz.f() * 6.99f)];
            io.AddKeyEvent(q, true);
            io.AddKeyEvent(q, false);
        }
        if (chance(0.02f)) {
            thShape = int(frz.f() * 7.99f);
            thSize = frz.range(0.05f, 1.5f);
            thBreak = chance(0.3f);
            thJelly = chance(0.2f);
            thGlass = chance(0.2f);
            thSpeed = frz.range(0, 100);
            log("throw " + std::to_string(thShape) + " size " + std::to_string(thSize) + (thBreak ? " breakable" : "") +
                (thJelly ? " jelly" : ""));
            shoot();
        }
        if (chance(0.004f) && !shipped.empty()) {
            std::string m = shipped[size_t(frz.f() * 0.999f * float(shipped.size()))];
            log("import " + m);
            import(m);
        }
        if (chance(0.004f) && !models.empty()) {
            scenerySize = frz.range(0.5f, 20);
            log("place " + std::to_string(scenerySize));
            place();
        }
        if (chance(0.002f)) {
            int w = int(frz.range(200, 1400)), h = int(frz.range(150, 900));
            log("window " + std::to_string(w) + " x " + std::to_string(h));
            glfwSetWindowSize(win, w, h);
        }
        if (chance(0.006f)) {
            auto& l = Scenes::list();
            std::string n = l[size_t(frz.f() * 0.999f * float(l.size()))].first;
            auto c = counts.find(n);
            if (c != counts.end())
                c->second.now = int(
                    c->second.lo * std::pow(float(c->second.hi) / c->second.lo, frz.f() * frz.f() * fuzzLoad));
            log("scene " + n);
            load(n);
        }
        if (++fuzzFrames % 40 == 0) {
            vkDeviceWaitIdle(vk.dev);
            std::vector<gpu::PoseG> p;
            std::vector<gpu::SolveG> v;
            ph.readPoses(p, v);
            size_t bad = 0;
            for (size_t i = 0; i < std::min(p.size(), size_t(ph.stepped)); i++)
                bad += !std::isfinite(p[i].x.x + p[i].x.y + p[i].x.z + p[i].q.x + p[i].q.w);
            if (bad) log("NOT A NUMBER in " + std::to_string(bad) + " bodies of scene " + scene);
            if (st.c.dropped) log("over capacity " + std::to_string(st.c.dropped));
        }
        if (glfwGetTime() > secs) {
            log("done after " + std::to_string(fuzzFrames) + " frames");
            glfwSetWindowShouldClose(win, GLFW_TRUE);
        }
        if (f && f != stderr) fclose(f);
    }

    void fullScreen() {  // on and off, on the screen that holds the middle of the window
        if (glfwGetWindowMonitor(win)) {
            glfwSetWindowMonitor(win, nullptr, winAt[0], winAt[1], winAt[2], winAt[3], 0);
            return;
        }
        glfwGetWindowPos(win, &winAt[0], &winAt[1]);
        glfwGetWindowSize(win, &winAt[2], &winAt[3]);
        int n = 0, mx = winAt[0] + winAt[2] / 2, my = winAt[1] + winAt[3] / 2;
        GLFWmonitor **m = glfwGetMonitors(&n), *best = glfwGetPrimaryMonitor();
        for (int i = 0; i < n; i++) {
            int x, y;
            glfwGetMonitorPos(m[i], &x, &y);
            const GLFWvidmode* v = glfwGetVideoMode(m[i]);
            if (v && mx >= x && my >= y && mx < x + v->width && my < y + v->height) best = m[i];
        }
        if (!best) return;
        const GLFWvidmode* v = glfwGetVideoMode(best);
        glfwSetWindowMonitor(win, best, 0, 0, v->width, v->height, v->refreshRate);
    }

    void input(float dt) {
        ImGuiIO& io = ImGui::GetIO();
        vec3 f = dir(), r = normalize(cross(f, vec3(0, 1, 0)));
        if (!io.WantCaptureKeyboard) {
            float sp = (glfwGetKey(win, GLFW_KEY_LEFT_SHIFT) ? 12.f : 4.f) * dt;
            auto k = [&](int c) { return glfwGetKey(win, c) == GLFW_PRESS; };
            if (k(GLFW_KEY_W)) cam.eye += f * sp;
            if (k(GLFW_KEY_S)) cam.eye -= f * sp;
            if (k(GLFW_KEY_A)) cam.eye -= r * sp;
            if (k(GLFW_KEY_D)) cam.eye += r * sp;
            if (k(GLFW_KEY_E)) cam.eye.y += sp;
            if (k(GLFW_KEY_Q)) cam.eye.y -= sp;
            if (ImGui::IsKeyPressed(ImGuiKey_P, false)) paused = !paused;
            if (ImGui::IsKeyPressed(ImGuiKey_O)) stepOnce = true;
            if (ImGui::IsKeyPressed(ImGuiKey_R, false)) load(scene);
            if (ImGui::IsKeyPressed(ImGuiKey_F1, false)) uiMode = (uiMode + 2) % 3;
            if (ImGui::IsKeyPressed(ImGuiKey_F11, false) ||
                (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && glfwGetWindowMonitor(win)))
                fullScreen();
            if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) shoot();
            if (!paused && k(GLFW_KEY_1)) pour(pourSand, false, dt);
            if (!paused && k(GLFW_KEY_2)) pour(pourWater, true, dt);
        }
        if (!io.WantCaptureMouse) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
                yaw += io.MouseDelta.x * 0.003f;
                pitch = clampf(pitch - io.MouseDelta.y * 0.003f, -1.55f, 1.55f);
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                if (pick.body != ~0u && !io.KeyCtrl) {
                    grabbing = true;
                    grabDist = pick.t;
                    ph.grabBody = int(pick.body);
                    ph.grabLocal = pick.local;
                } else
                    shoot();
            }
            if (io.KeyCtrl && ImGui::IsMouseDown(ImGuiMouseButton_Left) && glfwGetTime() - lastShot > 0.06) {
                shoot();
                lastShot = glfwGetTime();
            }
            if (grabbing) grabDist = std::max(0.5f, grabDist * (1 + 0.1f * io.MouseWheel));
        }
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            grabbing = false;
            ph.grabBody = -1;
        }
        cam.at = cam.eye + dir();
        if (autoPour && !paused) pour(autoPour == 2 ? pourWater : pourSand, autoPour == 2, dt);
        if (autoFire) lastShot = std::max(lastShot, clock() - std::max(0.1, 1.5 / fireRate));
        while (autoFire && !paused && clock() - lastShot > 1 / fireRate) {
            shoot(given.count("fy") > 0);
            lastShot += 1 / fireRate;
        }
    }

    vec3 mouseDir() {
        double mx, my;
        glfwGetCursorPos(win, &mx, &my);
        int w, h;
        glfwGetWindowSize(win, &w, &h);
        vec3 f = dir(), r = normalize(cross(f, vec3(0, 1, 0))), u = cross(r, f);
        float t = std::tan(cam.fov * float(M_PI) / 360), a = float(w) / std::max(1, h);
        return normalize(f + r * (float(2 * mx / w - 1) * t * a) + u * (float(1 - 2 * my / h) * t));
    }

    void captions() {
        ImVec2 sz = ImGui::GetIO().DisplaySize;
        ImDrawList* d = ImGui::GetForegroundDrawList();
        ImFont* f = capFont ? capFont : ImGui::GetFont();
        float h = sz.y * 0.042f, x = sz.y * 0.05f, pad = h * 0.45f;
        auto box = [&](const std::vector<std::pair<std::string, float>>& lines, bool centred,
                       float a = 1) {  // white text on a dark plate at the lower edge
            float w = 0, t = 0;
            for (auto& l : lines) {
                ImVec2 e = f->CalcTextSizeA(l.second, FLT_MAX, 0, l.first.c_str());
                w = std::max(w, e.x);
                t += l.second * 1.12f;
            }
            float x0 = centred ? (sz.x - w) / 2 : x, y = sz.y - x * 0.9f - t;
            d->AddRectFilled({x0 - pad, y - pad * 0.7f}, {x0 + w + pad, y + t + pad * 0.6f},
                IM_COL32(14, 16, 20, int(165 * a)), h * 0.3f);
            for (auto& l : lines) {
                d->AddText(f, l.second, {x0, y}, IM_COL32(255, 255, 255, int(255 * a)), l.first.c_str());
                y += l.second * 1.12f;
            }
        };
        if (!caption.empty()) {
            std::vector<std::pair<std::string, float>> l{{caption, h}};
            if (!caption2.empty()) l.push_back({caption2, h * 0.64f});
            float a = video.empty() ? 1.f : clampf(float(5.2 - clock()) / 0.6f, 0, 1);
            if (a > 0) box(l, false, a);
        } else if (glfwGetTime() < noteUntil)
            box({{note, h * 0.6f}}, true);
    }

    void panel() {
        captions();
        if (!uiMode) return;
        ImGuiIO& io = ImGui::GetIO();
        float em = ImGui::GetFontSize();
        ImGui::SetNextWindowPos({em * 0.6f, em * 0.6f}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({em * 32, 0});
        ImGui::Begin("Performance", nullptr, ImGuiWindowFlags_NoCollapse);
        bool hp = pt.active();
        float tot = st.msAS + st.msTrace + st.msReduce + st.msSolve + (hp ? st.msParts : 0);
        ImGui::Text("%s", vk.props.deviceName);
        ImGui::Text("Physics total    %7.3f ms per tick", tot);
        ImGui::Text("  AS + prepare   %7.3f ms", st.msAS);
        ImGui::Text(
            "  1. ray trace   %7.3f ms  (%.2fM rays, %.0fK hits)", st.msTrace, st.c.rays * 1e-6, st.c.hits * 1e-3);
        ImGui::Text("  2. reduce      %7.3f ms  (%u patches)", st.msReduce, st.c.patches);
        ImGui::Text("  3. solve       %7.3f ms", st.msSolve);
        if (hp) ImGui::Text("  4. particles   %7.3f ms  (%zu)", st.msParts, pt.part.size());
        ImGui::Text("Render           %7.3f ms", msRender + (hp ? st.msDraw : 0));
        if (rn.R.scale < 1) {
            ImGui::SameLine();
            ImGui::Text(" (%.0f%% resolution)", rn.R.scale * 100);
        }
        if (video.empty())
            ImGui::Text("%.0f fps, sim time %.1f s", fps, simTime);
        else
            ImGui::Text("sim time %.1f s", simTime);
        ImGui::Text("Bodies %u (%u awake)", st.bodies, st.c.awake);
        if (st.c.dropped) ImGui::TextColored({1, 0.5f, 0.3f, 1}, "over capacity: %u", st.c.dropped);
        ImGui::End();
        if (uiMode < 2) return;
        ImGui::SetNextWindowPos({em * 0.6f, em * 17.5f}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSizeConstraints(
            {em * 20, em * 8}, {em * 60, std::max(em * 9, io.DisplaySize.y - em * 18.1f)});
        // As high as its content or as the window allows, and once more whenever the window gets another height
        ImGui::SetNextWindowSize({panelW > 0 ? panelW : em * 32, 0},
            panelFor == io.DisplaySize.y ? ImGuiCond_FirstUseEver : ImGuiCond_Always);
        panelFor = io.DisplaySize.y;
        ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_NoCollapse);
        panelW = ImGui::GetWindowWidth();
        ImGui::PushItemWidth(em * 12);
        ImGui::TextUnformatted(
            "Left drag: grab an object    Right drag: look\n"
            "Space: throw                 WASD QE: fly\n"
            "Ctrl+left: rapid fire        1, 2: pour sand, water\n"
            "P: pause   O: one step       R: restart\n"
            "F1: panels                   F11: full screen");
        if (ImGui::CollapsingHeader("Scenes", ImGuiTreeNodeFlags_DefaultOpen)) {
            int i = 0;
            float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) / 2;
            for (auto& s : Scenes::list()) {
                if (i++ % 2) ImGui::SameLine();
                if (ImGui::Button(s.second, {half, 0})) load(s.first);
            }
            auto c = counts.find(scene);
            if (c != counts.end()) {
                slide(c->second.what, &c->second.now, c->second.lo, c->second.hi, "%d", ImGuiSliderFlags_Logarithmic);
                ImGui::SameLine();
                if (ImGui::Button("Restart")) load(scene);
            }
        }
        if (ImGui::CollapsingHeader("Throwables", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Combo("Shape", &thShape,
                models.empty() ? "Monkey head\0Torus\0Box\0Sphere mesh\0Bowl\0Stick\0Palace\0"
                               : "Monkey head\0Torus\0Box\0Sphere mesh\0Bowl\0Stick\0Palace\0Your model\0");
            slide("Size", &thSize, 0.05f, 1.5f, "%.2f m");
            slide("Speed", &thSpeed, 0, 100, "%.0f m/s");
            slide("Density", &thDensity, 50, 10000, "%.0f kg/m3", ImGuiSliderFlags_Logarithmic);
            slide("Friction", &thFriction, 0, 1.5f);
            slide("Bounciness", &thBounce, 0, 0.95f);
            ImGui::Checkbox("Breakable", &thBreak);
            ImGui::SameLine();
            ImGui::Checkbox("Jelly##throw", &thJelly);  // the scene has the same name
            ImGui::SameLine();
            ImGui::Checkbox("Glass", &thGlass);
            ImGui::SameLine();
            ImGui::Checkbox("Chrome", &thChrome);
            ImGui::SameLine();
            ImGui::Checkbox("Auto fire", &autoFire);
        }
        if (ImGui::CollapsingHeader("Your own models", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (models.empty())
                ImGui::TextWrapped("Drop a .glb, .gltf, .obj or .stl file onto this window.");
            else {
                auto label = [&](const Model& m) { return m.name.substr(0, m.name.rfind('#')); };
                if (ImGui::BeginCombo("Model", label(models[size_t(modelPick)]).c_str())) {
                    for (int i = 0; i < int(models.size()); i++) {
                        ImGui::PushID(i);
                        if (ImGui::Selectable(label(models[size_t(i)]).c_str(), i == modelPick)) {
                            modelPick = i;
                            thShape = MODEL;
                        }
                        ImGui::PopID();
                    }
                    ImGui::EndCombo();
                }
                if (ImGui::Checkbox("Use them instead of the monkey heads", &modelHeads)) load(scene);
                slide("Scenery size", &scenerySize, 0.5f, 40, "%.1f m", ImGuiSliderFlags_Logarithmic);
                ImGui::SameLine();
                if (ImGui::Button("Place it")) place();
            }
        }
        if (ImGui::CollapsingHeader("Sand, water and cloth")) {
            slide("Grain radius", &grain, 0.004f, 0.03f, "%.3f m");
            ImGui::Button("Hold to pour sand");
            if (ImGui::IsItemActive() && !paused) pour(pourSand, false, io.DeltaTime);
            ImGui::SameLine();
            ImGui::Button("Hold to pour water");
            if (ImGui::IsItemActive() && !paused) pour(pourWater, true, io.DeltaTime);
            bool sm = pt.smooth;
            if (ImGui::Checkbox("Smooth water (off: show the beads)", &sm)) pt.smoothWater(sm);
            if (ImGui::Button("Drop a cloth")) {
                vec3 p = cam.eye + dir() * 3.f + vec3(0, 0.8f, 0);
                vec3 col = hue(rng.f());
                col = col * col;
                pt.cloth(
                    sc->fabric(1.6f / 64), p - vec3(0.8f, 0, 0.8f), {1.6f, 0, 0}, {0, 0, 1.6f}, 64, 64, 0.3f,
                    [=](float a, float b) { return (int(a * 8) + int(b * 8)) & 1 ? col : vec3(0.85f, 0.82f, 0.75f); },
                    [](int, int) { return false; });
            }
        }
        if (ImGui::CollapsingHeader("Physics")) {
            slide("Tick rate", &ph.P.rate, 30, 240, "%.0f Hz");
            slide("Substeps", &ph.P.substeps, 1, 12);
            slide("Solver colours", &ph.P.colors, 1, 16);
            slide("Ray budget", &ph.P.quality, 0.1f, 1);
            slide("Gravity", &ph.P.gravity.y, -25, 5);
            slide("Time scale", &timeScale, 0.05f, 2);
            ImGui::Checkbox("Sleeping", &ph.P.sleeping);
            ImGui::SameLine();
            ImGui::Checkbox("Paused", &paused);
            ImGui::Checkbox("Lock-step (slows down instead of skipping)", &lockstep);
        }
        if (ImGui::CollapsingHeader("Rendering")) {
            slide("Samples per pixel", &rn.R.spp, 1, 8);
            slide("Light bounces", &rn.R.bounces, 1, 4);
            ImGui::Checkbox("Denoise", &rn.R.denoise);
            ImGui::Checkbox("Trace fewer pixels to keep 60 pictures per second", &autoRes);
            if (!autoRes) slide("Resolution", &rn.R.scale, 0.5f, 1, "%.2f");
            slide("Sun direction", &cam.sunAngle, 0, 6.28f);
            slide("Sun height", &cam.sunHeight, 0.05f, 1.5f);
            slide("Exposure", &rn.R.exposure, 0.2f, 3);
            slide("Field of view", &cam.fov, 20, 100);
            if (ImGui::Checkbox("V-sync", &vsync)) dirty = true;
        }
        ImGui::PopItemWidth();
        ImGui::End();
        (void)io;
    }

    void fit() {
        double now = glfwGetTime();
        if (!autoRes || now - resAt < 0.3) return;
        resAt = now;
        float ticks = paused ? 0 : ph.P.rate * timeScale / 60,
              left = 15.4f -
                     ticks * (st.msAS + st.msTrace + st.msReduce + st.msSolve + (pt.active() ? st.msParts : 0)) -
                     (pt.active() ? st.msDraw : 0);
        float s = rn.R.scale, want = clampf(s * std::sqrt(std::max(1.5f, left) / std::max(0.1f, msRender)), 0.5f, 1);
        if (want > s - 0.02f && want < s + 0.05f) return;
        rn.R.scale = std::min(want, s + 0.1f);
        msRender *= (rn.R.scale / s) * (rn.R.scale / s);
    }

    void frame(float dt) {
        VKC(vkWaitForFences(vk.dev, 1, &fence[fi], VK_TRUE, UINT64_MAX));
        if (!video.empty()) {
            flushVideo(fi);
            if (vframe >= int(secs * 60)) {
                glfwSetWindowShouldClose(win, GLFW_TRUE);
                return;
            }
            float t = vframe / (secs * 60), u = t * t * (3 - 2 * t);
            auto o = given.find("orbit");
            cam.eye = camA.eye + (camB.eye - camA.eye) * u;
            cam.at = camA.at + (camB.at - camA.at) * u;
            cam.fov = camA.fov + (camB.fov - camA.fov) * u;
            if (o != given.end())
                cam.eye = cam.at +
                          toMat(axisAngle({0, 1, 0}, o->second * float(M_PI) / 180 * vframe / 60)) * (cam.eye - cam.at);
            orient();
        }
        if (!first[fi]) {
            PhysStats s = ph.stats(fi);
            if (s.msTrace > 0) {
                if (bench.t0 >= 0) {
                    float p[5] = {s.msAS, s.msTrace, s.msReduce, s.msSolve, s.msParts}, t = 0;
                    for (int k = 0; k < 5; k++) {
                        bench.part[k] += p[k];
                        t += p[k];
                    }
                    bench.phys += t;
                    bench.worst = std::max(bench.worst, double(t));
                    bench.awake += s.c.awake;
                    bench.n++;
                }
                float a = 0.1f;
                st.c = s.c;
                st.bodies = s.bodies;
                st.msAS += (s.msAS - st.msAS) * a;
                st.msTrace += (s.msTrace - st.msTrace) * a;
                st.msReduce += (s.msReduce - st.msReduce) * a;
                st.msSolve += (s.msSolve - st.msSolve) * a;
                st.msParts += (s.msParts - st.msParts) * a;
                st.msDraw += (s.msDraw - st.msDraw) * a;
            }
            uint64_t t[2];
            if (vkGetQueryPoolResults(vk.dev, rq[fi], 0, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                bench.render += (t[1] - t[0]) * vk.props.limits.timestampPeriod * 1e-6 + st.msDraw;
                msRender += (float((t[1] - t[0]) * vk.props.limits.timestampPeriod * 1e-6) - msRender) * 0.1f;
            }
            if (!grabbing) pick = *(Pick*)pickBuf[fi].map;
        }
        fit();
        int fw = 0, fh = 0;
        glfwGetFramebufferSize(win, &fw, &fh);
        if (!fw || !fh) dirty = true;  // minimised: wait before anything is laid out for a window without a size
        if (dirty && !makeSwap()) return;
        uint32_t ii;
        VkResult r = vkAcquireNextImageKHR(vk.dev, swap, UINT64_MAX, acq[fi], VK_NULL_HANDLE, &ii);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            makeSwap();
            return;
        }
        if (r < 0) VKC(r);
        vkResetFences(vk.dev, 1, &fence[fi]);
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        if (fuzz) fuzzStep();
        ImGui::NewFrame();
        input(dt);
        panel();
        ImGui::Render();
        float tick = 1 / ph.P.rate;
        int ticks = 0;
        if (!paused) {
            acc += std::min(dt, 0.1f) * timeScale;
            ticks = int(acc / tick);
            if (ticks > maxTicks) {
                ticks = maxTicks;
                acc = 0;
            } else
                acc -= ticks * tick;
            if (lockstep) ticks = 1;
        } else if (stepOnce)
            ticks = 1;
        stepOnce = false;
        if (!ph.tick) ticks = std::max(ticks, 1);
        simTime += ticks * tick;
        if (grabbing) ph.grabTarget = cam.eye + mouseDir() * grabDist;
        VkCommandBuffer c = cb[fi];
        Vk::begin(c);
        ph.record(c, ticks, fi);
        vkResetQueryPool(vk.dev, rq[fi], 0, 2);
        vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, rq[fi], 0);
        rn.record(c, cam);
        vkCmdWriteTimestamp2(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, rq[fi], 1);
        Pick* p = (Pick*)pickBuf[fi].map;
        p->o = cam.eye;
        p->d = mouseDir();

        struct {
            uint64_t g;
            uint32_t q[4];
            uint64_t e;
        } pc{ph.globals(), {}, pickBuf[fi].addr};

        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pPick);
        vkCmdPushConstants(c, vk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        if (!ph.bodies.empty() && simTime > 0) vkCmdDispatch(c, 1, 1, 1);
        auto trans = [&](VkImageLayout a, VkImageLayout b, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
            VkImageMemoryBarrier2 m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            m.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            m.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            m.dstStageMask = ds;
            m.dstAccessMask = da;
            m.oldLayout = a;
            m.newLayout = b;
            m.image = img[ii];
            m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            m.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            d.imageMemoryBarrierCount = 1;
            d.pImageMemoryBarriers = &m;
            vkCmdPipelineBarrier2(c, &d);
        };
        trans(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy bc{};
        bc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bc.imageExtent = {ext.width, ext.height, 1};
        vkCmdCopyBufferToImage(c, rn.out.h, img[ii], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bc);
        trans(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = view[ii];
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, ext};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(c, &ri);
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), c);
        vkCmdEndRendering(c);
        bool grab = !shot.empty() && glfwGetTime() > shotAt, film = !video.empty();
        if (grab) shotBuf = vk.buffer(VkDeviceSize(ext.width) * ext.height * 4, 0, true, true);
        if (grab || film) {
            Buffer& to = film ? vbuf[fi] : shotBuf;
            if (film && !pipe) {
                for (auto& b : vbuf) b = vk.buffer(VkDeviceSize(ext.width) * ext.height * 4, 0, true, true);
                std::string cmd = "\"" + ffmpeg + "\" -y -loglevel error -f rawvideo -pix_fmt bgra -s " +
                                  std::to_string(ext.width) + "x" + std::to_string(ext.height) + " -r 60 -i - " +
                                  codec + " -pix_fmt yuv420p \"" + video + "\"";
                pipe = openPipe(cmd);
                if (!pipe) throw std::runtime_error("could not start ffmpeg");
            }
            trans(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            vkCmdCopyImageToBuffer(c, img[ii], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to.h, 1, &bc);
            if (film) {
                vfull[fi] = true;
                vframe++;
            }
        }
        trans(grab || film ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_NONE, 0);
        VKC(vkEndCommandBuffer(c));
        VkSemaphoreSubmitInfo ws{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        ws.semaphore = acq[fi];
        ws.stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        VkSemaphoreSubmitInfo sg{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        sg.semaphore = doneSem[ii];
        sg.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        ci.commandBuffer = c;
        VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &ws;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &ci;
        si.signalSemaphoreInfoCount = 1;
        si.pSignalSemaphoreInfos = &sg;
        VKC(vkQueueSubmit2(vk.queue, 1, &si, fence[fi]));
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &doneSem[ii];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swap;
        pi.pImageIndices = &ii;
        r = vkQueuePresentKHR(vk.queue, &pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
            dirty = true;
        else if (r < 0)
            VKC(r);
        first[fi] = false;
        fi = (fi + 1) % F;
        if (bench.secs > 0) {
            if (bench.t0 < 0) {
                bench = {bench.secs};
                bench.t0 = glfwGetTime();
                bench.sim0 = simTime;
            } else {
                bench.frames++;
                bench.res += rn.R.scale;
            }
            double w = glfwGetTime() - bench.t0;
            if (w >= bench.secs) {
                double n = std::max(1, bench.n), k = std::max(1, bench.frames);
                FILE* f = logFile.empty() ? stdout : fopen(logFile.c_str(), "a");
                if (f) {
                    fprintf(f,
                        "%s bodies %u particles %zu %ux%u | live %.1f s, simulated %.1f s, %.0f fps | physics per tick "
                        "avg %.2f max %.2f ms (as %.2f trace %.2f reduce %.2f solve %.2f particles %.2f) | render %.2f "
                        "ms at %.0f%% resolution | awake avg %.0f\n",
                        scene.c_str(), st.bodies, pt.part.size(), ext.width, ext.height, w, simTime - bench.sim0, k / w,
                        bench.phys / n, bench.worst, bench.part[0] / n, bench.part[1] / n, bench.part[2] / n,
                        bench.part[3] / n, bench.part[4] / n, bench.render / k, bench.res / k * 100, bench.awake / n);
                    if (f != stdout) fclose(f);
                }
                glfwSetWindowShouldClose(win, GLFW_TRUE);
            }
        }
        if (grab) {
            vkDeviceWaitIdle(vk.dev);
            auto* p = (uint8_t*)shotBuf.map;
            for (size_t i = 0; i < size_t(ext.width) * ext.height; i++) {
                std::swap(p[i * 4], p[i * 4 + 2]);
                p[i * 4 + 3] = 255;
            }
            stbi_write_png(shot.c_str(), int(ext.width), int(ext.height), 4, p, int(ext.width) * 4);
            glfwSetWindowShouldClose(win, GLFW_TRUE);
        }
    }

    void run() {
        auto last = std::chrono::steady_clock::now();
        while (!glfwWindowShouldClose(win)) {
            glfwPollEvents();
            auto now = std::chrono::steady_clock::now();
            float dt = std::chrono::duration<float>(now - last).count();
            last = now;
            fps += (1 / std::max(dt, 1e-5f) - fps) * 0.05f;
            frame(video.empty() ? dt : 1 / 60.f);
        }
        vkDeviceWaitIdle(vk.dev);
        if (pipe) {
            flushVideo(fi);
            flushVideo(fi ^ 1);
            closePipe(pipe);
        }
    }
};

int main(int argc, char** argv) {
    try {
        App a;
        a.init(argc, argv);
        a.run();
        return 0;
    } catch (const std::exception& e) {
#ifdef _WIN32
        MessageBoxA(nullptr, e.what(), "Ray traced physics", MB_ICONERROR);
#endif
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
