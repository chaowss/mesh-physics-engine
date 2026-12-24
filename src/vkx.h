// Thin Vulkan layer: device selection, buffers, compute pipelines, acceleration structures, timestamps.
#pragma once
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include "volk.h"
#ifdef __APPLE__
#include <dlfcn.h>
#endif

#define VKC(x)                                                                                                    \
    do {                                                                                                          \
        VkResult _r = (x);                                                                                        \
        if (_r < 0) throw std::runtime_error(std::string("Vulkan error ") + std::to_string(int(_r)) + " in " #x); \
    } while (0)

struct Buffer {
    VkBuffer h = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress addr = 0;
    void* map = nullptr;
};

struct Vk {
    VkInstance inst{};
    VkPhysicalDevice pd{};
    VkDevice dev{};
    VkQueue queue{};
    uint32_t qf = 0;
    VkSurfaceKHR surface{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem{};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkCommandPool pool{};
    VkPipelineLayout layout{};
    std::string log;
    bool validation = false,
         parks = false;         // parks: bodies that take no part are put far away instead of being switched off
    VkDescriptorSet sets[2]{};  // what rays search. 0: the bodies, 1: the bodies and everything the picture shows
                                // (scene[2] in the shaders)

    static VKAPI_ATTR VkBool32 VKAPI_CALL dbg(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
        const VkDebugUtilsMessengerCallbackDataEXT* d, void*) {
        fprintf(stderr, "[vulkan] %s\n", d->pMessage);
        return VK_FALSE;
    }

    static void loadDriver() {
        if (vkGetInstanceProcAddr) return;
#ifdef __APPLE__  // Metal is reached through MoltenVK, which so far traces rays only in a test version (README): one in
                  // the current folder goes first
        setenv("MVK_CONFIG_ENABLE_EXPERIMENTAL_RAY_TRACING", "1", 0);
        void* m = dlopen("libMoltenVK.dylib", RTLD_NOW | RTLD_LOCAL);
        if (auto f = m ? (PFN_vkGetInstanceProcAddr)dlsym(m, "vkGetInstanceProcAddr") : nullptr) {
            volkInitializeCustom(f);
            return;
        }
#endif
        if (volkInitialize() != VK_SUCCESS)
            throw std::runtime_error("No Vulkan driver found. Update the graphics driver.");
    }

    void createInstance(std::vector<const char*> ext, bool validate) {
        loadDriver();
        VkInstanceCreateFlags flags = 0;
#ifdef __APPLE__
        uint32_t c = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &c, nullptr);
        std::vector<VkExtensionProperties> e(c);
        vkEnumerateInstanceExtensionProperties(nullptr, &c, e.data());
        if (hasExt(e, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            ext.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
#endif
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "Physics";
        ai.apiVersion = VK_API_VERSION_1_3;
        const char* layer = "VK_LAYER_KHRONOS_validation";
        if (validate) ext.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.flags = flags;
        ci.pApplicationInfo = &ai;
        ci.enabledExtensionCount = uint32_t(ext.size());
        ci.ppEnabledExtensionNames = ext.data();
        if (validate) {
            ci.enabledLayerCount = 1;
            ci.ppEnabledLayerNames = &layer;
        }
        VKC(vkCreateInstance(&ci, nullptr, &inst));
        volkLoadInstance(inst);
        validation = validate;
        if (validate) {
            VkDebugUtilsMessengerCreateInfoEXT d{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            d.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            d.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
            d.pfnUserCallback = dbg;
            VkDebugUtilsMessengerEXT m;
            vkCreateDebugUtilsMessengerEXT(inst, &d, nullptr, &m);
        }
    }

    static bool hasExt(const std::vector<VkExtensionProperties>& l, const char* n) {
        for (auto& e : l)
            if (!strcmp(e.extensionName, n)) return true;
        return false;
    }

    // want < 0: discrete GPU first, else the index in the driver's list
    void createDevice(int want) {
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> l(n);
        vkEnumeratePhysicalDevices(inst, &n, l.data());
        int best = -1, score = -1;
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(l[i], &p);
            uint32_t c = 0;
            vkEnumerateDeviceExtensionProperties(l[i], nullptr, &c, nullptr);
            std::vector<VkExtensionProperties> e(c);
            vkEnumerateDeviceExtensionProperties(l[i], nullptr, &c, e.data());
            bool ok = hasExt(e, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                      hasExt(e, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) && p.apiVersion >= VK_API_VERSION_1_3;
            log += std::string(p.deviceName) + (ok ? "" : " (no hardware ray query)") + "\n";
            int s = !ok                                                      ? -1
                    : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU   ? 3
                    : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                                                                             : 1;
            if (ok && want == int(i)) s = 10;
            if (s > score) {
                score = s;
                best = int(i);
            }
        }
        if (best < 0)
            throw std::runtime_error("No graphics card with Vulkan ray tracing (ray query) was found.\n" + log);
        pd = l[best];
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &asp};
        vkGetPhysicalDeviceProperties2(pd, &p2);
        props = p2.properties;
        vkGetPhysicalDeviceMemoryProperties(pd, &mem);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
        std::vector<VkQueueFamilyProperties> q(n);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, q.data());
        for (uint32_t i = 0; i < n; i++) {
            VkBool32 pr = VK_TRUE;
            if (surface) vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &pr);
            if ((q[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && pr) {
                qf = i;
                break;
            }
        }
        float pr = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = qf;
        qi.queueCount = 1;
        qi.pQueuePriorities = &pr;
        VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        rq.rayQuery = VK_TRUE;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rq};
        as.accelerationStructure = VK_TRUE;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &as};
        f13.synchronization2 = VK_TRUE;
        f13.dynamicRendering = VK_TRUE;
        f13.maintenance4 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
        f12.bufferDeviceAddress = VK_TRUE;
        f12.scalarBlockLayout = VK_TRUE;
        f12.hostQueryReset = VK_TRUE;
        f12.timelineSemaphore = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
        f2.features.shaderInt64 = VK_TRUE;
        std::vector<const char*> ext{VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
        if (surface) ext.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> e(n);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, e.data());
        bool port = hasExt(e, "VK_KHR_portability_subset");
        if (port) ext.push_back("VK_KHR_portability_subset");
        parks = port || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
        ci.queueCreateInfoCount = 1;
        ci.pQueueCreateInfos = &qi;
        ci.enabledExtensionCount = uint32_t(ext.size());
        ci.ppEnabledExtensionNames = ext.data();
        VKC(vkCreateDevice(pd, &ci, nullptr, &dev));
        volkLoadDevice(dev);
        vkGetDeviceQueue(dev, qf, 0, &queue);
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = qf;
        VKC(vkCreateCommandPool(dev, &pi, nullptr, &pool));
        VkDescriptorSetLayoutBinding sb{
            0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = 1;
        sl.pBindings = &sb;
        VkDescriptorSetLayout l1;
        VKC(vkCreateDescriptorSetLayout(dev, &sl, nullptr, &l1));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 2;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &ps;
        VkDescriptorPool sp;
        VKC(vkCreateDescriptorPool(dev, &dp, nullptr, &sp));
        VkDescriptorSetLayout l2[2] = {l1, l1};
        VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sa.descriptorPool = sp;
        sa.descriptorSetCount = 2;
        sa.pSetLayouts = l2;
        VKC(vkAllocateDescriptorSets(dev, &sa, sets));
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 1;
        li.pSetLayouts = &l1;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &pc;
        VKC(vkCreatePipelineLayout(dev, &li, nullptr, &layout));
    }

    void setScene(int set, VkAccelerationStructureKHR bodies, VkAccelerationStructureKHR shown) {
        VkAccelerationStructureKHR a[2] = {bodies, shown};
        VkWriteDescriptorSetAccelerationStructureKHR wa{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        wa.accelerationStructureCount = 2;
        wa.pAccelerationStructures = a;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &wa};
        w.dstSet = sets[set];
        w.descriptorCount = 2;
        w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }

    void bindScene(VkCommandBuffer c, int set) const {
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[set], 0, nullptr);
    }

    uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) {
        for (uint32_t i = 0; i < mem.memoryTypeCount; i++)
            if ((bits >> i & 1) && (mem.memoryTypes[i].propertyFlags & want) == want &&
                !(mem.memoryTypes[i].propertyFlags & avoid))
                return i;
        for (uint32_t i = 0; i < mem.memoryTypeCount; i++)
            if ((bits >> i & 1) && (mem.memoryTypes[i].propertyFlags & want) == want) return i;
        throw std::runtime_error("no suitable GPU memory type");
    }

    Buffer buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host = false, bool cached = false) {
        Buffer b;
        b.size = size;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = size;
        ci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VKC(vkCreateBuffer(dev, &ci, nullptr, &b.h));
        VkMemoryRequirements r;
        vkGetBufferMemoryRequirements(dev, b.h, &r);
        VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi};
        ai.allocationSize = r.size;
        ai.memoryTypeIndex =
            host ? memType(r.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                           (cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0),
                       cached ? 0 : VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                 : memType(r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VKC(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        VKC(vkBindBufferMemory(dev, b.h, b.mem, 0));
        if (host) VKC(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
        VkBufferDeviceAddressInfo di{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        di.buffer = b.h;
        b.addr = vkGetBufferDeviceAddress(dev, &di);
        return b;
    }

    void destroy(Buffer& b) {
        if (b.h) {
            vkDestroyBuffer(dev, b.h, nullptr);
            vkFreeMemory(dev, b.mem, nullptr);
        }
        b = Buffer();
    }

    VkPipeline compute(const uint32_t* code, size_t bytes) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = code;
        VkShaderModule m;
        VKC(vkCreateShaderModule(dev, &mi, nullptr, &m));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = m;
        ci.stage.pName = "main";
        ci.layout = layout;
        VkPipeline p;
        VKC(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
        vkDestroyShaderModule(dev, m, nullptr);
        return p;
    }

    VkCommandBuffer cmd() {
        VkCommandBufferAllocateInfo a{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        a.commandPool = pool;
        a.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        a.commandBufferCount = 1;
        VkCommandBuffer c;
        VKC(vkAllocateCommandBuffers(dev, &a, &c));
        return c;
    }

    static void begin(VkCommandBuffer c) {
        VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKC(vkBeginCommandBuffer(c, &b));
    }

    void now(const std::function<void(VkCommandBuffer)>& f) {
        VkCommandBuffer c = cmd();
        begin(c);
        f(c);
        VKC(vkEndCommandBuffer(c));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fe;
        VKC(vkCreateFence(dev, &fi, nullptr, &fe));
        VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        s.commandBufferCount = 1;
        s.pCommandBuffers = &c;
        VKC(vkQueueSubmit(queue, 1, &s, fe));
        VKC(vkWaitForFences(dev, 1, &fe, VK_TRUE, UINT64_MAX));
        vkDestroyFence(dev, fe, nullptr);
        vkFreeCommandBuffers(dev, pool, 1, &c);
    }

    static void barrier(
        VkCommandBuffer c, VkPipelineStageFlags2 s, VkAccessFlags2 sa, VkPipelineStageFlags2 d, VkAccessFlags2 da) {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        b.srcStageMask = s;
        b.srcAccessMask = sa;
        b.dstStageMask = d;
        b.dstAccessMask = da;
        VkDependencyInfo i{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        i.memoryBarrierCount = 1;
        i.pMemoryBarriers = &b;
        vkCmdPipelineBarrier2(c, &i);
    }

    static void computeBarrier(VkCommandBuffer c) {
        barrier(c, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    }

    static void fullBarrier(VkCommandBuffer c) {
        barrier(c, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }

    void upload(const Buffer& dst, VkDeviceSize off, const void* data, VkDeviceSize size) {
        if (!size) return;
        Buffer s = buffer(size, 0, true);
        memcpy(s.map, data, size);
        now([&](VkCommandBuffer c) {
            VkBufferCopy r{0, off, size};
            vkCmdCopyBuffer(c, s.h, dst.h, 1, &r);
        });
        destroy(s);
    }

    void download(const Buffer& src, VkDeviceSize off, void* data, VkDeviceSize size) {
        Buffer s = buffer(size, 0, true, true);
        now([&](VkCommandBuffer c) {
            fullBarrier(c);
            VkBufferCopy r{off, 0, size};
            vkCmdCopyBuffer(c, src.h, s.h, 1, &r);
            fullBarrier(c);
        });
        memcpy(data, s.map, size);
        destroy(s);
    }
};
