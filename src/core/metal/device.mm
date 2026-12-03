#include "core/metal/device.h"
#include <algorithm>
#include <TargetConditionals.h>
#if !TARGET_OS_OSX
#include <os/proc.h>
#endif

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "core/metal/utility_shaders.h"
#include "core/util/log.h"

namespace wmgl {


namespace {

// See DeviceCaps::videoMemoryBytes.
uint64_t reportedVideoMemory(uint64_t workingSet) {
    constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
    if (const char* v = std::getenv("WINEMETALGL_VIDEO_MEMORY_MB")) {
        const long long mb = std::atoll(v);
        if (mb > 0) return static_cast<uint64_t>(mb) * kMiB;
    }
#if !WMGL_REALISTIC_VIDEO_MEMORY
    return workingSet;  // Metal's recommended working set, as before
#endif
#if TARGET_OS_OSX
    const uint64_t ram = [NSProcessInfo processInfo].physicalMemory;
    uint64_t bytes = std::min<uint64_t>({workingSet ? workingSet : ram, ram / 4, 8 * kGiB});
    return std::max<uint64_t>(bytes, kGiB);
#else
    const uint64_t available = os_proc_available_memory();
    uint64_t bytes = available ? available / 10 * 4 : workingSet / 4;
    if (workingSet) bytes = std::min(bytes, workingSet);
    return std::max<uint64_t>(bytes, 512 * kMiB);
#endif
}

}  // namespace

namespace {
std::atomic<uint64_t> g_trimEpoch{0};
}

void requestMemoryTrim(int level) {
    if (!WMGL_MEMORY_PRESSURE) return;
    ++g_trimEpoch;
    WMGL_INFO(Gpu, "memory pressure (%s): releasing rebuildable memory", level >= 2 ? "critical" : "warning");
}

uint64_t memoryTrimEpoch() { return g_trimEpoch.load(std::memory_order_relaxed); }

Device& Device::get() {
    static Device* device = new Device();
    return *device;
}

Device::Device() {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
        WMGL_ERR(Gpu, "no Metal device");
        return;
    }
    std::strncpy(name_, device_.name.UTF8String, sizeof(name_) - 1);
    caps_.bcTextures = device_.supportsBCTextureCompression;
    caps_.astcTextures = [device_ supportsFamily:MTLGPUFamilyApple2];
#if TARGET_OS_OSX
    caps_.depth24Stencil8 = device_.depth24Stencil8PixelFormatSupported;
#else
    caps_.depth24Stencil8 = false;  // iOS has no Depth24Unorm_Stencil8
#endif
    caps_.meshShaders = [device_ supportsFamily:MTLGPUFamilyMetal3];
    caps_.framebufferFetch = [device_ supportsFamily:MTLGPUFamilyApple1];
    caps_.samplerBorderColor = true;
    {
        // macOS 15 has the setter, but its samplers ignore the bias (measured
        // on GitHub's macOS 15 runners). macOS 26 reports itself as 16 to
        // binaries built with older SDKs.
        MTLSamplerDescriptor* sampler = [MTLSamplerDescriptor new];
        const char* env = std::getenv("WINEMETALGL_SAMPLER_LOD_BIAS");
        caps_.samplerLodBias = [NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:(NSOperatingSystemVersion){16, 0, 0}] &&
                               [sampler respondsToSelector:NSSelectorFromString(@"setLodBias:")] &&
                               !(env && std::strcmp(env, "0") == 0);
        const char* offsets = std::getenv("WINEMETALGL_VERTEX_OFFSETS16");
        caps_.drawOffsets16 = std::strstr(name_, "Paravirtual") != nullptr || (offsets && std::strcmp(offsets, "1") == 0);
    }
    caps_.primitiveId = [device_ supportsFamily:MTLGPUFamilyApple7] || [device_ supportsFamily:MTLGPUFamilyMac2];
    caps_.workingSetBytes = device_.recommendedMaxWorkingSetSize;
    caps_.videoMemoryBytes = reportedVideoMemory(caps_.workingSetBytes);
    for (uint32_t samples : {1u, 2u, 4u, 8u}) {
        caps_.sampleCountSupported[samples] = [device_ supportsTextureSampleCount:samples];
        if (caps_.sampleCountSupported[samples]) caps_.maxSamples = samples;
    }
    WMGL_INFO(Gpu, "device %s: bc=%d mesh=%d fbfetch=%d lodBias=%d offsets16=%d maxSamples=%u", name_, caps_.bcTextures,
              caps_.meshShaders, caps_.framebufferFetch, caps_.samplerLodBias, caps_.drawOffsets16, caps_.maxSamples);
    // The system's memory pressure (iOS and macOS): see requestMemoryTrim.
    const char* pressure = std::getenv("WINEMETALGL_MEMORY_PRESSURE");
    if (WMGL_MEMORY_PRESSURE && (!pressure || pressure[0] != '0')) {
        static dispatch_source_t source = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        dispatch_source_set_event_handler(source, ^{
            const uintptr_t level = dispatch_source_get_data(source);
            requestMemoryTrim(level & DISPATCH_MEMORYPRESSURE_CRITICAL ? 2 : 1);
        });
        dispatch_resume(source);
    }
}

id<MTLLibrary> Device::utilityLibrary() {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    if (!utility_) {
        NSError* error = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_0;
        utility_ = [device_ newLibraryWithSource:[NSString stringWithUTF8String:kUtilityShaderSource]
                                         options:options
                                           error:&error];
        if (!utility_) WMGL_ERR(Pipeline, "utility shaders failed to compile: %s",
                                error.localizedDescription.UTF8String);
    }
    return utility_;
}

}  // namespace wmgl
