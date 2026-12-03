// The Metal device shared by every WineMetalGL context, plus the device
// capabilities that decide GL limits and format support.
#pragma once

#import <Metal/Metal.h>

#include <cstdint>

namespace wmgl {

struct DeviceCaps {
    bool bcTextures = false;            // BC1-7 (S3TC, RGTC, BPTC)
    bool astcTextures = false;          // ASTC LDR (Apple GPUs)
    bool depth24Stencil8 = false;       // never on Apple GPUs; emulated with D32F_S8
    bool meshShaders = false;           // Metal 3 mesh pipelines (geometry-shader emulation)
    bool framebufferFetch = false;      // programmable blending (logic op emulation)
    bool samplerBorderColor = false;
    // MTLSamplerDescriptor.lodBias that works (macOS 26). Without it, samplers with a
    // TEXTURE_LOD_BIAS are filtered in the shader (core/shader/border.h).
    // WINEMETALGL_SAMPLER_LOD_BIAS=0 turns it off, to test that path.
    bool samplerLodBias = false;
    // Metal keeps only 16 bits of a draw's vertex start and base vertex:
    // "Apple Paravirtual device", the GPU of macOS virtual machines (CI
    // runners) on macOS 15, measured (vertexStart 65536 and base vertices
    // -32769 or 65536 draw from the wrong vertices). Draws past that take
    // their vertex numbers from indices (DrawState::issue).
    // WINEMETALGL_VERTEX_OFFSETS16=1 turns it on, to test that path.
    bool drawOffsets16 = false;
    bool primitiveId = false;
    uint32_t maxTextureSize2D = 16384;
    uint32_t maxTextureSize3D = 2048;
    uint32_t maxTextureLayers = 2048;
    uint32_t maxColorAttachments = 8;
    uint32_t maxSamples = 4;            // highest power of two supported for colour and depth
    uint64_t workingSetBytes = 0;       // recommendedMaxWorkingSetSize
    // The video memory reported to applications (wmgl_video_memory_mb,
    // GL_NVX_gpu_memory_info, GL_ATI_meminfo), which they size their texture
    // budgets by. On unified memory the working set is most of RAM (110 GB on
    // a 128 GB Mac), so a budget made from it never engages: macOS reports
    // min(working set, RAM / 4, 8 GiB); iOS, whose apps get a fraction of RAM
    // before the system ends them, 40% of os_proc_available_memory() when
    // the device is made. At least 1 GiB (512 MiB on iOS).
    // WINEMETALGL_VIDEO_MEMORY_MB overrides it.
    uint64_t videoMemoryBytes = 0;
    bool sampleCountSupported[9] = {};  // index = sample count (1, 2, 4, 8)
};

// Memory pressure (the system's, from a dispatch memory-pressure source the
// device starts, or wmgl_trim_memory): each request bumps an epoch that the
// holders of rebuildable memory check and act on once, on their own
// threads: transient allocators release every chunk the GPU is done with,
// share groups drop retired buffer storage (TransientAllocator,
// trimShareGroup). Level 1: warning, 2: critical.
// WINEMETALGL_MEMORY_PRESSURE=0 ignores the system's notifications.
void requestMemoryTrim(int level);
uint64_t memoryTrimEpoch();

class Device {
public:
    static Device& get();

    id<MTLDevice> mtl() const { return device_; }
    const DeviceCaps& caps() const { return caps_; }
    const char* name() const { return name_; }

    // Compute pipeline / render pipeline helpers for internal utility shaders.
    id<MTLLibrary> utilityLibrary();

private:
    Device();
    id<MTLDevice> device_;
    id<MTLLibrary> utility_ = nil;
    DeviceCaps caps_;
    char name_[128] = {};
};

}  // namespace wmgl
