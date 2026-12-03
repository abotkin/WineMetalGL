// Transient GPU memory for per-draw data: uniforms larger than setBytes
// allows, converted index buffers, client-array uploads, staging for texture
// uploads. Chunks are recycled once the command buffer that used them has
// completed.
#pragma once

#include <atomic>

#import <Metal/Metal.h>

#include <cstdint>
#include <vector>

#include "core/metal/queue.h"

namespace wmgl {

struct TransientAllocation {
    id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0;
    void* data = nullptr;
};

class TransientAllocator {
public:
    explicit TransientAllocator(Queue& queue) : queue_(queue) {}
    ~TransientAllocator();
    // Bytes of all allocators' chunks, for the memory report (memory_report.h).
    static std::atomic<size_t>& totalBytes();
    // Allocates `size` bytes for work recorded in command buffer `serial`;
    // an empty allocation (nil buffer) when the device has no memory for it.
    TransientAllocation allocate(size_t size, uint64_t serial, size_t alignment = 256);

private:
    struct Chunk {
        id<MTLBuffer> buffer;
        size_t used = 0;
        uint64_t lastSerial = 0;
        uint64_t lastUseNanos = 0;  // when it last gave out memory
    };
    // Releases chunks the GPU is done with that have gone unused for a while
    // (WINEMETALGL_TRANSIENT_IDLE_MS, 2000), keeping the most recently used up
    // to a floor: a burst of uploads (a game's or the Second Life viewer's
    // loading, 532 MB there) otherwise kept its chunks for the life of the
    // process. Checked at most every 250 ms, from allocate().
    void trimIdle(uint64_t now);
    Queue& queue_;
    std::vector<Chunk> chunks_;
    size_t current_ = SIZE_MAX;
    uint64_t lastTrimNanos_ = 0;
    uint64_t trimEpoch_ = 0;  // the last memory-pressure request acted on (requestMemoryTrim)
};

}  // namespace wmgl
