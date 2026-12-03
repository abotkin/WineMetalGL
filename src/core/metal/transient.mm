#include "core/metal/transient.h"

#include <algorithm>
#include <cstdlib>

#include "core/metal/device.h"
#include "core/stats.h"
#include "core/util/log.h"

namespace wmgl {

namespace {
constexpr size_t kChunkSize = 4u << 20;
// Transient memory kept however long it is idle (four standard chunks).
constexpr size_t kFloorBytes = 16u << 20;

uint64_t idleNanos() {
    static const uint64_t nanos = [] {
        const char* v = std::getenv("WINEMETALGL_TRANSIENT_IDLE_MS");
        const long ms = v ? std::atol(v) : 2000;
        return static_cast<uint64_t>(ms > 0 ? ms : 2000) * 1000000ull;
    }();
    return nanos;
}
}  // namespace

void TransientAllocator::trimIdle(uint64_t now) {
    // Memory pressure: every chunk the GPU is done with goes now, floor and
    // quiet period aside.
    const uint64_t epoch = memoryTrimEpoch();
    const bool pressure = epoch != trimEpoch_;
    if (!pressure && now - lastTrimNanos_ < 250000000ull) return;
    trimEpoch_ = epoch;
    lastTrimNanos_ = now;
    // Most recently used first: those are kept up to the floor.
    std::vector<size_t> order(chunks_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return chunks_[a].lastUseNanos > chunks_[b].lastUseNanos; });
    std::vector<bool> release(chunks_.size(), false);
    size_t kept = 0;
    for (size_t i : order) {
        const Chunk& chunk = chunks_[i];
        const bool done = i != current_ && queue_.isComplete(chunk.lastSerial);
        const bool idle = done && (pressure || (WMGL_TRANSIENT_TRIM && now - chunk.lastUseNanos > idleNanos()));
        if (!idle || (!pressure && kept + chunk.buffer.length <= kFloorBytes)) {
            kept += chunk.buffer.length;
            continue;
        }
        release[i] = true;
    }
    for (size_t i = chunks_.size(); i-- > 0;) {
        if (!release[i]) continue;
        totalBytes() -= chunks_[i].buffer.length;
        chunks_.erase(chunks_.begin() + static_cast<long>(i));
        if (current_ != SIZE_MAX && current_ > i) --current_;
    }
}

std::atomic<size_t>& TransientAllocator::totalBytes() {
    static std::atomic<size_t> bytes{0};
    return bytes;
}

TransientAllocator::~TransientAllocator() {
    for (const Chunk& chunk : chunks_) totalBytes() -= chunk.buffer.length;
}

TransientAllocation TransientAllocator::allocate(size_t size, uint64_t serial, size_t alignment) {
    size = std::max<size_t>(size, 4);
    stats::count(&stats::Frame::transientBytes, size);
    const uint64_t now = stats::nowNanos();
    trimIdle(now);
    // Each context owns its allocator and only appends, so earlier regions of
    // a chunk stay valid while their command buffers run. A chunk is rewound
    // only once the last command buffer that used it has completed.
    if (current_ != SIZE_MAX) {
        Chunk& chunk = chunks_[current_];
        const size_t start = (chunk.used + alignment - 1) / alignment * alignment;
        if (start + size <= chunk.buffer.length) {
            chunk.used = start + size;
            chunk.lastSerial = std::max(chunk.lastSerial, serial);
            chunk.lastUseNanos = now;
            return {chunk.buffer, start, static_cast<uint8_t*>(chunk.buffer.contents) + start};
        }
    }
    for (size_t i = 0; i < chunks_.size(); ++i) {
        Chunk& chunk = chunks_[i];
        if (i == current_ || chunk.buffer.length < size) continue;
        if (chunk.lastSerial == serial || !queue_.isComplete(chunk.lastSerial)) continue;
        chunk.used = size;
        chunk.lastSerial = serial;
        chunk.lastUseNanos = now;
        current_ = i;
        return {chunk.buffer, 0, chunk.buffer.contents};
    }
    if (size > kChunkSize) {
        // Chunks made for one large allocation go once their work is done,
        // so a few huge draws do not keep their memory.
        for (size_t i = chunks_.size(); i-- > 0;) {
            if (i == current_ || chunks_[i].buffer.length <= kChunkSize || !queue_.isComplete(chunks_[i].lastSerial)) continue;
            totalBytes() -= chunks_[i].buffer.length;
            chunks_.erase(chunks_.begin() + static_cast<long>(i));
            if (current_ != SIZE_MAX && current_ > i) --current_;
        }
    }
    Chunk chunk;
    chunk.buffer = [Device::get().mtl() newBufferWithLength:std::max(kChunkSize, size)
                                                    options:MTLResourceStorageModeShared |
                                                            MTLResourceCPUCacheModeWriteCombined];
    if (!chunk.buffer) {
        logOnce(LogLevel::Warn, LogCategory::Gpu, "transient-memory", "no GPU memory for %zu bytes of per-draw data",
                size);
        return {};
    }
    chunk.buffer.label = @"WineMetalGL transient";
    chunk.used = size;
    chunk.lastSerial = serial;
    chunk.lastUseNanos = now;
    totalBytes() += chunk.buffer.length;
    chunks_.push_back(chunk);
    current_ = chunks_.size() - 1;
    return {chunk.buffer, 0, chunk.buffer.contents};
}

}  // namespace wmgl
