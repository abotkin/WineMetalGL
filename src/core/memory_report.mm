// WINEMETALGL_MEMORY_REPORT=<seconds>: every so many seconds, at a swap, log
// (category perf, info) where the share group's GPU and CPU memory goes:
// GL buffers and their retired copies, CPU shadows and converted caches;
// textures, the bytes of mip levels allocated but never defined, and RGB
// formats stored as RGBA; renderbuffers; transient chunks; render pipeline
// states; and Metal's own count (currentAllocatedSize). Instrumentation only:
// nothing it reads changes. Off unless set.
#include "core/memory_report.h"

#include <chrono>
#include <cstdlib>
#include <mutex>

#include "core/context.h"
#include "core/metal/device.h"
#include "core/metal/pipeline_cache.h"
#include "core/metal/transient.h"
#include "core/objects.h"
#include "core/share_group.h"
#include "core/stats.h"
#include "core/util/log.h"

namespace wmgl {

namespace {

double mb(uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; }

// RGB internal formats Metal stores with a fourth channel.
bool rgbStoredAsRgba(GLenum f) {
    switch (f) {
    case GL_RGB: case GL_RGB8: case GL_SRGB8: case GL_SRGB: case GL_RGB8_SNORM: case GL_RGB16: case GL_RGB16F:
    case GL_RGB32F: case GL_RGB8UI: case GL_RGB8I: case GL_RGB16UI: case GL_RGB16I: case GL_RGB32UI: case GL_RGB32I:
    case GL_RGB10: case GL_RGB12: case GL_RGB4: case GL_RGB5: case GL_R3_G3_B2: case GL_RGB565:
        return true;
    default:
        return false;
    }
}

// The fraction of a mipmapped texture's bytes in levels [from, levels):
// each level a quarter of the one above (2D, cube, arrays; 3D is less).
double levelFraction(int from, int levels) {
    double all = 0, part = 0, w = 1;
    for (int l = 0; l < levels; ++l, w /= 4) {
        all += w;
        if (l >= from) part += w;
    }
    return all > 0 ? part / all : 0;
}

}  // namespace

void memoryReport(Context& ctx) {
    static const double interval = [] {
        const char* v = std::getenv("WINEMETALGL_MEMORY_REPORT");
        return v ? std::atof(v) : 0.0;
    }();
    if (interval <= 0) return;
    static std::mutex mutex;
    static std::chrono::steady_clock::time_point last;
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto now = std::chrono::steady_clock::now();
        if (last.time_since_epoch().count() && now - last < std::chrono::duration<double>(interval)) return;
        last = now;
    }
    ShareGroup& share = ctx.share();
    struct {
        uint64_t count = 0, bytes = 0, retired = 0, retiredCount = 0, shadow = 0, indexScans = 0;
    } buffers;
    struct {
        uint64_t count = 0, bytes = 0, mipUnused = 0, mipUnusedCount = 0, rgbExpanded = 0, rgbCount = 0;
        uint64_t renderTargetBytes = 0, rgb32Shadow = 0, views = 0;
    } textures;
    uint64_t renderbufferBytes = 0, renderbuffers = 0;
    {
        std::lock_guard<std::recursive_mutex> lock(share.mutex);
        share.buffers.forEach([&](GLuint, Buffer* b) {
            ++buffers.count;
            if (b->mtl) buffers.bytes += b->mtl.allocatedSize;
            for (const auto* pool : {&b->retired, &b->retiredStaging})
                for (const Buffer::Retired& r : *pool) {
                    if (r.mtl) buffers.retired += r.mtl.allocatedSize;
                    ++buffers.retiredCount;
                }
            if (b->mapStaging) buffers.retired += b->mapStaging.allocatedSize;
            buffers.shadow += b->shadow.capacity();
            buffers.indexScans += b->indexScans.size();
        });
        share.textures.forEach([&](GLuint, Texture* t) {
            if (t->rgb32Shadow) textures.rgb32Shadow += t->rgb32Shadow.allocatedSize;
            textures.views += t->views.size();
            if (!t->mtl || t->viewOf) return;  // views share their root's storage
            ++textures.count;
            const uint64_t bytes = t->mtl.allocatedSize;
            textures.bytes += bytes;
            if (t->mtl.usage & MTLTextureUsageRenderTarget) textures.renderTargetBytes += bytes;
            // Levels allocated beyond the last one ever defined.
            int top = -1;
            for (int f = 0; f < t->faceCount(); ++f)
                for (int l = 0; l < Texture::kMaxLevels; ++l)
                    if (t->images[f][l].defined() && l > top) top = l;
            if (!t->immutable && t->mtlLevels > 1 && top + 1 < t->mtlLevels) {
                textures.mipUnused += static_cast<uint64_t>(static_cast<double>(bytes) * levelFraction(top + 1, t->mtlLevels));
                ++textures.mipUnusedCount;
            }
            const TextureImage& base = t->images[0][0];
            if (base.defined() && rgbStoredAsRgba(base.format->internalFormat)) {
                textures.rgbExpanded += bytes / 4;  // the fourth channel (approximately, by bytes)
                ++textures.rgbCount;
            }
        });
        share.renderbuffers.forEach([&](GLuint, Renderbuffer* r) {
            if (!r->mtl) return;
            ++renderbuffers;
            renderbufferBytes += r->mtl.allocatedSize;
        });
    }
    const uint64_t pipelines = share.pipelines().renderCount();
    WMGL_INFO(Perf,
              "memory: Metal allocated %.0f MB | buffers %llu: %.0f MB, retired copies %llu: %.0f MB, CPU shadows %.0f MB, "
              "converted %.0f MB, index scans %llu | textures %llu: %.0f MB (render targets %.0f MB), unused mip levels "
              "%.0f MB in %llu, RGB stored as RGBA %.0f MB of padding in %llu, views %llu, RGB32 copies %.0f MB | "
              "renderbuffers %llu: %.0f MB | transient chunks %.0f MB | render pipelines %llu (predicted %llu)",
              mb(Device::get().mtl().currentAllocatedSize), static_cast<unsigned long long>(buffers.count), mb(buffers.bytes),
              static_cast<unsigned long long>(buffers.retiredCount), mb(buffers.retired), mb(buffers.shadow),
              mb(Buffer::convertedBytes().load()), static_cast<unsigned long long>(buffers.indexScans),
              static_cast<unsigned long long>(textures.count), mb(textures.bytes), mb(textures.renderTargetBytes),
              mb(textures.mipUnused), static_cast<unsigned long long>(textures.mipUnusedCount), mb(textures.rgbExpanded),
              static_cast<unsigned long long>(textures.rgbCount), static_cast<unsigned long long>(textures.views),
              mb(textures.rgb32Shadow), static_cast<unsigned long long>(renderbuffers), mb(renderbufferBytes),
              mb(TransientAllocator::totalBytes().load()), static_cast<unsigned long long>(pipelines),
              static_cast<unsigned long long>(stats::g_pipelinesPredicted.load()));
}

void trimShareGroup(Context& ctx) {
    ShareGroup& share = ctx.share();
    const uint64_t epoch = memoryTrimEpoch();
    if (epoch == share.trimEpoch) return;
    std::lock_guard<std::recursive_mutex> lock(share.mutex);
    if (epoch == share.trimEpoch) return;
    share.trimEpoch = epoch;
    size_t bytes = 0, count = 0;
    share.buffers.forEach([&](GLuint, Buffer* b) {
        for (auto* pool : {&b->retired, &b->retiredStaging})
            for (size_t i = pool->size(); i-- > 0;) {
                const Buffer::Retired& r = (*pool)[i];
                if (!share.queue.isComplete(r.serial)) continue;
                if (r.mtl) bytes += r.mtl.allocatedSize;
                ++count;
                pool->erase(pool->begin() + static_cast<std::ptrdiff_t>(i));
            }
    });
    WMGL_INFO(Gpu, "memory pressure: released %zu retired buffers (%.1f MB)", count, mb(bytes));
}

}  // namespace wmgl
