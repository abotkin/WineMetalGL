// ASTC recompression of generic compressed textures (astc.h).
//
// The life of a candidate:
//  1. Every upload to a 2D texture whose base image has a generic compressed
//     internal format queues it (astcNoteUpload).
//  2. At each swap (astcProcess), a queued texture that nothing but sampling
//     has touched for WINEMETALGL_ASTC_DELAY swaps (30 by default) is read
//     back: a blit copies its defined levels into a shared buffer.
//  3. Once that command buffer completes, a worker thread encodes each level
//     with ImageIO (org.khronos.astc, 4x4 blocks).
//  4. At a later swap, if the texture is still as it was read, new ASTC
//     storage gets the blocks and replaces the old storage.
// Anything but sampling (astcBeforeUse, from ensureTextureStorage and the
// uploads) drops a compression in flight and decodes ASTC storage back.
//
// Only RGBA8 storage (GL_RGB8, GL_RGBA8 and their sRGB forms, which is what
// the generic formats resolve to) of at least 16x16 texels is compressed.
#include "core/astc.h"

#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <vector>

#include "core/context.h"
#include "core/format/formats.h"
#include "core/metal/device.h"
#include "core/objects.h"
#include "core/share_group.h"
#include "core/texture_storage.h"
#include "core/util/log.h"

namespace wmgl {

// A compression in flight (share_group.h holds them).
struct AstcJob {
    RefPtr<Texture> texture;
    id<MTLTexture> source = nil;  // the storage read back
    uint64_t epoch = 0;           // texture->astcEpoch when read
    uint64_t serial = 0;          // the command buffer with the readback
    bool srgb = false;
    int levels = 0;
    std::vector<GLsizei> widths, heights;
    id<MTLBuffer> readback = nil;  // levels' RGBA8 texels, tightly packed
    std::vector<size_t> readbackOffsets;
    // 0: reading back, 1: encoding, 2: encoded, 3: failed.
    std::atomic<int> state{0};
    std::vector<uint8_t> blocks;  // every level's ASTC blocks
    std::vector<size_t> blockOffsets;
};

#if WMGL_ENABLE_ASTC

namespace {

constexpr GLsizei kMinSize = 16;
// Readback buffers in flight (bytes) and readbacks started per swap: bounds
// the extra memory and the GPU and encoder work while a region loads.
constexpr size_t kMaxReadbackBytes = 96u << 20;
constexpr int kMaxStartsPerSwap = 24;

std::atomic<size_t> g_readbackBytes{0};
std::atomic<uint64_t> g_compressed{0}, g_decoded{0}, g_replaced{0}, g_failed{0}, g_dropped{0};
std::atomic<int64_t> g_savedBytes{0};

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("WINEMETALGL_ASTC");
        if (v && v[0] == '0') return false;
        if (![Device::get().mtl() supportsFamily:MTLGPUFamilyApple2]) return false;
        return true;
    }();
    return on;
}

uint32_t quietSwaps() {
    const char* v = std::getenv("WINEMETALGL_ASTC_DELAY");
    return v ? static_cast<uint32_t>(std::max(0, std::atoi(v))) : 30u;
}

bool genericCompressed(GLenum f) {
    return f == GL_COMPRESSED_RGB || f == GL_COMPRESSED_RGBA || f == GL_COMPRESSED_SRGB || f == GL_COMPRESSED_SRGB_ALPHA;
}

bool isCandidate(const Texture& tex) {
    return tex.target == GL_TEXTURE_2D && !tex.viewOf && !tex.immutable && genericCompressed(tex.image(0, 0).requestedFormat);
}

// The number of levels to compress (the defined levels from 0 that fit the
// storage), or 0 when the texture cannot be compressed now.
int compressibleLevels(Context& ctx, Texture& tex) {
    if (!isCandidate(tex) || tex.astc || tex.formatViews || tex.shaderWrite || tex.purgeable || !tex.mtl ||
        tex.storageDirty || tex.mtlSamples > 1 || tex.mtl.textureType != MTLTextureType2D)
        return 0;
    const MTLPixelFormat pf = tex.mtl.pixelFormat;
    if (pf != MTLPixelFormatRGBA8Unorm && pf != MTLPixelFormatRGBA8Unorm_sRGB) return 0;
    const TextureImage& base = tex.image(0, 0);
    if (base.width < kMinSize || base.height < kMinSize || !base.pending.empty()) return 0;
    int levels = 0;
    for (int level = 0; level < tex.mtlLevels; ++level) {
        const TextureImage& image = tex.image(0, level);
        if (!image.defined() || image.internalFormat != base.internalFormat || !image.pending.empty()) break;
        GLsizei w, h, d;
        storageLevelSize(tex, level, w, h, d);
        if (image.width != w || image.height != h) break;
        levels = level + 1;
    }
    (void)ctx;
    return levels;
}

size_t blocksAcross(GLsizei texels) { return (static_cast<size_t>(texels) + 3) / 4; }

// Encodes one level (RGBA8, top row first, straight alpha) to ASTC 4x4
// blocks appended to `out`. ImageIO writes an .astc file (a 16-byte header,
// then the blocks) of the image bottom row first, so the rows go in reversed.
bool encodeLevel(const uint8_t* texels, GLsizei width, GLsizei height, std::vector<uint8_t>& out) {
    const size_t rowBytes = static_cast<size_t>(width) * 4;
    std::vector<uint8_t> flipped(rowBytes * static_cast<size_t>(height));
    for (GLsizei y = 0; y < height; ++y)
        std::memcpy(flipped.data() + rowBytes * static_cast<size_t>(height - 1 - y), texels + rowBytes * static_cast<size_t>(y),
                    rowBytes);
    static CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef provider = CGDataProviderCreateWithData(nullptr, flipped.data(), flipped.size(), nullptr);
    CGImageRef image = CGImageCreate(static_cast<size_t>(width), static_cast<size_t>(height), 8, 32, rowBytes, space,
                                     kCGImageAlphaLast | kCGBitmapByteOrderDefault, provider, nullptr, false,
                                     kCGRenderingIntentDefault);
    CGDataProviderRelease(provider);
    if (!image) return false;
    bool ok = false;
    @autoreleasepool {
        NSMutableData* file = [NSMutableData data];
        CGImageDestinationRef destination =
            CGImageDestinationCreateWithData((__bridge CFMutableDataRef)file, CFSTR("org.khronos.astc"), 1, nullptr);
        if (destination) {
            CGImageDestinationAddImage(destination, image, nullptr);
            const size_t expected = blocksAcross(width) * blocksAcross(height) * 16;
            const bool fin = CGImageDestinationFinalize(destination);
            const uint8_t* bytes = static_cast<const uint8_t*>(file.bytes);  // after Finalize: the data grew
            if (fin && file.length == 16 + expected && bytes[4] == 4 && bytes[5] == 4) {
                out.insert(out.end(), bytes + 16, bytes + 16 + expected);
                ok = true;
            }
            CFRelease(destination);
        }
    }
    CGImageRelease(image);
    return ok;
}

void encode(const std::shared_ptr<AstcJob>& job) {
    const uint8_t* texels = static_cast<const uint8_t*>(job->readback.contents);
    bool ok = true;
    for (int level = 0; level < job->levels && ok; ++level) {
        job->blockOffsets.push_back(job->blocks.size());
        ok = encodeLevel(texels + job->readbackOffsets[static_cast<size_t>(level)], job->widths[static_cast<size_t>(level)],
                         job->heights[static_cast<size_t>(level)], job->blocks);
    }
    g_readbackBytes -= job->readback.length;
    job->readback = nil;
    job->state.store(ok ? 2 : 3, std::memory_order_release);
}

bool alive(ShareGroup& share, Texture& tex) { return share.textures.get(tex.name) == &tex; }

// Reads tex's levels into a shared buffer, in this command buffer.
std::shared_ptr<AstcJob> startReadback(Context& ctx, Texture& tex, int levels) {
    auto job = std::make_shared<AstcJob>();
    size_t total = 0;
    for (int level = 0; level < levels; ++level) {
        GLsizei w, h, d;
        storageLevelSize(tex, level, w, h, d);
        job->widths.push_back(w);
        job->heights.push_back(h);
        job->readbackOffsets.push_back(total);
        total += static_cast<size_t>(w) * static_cast<size_t>(h) * 4;
    }
    job->readback = [Device::get().mtl() newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!job->readback) return nullptr;
    id<MTLBlitCommandEncoder> blit = ctx.stream().blit();
    for (int level = 0; level < levels; ++level) {
        const size_t w = static_cast<size_t>(job->widths[static_cast<size_t>(level)]);
        const size_t h = static_cast<size_t>(job->heights[static_cast<size_t>(level)]);
        [blit copyFromTexture:tex.mtl sourceSlice:0 sourceLevel:static_cast<NSUInteger>(level)
                  sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:job->readback
             destinationOffset:job->readbackOffsets[static_cast<size_t>(level)] destinationBytesPerRow:w * 4
       destinationBytesPerImage:w * h * 4];
    }
    g_readbackBytes += total;
    job->texture = &tex;
    job->source = tex.mtl;
    job->epoch = tex.astcEpoch;
    job->serial = ctx.stream().serial();
    tex.touchSerial = job->serial;
    job->srgb = tex.mtl.pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB;
    job->levels = levels;
    return job;
}

// Puts the encoded blocks in new ASTC storage and makes it tex's storage.
bool install(Context& ctx, AstcJob& job) {
    Texture& tex = *job.texture;
    MTLTextureDescriptor* desc = [MTLTextureDescriptor new];
    desc.textureType = MTLTextureType2D;
    desc.pixelFormat = job.srgb ? MTLPixelFormatASTC_4x4_sRGB : MTLPixelFormatASTC_4x4_LDR;
    desc.width = job.source.width;
    desc.height = job.source.height;
    desc.mipmapLevelCount = job.source.mipmapLevelCount;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> astc = [Device::get().mtl() newTextureWithDescriptor:desc];
    id<MTLBuffer> staging = [Device::get().mtl() newBufferWithBytes:job.blocks.data()
                                                             length:job.blocks.size()
                                                            options:MTLResourceStorageModeShared];
    if (!astc || !staging) return false;
    id<MTLBlitCommandEncoder> blit = ctx.stream().blit();
    for (int level = 0; level < job.levels; ++level) {
        const size_t w = static_cast<size_t>(job.widths[static_cast<size_t>(level)]);
        const size_t h = static_cast<size_t>(job.heights[static_cast<size_t>(level)]);
        const size_t rowBytes = blocksAcross(static_cast<GLsizei>(w)) * 16;
        [blit copyFromBuffer:staging sourceOffset:job.blockOffsets[static_cast<size_t>(level)] sourceBytesPerRow:rowBytes
            sourceBytesPerImage:rowBytes * blocksAcross(static_cast<GLsizei>(h)) sourceSize:MTLSizeMake(w, h, 1)
                      toTexture:astc destinationSlice:0 destinationLevel:static_cast<NSUInteger>(level)
              destinationOrigin:MTLOriginMake(0, 0, 0)];
    }
    g_savedBytes += static_cast<int64_t>(tex.mtl.allocatedSize) - static_cast<int64_t>(astc.allocatedSize);
    tex.mtl = astc;
    tex.storage = job.srgb ? Storage::ASTC_4x4_sRGB : Storage::ASTC_4x4;
    tex.views.clear();
    tex.astc = true;
    tex.touchSerial = ctx.stream().serial();
    ++tex.version;
    ctx.markDirty(kDirtyTextures);
    return true;
}

void queue(ShareGroup& share, Texture& tex) {
    if (tex.astcQueued) return;
    tex.astcQueued = true;
    share.astcCandidates.push_back({&tex, tex.astcEpoch, 0});
}

}  // namespace

void astcNoteUpload(Context& ctx, Texture& tex) {
    if (tex.astcQueued || !isCandidate(tex) || !enabled()) return;
    queue(ctx.share(), tex);
}

void astcBeforeUse(Context& ctx, Texture& tex) {
    Texture& root = tex.root();
    ++root.astcEpoch;
    if (!root.astc) return;
    // Back to storage in the images' format, of the same shape, with the
    // decoded texels.
    id<MTLTexture> compressed = root.mtl;
    const int levels = root.mtlLevels;
    root.astc = false;
    root.mtl = nil;
    root.storageDirty = true;
    root.views.clear();
    const bool made = ensureTextureStorage(ctx, root);
    const FormatInfo* format = root.image(0, 0).format;
    if (made && root.mtl && (root.mtl.width != compressed.width || root.mtl.height != compressed.height)) {
        // The images were redefined at another size (glTexImage2D on a
        // compressed texture, as the viewer does when a texture streams in at
        // a higher resolution): the old texels are not kept, nothing to decode.
        ++g_replaced;
    } else if (!made || !root.mtl ||
               !api::decodeLevelsGpu(ctx, compressed, root.mtl,
                                     std::min<int>(levels, static_cast<int>(root.mtl.mipmapLevelCount)),
                                     !(format && format->storedAlphaIsOne))) {
        WMGL_ERR(Texture, "ASTC: texture %u could not be decoded", root.name);
        ++g_failed;
    } else {
        ++g_decoded;
    }
    root.touchSerial = ctx.stream().serial();
    ++root.version;
    // Compressed again once it is quiet.
    queue(ctx.share(), root);
}

void astcProcess(Context& ctx) {
    if (!enabled()) return;
    ShareGroup& share = ctx.share();
    std::lock_guard<std::recursive_mutex> lock(share.mutex);
    // Finished work first: encoded storage goes in, readbacks go to the encoder.
    for (size_t i = share.astcJobs.size(); i-- > 0;) {
        std::shared_ptr<AstcJob> job = share.astcJobs[i];
        const int state = job->state.load(std::memory_order_acquire);
        if (state == 0 && share.queue.isComplete(job->serial)) {
            job->state.store(1, std::memory_order_relaxed);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ encode(job); });
            continue;
        }
        if (state < 2) continue;
        share.astcJobs.erase(share.astcJobs.begin() + static_cast<std::ptrdiff_t>(i));
        Texture& tex = *job->texture;
        const bool live = alive(share, tex);
        if (live) tex.astcQueued = false;
        if (state == 3) {
            ++g_failed;
            continue;
        }
        if (!live || tex.astcEpoch != job->epoch || tex.mtl != job->source || tex.storageDirty || tex.purgeable ||
            !install(ctx, *job)) {
            ++g_dropped;
            if (live && !tex.astc) queue(share, tex);
            continue;
        }
        ++g_compressed;
    }
    // Candidates quiet for long enough are read back.
    const uint32_t needed = quietSwaps();
    int started = 0;
    for (size_t i = share.astcCandidates.size(); i-- > 0;) {
        ShareGroup::AstcCandidate& c = share.astcCandidates[i];
        Texture& tex = *c.texture;
        if (!alive(share, tex) || !isCandidate(tex) || tex.astc) {
            tex.astcQueued = false;
            share.astcCandidates.erase(share.astcCandidates.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        if (tex.astcEpoch != c.epoch) {
            c.epoch = tex.astcEpoch;
            c.quietSwaps = 0;
            continue;
        }
        if (++c.quietSwaps < needed || started >= kMaxStartsPerSwap || g_readbackBytes.load() >= kMaxReadbackBytes) continue;
        const int levels = compressibleLevels(ctx, tex);
        if (!levels) continue;  // not now (purgeable, incomplete): asked again later
        std::shared_ptr<AstcJob> job = startReadback(ctx, tex, levels);
        if (!job) continue;
        share.astcJobs.push_back(job);
        share.astcCandidates.erase(share.astcCandidates.begin() + static_cast<std::ptrdiff_t>(i));
        ++started;  // astcQueued stays set until the job is done
    }
    // WINEMETALGL_MEMORY_REPORT's companion line, once a minute at most.
    static uint64_t lastReport = 0;
    const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (std::getenv("WINEMETALGL_MEMORY_REPORT") && now - lastReport > 60ull * 1000000000ull) {
        lastReport = now;
        WMGL_INFO(Perf, "ASTC: %llu compressed (%.0f MB saved), %llu decoded, %llu redefined, %llu dropped, %llu failed; %zu queued, %zu in flight",
                  static_cast<unsigned long long>(g_compressed.load()), static_cast<double>(g_savedBytes.load()) / 1048576.0,
                  static_cast<unsigned long long>(g_decoded.load()), static_cast<unsigned long long>(g_replaced.load()),
                  static_cast<unsigned long long>(g_dropped.load()),
                  static_cast<unsigned long long>(g_failed.load()), share.astcCandidates.size(), share.astcJobs.size());
    }
}

#else

void astcNoteUpload(Context&, Texture&) {}
void astcBeforeUse(Context&, Texture&) {}
void astcProcess(Context&) {}

#endif  // WMGL_ENABLE_ASTC

}  // namespace wmgl
