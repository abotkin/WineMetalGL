// GL_APPLE_object_purgeable: a program marks a texture or buffer whose
// contents it can rebuild as purgeable, and later asks for it back, learning
// whether the contents survived. It maps onto Metal's purgeable states:
// volatile storage is not counted in the process's footprint (what iOS ends
// apps by) and the system may discard it under memory pressure; a released
// object's storage is emptied at once.
//
// Storage the GPU may still read is made volatile only once its last command
// buffer completes (pending on the share group, applied by the next GL_APPLE
// call or at swap: applyPendingPurgeable), so no draw in flight loses data.
// Using an object while it is purgeable is undefined, as the extension says.
#include "core/api/purgeable.h"

#include "gl_api.gen.h"

#include "core/context.h"
#include "core/objects.h"
#include "core/share_group.h"
#include "core/util/log.h"

namespace wmgl {

#if WMGL_ENABLE_PURGEABLE

namespace {

// The storage an object's contents live in: a buffer's, or a texture's
// (its root's, for views).
id<MTLResource> storageOf(Texture* texture, Buffer* buffer) {
    if (texture) return texture->root().mtl;
    return buffer ? buffer->mtl : nil;
}

void applyPurge(Texture* texture, Buffer* buffer, GLenum option) {
    id<MTLResource> storage = storageOf(texture, buffer);
    if (!storage) return;
    [storage setPurgeableState:option == GL_RELEASED_APPLE ? MTLPurgeableStateEmpty : MTLPurgeableStateVolatile];
    if (texture) texture->purged = storage;
    if (buffer) buffer->purged = storage;
}

// Looks the object up (share mutex held); sets GL errors.
bool lookup(Context& ctx, GLenum objectType, GLuint name, Texture*& texture, Buffer*& buffer) {
    texture = nullptr;
    buffer = nullptr;
    if (objectType == GL_TEXTURE) texture = ctx.share().textures.get(name);
    else if (objectType == GL_BUFFER_OBJECT_APPLE) buffer = ctx.share().buffers.get(name);
    else return ctx.setError(GL_INVALID_ENUM), false;
    if (!name || (!texture && !buffer)) return ctx.setError(GL_INVALID_VALUE), false;
    return true;
}

}  // namespace

void applyPendingPurgeable(ShareGroup& share) {
    if (share.pendingPurge.empty()) return;
    for (size_t i = share.pendingPurge.size(); i-- > 0;) {
        ShareGroup::PendingPurge& p = share.pendingPurge[i];
        if (!share.queue.isComplete(p.serial)) continue;
        const GLenum option = p.texture ? p.texture->purgeable : p.buffer->purgeable;
        if (option) applyPurge(p.texture.get(), p.buffer.get(), option);
        share.pendingPurge.erase(share.pendingPurge.begin() + static_cast<std::ptrdiff_t>(i));
    }
}

namespace api {

GLenum ObjectPurgeableAPPLE(Context& ctx, GLenum objectType, GLuint name, GLenum option) {
    if (option != GL_VOLATILE_APPLE && option != GL_RELEASED_APPLE) return ctx.setError(GL_INVALID_ENUM), 0;
    ShareLock lock(ctx);
    ShareGroup& share = ctx.share();
    Texture* texture;
    Buffer* buffer;
    if (!lookup(ctx, objectType, name, texture, buffer)) return 0;
    GLenum& state = texture ? texture->purgeable : buffer->purgeable;
    if (state) return ctx.setError(GL_INVALID_OPERATION), 0;
    state = option;
    // Work recorded on this context and not yet committed goes now, so the
    // serial it waits for can complete.
    const uint64_t serial = texture ? texture->root().touchSerial
                                    : std::max(buffer->lastUseSerial, buffer->lastWriteSerial);
    if (serial && !share.queue.isCommitted(serial)) ctx.stream().flush(false);
    share.pendingPurge.push_back({texture, buffer, serial});
    applyPendingPurgeable(share);
    return option;
}

GLenum ObjectUnpurgeableAPPLE(Context& ctx, GLenum objectType, GLuint name, GLenum option) {
    if (option != GL_RETAINED_APPLE && option != GL_UNDEFINED_APPLE) return ctx.setError(GL_INVALID_ENUM), 0;
    ShareLock lock(ctx);
    ShareGroup& share = ctx.share();
    Texture* texture;
    Buffer* buffer;
    if (!lookup(ctx, objectType, name, texture, buffer)) return 0;
    GLenum& state = texture ? texture->purgeable : buffer->purgeable;
    __strong id<MTLResource>& purged = texture ? texture->purged : buffer->purged;
    if (!state) return ctx.setError(GL_INVALID_OPERATION), 0;
    // Still pending: the storage was never made purgeable.
    bool retained = true;
    for (size_t i = 0; i < share.pendingPurge.size(); ++i) {
        const ShareGroup::PendingPurge& p = share.pendingPurge[i];
        if (p.texture.get() == texture && p.buffer.get() == buffer) {
            share.pendingPurge.erase(share.pendingPurge.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
    if (purged) {
        const MTLPurgeableState previous = [purged setPurgeableState:MTLPurgeableStateNonVolatile];
        retained = previous != MTLPurgeableStateEmpty;
        // The storage was replaced meanwhile (respecified): the new one was never purgeable.
        if (purged != storageOf(texture, buffer)) retained = true;
    }
    if (state == GL_RELEASED_APPLE && purged) retained = false;
    state = 0;
    purged = nil;
    if (!retained) WMGL_INFO(Texture, "purgeable %s %u: contents discarded", texture ? "texture" : "buffer", name);
    return retained && option == GL_RETAINED_APPLE ? GL_RETAINED_APPLE : GL_UNDEFINED_APPLE;
}

void GetObjectParameterivAPPLE(Context& ctx, GLenum objectType, GLuint name, GLenum pname, GLint* params) {
    if (pname != GL_PURGEABLE_APPLE) return ctx.setError(GL_INVALID_ENUM);
    ShareLock lock(ctx);
    Texture* texture;
    Buffer* buffer;
    if (!lookup(ctx, objectType, name, texture, buffer)) return;
    if (params) *params = (texture ? texture->purgeable : buffer->purgeable) ? GL_TRUE : GL_FALSE;
}

}  // namespace api

#else

void applyPendingPurgeable(ShareGroup&) {}

#endif  // WMGL_ENABLE_PURGEABLE

}  // namespace wmgl
