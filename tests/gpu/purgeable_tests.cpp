// GL_APPLE_object_purgeable (src/core/api/purgeable.mm): volatile textures
// and buffers leave the process's physical footprint (what iOS ends apps by)
// and come back with their contents unless the system discarded them.
#include <mach/mach.h>
#include <unistd.h>

#include <cstring>
#include <string>
#include <vector>

#include "gpu.h"

namespace {

typedef GLenum (*PFN_ObjectPurgeable)(GLenum, GLuint, GLenum);
typedef void (*PFN_GetObjectParameteriv)(GLenum, GLuint, GLenum, GLint*);

struct Purgeable {
    PFN_ObjectPurgeable purgeable = nullptr, unpurgeable = nullptr;
    PFN_GetObjectParameteriv parameter = nullptr;
    Purgeable() {
        purgeable = reinterpret_cast<PFN_ObjectPurgeable>(wmgl_get_proc_address("glObjectPurgeableAPPLE"));
        unpurgeable = reinterpret_cast<PFN_ObjectPurgeable>(wmgl_get_proc_address("glObjectUnpurgeableAPPLE"));
        parameter = reinterpret_cast<PFN_GetObjectParameteriv>(wmgl_get_proc_address("glGetObjectParameterivAPPLE"));
    }
};

double footprintMB() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count);
    return static_cast<double>(info.phys_footprint) / 1048576.0;
}

bool advertised(const char* name) {
    GLint count = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (GLint i = 0; i < count; ++i)
        if (!std::strcmp(reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i))), name)) return true;
    return false;
}

// A texture filled with `value` (RGBA8, `size` x `size`).
GLuint filledTexture(int size, uint8_t value) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    std::vector<uint8_t> texels(static_cast<size_t>(size) * size * 4, value);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    return tex;
}

uint8_t texel(GLuint tex) {
    GLuint fb = 0;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    const std::vector<uint8_t> p = gpu::readRGBA8(10, 10, 1, 1);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fb);
    return p[0];
}

}  // namespace

GPU_TEST(gpu_purgeable_textures_leave_footprint) {
    if (!WMGL_ENABLE_PURGEABLE) return;  // compiled out
    Purgeable p;
    CHECK(p.purgeable && p.unpurgeable && p.parameter);
    CHECK(advertised("GL_APPLE_object_purgeable"));
    if (!p.purgeable) return;
    // Four 64 MiB textures.
    GLuint tex[4];
    for (int i = 0; i < 4; ++i) tex[i] = filledTexture(4096, static_cast<uint8_t>(0x30 + i));
    glFinish();
    const double before = footprintMB();
    for (GLuint t : tex) CHECK_EQ(p.purgeable(GL_TEXTURE, t, GL_VOLATILE_APPLE), static_cast<GLenum>(GL_VOLATILE_APPLE));
    GLint isPurgeable = 0;
    p.parameter(GL_TEXTURE, tex[0], GL_PURGEABLE_APPLE, &isPurgeable);
    CHECK_EQ(isPurgeable, GL_TRUE);
    // The footprint follows volatile textures within a second or two.
    ::usleep(2500000);
    const double volatileFootprint = footprintMB();
    // Back again: no memory pressure here, so the contents are kept.
    for (GLuint t : tex) CHECK_EQ(p.unpurgeable(GL_TEXTURE, t, GL_RETAINED_APPLE), static_cast<GLenum>(GL_RETAINED_APPLE));
    ::usleep(2500000);
    const double after = footprintMB();
    std::printf("  footprint: %.0f MB with the textures, %.0f MB while volatile, %.0f MB unpurged\n", before,
                volatileFootprint, after);
    CHECK(before - volatileFootprint > 200.0);
    CHECK(after - volatileFootprint > 200.0);
    for (int i = 0; i < 4; ++i) CHECK_EQ(texel(tex[i]), static_cast<uint8_t>(0x30 + i));
    p.parameter(GL_TEXTURE, tex[0], GL_PURGEABLE_APPLE, &isPurgeable);
    CHECK_EQ(isPurgeable, GL_FALSE);
    glDeleteTextures(4, tex);
    CHECK_GL();
}

// GL_RELEASED_APPLE discards the contents: the object comes back undefined.
GPU_TEST(gpu_purgeable_released_is_undefined) {
    if (!WMGL_ENABLE_PURGEABLE) return;  // compiled out
    Purgeable p;
    CHECK(p.purgeable != nullptr);
    if (!p.purgeable) return;
    GLuint tex = filledTexture(256, 0x55);
    glFinish();
    CHECK_EQ(p.purgeable(GL_TEXTURE, tex, GL_RELEASED_APPLE), static_cast<GLenum>(GL_RELEASED_APPLE));
    CHECK_EQ(p.unpurgeable(GL_TEXTURE, tex, GL_RETAINED_APPLE), static_cast<GLenum>(GL_UNDEFINED_APPLE));
    // Asking for GL_UNDEFINED_APPLE always gets it.
    CHECK_EQ(p.purgeable(GL_TEXTURE, tex, GL_VOLATILE_APPLE), static_cast<GLenum>(GL_VOLATILE_APPLE));
    CHECK_EQ(p.unpurgeable(GL_TEXTURE, tex, GL_UNDEFINED_APPLE), static_cast<GLenum>(GL_UNDEFINED_APPLE));
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// Buffers too; and the extension's errors.
GPU_TEST(gpu_purgeable_buffers_and_errors) {
    if (!WMGL_ENABLE_PURGEABLE) return;  // compiled out
    Purgeable p;
    CHECK(p.purgeable != nullptr);
    if (!p.purgeable) return;
    GLuint buffer = 0;
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    std::vector<uint8_t> data(1 << 20, 0x7f);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(data.size()), data.data(), GL_STATIC_DRAW);
    glFinish();
    CHECK_EQ(p.purgeable(GL_BUFFER_OBJECT_APPLE, buffer, GL_VOLATILE_APPLE), static_cast<GLenum>(GL_VOLATILE_APPLE));
    // Purgeable twice: INVALID_OPERATION.
    CHECK_EQ(p.purgeable(GL_BUFFER_OBJECT_APPLE, buffer, GL_VOLATILE_APPLE), static_cast<GLenum>(0));
    CHECK_EQ(glGetError(), static_cast<GLenum>(GL_INVALID_OPERATION));
    CHECK_EQ(p.unpurgeable(GL_BUFFER_OBJECT_APPLE, buffer, GL_RETAINED_APPLE), static_cast<GLenum>(GL_RETAINED_APPLE));
    std::vector<uint8_t> back(16);
    glGetBufferSubData(GL_ARRAY_BUFFER, 1000, 16, back.data());
    CHECK_EQ(back[0], static_cast<uint8_t>(0x7f));
    // Not purgeable: INVALID_OPERATION. Bad option or type: INVALID_ENUM. No object: INVALID_VALUE.
    CHECK_EQ(p.unpurgeable(GL_BUFFER_OBJECT_APPLE, buffer, GL_RETAINED_APPLE), static_cast<GLenum>(0));
    CHECK_EQ(glGetError(), static_cast<GLenum>(GL_INVALID_OPERATION));
    CHECK_EQ(p.purgeable(GL_BUFFER_OBJECT_APPLE, buffer, GL_RETAINED_APPLE), static_cast<GLenum>(0));
    CHECK_EQ(glGetError(), static_cast<GLenum>(GL_INVALID_ENUM));
    CHECK_EQ(p.purgeable(GL_RENDERBUFFER, buffer, GL_VOLATILE_APPLE), static_cast<GLenum>(0));
    CHECK_EQ(glGetError(), static_cast<GLenum>(GL_INVALID_ENUM));
    CHECK_EQ(p.purgeable(GL_TEXTURE, 987654, GL_VOLATILE_APPLE), static_cast<GLenum>(0));
    CHECK_EQ(glGetError(), static_cast<GLenum>(GL_INVALID_VALUE));
    glDeleteBuffers(1, &buffer);
    CHECK_GL();
}
