// ASTC recompression of generic compressed textures (src/core/astc.mm):
// quiet GL_COMPRESSED_RGB(A)/SRGB(_ALPHA) textures are stored as ASTC 4x4 and
// sample (nearly) as before; writes and readback decode them back first.
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <vector>

#include "gpu.h"

namespace {

// Photographic-ish content: smooth gradients with some detail, straight alpha.
std::vector<uint8_t> testImage(int w, int h, bool alpha) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &px[(static_cast<size_t>(y) * w + x) * 4];
            p[0] = static_cast<uint8_t>(128 + 100 * std::sin(x * 0.05) * std::cos(y * 0.03));
            p[1] = static_cast<uint8_t>(x * 255 / (w - 1));
            p[2] = static_cast<uint8_t>(255 - y * 255 / (h - 1));
            p[3] = alpha ? static_cast<uint8_t>(x < w / 2 ? 255 : y * 255 / (h - 1)) : 255;
        }
    return px;
}

double psnr(const uint8_t* a, const uint8_t* b, size_t texels, int channels = 4) {
    double se = 0;
    for (size_t i = 0; i < texels; ++i)
        for (int c = 0; c < channels; ++c) {
            const double d = static_cast<double>(a[i * 4 + c]) - static_cast<double>(b[i * 4 + c]);
            se += d * d;
        }
    const double mse = se / static_cast<double>(texels * channels);
    return mse == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

bool compressed(GLuint tex) {
    glBindTexture(GL_TEXTURE_2D, tex);
    GLint v = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &v);
    return v != 0;
}

// Swaps until `tex` is stored as ASTC (or a few seconds pass).
bool waitCompressed(wmgl_surface* surface, GLuint tex) {
    for (int i = 0; i < 400; ++i) {
        wmgl_surface_swap(surface);
        glFinish();
        if (compressed(tex)) return true;
        ::usleep(10000);
    }
    return false;
}

GLuint makeTexture(GLenum internalFormat, int size, const std::vector<uint8_t>& texels) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(internalFormat), size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                 texels.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return tex;
}

// Level 0 of `tex` as sampled by a shader (texelFetch), drawn into an RGBA8
// target `size` x `size`: sampling must not decode the texture.
std::vector<uint8_t> sampled(GLuint tex, int size) {
    GLuint target = 0, fb = 0;
    glGenTextures(1, &target);
    glBindTexture(GL_TEXTURE_2D, target);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    static GLuint prog = gpu::program(
        "#version 330 core\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n",
        "#version 330 core\nuniform sampler2D t;\nout vec4 c;\n"
        "void main() { c = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }\n");
    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);
    glViewport(0, 0, size, size);
    glBindVertexArray(gpu::quad());
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    std::vector<uint8_t> out = gpu::readRGBA8(0, 0, size, size);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fb);
    glDeleteTextures(1, &target);
    return out;
}

std::vector<uint8_t> getImage(GLuint tex, int level, int size) {
    std::vector<uint8_t> out(static_cast<size_t>(size) * size * 4);
    glBindTexture(GL_TEXTURE_2D, tex);
    glGetTexImage(GL_TEXTURE_2D, level, GL_RGBA, GL_UNSIGNED_BYTE, out.data());
    return out;
}

struct QuickAstc {
    QuickAstc() { setenv("WINEMETALGL_ASTC_DELAY", "1", 1); }
    ~QuickAstc() { unsetenv("WINEMETALGL_ASTC_DELAY"); }
};

}  // namespace

// A generic compressed RGBA texture becomes ASTC once quiet and samples within
// ASTC 4x4's error; sampling keeps it compressed.
GPU_TEST(gpu_astc_generic_rgba_sampled) {
    QuickAstc quick;
    gpu::Fixture f(64, 64);
    CHECK(f.ok);
    const int size = 128;
    const std::vector<uint8_t> image = testImage(size, size, true);
    GLuint tex = makeTexture(GL_COMPRESSED_RGBA, size, image);
    CHECK_GL();
    if (!WMGL_ENABLE_ASTC) {
        for (int i = 0; i < 10; ++i) wmgl_surface_swap(f.surface);
        glFinish();
        CHECK(!compressed(tex));  // compiled out: stays uncompressed
        glDeleteTextures(1, &tex);
        return;
    }
    CHECK(waitCompressed(f.surface, tex));
    const std::vector<uint8_t> got = sampled(tex, size);
    const double db = psnr(image.data(), got.data(), static_cast<size_t>(size) * size);
    std::printf("  ASTC 4x4 sampled: %.1f dB\n", db);
    CHECK(db > 38.0);
    CHECK(compressed(tex));  // sampling did not decode it
    // A plain RGBA8 texture is never compressed.
    GLuint plain = makeTexture(GL_RGBA8, size, image);
    for (int i = 0; i < 5; ++i) wmgl_surface_swap(f.surface);
    glFinish();
    ::usleep(100000);
    for (int i = 0; i < 5; ++i) wmgl_surface_swap(f.surface);
    CHECK(!compressed(plain));
    glDeleteTextures(1, &plain);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// Writes after compression: the texture is decoded first, so the rest of it
// keeps its (ASTC-decoded) texels and the written region is exact.
GPU_TEST(gpu_astc_write_after_compression) {
    if (!WMGL_ENABLE_ASTC) return;  // compiled out
    QuickAstc quick;
    gpu::Fixture f(64, 64);
    CHECK(f.ok);
    const int size = 128;
    const std::vector<uint8_t> image = testImage(size, size, false);
    GLuint tex = makeTexture(GL_COMPRESSED_RGB, size, image);
    CHECK(waitCompressed(f.surface, tex));
    std::vector<uint8_t> patch(16 * 16 * 4, 0x40);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 8, 8, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, patch.data());
    CHECK(!compressed(tex));
    const std::vector<uint8_t> back = getImage(tex, 0, size);
    // Row 40 is outside the patch: close to the original.
    const size_t row = 80;
    const double db = psnr(&image[row * size * 4], &back[row * size * 4], static_cast<size_t>(size), 3);
    std::printf("  after decode, untouched row: %.1f dB\n", db);
    CHECK(db > 38.0);
    CHECK_EQ(back[(10 * size + 10) * 4], static_cast<uint8_t>(0x40));
    CHECK_EQ(back[(10 * size + 10) * 4 + 3], static_cast<uint8_t>(255));  // RGB: alpha one
    // Mipmaps regenerate from the decoded texels, and it compresses again later.
    glGenerateMipmap(GL_TEXTURE_2D);
    CHECK_GL();
    CHECK(waitCompressed(f.surface, tex));
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// sRGB: the stored encoding survives compression and decoding (no extra
// conversion): readback gives back the uploaded values within ASTC's error.
GPU_TEST(gpu_astc_srgb_round_trip) {
    if (!WMGL_ENABLE_ASTC) return;  // compiled out
    QuickAstc quick;
    gpu::Fixture f(64, 64);
    CHECK(f.ok);
    const int size = 128;
    const std::vector<uint8_t> image = testImage(size, size, true);
    GLuint tex = makeTexture(GL_COMPRESSED_SRGB_ALPHA, size, image);
    CHECK(waitCompressed(f.surface, tex));
    const std::vector<uint8_t> back = getImage(tex, 0, size);  // decodes
    const double db = psnr(image.data(), back.data(), static_cast<size_t>(size) * size);
    std::printf("  sRGB round trip: %.1f dB\n", db);
    CHECK(db > 38.0);
    // A smaller mip level, too (level 2: 32x32).
    const std::vector<uint8_t> level2 = getImage(tex, 2, 32);
    CHECK(level2[3] > 0);
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// Redefining a compressed texture at another size (the viewer does this when
// a texture streams in at a higher resolution) replaces it: no decode, no
// error, and the new images are exact.
GPU_TEST(gpu_astc_redefine_other_size) {
    if (!WMGL_ENABLE_ASTC) return;  // compiled out
    QuickAstc quick;
    gpu::Fixture f(64, 64);
    CHECK(f.ok);
    const std::vector<uint8_t> small = testImage(64, 64, true);
    GLuint tex = makeTexture(GL_COMPRESSED_RGBA, 64, small);
    CHECK(waitCompressed(f.surface, tex));
    const int size = 128;
    std::vector<uint8_t> big(static_cast<size_t>(size) * size * 4, 0x80);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, big.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    CHECK_GL();
    CHECK(!compressed(tex));
    const std::vector<uint8_t> back = getImage(tex, 0, size);
    CHECK_EQ(back[0], static_cast<uint8_t>(0x80));
    CHECK_EQ(back[(static_cast<size_t>(size) * size - 1) * 4 + 3], static_cast<uint8_t>(0x80));
    CHECK(waitCompressed(f.surface, tex));
    glDeleteTextures(1, &tex);
    CHECK_GL();
}
