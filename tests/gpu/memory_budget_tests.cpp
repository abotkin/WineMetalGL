// Memory the core keeps for itself (docs/building.md): transient chunks are
// released after a quiet period, the on-disk pipeline cache is opt-in, and
// the video memory reported to programs is a realistic figure, not Metal's
// recommended working set (most of RAM on unified memory).
#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "gpu.h"

namespace {

std::string selfPath() {
    char path[4096];
    uint32_t size = sizeof(path);
    return _NSGetExecutablePath(path, &size) == 0 ? std::string(path) : std::string();
}

// Runs this binary's test `test` with environment `env` ("A=b C=d");
// returns its output, or "" if it failed.
std::string runChild(const char* test, const std::string& env) {
    char templ[] = "/tmp/wmgl-memory-XXXXXX";
    const int fd = ::mkstemp(templ);
    if (fd < 0) return "";
    ::close(fd);
    const std::string command = env + " WMGL_MEMORY_CHILD=1 WINEMETALGL_LOG_FILE=0 '" + selfPath() + "' " + test + " > " +
                                templ + " 2>&1";
    const int status = std::system(command.c_str());
    std::string out;
    if (FILE* f = std::fopen(templ, "r")) {
        char line[1024];
        while (std::fgets(line, sizeof(line), f)) out += line;
        std::fclose(f);
    }
    ::unlink(templ);
    return status == 0 ? out : "";
}

unsigned long long counter(const char* name) {
    unsigned long long value = 0;
    wmgl_stats_counter(name, &value);
    return value;
}

}  // namespace

// A burst of texture uploads in one command buffer fills many 4 MiB staging
// chunks; once the GPU is done and they have been idle past the quiet period
// (2 s), the next allocation releases them down to the 16 MiB floor.
GPU_TEST(gpu_transient_chunks_released_when_idle) {
    if (!WMGL_TRANSIENT_TRIM) return;  // compiled out
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 512, 512, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    std::vector<uint8_t> texels(512 * 512 * 4, 0x80);
    const unsigned long long before = counter("transientChunkBytes");
    for (int i = 0; i < 64; ++i)  // 64 MiB staged, no flush in between
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 512, 512, GL_RGBA, GL_UNSIGNED_BYTE, texels.data());
    const unsigned long long burst = counter("transientChunkBytes");
    CHECK(burst >= before + (48ull << 20));
    glFinish();
    std::this_thread::sleep_for(std::chrono::milliseconds(2600));
    // Small allocations (a 64x64 upload each) give the allocator its chance to trim.
    for (int i = 0; i < 3; ++i) {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, texels.data());
        glFinish();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    const unsigned long long after = counter("transientChunkBytes");
    std::printf("  transient chunks: %llu MB before, %llu MB after the burst, %llu MB after idling\n", before >> 20,
                burst >> 20, after >> 20);
    CHECK(after <= (20ull << 20));
    glDeleteTextures(1, &tex);
    CHECK_GL();
}

// Without WINEMETALGL_PIPELINE_CACHE there is no on-disk pipeline cache: a
// run with HOME in a new directory draws and leaves no cache directory.
GPU_TEST(gpu_pipeline_cache_off_by_default) {
    if (!WMGL_PIPELINE_CACHE_OPT_IN) return;  // compiled out
    if (std::getenv("WMGL_MEMORY_CHILD")) {
        GLuint vao = gpu::quad();
        GLuint p = gpu::program("#version 410 core\nlayout(location = 0) in vec2 pos;\n"
                                "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n",
                                "#version 410 core\nout vec4 color;\nvoid main() { color = vec4(0.5); }\n");
        glUseProgram(p);
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glFinish();
        return;
    }
    char templ[] = "/tmp/wmgl-home-XXXXXX";
    const char* home = ::mkdtemp(templ);
    CHECK(home != nullptr);
    if (!home) return;
    const std::string out = runChild("gpu_pipeline_cache_off_by_default", std::string("HOME='") + home + "'");
    CHECK(out.find("PASS gpu_pipeline_cache_off_by_default") != std::string::npos);
    struct stat st;
    CHECK(::stat((std::string(home) + "/Library/Caches/WineMetalGL/pipelines").c_str(), &st) != 0);
    // WINEMETALGL_PIPELINE_CACHE=1 turns it on, in the default directory.
    const std::string on = runChild("gpu_pipeline_cache_off_by_default",
                                    std::string("HOME='") + home + "' WINEMETALGL_PIPELINE_CACHE=1");
    CHECK(on.find("PASS gpu_pipeline_cache_off_by_default") != std::string::npos);
    CHECK(::stat((std::string(home) + "/Library/Caches/WineMetalGL/pipelines").c_str(), &st) == 0);
    std::system((std::string("rm -rf '") + home + "'").c_str());
}

// The video memory reported (GL_NVX_gpu_memory_info and wmgl_video_memory_mb):
// on macOS the smallest of the working set, RAM / 4 and 8 GiB, at least
// 1 GiB; WINEMETALGL_VIDEO_MEMORY_MB overrides it.
GPU_TEST(gpu_video_memory_reported) {
    if (!WMGL_REALISTIC_VIDEO_MEMORY) return;  // compiled out
    GLint totalKiB = 0;
    glGetIntegerv(GL_GPU_MEMORY_INFO_TOTAL_AVAILABLE_MEMORY_NVX, &totalKiB);
    const unsigned mb = wmgl_video_memory_mb();
    if (std::getenv("WMGL_MEMORY_CHILD")) {
        std::printf("video memory %u MB, NVX %d KiB\n", mb, totalKiB);
        return;
    }
    uint64_t ram = 0;
    size_t size = sizeof(ram);
    sysctlbyname("hw.memsize", &ram, &size, nullptr, 0);
    const uint64_t expectedMax = std::max<uint64_t>(std::min<uint64_t>(ram / 4, 8ull << 30), 1ull << 30) >> 20;
    CHECK(mb >= 1024 && mb <= expectedMax);
    CHECK_EQ(static_cast<long long>(totalKiB), static_cast<long long>(mb) * 1024);
    const std::string out = runChild("gpu_video_memory_reported", "WINEMETALGL_VIDEO_MEMORY_MB=3000");
    CHECK(out.find("video memory 3000 MB, NVX 3072000 KiB") != std::string::npos);
    CHECK_GL();
}

// Memory pressure (wmgl_trim_memory, or the system's notification): the
// next allocation releases every transient chunk the GPU is done with, with
// no quiet period and no floor.
GPU_TEST(gpu_memory_trim_releases_transient_chunks) {
    if (!WMGL_MEMORY_PRESSURE) return;  // compiled out
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 512, 512, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    std::vector<uint8_t> texels(512 * 512 * 4, 0x40);
    for (int i = 0; i < 32; ++i)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 512, 512, GL_RGBA, GL_UNSIGNED_BYTE, texels.data());
    glFinish();
    const unsigned long long burst = counter("transientChunkBytes");
    CHECK(burst >= (24ull << 20));
    wmgl_trim_memory(2);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, texels.data());
    const unsigned long long after = counter("transientChunkBytes");
    std::printf("  transient chunks: %llu MB after the burst, %llu MB after wmgl_trim_memory\n", burst >> 20, after >> 20);
    // At most two chunks: the one being filled when the request came, and
    // the one the small upload then takes.
    CHECK(after <= (8ull << 20));
    glFinish();
    // The texture still holds what was uploaded.
    const std::vector<uint8_t> pixel = [&] {
        GLuint fb = 0;
        glGenFramebuffers(1, &fb);
        glBindFramebuffer(GL_FRAMEBUFFER, fb);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        std::vector<uint8_t> p = gpu::readRGBA8(100, 100, 1, 1);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fb);
        return p;
    }();
    const uint8_t expected[4] = {0x40, 0x40, 0x40, 0x40};
    CHECK(gpu::near(pixel.data(), expected));
    glDeleteTextures(1, &tex);
    CHECK_GL();
}
