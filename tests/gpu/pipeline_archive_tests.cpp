// The on-disk pipeline cache (PipelineArchive, pipeline_cache.mm) across
// runs: each run's new pipelines go to a new file (the cache file, then
// <file>.1, <file>.2 ...), and a file written by an earlier run is never
// opened for writing again. Metal's serializer crashed re-packing a large
// archive opened from disk with additions (the Second Life viewer's 211 MB
// cache, SIGSEGV in MTLMetalScriptBuilderImpl::initFromData).
//
// The cache is one per process, so the test runs this binary again for each
// "run" (WMGL_ARCHIVE_CHILD=<run>), against a cache directory of its own.
#include <mach-o/dyld.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "gpu.h"

namespace {

// Draws `count` programs, each a distinct pipeline (its own fragment colour),
// numbered from `first`.
void drawPrograms(int first, int count) {
    GLuint vao = gpu::quad();
    glBindVertexArray(vao);
    for (int i = first; i < first + count; ++i) {
        char fs[256];
        std::snprintf(fs, sizeof(fs),
                      "#version 410 core\nout vec4 color;\nvoid main() { color = vec4(%d.0 / 255.0, 0.25, 0.5, 1.0); }\n",
                      i);
        GLuint p = gpu::program("#version 410 core\nlayout(location = 0) in vec2 pos;\n"
                                "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n",
                                fs);
        glUseProgram(p);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glFinish();
        glDeleteProgram(p);
    }
}

std::string selfPath() {
    char path[4096];
    uint32_t size = sizeof(path);
    return _NSGetExecutablePath(path, &size) == 0 ? std::string(path) : std::string();
}

struct FileState {
    bool exists = false;
    off_t size = 0;
    ino_t inode = 0;
    long mtime = 0;
    bool operator==(const FileState& o) const {
        return exists == o.exists && size == o.size && inode == o.inode && mtime == o.mtime;
    }
};

FileState stateOf(const std::string& file) {
    FileState s;
    struct stat st;
    if (::stat(file.c_str(), &st) == 0) {
        s.exists = true;
        s.size = st.st_size;
        s.inode = st.st_ino;
        s.mtime = st.st_mtimespec.tv_sec * 1000000000L + st.st_mtimespec.tv_nsec;
    }
    return s;
}

// The cache's one file in `dir` without a part number (the run names it
// after the program, WineMetalGL build, GPU and macOS build).
std::string baseFile(const std::string& dir) {
    std::string found;
    if (DIR* d = ::opendir(dir.c_str())) {
        while (dirent* e = ::readdir(d)) {
            const std::string name = e->d_name;
            if (name.size() > 9 && name.compare(name.size() - 9, 9, ".metallib") == 0) found = dir + "/" + name;
        }
        ::closedir(d);
    }
    return found;
}

// Runs this binary as run `run`; returns the number of new pipelines it
// saved to the cache (the log's "saved N new pipelines"), -1 on failure.
long runChild(const std::string& dir, int run) {
    const std::string self = selfPath();
    const std::string out = dir + "/run" + std::to_string(run) + ".txt";
    const std::string command = "WINEMETALGL_PIPELINE_CACHE='" + dir + "' WMGL_ARCHIVE_CHILD=" + std::to_string(run) +
                                " WINEMETALGL_LOG=pipeline:2 WINEMETALGL_LOG_FILE=0 '" + self + "' gpu_pipeline_archive_runs > '" + out + "' 2>&1";
    if (std::system(command.c_str()) != 0) return -1;
    long saved = -1;
    if (FILE* f = std::fopen(out.c_str(), "r")) {
        char line[1024];
        while (std::fgets(line, sizeof(line), f))
            if (const char* at = std::strstr(line, "pipeline cache: saved ")) std::sscanf(at, "pipeline cache: saved %ld", &saved);
        std::fclose(f);
    }
    return saved;
}

}  // namespace

GPU_TEST(gpu_pipeline_archive_runs) {
    if (const char* child = std::getenv("WMGL_ARCHIVE_CHILD")) {
        // A run: programs 0-7 every time, plus eight of its own; the cache
        // finishes reading (asynchronously) before the first draw.
        const int run = std::atoi(child);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        drawPrograms(0, 8);
        drawPrograms(100 * run, 8);
        return;  // the cache is saved at exit
    }
    char templ[] = "/tmp/wmgl-archive-XXXXXX";
    const char* dir = ::mkdtemp(templ);
    CHECK(dir != nullptr);
    if (!dir) return;
    const std::string d = dir;
    // Run 1 writes the cache file with all sixteen.
    CHECK_EQ(runChild(d, 1), 16L);
    const std::string base = baseFile(d);
    CHECK(!base.empty());
    const FileState first = stateOf(base);
    CHECK(first.exists && first.size > 0);
    // Run 2 finds programs 0-7 in it and saves only its own eight, as part
    // 1; the cache file is not written again.
    CHECK_EQ(runChild(d, 2), 8L);
    CHECK(stateOf(base) == first);
    CHECK(stateOf(base + ".1").exists);
    // Run 3 likewise, as part 2.
    CHECK_EQ(runChild(d, 3), 8L);
    CHECK(stateOf(base) == first);
    CHECK(stateOf(base + ".1").exists && stateOf(base + ".2").exists);
    std::system(("rm -rf '" + d + "'").c_str());
}
